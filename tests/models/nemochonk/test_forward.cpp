// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
//
// The whole NemoChonk forward on the tiny converted fixture against tools/nemochonk/reference.py's FP32 logits
// (NINFER_NEMOCHONK_FIXTURE: the directory tools/nemochonk/make_runtime_fixture.py writes, tiny.ninfer and
// golden.json; skips with 77 without it). Checks, all with the experts served from the artifact file:
//   * the prompt's last logits and three forced decode steps against the reference;
//   * the prompt in two chunks gives the same logits as in one;
//   * a checkpoint restored after a decode step replays that step exactly;
//   * the device expert tier serves the same logits as the pinned RAM records;
//   * a 72-token prompt in one call (the BF16 linears' wide MMA tiles, the router's tensor-core projection) against
//     the same prompt in chunks of 16 (the linears' decode tile, the exact FP32 router);
// and, with three slots (lanes):
//   * a decode round of three one-token rows (three sequences at different positions, one of them a different prompt)
//     gives each row the logits it gets alone, so the slots' GDP states and DSA stores stay apart;
//   * a mixed call (one slot's prompt as a prefill row beside another slot's decode row) gives both their own logits;
//   * read_logits returns the rows' columns, and a checkpoint is refused by any slot but its own;
// and in resident expert mode (every record in a device frame or pinned RAM, read through always-complete tables):
//   * the prompt and the decode steps equal the file-backed forward's (placement invariance; the first decode of a row
//     count runs eagerly, the second is captured as a CUDA graph, later ones replay it);
//   * twelve rounds over three slots with the row count changing (3, 2, 1, 3, ...) and positions growing, with records
//     moving between frames and slots between rounds, equal the file-backed (eager) forward's rounds, each row count
//     captured once and replayed after;
//   * the inclusive placement's early copies: in a captured graph a block's cache step follows its router and the previous block's
//     experts, runs beside its mixer and comes before its experts.
// The reference bounds catch only gross errors (see kReferenceCosine); ninfer_nemochonk_streams_check, which reads the
// prompt's streams this test writes with NINFER_NEMOCHONK_DUMP_STREAMS, checks each sublayer closely.

#include "artifact/reader.h"
#include "core/device.h"
#include "models/dsv4/execution/expert_source.h"
#include "models/nemochonk/execution/forward.h"
#include "models/nemochonk/execution/resident_experts.h"
#include "models/nemochonk/model.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <iterator>
#include <map>
#include <set>
#include <vector>

namespace nc   = ninfer::models::nemochonk;
namespace dsv4 = ninfer::models::dsv4;
using ninfer::artifact::Json;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

void cuda(cudaError_t status) {
    if (status != cudaSuccess) { throw std::runtime_error(cudaGetErrorString(status)); }
}

std::vector<cudaGraphNode_t> dependencies(cudaGraphNode_t node) {
#if CUDART_VERSION >= 13000
    const auto get = [&](cudaGraphNode_t* out, std::size_t* n) { return cudaGraphNodeGetDependencies(node, out, nullptr, n); };
#else
    const auto get = [&](cudaGraphNode_t* out, std::size_t* n) { return cudaGraphNodeGetDependencies(node, out, n); };
#endif
    std::size_t n = 0;
    cuda(get(nullptr, &n));
    std::vector<cudaGraphNode_t> from(n);
    if (n != 0) { cuda(get(from.data(), &n)); }
    return from;
}

// ResidentExperts::prefetch and stage around two blocks, captured and never run. A missing dependency between the two
// streams need not change any output here (on Windows least of all), so the graph's edges are checked instead. Memsets
// of distinct values stand for a block's router, mixer and experts; the kernel nodes are the cache steps. `guess`: the
// first block also guesses the second's route (its own memset), as Forward does.
void check_prefetch_graph(nc::ResidentExperts& resident, bool guess) {
    cudaStream_t stream = nullptr;
    cudaGraph_t graph   = nullptr;
    void* scratch       = nullptr;
    cuda(cudaMalloc(&scratch, 256));
    cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    enum : int { Router = 1, Mixer = 2, Experts = 3, Guess = 4 };
    const std::string name = guess ? "guess graph: " : "prefetch graph: ";
    // A call that fails between a prefetch and its stage, or between a guess and the step it is for: abandoned, its capture still ends, and the next one is clean.
    cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
    resident.prefetch(0, resident.route_ids(0, 1), stream);
    if (guess) {
        resident.guess(1, resident.guess_ids(1, 1), stream);
        (void)resident.stage(0, resident.route_ids(0, 1), stream);
    }
    resident.abandon_call(stream);
    const cudaError_t ended = cudaStreamEndCapture(stream, &graph);
    check(ended == cudaSuccess && graph != nullptr, name + "a capture abandoned after it ends (" + cudaGetErrorString(ended) + ")");
    if (graph != nullptr) { cuda(cudaGraphDestroy(graph)); }
    graph = nullptr;
    cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
    for (int block = 0; block < 2; ++block) {
        const auto bank        = static_cast<std::uint32_t>(block);
        const ninfer::Tensor ids = resident.route_ids(bank, 1);
        cuda(cudaMemsetAsync(scratch, block * 10 + Router, 256, stream));
        resident.prefetch(bank, ids, stream);
        if (guess && block == 0) {
            cuda(cudaMemsetAsync(scratch, Guess, 256, stream));
            resident.guess(1, resident.guess_ids(1, 1), stream);
        }
        cuda(cudaMemsetAsync(scratch, block * 10 + Mixer, 256, stream));
        (void)resident.stage(bank, ids, stream);
        cuda(cudaMemsetAsync(scratch, block * 10 + Experts, 256, stream));
    }
    cuda(cudaStreamEndCapture(stream, &graph));

    std::size_t count = 0;
    cuda(cudaGraphGetNodes(graph, nullptr, &count));
    std::vector<cudaGraphNode_t> nodes(count);
    cuda(cudaGraphGetNodes(graph, nodes.data(), &count));
    std::map<int, cudaGraphNode_t> steps;
    std::vector<cudaGraphNode_t> kernels;
    std::map<cudaGraphNode_t, std::set<cudaGraphNode_t>> before; // every node's ancestors
    for (const cudaGraphNode_t node : nodes) {
        cudaGraphNodeType type{};
        cuda(cudaGraphNodeGetType(node, &type));
        if (type == cudaGraphNodeTypeKernel) { kernels.push_back(node); }
        if (type == cudaGraphNodeTypeMemset) {
            cudaMemsetParams params{};
            cuda(cudaGraphMemsetNodeGetParams(node, &params));
            steps[static_cast<int>(params.value)] = node;
        }
        std::vector<cudaGraphNode_t> todo{node};
        while (!todo.empty()) {
            const cudaGraphNode_t at = todo.back();
            todo.pop_back();
            for (const cudaGraphNode_t f : dependencies(at)) { if (before[node].insert(f).second) { todo.push_back(f); } }
        }
    }
    const std::size_t want_steps = guess ? 7 : 6, want_kernels = guess ? 6 : 4;
    check(steps.size() == want_steps && kernels.size() == want_kernels, name + std::to_string(steps.size()) + " steps and " + std::to_string(kernels.size()) +
                                                                            " cache kernels (want " + std::to_string(want_steps) + " and " + std::to_string(want_kernels) + ")");
    int after_router = 0, beside_mixer = 0, before_experts = 0, after_previous = 0;
    int guesses = 0, beside_experts = 0, before_next = 0;
    if (steps.size() == want_steps) {
        for (const cudaGraphNode_t kernel : kernels) {
            if (!guess || before[kernel].count(steps.at(Guess)) == 0 || before[kernel].count(steps.at(10 + Router)) != 0) { continue; }
            ++guesses;
            if (before[kernel].count(steps.at(Experts)) == 0 && before[steps.at(Experts)].count(kernel) == 0) { ++beside_experts; }
            int behind = 0; // the second step's kernels that wait for it
            for (const cudaGraphNode_t other : kernels) { behind += before[other].count(steps.at(10 + Router)) != 0 && before[other].count(kernel) != 0 ? 1 : 0; }
            if (behind == 2 && before[steps.at(10 + Experts)].count(kernel) != 0) { ++before_next; }
        }
        for (int block = 0; block < 2; ++block) {
            const auto step = [&](int what) { return steps.at(block * 10 + what); };
            for (const cudaGraphNode_t kernel : kernels) {
                if (block == 1 && before[kernel].count(steps.at(Experts)) != 0) { ++after_previous; }
                if (before[kernel].count(step(Router)) == 0 || (block == 0 && before[kernel].count(steps.at(Experts)) != 0)) { continue; } // the other block's
                ++after_router;
                if (before[kernel].count(step(Mixer)) == 0 && before[step(Mixer)].count(kernel) == 0) { ++beside_mixer; }
                if (before[step(Experts)].count(kernel) != 0) { ++before_experts; }
            }
        }
    }
    const int extra = guess ? 2 : 0; // the guess's kernels follow the first router and run beside its mixer too
    check(after_router == 4 + extra, name + "every cache step follows its router");
    check(beside_mixer == 4 + extra, name + "every cache step runs beside its mixer");
    check(before_experts == 4, name + "every cache step comes before its experts");
    check(after_previous == 2, name + "the second cache step follows the first block's experts");
    if (guess) {
        check(guesses == 2, name + "the guess follows its router");
        check(beside_experts == 2, name + "the guess runs beside the first block's experts");
        check(before_next == 2, name + "the guess comes before the second block's cache step and experts");
    }
    cuda(cudaGraphDestroy(graph));
    cuda(cudaStreamDestroy(stream));
    cuda(cudaFree(scratch));
}

// The runtime against itself (batching, chunking, restores, placement, graphs): the same arithmetic, so equal logits.
constexpr double kTolerance = 0.04; // absolute, on logits whose spread is about 0.4
constexpr double kClearGap  = 0.08; // the other run's top-1 must match where it leads by this much

// The runtime against reference.py, end to end: only gross errors. The fixture amplifies rounding (a few BF16 steps
// move an MXFP8-coded activation a whole E4M3 step), so the reference itself, with its linear outputs rounded to BF16
// as the runtime serves them, moves its logits by up to 0.6, changes its top-1 and keeps a centred cosine of 0.89;
// the runtime measured 0.84 to 0.996 and at most 0.91 (2026-12-21), and K and V swapped in the DSA block read 0.07 to
// 0.37 and 2.0. ninfer_nemochonk_streams_check holds each sublayer to the reference closely instead.
constexpr double kReferenceCosine  = 0.7;
constexpr double kReferenceMaxDiff = 1.5;

// Column `column` of a call's logits [vocab, B].
std::vector<float> download(const ninfer::Tensor& logits, cudaStream_t stream, std::int32_t column = 0) {
    std::vector<float> out(static_cast<std::size_t>(logits.ne[0]));
    cudaMemcpyAsync(out.data(), static_cast<const float*>(logits.data) + std::size_t(column) * out.size(), out.size() * 4,
                    cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    return out;
}

// One row of `slot`.
const ninfer::Tensor& run(nc::Forward& forward, std::span<const std::int32_t> tokens, std::int32_t start, std::int32_t slot = 0) {
    const nc::ForwardRow row{.slot = slot, .start = start, .tokens = tokens};
    return forward.run(std::span<const nc::ForwardRow>(&row, 1));
}

int argmax(const std::vector<float>& v) { return static_cast<int>(std::max_element(v.begin(), v.end()) - v.begin()); }

void compare(const std::vector<float>& got, const std::vector<float>& want, double tolerance, const std::string& what) {
    if (got.size() != want.size()) {
        check(false, what + ": vocabulary size");
        return;
    }
    double worst = 0;
    bool finite  = true;
    for (std::size_t i = 0; i < got.size(); ++i) {
        finite = finite && std::isfinite(got[i]);
        worst  = std::max(worst, std::abs(double(got[i]) - double(want[i])));
    }
    std::vector<float> sorted = want;
    std::partial_sort(sorted.begin(), sorted.begin() + 2, sorted.end(), std::greater<>());
    const bool clear = double(sorted[0]) - double(sorted[1]) >= kClearGap;
    std::printf("%-48s max |diff| %.5f, top-1 %d (reference %d)\n", what.c_str(), worst, argmax(got), argmax(want));
    check(finite, what + ": finite logits");
    check(worst <= tolerance, what + ": within tolerance");
    if (clear) { check(argmax(got) == argmax(want), what + ": the other run's clear top-1"); }
}

void compare_reference(const std::vector<float>& got, const std::vector<float>& want, const std::string& what) {
    if (got.size() != want.size()) {
        check(false, what + ": vocabulary size");
        return;
    }
    const std::size_t n = got.size();
    double mean_got = 0, mean_want = 0, worst = 0;
    bool finite = true;
    for (std::size_t i = 0; i < n; ++i) {
        finite = finite && std::isfinite(got[i]);
        mean_got += got[i];
        mean_want += want[i];
        worst = std::max(worst, std::abs(double(got[i]) - double(want[i])));
    }
    mean_got /= double(n);
    mean_want /= double(n);
    double dot = 0, norm_got = 0, norm_want = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const double a = got[i] - mean_got, b = want[i] - mean_want;
        dot += a * b;
        norm_got += a * a;
        norm_want += b * b;
    }
    const double cosine = dot / std::sqrt(norm_got * norm_want);
    std::printf("%-48s centred cosine %.4f, max |diff| %.5f, top-1 %d (reference %d)\n", what.c_str(), cosine, worst,
                argmax(got), argmax(want));
    check(finite, what + ": finite logits");
    check(cosine >= kReferenceCosine, what + ": centred cosine against the reference");
    check(worst <= kReferenceMaxDiff, what + ": max |diff| against the reference");
}

std::vector<float> floats(const Json& row) {
    std::vector<float> out;
    for (const auto& v : row) { out.push_back(v.get<float>()); }
    return out;
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const char* dir = std::getenv("NINFER_NEMOCHONK_FIXTURE");
    if (dir == nullptr || dir[0] == '\0') {
        std::printf("SKIP: NINFER_NEMOCHONK_FIXTURE is not set\n");
        return 77;
    }
    const std::filesystem::path root(dir);
    std::ifstream golden_file(root / "golden.json");
    std::stringstream text;
    text << golden_file.rdbuf();
    const Json golden = Json::parse(text.str());
    const std::vector<std::int32_t> prompt = golden.at("prompt").get<std::vector<std::int32_t>>();
    const std::vector<std::int32_t> decode = golden.at("decode").get<std::vector<std::int32_t>>();

    ninfer::artifact::Reader reader(root / "tiny.ninfer");
    auto plan        = nc::plan_load(reader);
    const auto banks = plan.file_banks();
    ninfer::DeviceContext device(0);
    auto model          = nc::materialize_model(std::move(plan), device, nullptr);
    const auto& config  = model->config();
    cudaStream_t stream = device.stream;

    constexpr std::uint32_t kChunk = 80;
    dsv4::FileExpertOptions options;
    options.cache_bytes   = 64ULL << 20;
    options.staging_slots = 1;
    options.max_entries   = static_cast<std::int32_t>(config.moe.top_k * kChunk);
    dsv4::FileExpertSource experts(reader, model->expert_banks(), config.moe.experts, options);
    constexpr std::uint32_t kSlots = 3;
    nc::Forward forward(*model, experts, {.max_context = 128, .max_chunk = kChunk, .slots = kSlots}, stream);
    check(forward.slots() == static_cast<std::int32_t>(kSlots), "the forward holds three slots");

    // The reference: the prompt, then each decode token.
    const std::vector<float> prefill = download(run(forward, prompt, 0), stream);
    compare_reference(prefill, floats(golden.at("prefill_logits")), "prompt (one chunk)");
    std::vector<std::vector<float>> steps;
    for (std::size_t i = 0; i < decode.size(); ++i) {
        const std::int32_t token = decode[i];
        steps.push_back(download(run(forward, {&token, 1}, forward.position(0)), stream));
        compare_reference(steps.back(), floats(golden.at("decode_logits").at(i)), "decode step " + std::to_string(i + 1));
    }
    check(forward.position(0) == static_cast<std::int32_t>(prompt.size() + decode.size()), "the position counts every token");

    // Two chunks: the GDP and DSA state carry across calls.
    const std::size_t split = 5;
    (void)run(forward, {prompt.data(), split}, 0);
    const std::vector<float> chunked = download(run(forward, {prompt.data() + split, prompt.size() - split}, static_cast<std::int32_t>(split)), stream);
    compare(chunked, prefill, 1e-3, "prompt (5 + 7) against one chunk");

    // A checkpoint after the prompt replays the first decode step exactly; another slot cannot restore it.
    ninfer::models::lane_program::ForwardCheckpoint checkpoint;
    forward.capture(0, checkpoint);
    const std::int32_t first = decode[0];
    const std::vector<float> once = download(run(forward, {&first, 1}, forward.position(0)), stream);
    forward.restore(0, checkpoint);
    const std::vector<float> again = download(run(forward, {&first, 1}, forward.position(0)), stream);
    compare(again, once, 1e-5, "decode after restore against before");
    bool refused = false;
    try {
        forward.restore(1, checkpoint);
    } catch (const std::invalid_argument&) { refused = true; }
    check(refused, "a checkpoint restores only into its own slot");

    // Three lanes. Slot 1 runs a different prompt (the same tokens shifted by one), slot 2 the prompt; slot 0 stands
    // after the prompt and the first decode token. A decode round of one row each gives every row its own logits.
    {
        std::vector<std::int32_t> other = prompt;
        for (auto& token : other) { token = (token + 1) % static_cast<std::int32_t>(config.vocab_size); }
        const std::vector<float> other_alone = download(run(forward, other, 0, 1), stream);
        const std::int32_t other_next        = argmax(other_alone);
        const std::vector<float> other_step  = download(run(forward, {&other_next, 1}, forward.position(1), 1), stream);
        (void)run(forward, other, 0, 1); // back to the end of its prompt
        (void)run(forward, prompt, 0, 2);
        (void)run(forward, prompt, 0, 0);
        (void)run(forward, {&decode[0], 1}, forward.position(0), 0);
        const std::int32_t second = decode[1];
        const nc::ForwardRow rows[] = {{.slot = 1, .start = forward.position(1), .tokens = {&other_next, 1}},
                                       {.slot = 0, .start = forward.position(0), .tokens = {&second, 1}},
                                       {.slot = 2, .start = forward.position(2), .tokens = {&first, 1}}};
        const ninfer::Tensor& logits = forward.run(rows);
        check(logits.ne[1] == 3, "a decode round's logits have one column per row");
        check(forward.last_shape().decode() && forward.last_shape().rows == 3, "a round of one-token rows has the decode shape");
        std::vector<float> host(std::size_t(config.vocab_size) * 3);
        forward.read_logits(3, config.vocab_size, host.data());
        const auto column = [&](int c) { return std::vector<float>(host.begin() + std::ptrdiff_t(c) * config.vocab_size,
                                                                   host.begin() + std::ptrdiff_t(c + 1) * config.vocab_size); };
        compare(column(0), other_step, 1e-3, "round row 0 (slot 1, other prompt) against alone");
        compare(column(1), steps[1], 1e-3, "round row 1 (slot 0, step 2) against alone");
        compare(column(2), once, 1e-3, "round row 2 (slot 2, step 1) against alone");
        check(forward.position(0) == static_cast<std::int32_t>(prompt.size() + 2) && forward.position(1) == static_cast<std::int32_t>(prompt.size() + 1) &&
                  forward.position(2) == static_cast<std::int32_t>(prompt.size() + 1),
              "each slot advances by its own row");

        // A mixed call: slot 1 starts the prompt afresh beside slot 0's third decode step.
        const std::int32_t third = decode[2];
        const nc::ForwardRow mixed[] = {{.slot = 1, .start = 0, .tokens = prompt},
                                        {.slot = 0, .start = forward.position(0), .tokens = {&third, 1}}};
        const ninfer::Tensor& mixed_logits = forward.run(mixed);
        compare(download(mixed_logits, stream, 0), prefill, kTolerance, "mixed call: the prefill row against alone");
        compare(download(mixed_logits, stream, 1), steps[2], kTolerance, "mixed call: the decode row against alone");
        check(!forward.last_shape().decode(), "a call with a prefill row is not the decode shape");

        bool twice = false;
        try {
            const nc::ForwardRow same[] = {{.slot = 0, .start = 0, .tokens = {&first, 1}}, {.slot = 0, .start = 0, .tokens = {&first, 1}}};
            (void)forward.run(same);
        } catch (const std::invalid_argument&) { twice = true; }
        check(twice, "two rows of one slot are refused");
    }

    // The device tier serves the same records.
    experts.set_device_cache_bytes(16ULL << 20);
    (void)run(forward, prompt, 0); // fills the tier
    const std::vector<float> tiered = download(run(forward, prompt, 0), stream);
    std::printf("device frames: %u; VRAM hits %llu\n", experts.device_frames(), static_cast<unsigned long long>(experts.stats().vram_hits));
    compare(tiered, prefill, 1e-3, "prompt with the device tier");

    // 72 tokens: one call runs the linears' wide tiles, chunks of 16 their decode tile.
    std::vector<std::int32_t> long_prompt;
    for (int i = 0; i < 72; ++i) { long_prompt.push_back(prompt[std::size_t(i) % prompt.size()] + (i / 12)); }
    const std::vector<float> wide = download(run(forward, long_prompt, 0), stream);
    std::vector<float> narrow;
    for (std::size_t s = 0; s < long_prompt.size(); s += 16) {
        const std::size_t n = std::min<std::size_t>(16, long_prompt.size() - s);
        narrow = download(run(forward, {long_prompt.data() + s, n}, static_cast<std::int32_t>(s)), stream);
    }
    compare(wide, narrow, kTolerance, "72 tokens: wide linear tiles against decode tiles");

    // Resident expert mode against the file-backed forward: exclusive (a quarter of the records in frames, so the
    // placement moves records while the rounds run), partial, and inclusive (every record pinned, the frames a cache
    // one record larger than a block's experts, so nearly every block evicts), also with one record that has no home.
    enum class Placement { Exclusive, Partial, Inclusive, Homeless };
    const auto resident_case = [&](Placement placement) {
        const bool partial      = placement == Placement::Partial;
        const bool homeless     = placement == Placement::Homeless;
        const bool inclusive    = placement == Placement::Inclusive || homeless;
        const std::string label = partial ? "partial" : homeless ? "homeless" : inclusive ? "inclusive" : "resident";
        nc::ResidentExpertOptions resident_options;
        resident_options.top_k               = config.moe.top_k;
        resident_options.max_columns         = static_cast<std::int32_t>(kChunk);
        resident_options.spare_slots         = partial ? 0 : 2;
        resident_options.moves_per_call      = partial ? 0 : 4;
        resident_options.admissions_per_call = 4;
        resident_options.read_threads        = 2;
        if (inclusive) { resident_options.staging_records = 1; }
        nc::ResidentExperts resident(reader, model->expert_banks(), config.moe.experts, resident_options);
        if (partial) {
            // No frames and no moves: every record in a slot or the file, three of eight in the file, so most calls
            // fault several records in (the host test covers faults among moves).
            resident.allocate(0, {.max_slots = resident.keys() - 3});
            check(resident.partial() && resident.slots() == resident.keys() - 3, "partial: three records stay in the file");
        } else if (inclusive) {
            const std::uint32_t frames = config.moe.experts + 1;
            resident.allocate(frames - resident_options.staging_records, {.inclusive = true, .max_slots = homeless ? resident.keys() - 1 : 0}); // which adds the staging slots' memory
            check(resident.inclusive() && !resident.partial() && resident.frames() == frames && resident.slots() == resident.keys() - (homeless ? 1 : 0),
                  label + ": the records with a home");
            check_prefetch_graph(resident, false);
            check_prefetch_graph(resident, true);
        } else {
            resident.allocate(resident.keys() / 4);
        }
        std::uint64_t loaded = 0;
        resident.load([&](std::uint64_t done, std::uint64_t) { loaded = done; }, stream);
        check(loaded == std::uint64_t(resident.keys()) * resident.slot_bytes(), "the load reports every record's bytes");
        nc::Forward rf(*model, resident, {.max_context = 128, .max_chunk = kChunk, .slots = kSlots}, stream);
        check(rf.graphs_enabled(), "resident mode decodes with CUDA graphs");

        // The prompt and three decode steps (eager, captured, replayed) against the file-backed forward's.
        compare(download(run(rf, prompt, 0), stream), prefill, 1e-6, label + ": prompt against file-backed");
        for (std::size_t i = 0; i < decode.size(); ++i) {
            const std::int32_t token = decode[i];
            const std::vector<float> got = download(run(rf, {&token, 1}, rf.position(0)), stream);
            check(rf.last_call_graphed() == (i >= 1), label + ": the first decode of one row is eager, later ones are graphs");
            compare(got, steps[i], 1e-5, label + ": decode step " + std::to_string(i + 1) + " against file-backed");
        }
        check(rf.graphs_captured() == 1, label + ": one graph for one row");

        // Twelve rounds over three slots, the row count changing, both forwards from the same prompts.
        std::vector<std::int32_t> prompts[kSlots];
        for (std::uint32_t slot = 0; slot < kSlots; ++slot) {
            prompts[slot] = prompt;
            for (auto& token : prompts[slot]) { token = (token + 3 * static_cast<std::int32_t>(slot)) % static_cast<std::int32_t>(config.vocab_size); }
            prompts[slot].resize(prompts[slot].size() - slot); // different positions
        }
        std::int32_t next[kSlots] = {};
        for (std::uint32_t slot = 0; slot < kSlots; ++slot) {
            const auto slot_id = static_cast<std::int32_t>(slot);
            const std::vector<float> a = download(run(forward, prompts[slot], 0, slot_id), stream);
            const std::vector<float> b = download(run(rf, prompts[slot], 0, slot_id), stream);
            compare(b, a, 1e-6, label + ": slot " + std::to_string(slot) + " prompt");
            next[slot] = argmax(a);
        }
        const std::int32_t widths[] = {3, 2, 1, 3, 2, 1, 3, 3, 2, 2, 1, 3};
        for (std::size_t round = 0; round < std::size(widths); ++round) {
            const std::int32_t B = widths[round];
            std::vector<nc::ForwardRow> file_rows, resident_rows;
            for (std::int32_t r = 0; r < B; ++r) {
                const std::int32_t slot = (r + static_cast<std::int32_t>(round)) % static_cast<std::int32_t>(kSlots);
                file_rows.push_back({.slot = slot, .start = forward.position(slot), .tokens = {&next[slot], 1}});
                resident_rows.push_back({.slot = slot, .start = rf.position(slot), .tokens = {&next[slot], 1}});
                check(forward.position(slot) == rf.position(slot), label + ": both forwards at the same positions");
            }
            (void)forward.run(file_rows);
            std::vector<float> want(std::size_t(config.vocab_size) * B), got(want.size());
            forward.read_logits(std::size_t(B), config.vocab_size, want.data());
            (void)rf.run(resident_rows);
            rf.read_logits(std::size_t(B), config.vocab_size, got.data());
            double worst = 0;
            for (std::size_t i = 0; i < want.size(); ++i) { worst = std::max(worst, std::abs(double(got[i]) - double(want[i]))); }
            std::printf("%s round %2zu (B = %d, %s): max |diff| %.6f\n", label.c_str(), round, B, rf.last_call_graphed() ? "graph" : "eager", worst);
            check(worst <= 1e-5, label + ": round " + std::to_string(round) + " equals the file-backed round");
            for (std::int32_t r = 0; r < B; ++r) {
                const std::vector<float> column(want.begin() + std::ptrdiff_t(r) * config.vocab_size, want.begin() + std::ptrdiff_t(r + 1) * config.vocab_size);
                next[file_rows[std::size_t(r)].slot] = argmax(column);
            }
        }
        check(rf.graphs_captured() == 3, label + ": one graph per row count (1, 2 and 3)");
        resident.drain(stream);
        const auto stats = resident.stats();
        std::printf("%s: %llu calls, %llu logs observed, %llu skipped, hits %llu of %llu, %llu promotions, %llu demotions, %llu faults in %llu requests\n",
                    label.c_str(), static_cast<unsigned long long>(stats.calls), static_cast<unsigned long long>(stats.logs_observed),
                    static_cast<unsigned long long>(stats.logs_skipped), static_cast<unsigned long long>(stats.hits),
                    static_cast<unsigned long long>(stats.routed), static_cast<unsigned long long>(stats.promotions),
                    static_cast<unsigned long long>(stats.demotions), static_cast<unsigned long long>(stats.faults),
                    static_cast<unsigned long long>(stats.fault_requests));
        if (inclusive) {
            check(stats.hits < stats.routed, label + ": routed records were copied in");
            check(stats.guessed > 0, label + ": " + std::to_string(stats.guessed) + " records were copied on a guess");
            check((stats.home_swaps > 0) == homeless, label + ": " + std::to_string(stats.home_swaps) + " homes changed hands");
        }
        check((inclusive || stats.logs_observed > 0) && stats.routed > 0, label + ": the routes reach the placement");
        if (partial) {
            check(stats.faults > 0 && stats.fault_requests > 0 && stats.faults >= stats.fault_requests,
                  "partial: routed records were faulted in from the file");
        }
    };
    resident_case(Placement::Exclusive);
    resident_case(Placement::Partial);
    resident_case(Placement::Inclusive);
    resident_case(Placement::Homeless);

    // MTP (the forward loaded with its MTP layer, resident experts, two drafts a verify row). Slot 0 decodes the
    // golden tokens one by one, drafting before each; slot 1 runs them through verify rows, with wrong drafts cut
    // back by keep(), and must arrive at the same logits and drafts.
    {
        auto mtp_model = nc::materialize_model(nc::plan_load(reader, {.mtp = true}), device, nullptr);
        nc::ResidentExpertOptions o;
        o.top_k               = config.moe.top_k;
        o.max_columns         = static_cast<std::int32_t>(kChunk);
        o.spare_slots         = 2;
        o.moves_per_call      = 4;
        o.admissions_per_call = 4;
        o.read_threads        = 2;
        nc::ResidentExperts resident(reader, mtp_model->expert_banks(), config.moe.experts, o);
        check(resident.keys() == (config.moe_blocks() + 1) * config.moe.experts, "MTP: the MTP layer's bank is resident too");
        resident.allocate(resident.keys() / 4);
        resident.load([](std::uint64_t, std::uint64_t) {}, stream);
        nc::Forward mf(*mtp_model, resident, {.max_context = 128, .max_chunk = kChunk, .slots = kSlots, .drafts = 2, .speculation_graphs = 3}, stream);
        check(mf.max_drafts() == 2, "MTP: two drafts a verify row");
        const std::size_t vocab = config.vocab_size;
        const auto draft = [&](std::int32_t slot, std::int32_t next, std::int32_t depth, std::vector<std::int32_t>* ids = nullptr) {
            std::vector<std::int32_t> out(static_cast<std::size_t>(depth));
            std::vector<float> sure(static_cast<std::size_t>(depth));
            mf.draft({&slot, 1}, {&next, 1}, depth, out.data(), sure.data());
            if (ids != nullptr) { *ids = out; }
            std::vector<float> logits(vocab);
            mf.read_draft_logits(1, logits.data());
            double top = logits[0], sum = 0;
            for (const float v : logits) { top = std::max(top, double(v)); }
            for (const float v : logits) { sum += std::exp(double(v) - top); }
            const double want = std::exp(double(logits[std::size_t(out.back())]) - top) / sum;
            check(std::abs(sure.back() - want) <= 1e-5 * want, "MTP: a draft's probability is the softmax of its logits at its id");
            return logits;
        };

        // Slot 0: the MTP pass changes no trunk logit, and each draft against the reference's.
        compare(download(run(mf, prompt, 0), stream), prefill, 1e-6, "MTP: prompt against file-backed");
        ninfer::models::lane_program::ForwardCheckpoint after_prompt;
        mf.capture(0, after_prompt);
        std::vector<std::vector<float>> drafted;
        for (std::size_t i = 0; i < decode.size(); ++i) {
            std::vector<std::int32_t> one, two;
            drafted.push_back(draft(0, decode[i], 1, &one));
            compare_reference(drafted.back(), floats(golden.at("mtp_draft_logits").at(i)), "MTP: draft " + std::to_string(i));
            (void)draft(0, decode[i], 2, &two);
            check(two[0] == one[0], "MTP: a depth-2 draft starts with the depth-1 draft");
            const std::vector<float> got = download(run(mf, {&decode[i], 1}, mf.position(0)), stream);
            compare(got, steps[i], 1e-5, "MTP: decode step " + std::to_string(i + 1) + " against file-backed");
        }
        check(mf.last_call_graphed(), "MTP: decode calls still run as graphs");

        // Slot 1: the prompt, then [decode 0, two wrong drafts] cut back to its first column.
        (void)run(mf, prompt, 0, 1);
        const std::int32_t P = mf.position(1);
        std::vector<std::int32_t> row = {decode[0], 7, 9};
        const nc::ForwardRow verify_row{.slot = 1, .start = P, .tokens = row};
        const ninfer::Tensor& logits = mf.verify({&verify_row, 1});
        check(logits.ne[1] == 3, "MTP: a verify call returns every column's logits");
        compare(download(logits, stream, 0), steps[0], kTolerance, "MTP: verify column 0 against decode step 1");
        check(mf.position(1) == P + 3, "MTP: until keep() the slot stands after the whole row");
        mf.keep(1, 1);
        check(mf.position(1) == P + 1, "MTP: keep(1) leaves the slot after the row's first column");
        compare(draft(1, decode[1], 1), drafted[1], kTolerance, "MTP: draft after a cut-back row against slot 0's");
        // [decode 1, decode 2]: both columns kept.
        row = {decode[1], decode[2]};
        const nc::ForwardRow second{.slot = 1, .start = mf.position(1), .tokens = {row.data(), 2}};
        const ninfer::Tensor& both = mf.verify({&second, 1});
        compare(download(both, stream, 0), steps[1], kTolerance, "MTP: verify column 0 against decode step 2");
        compare(download(both, stream, 1), steps[2], kTolerance, "MTP: verify column 1 against decode step 3");
        mf.keep(1, 2);
        check(mf.position(1) == mf.position(0), "MTP: both slots at the same position");
        const std::int32_t probe = 1111;
        const std::vector<float> a = draft(0, probe, 1), b = draft(1, probe, 1);
        compare(b, a, kTolerance, "MTP: slot 1's next draft against slot 0's");
        // A one-token verify row runs as a decode call: the logits of slot 0's plain row, and keep(1) keeps it.
        const std::vector<float> plain = download(run(mf, {&probe, 1}, mf.position(0), 0), stream);
        const nc::ForwardRow single{.slot = 1, .start = mf.position(1), .tokens = {&probe, 1}};
        compare(download(mf.verify({&single, 1}), stream), plain, kTolerance, "MTP: a one-token verify row against a plain row");
        mf.keep(1, 1);
        bool again = false;
        try {
            mf.keep(1, 1);
        } catch (const std::invalid_argument&) { again = true; }
        check(again, "MTP: keep() of a row already kept is refused");

        // Two draft shapes and a verify of three tokens took the three graphs: a verify of two stays eager however often it runs.
        check(nc::ForwardLimits{.slots = kSlots, .drafts = 2, .speculation_graphs = 3}.graphs() == kSlots + 3 && nc::ForwardLimits{.slots = kSlots}.graphs() == kSlots,
              "MTP: the graphs the limits plan for");
        for (int i = 0; i < 3; ++i) {
            const std::int32_t pair[2] = {probe, probe};
            const nc::ForwardRow more{.slot = 1, .start = mf.position(1), .tokens = pair};
            (void)mf.verify({&more, 1});
            check(!mf.last_call_graphed(), "MTP: a shape past the limit runs eagerly");
            mf.keep(1, 2);
        }
        check(mf.graphs_captured() <= std::int32_t(kSlots) + 3, "MTP: never more graphs than the limits plan for");

        // A checkpoint carries the slot's last hidden: restored, the next draft is the one taken after the prompt.
        mf.restore(0, after_prompt);
        compare(draft(0, decode[0], 1), drafted[0], 1e-5, "MTP: draft after a restored checkpoint");
        resident.drain(stream);
    }

    if (failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("nemochonk forward: all checks passed\n");
    return 0;
}
