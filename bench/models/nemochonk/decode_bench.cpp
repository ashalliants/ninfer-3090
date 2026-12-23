// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
//
// NemoChonk decode rounds over a real artifact, below the Engine: B lanes each prefill a short prompt, then N decode
// rounds of B one-token rows run with the tokens sampled on the host (temperature 0.8, a seed per lane, so the lanes'
// routes differ as real requests' do). Use --prompt-ids with a real prompt's ids (a chat-templated question): random
// ids lead the model into degenerate text whose routes repeat, so the expert caches hit far more than on real text. Reports the rounds' time, tokens per second, and the expert source's reads;
// with --profile (NINFER_NEMOCHONK_PROFILE=1) the forward's per-stage times, which synchronise after every stage (with
// --verify, the rounds' and the verify calls' apart).
//
//   ninfer_nemochonk_decode_bench <model.ninfer> [--lanes B] [--rounds N] [--warmup W] [--prompt P]
//                                 [--experts file|resident] [--ram-cache-mib M] [--vram-cache-mib V] [--read-threads R]
//                                 [--prompt-ids FILE[,FILE...]] [--moves M] [--admissions A] [--spare S] [--slot-mib M] [--profile]
//                                 [--staging N] [--routes FILE] [--exclusive] [--no-prefetch] [--guess K] [--bf16] [--digest]
//                                 [--mtp K [--min-joint P]] [--greedy] [--verify N]
//
// file: the file-backed source (a pinned RAM cache of M MiB, default 8192, and a VRAM tier of V MiB, default what is
// free less 1.5 GiB; R threads read missing records, default 1). resident: every record in a VRAM frame (V MiB of them, same default) or pinned RAM, decode
// rounds as CUDA graphs. Every record is pinned with the frames as a device-run cache of them, or with --exclusive (or when
// too few can be pinned) a record is in a frame or in RAM. --routes (resident, without --mtp) writes every decode round's routed ids,
// warm-up included, for offline studies of the frame policy: I32 header [banks, experts, top_k, lanes], then
// [banks][lanes][top_k] a round. --bf16 keeps every dense matrix as BF16; --digest prints a digest of every logit, to
// compare two builds or placements bit for bit.

#include "artifact/reader.h"
#include "core/device.h"
#include "models/dsv4/execution/expert_source.h"
#include "models/nemochonk/execution/forward.h"
#include "models/nemochonk/execution/resident_experts.h"
#include "models/nemochonk/model.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace nc   = ninfer::models::nemochonk;
namespace dsv4 = ninfer::models::dsv4;

namespace {

struct Args {
    std::string artifact;
    std::uint32_t lanes = 1, rounds = 64, warmup = 8, prompt = 32;
    std::uint32_t verify = 0; // --verify T: replay the timed rounds' tokens T to a call (one lane)
    std::uint32_t mtp    = 0; // --mtp K: greedy decoding with K MTP drafts a round (resident)
    float min_joint      = 0.4F; // --min-joint P: a row's drafts end where their joint probability falls below P
    bool greedy          = false;
    int guess = -1; // entries a column guessed for the next block's copies; -1: the default
    bool resident = false, profile = false, exclusive = false, prefetch = true, coded = true, digest = false;
    std::uint64_t ram_cache_mib = 8192;
    std::uint32_t read_threads  = 1;
    std::string prompt_ids, routes;
    std::uint64_t slot_mib = 0; // resident mode: pin at most this much RAM for slots (0: every record; partial if less)
    std::int32_t staging = -1; // resident mode's staging slots (-1: the default; 0: read RAM records in place)
    std::uint32_t moves = 0, admissions = 0, spare = 0; // resident mode's move budgets per call and spare slots (0: the defaults) // a file of whitespace-separated token ids: every lane's prompt (random ids otherwise)
    long long vram_cache_mib    = -1; // -1: what is free less 1.5 GiB
};

Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto next = [&]() -> std::string {
            if (i + 1 >= argc) { throw std::invalid_argument(arg + " needs a value"); }
            return argv[++i];
        };
        if (arg == "--lanes") { a.lanes = std::stoul(next()); }
        else if (arg == "--rounds") { a.rounds = std::stoul(next()); }
        else if (arg == "--warmup") { a.warmup = std::stoul(next()); }
        else if (arg == "--prompt") { a.prompt = std::stoul(next()); }
        else if (arg == "--experts") {
            const std::string v = next();
            if (v != "file" && v != "resident") { throw std::invalid_argument("--experts file|resident"); }
            a.resident = v == "resident";
        }
        else if (arg == "--ram-cache-mib") { a.ram_cache_mib = std::stoull(next()); }
        else if (arg == "--read-threads") { a.read_threads = std::stoul(next()); }
        else if (arg == "--prompt-ids") { a.prompt_ids = next(); }
        else if (arg == "--bf16") { a.coded = false; }
        else if (arg == "--digest") { a.digest = true; }
        else if (arg == "--no-prefetch") { a.prefetch = false; }
        else if (arg == "--guess") { a.guess = std::stoi(next()); }
        else if (arg == "--exclusive") { a.exclusive = true; }
        else if (arg == "--routes") { a.routes = next(); }
        else if (arg == "--moves") { a.moves = std::stoul(next()); }
        else if (arg == "--admissions") { a.admissions = std::stoul(next()); }
        else if (arg == "--spare") { a.spare = std::stoul(next()); }
        else if (arg == "--staging") { a.staging = std::stol(next()); }
        else if (arg == "--slot-mib") { a.slot_mib = std::stoull(next()); }
        else if (arg == "--vram-cache-mib") { a.vram_cache_mib = std::stoll(next()); }
        else if (arg == "--profile") { a.profile = true; }
        else if (arg == "--verify") { a.verify = std::stoul(next()); }
        else if (arg == "--mtp") { a.mtp = std::stoul(next()); }
        else if (arg == "--greedy") { a.greedy = true; }
        else if (arg == "--min-joint") { a.min_joint = std::stof(next()); }
        else if (a.artifact.empty() && arg.rfind("--", 0) != 0) { a.artifact = arg; }
        else { throw std::invalid_argument("unknown argument " + arg); }
    }
    if (a.artifact.empty()) { throw std::invalid_argument("usage: ninfer_nemochonk_decode_bench <model.ninfer> [options]"); }
    if (a.lanes < 1 || a.lanes > nc::kMaxSlots) { throw std::invalid_argument("--lanes must be 1 to 8"); }
    if (a.verify != 0 && (a.lanes != 1 || !a.resident || a.verify > nc::kMaxDrafts + 1)) { throw std::invalid_argument("--verify T takes one lane, resident experts and T of 1 to 5"); }
    if (a.mtp != 0 && (!a.resident || a.mtp > nc::kMaxDrafts || a.verify != 0)) { throw std::invalid_argument("--mtp K takes resident experts, K of 1 to 4"); }
    // The routes file has one record of --lanes columns a round; a verify call's columns vary, and the draft call after it overwrites its log.
    if (a.mtp != 0 && !a.routes.empty()) { throw std::invalid_argument("--routes writes plain decode rounds only: remove --mtp"); }
    if (a.rounds < std::max(a.verify, 1U)) { throw std::invalid_argument("--rounds must be at least 1, and with --verify T at least T"); }
    if (a.mtp != 0) { a.greedy = true; }
    return a;
}

std::int32_t greedy_pick(const float* logits, std::int32_t vocab) {
    return static_cast<std::int32_t>(std::max_element(logits, logits + vocab) - logits);
}

std::int32_t sample(const float* logits, std::int32_t vocab, std::mt19937& rng) {
    float top = logits[0];
    for (std::int32_t i = 1; i < vocab; ++i) { top = std::max(top, logits[i]); }
    std::vector<double> p(static_cast<std::size_t>(vocab));
    double sum = 0;
    for (std::int32_t i = 0; i < vocab; ++i) { sum += p[std::size_t(i)] = std::exp((double(logits[i]) - top) / 0.8); }
    std::uniform_real_distribution<double> u(0.0, sum);
    double r = u(rng);
    for (std::int32_t i = 0; i < vocab; ++i) {
        if ((r -= p[std::size_t(i)]) <= 0) { return i; }
    }
    return vocab - 1;
}

double gib(std::uint64_t bytes) { return double(bytes) / double(1ULL << 30); }

} // namespace

int main(int argc, char** argv) try {
    std::setvbuf(stdout, nullptr, _IONBF, 0); // unbuffered: MSVC refuses _IOLBF with no buffer size (fails fast)
    const Args args = parse(argc, argv);
    if (args.profile) {
#ifdef _WIN32
        _putenv_s("NINFER_NEMOCHONK_PROFILE", "1");
#else
        setenv("NINFER_NEMOCHONK_PROFILE", "1", 1);
#endif
    }

    ninfer::artifact::Reader reader(args.artifact);
    auto plan = nc::plan_load(reader, {.coded_weights = args.coded, .mtp = args.mtp != 0 || args.verify > 1});
    ninfer::DeviceContext device(0);
    const auto t_load = std::chrono::steady_clock::now();
    auto model          = nc::materialize_model(std::move(plan), device, nullptr);
    const auto& config  = model->config();
    cudaStream_t stream = device.stream;
    std::printf("dense weights loaded in %.1f s, %u matrices coded, %u kept as BF16\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load).count(),
                model->coded_load_stats().coded, model->coded_load_stats().kept_bf16);

    const nc::ForwardLimits limits{.max_context = args.prompt + (args.warmup + args.rounds) * (args.mtp + 1) + 16, .max_chunk = std::max({args.prompt, args.lanes, args.verify}),
                                   .slots = args.lanes, .drafts = std::max(args.mtp, args.verify > 1 ? args.verify - 1 : 0)};
    const auto free_vram = [] {
        std::size_t free = 0, total = 0;
        cudaMemGetInfo(&free, &total);
        return std::uint64_t(free);
    };
    const auto vram_budget = [&](std::uint64_t free) -> std::uint64_t {
        if (args.vram_cache_mib >= 0) { return std::uint64_t(args.vram_cache_mib) << 20; }
        const std::uint64_t margin = 1536ULL << 20;
        return free > margin ? free - margin : 0;
    };

    std::unique_ptr<dsv4::FileExpertSource> file;
    std::unique_ptr<nc::ResidentExperts> resident;
    std::unique_ptr<nc::Forward> forward;
    if (args.resident) {
        nc::ResidentExpertOptions options;
        options.top_k       = config.moe.top_k;
        options.max_columns = static_cast<std::int32_t>(limits.columns());
        if (args.moves != 0) { options.moves_per_call = args.moves; }
        if (args.admissions != 0) { options.admissions_per_call = args.admissions; }
        if (args.staging >= 0) { options.staging_records = static_cast<std::uint32_t>(args.staging); }
        options.prefetch = args.prefetch;
        if (args.guess >= 0) { options.guess_k = std::uint32_t(args.guess); }
        if (args.spare != 0) { options.spare_slots = args.spare; }
        options.read_threads = std::max(1U, args.read_threads);
        resident            = std::make_unique<nc::ResidentExperts>(reader, model->expert_banks(), config.moe.experts, options);
        forward             = std::make_unique<nc::Forward>(*model, *resident, limits, stream);
        const std::uint32_t frames = static_cast<std::uint32_t>(vram_budget(free_vram()) / resident->slot_bytes());
        // A pin that fails part way keeps what it got, less 4 GiB, as a partial placement.
        nc::ResidentSlotBudget budget{.inclusive = !args.exclusive,
                                      .max_slots = static_cast<std::uint32_t>((args.slot_mib << 20) / resident->slot_bytes()),
                                      .partial_on_failure = true, .give_back_bytes = 4ULL << 30};
        if (args.slot_mib != 0 && budget.max_slots == 0) { budget.max_slots = 1; } // refused below the minimum, not "every record"
        resident->allocate(std::min<std::uint32_t>(frames, resident->keys()), budget);
        if (!resident->pin_note().empty()) { std::printf("%s\n", resident->pin_note().c_str()); }
        const auto t0 = std::chrono::steady_clock::now();
        resident->load([](std::uint64_t, std::uint64_t) {}, stream);
        cudaStreamSynchronize(stream);
        std::printf("resident experts: %u records (%u in VRAM frames, %u RAM slots), read in %.1f s\n", resident->keys(), resident->frames(),
                    resident->slots(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    } else {
        dsv4::FileExpertOptions options;
        options.cache_bytes   = args.ram_cache_mib << 20;
        options.staging_slots = 2;
        options.read_threads  = std::max(1U, args.read_threads);
        options.max_entries   = static_cast<std::int32_t>(config.moe.top_k * limits.columns());
        file                  = std::make_unique<dsv4::FileExpertSource>(reader, model->expert_banks(), config.moe.experts, options);
        forward               = std::make_unique<nc::Forward>(*model, *file, limits, stream);
        file->set_device_cache_bytes(vram_budget(free_vram()));
        std::printf("file-backed experts: RAM cache %.2f GiB (%u records), VRAM tier %u frames\n", gib(options.cache_bytes),
                    file->cache_slots(), file->device_frames());
    }

    const std::int32_t vocab = static_cast<std::int32_t>(config.vocab_size);
    std::vector<std::mt19937> rng;
    std::vector<std::int32_t> next(args.lanes);
    std::vector<float> logits(std::size_t(vocab) * args.lanes);
    std::uint64_t digest = 0xCBF29CE484222325ULL; // of every logit downloaded (--digest)
    // The logits, on the forward's stream: it is non-blocking, so a plain cudaMemcpy would not wait for the call.
    const auto download = [&](const ninfer::Tensor& out, std::size_t floats) {
        if (cudaMemcpyAsync(logits.data(), out.data, floats * sizeof(float), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            throw std::runtime_error("logits download failed");
        }
        if (args.digest) {
            for (std::size_t i = 0; i < floats; ++i) { digest = (digest ^ std::bit_cast<std::uint32_t>(logits[i])) * 0x100000001B3ULL; }
        }
    };
    for (std::uint32_t lane = 0; lane < args.lanes; ++lane) {
        rng.emplace_back(1234 + lane);
        std::uniform_int_distribution<std::int32_t> token(1000, vocab - 1);
        std::vector<std::int32_t> prompt(args.prompt);
        prompt[0] = 1;
        for (std::size_t i = 1; i < prompt.size(); ++i) { prompt[i] = token(rng.back()); }
        if (!args.prompt_ids.empty()) {
            // A comma-separated list gives lane i the (i mod n)-th file: different questions route as concurrent
            // requests do, which one shared prompt (the lanes differing only by their sampling) does not.
            std::vector<std::string> files;
            for (std::size_t at = 0; at <= args.prompt_ids.size();) {
                const std::size_t comma = std::min(args.prompt_ids.find(',', at), args.prompt_ids.size());
                files.push_back(args.prompt_ids.substr(at, comma - at));
                at = comma + 1;
            }
            const std::string& path = files[lane % files.size()];
            std::FILE* f = std::fopen(path.c_str(), "r");
            if (f == nullptr) { throw std::runtime_error("cannot read " + path); }
            prompt.clear();
            for (int id = 0; std::fscanf(f, "%d", &id) == 1;) { prompt.push_back(id); }
            std::fclose(f);
            if (prompt.empty() || prompt.size() > limits.max_chunk) { throw std::invalid_argument("--prompt-ids: 1 to --prompt ids"); }
        }
        const nc::ForwardRow row{.slot = std::int32_t(lane), .start = 0, .tokens = prompt};
        const ninfer::Tensor& out = forward->run(std::span<const nc::ForwardRow>(&row, 1));
        download(out, std::size_t(vocab));
        next[lane] = args.greedy ? greedy_pick(logits.data(), vocab) : sample(logits.data(), vocab, rng.back());
    }

    // --mtp: each lane's drafts for its next round, from the token it will run next.
    const std::uint32_t K = args.mtp;
    std::vector<std::int32_t> drafts(std::size_t(args.lanes) * K);
    std::vector<float> sure(drafts.size());
    std::vector<std::uint32_t> depth(args.lanes); // the drafts each lane verifies
    std::vector<std::uint64_t> accepted(K + 1, 0);
    std::uint64_t produced = 0;
    double verify_ms = 0, pick_ms = 0, draft_ms = 0; // --mtp: the parts of a round
    const auto now     = [] { return std::chrono::steady_clock::now(); };
    const auto elapsed = [](auto from, auto to) { return 1000.0 * std::chrono::duration<double>(to - from).count(); };
    const auto draft_all = [&] {
        std::vector<std::int32_t> slots(args.lanes);
        for (std::uint32_t lane = 0; lane < args.lanes; ++lane) { slots[lane] = std::int32_t(lane); }
        forward->draft(slots, next, std::int32_t(K), drafts.data(), sure.data());
        for (std::uint32_t lane = 0; lane < args.lanes; ++lane) {
            float joint = 1.0F;
            depth[lane] = 0;
            while (depth[lane] < K && (joint *= sure[lane * K + depth[lane]]) >= args.min_joint) { ++depth[lane]; }
        }
    };
    if (K != 0) {
        draft_all();
        logits.resize(std::size_t(vocab) * args.lanes * (K + 1));
    }

    std::unique_ptr<std::FILE, int (*)(std::FILE*)> routes(nullptr, &std::fclose);
    std::vector<std::int32_t> routed_ids;
    if (!args.routes.empty()) {
        if (!resident) { throw std::invalid_argument("--routes needs --experts resident"); }
        routes.reset(std::fopen(args.routes.c_str(), "wb"));
        if (!routes) { throw std::runtime_error("cannot write " + args.routes); }
        const std::int32_t header[4] = {std::int32_t(model->expert_banks().size()), std::int32_t(config.moe.experts), std::int32_t(config.moe.top_k),
                                        std::int32_t(args.lanes)};
        std::fwrite(header, sizeof(header), 1, routes.get());
    }
    std::vector<std::vector<std::int32_t>> history(args.lanes); // every token decoded, for --digest
    const auto round = [&] {
        if (K != 0) {
            // A verify row per lane, the greedy picks against its drafts, the accepted columns kept, new drafts.
            std::vector<std::vector<std::int32_t>> tokens(args.lanes);
            std::vector<nc::ForwardRow> rows;
            for (std::uint32_t lane = 0; lane < args.lanes; ++lane) {
                tokens[lane].push_back(next[lane]);
                tokens[lane].insert(tokens[lane].end(), drafts.begin() + std::ptrdiff_t(lane * K), drafts.begin() + std::ptrdiff_t(lane * K + depth[lane]));
                rows.push_back({.slot = std::int32_t(lane), .start = forward->position(std::int32_t(lane)), .tokens = tokens[lane]});
            }
            const auto t0 = now();
            const ninfer::Tensor& out = forward->verify(rows);
            download(out, std::size_t(vocab) * std::size_t(out.ne[1]));
            const auto t1 = now();
            std::size_t first = 0; // the lane's first column
            for (std::uint32_t lane = 0; lane < args.lanes; ++lane) {
                const float* column = logits.data() + first * std::size_t(vocab);
                first += depth[lane] + 1;
                std::uint32_t a = 0;
                for (;; ++a) {
                    const std::int32_t pick = greedy_pick(column + std::size_t(a) * vocab, vocab);
                    if (a < depth[lane] && pick == drafts[lane * K + a]) { continue; }
                    next[lane] = pick;
                    break;
                }
                forward->keep(std::int32_t(lane), std::int32_t(a + 1));
                history[lane].insert(history[lane].end(), drafts.begin() + std::ptrdiff_t(lane * K), drafts.begin() + std::ptrdiff_t(lane * K + a));
                history[lane].push_back(next[lane]);
                ++accepted[a];
                produced += a + 1;
            }
            const auto t2 = now();
            draft_all();
            const auto t3 = now();
            verify_ms += elapsed(t0, t1);
            pick_ms += elapsed(t1, t2);
            draft_ms += elapsed(t2, t3);
            return;
        }
        std::vector<nc::ForwardRow> rows;
        for (std::uint32_t lane = 0; lane < args.lanes; ++lane) {
            rows.push_back({.slot = std::int32_t(lane), .start = forward->position(std::int32_t(lane)), .tokens = std::span(&next[lane], 1)});
        }
        const ninfer::Tensor& out = forward->run(rows);
        download(out, std::size_t(vocab) * args.lanes);
        if (routes) {
            resident->last_routes(std::int32_t(args.lanes), routed_ids);
            std::fwrite(routed_ids.data(), sizeof(std::int32_t), routed_ids.size(), routes.get());
        }
        for (std::uint32_t lane = 0; lane < args.lanes; ++lane) {
            const float* column = logits.data() + std::size_t(lane) * vocab;
            next[lane]          = args.greedy ? greedy_pick(column, vocab) : sample(column, vocab, rng[lane]);
            history[lane].push_back(next[lane]);
        }
        produced += args.lanes;
    };
    for (std::uint32_t i = 0; i < args.warmup; ++i) { round(); }
    forward->reset_profile();
    if (file) { file->reset_stats(); }
    produced = 0;
    verify_ms = pick_ms = draft_ms = 0;
    std::fill(accepted.begin(), accepted.end(), 0);
    const nc::ResidentExperts::Stats before = resident ? resident->stats() : nc::ResidentExperts::Stats{};
    // --verify: the tokens the timed rounds run, from a checkpoint before them.
    ninfer::models::lane_program::ForwardCheckpoint start;
    std::vector<std::int32_t> replay;
    if (args.verify != 0) {
        forward->capture(0, start);
        logits.resize(std::size_t(vocab) * std::max(args.lanes, args.verify));
    }
    std::vector<float> stepped; // --verify: each round's logits, which the replayed calls are held to
    std::vector<double> ms;
    for (std::uint32_t i = 0; i < args.rounds; ++i) {
        if (args.verify != 0) { replay.push_back(next[0]); }
        const auto t0 = std::chrono::steady_clock::now();
        round();
        ms.push_back(1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        if (args.verify != 0) { stepped.insert(stepped.end(), logits.begin(), logits.begin() + vocab); }
    }
    if (args.verify != 0) {
        // The cost of a verify call that accepts everything: the same tokens, T to a call.
        forward->restore(0, start);
        if (args.profile) {
            std::printf("profile of the rounds:\n");
            std::fputs(forward->profile_report().c_str(), stdout);
            std::printf("profile of the verify calls:\n");
            forward->reset_profile();
        }
        std::vector<double> calls;
        std::size_t exact = 0, same_pick = 0, agreed = 0; // agreed: the tokens before the first difference
        float furthest    = 0;
        for (std::size_t at = 0; at + args.verify <= replay.size(); at += args.verify) {
            const nc::ForwardRow row{.slot = 0, .start = forward->position(0), .tokens = std::span(replay.data() + at, args.verify)};
            const auto t0 = std::chrono::steady_clock::now();
            const std::span<const nc::ForwardRow> only(&row, 1);
            const ninfer::Tensor& out = args.verify > 1 ? forward->verify(only) : forward->run(only);
            download(out, std::size_t(vocab) * args.verify);
            calls.push_back(1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            const float* want = stepped.data() + at * std::size_t(vocab);
            exact += std::memcmp(want, logits.data(), std::size_t(vocab) * args.verify * sizeof(float)) == 0 ? 1 : 0;
            if (exact == calls.size()) { agreed = at + args.verify; }
            same_pick += greedy_pick(want, vocab) == greedy_pick(logits.data(), vocab) ? 1 : 0;
            for (std::size_t i = 0; i < std::size_t(vocab) * args.verify; ++i) { furthest = std::max(furthest, std::abs(want[i] - logits[i])); }
        }
        std::sort(calls.begin(), calls.end());
        std::printf("verify %u tokens a call, %zu calls: median %.2f ms (p10 %.2f, p90 %.2f)\n", args.verify, calls.size(),
                    calls[calls.size() / 2], calls[calls.size() / 10], calls[calls.size() * 9 / 10]);
        std::printf("the calls' logits against the rounds': %zu of %zu bit-identical (the first %zu tokens), %zu with the same first argmax, furthest %.4g apart\n", exact,
                    calls.size(), agreed, same_pick, double(furthest));
    }
    std::vector<double> sorted = ms;
    std::sort(sorted.begin(), sorted.end());
    double total = 0;
    for (double v : ms) { total += v; }
    const double median = sorted[sorted.size() / 2];
    if (K != 0 || args.greedy) {
        std::printf("greedy%s: %.2f tokens a round, %.2f tok/s in total (mean round)", K != 0 ? " with MTP" : "",
                    double(produced) / double(ms.size()), 1000.0 * double(produced) / total);
        if (K != 0) {
            std::printf("; drafts accepted per lane-round:");
            for (std::uint32_t a = 0; a <= K; ++a) { std::printf(" %u: %llu", a, static_cast<unsigned long long>(accepted[a])); }
            const double n = double(ms.size());
            std::printf("; a round: verify %.2f ms, picks and keep %.2f ms, drafts %.2f ms", verify_ms / n, pick_ms / n, draft_ms / n);
        }
        std::printf("\n");
    }
    std::printf("lanes %u, %u rounds: median %.2f ms (p10 %.2f, p90 %.2f), mean %.2f ms; %.2f tok/s per lane, %.2f tok/s total "
                "(median)%s\n",
                args.lanes, args.rounds, median, sorted[sorted.size() / 10], sorted[sorted.size() * 9 / 10], total / double(ms.size()),
                1000.0 / median, 1000.0 * args.lanes / median, forward->last_call_graphed() ? ", CUDA graphs" : "");
    if (args.digest) { // the same number of tokens whatever a round gives: --greedy against --mtp K
        std::uint64_t tokens = 0xCBF29CE484222325ULL;
        for (const auto& lane : history) {
            for (std::size_t i = 0; i < args.warmup + args.rounds; ++i) { tokens = (tokens ^ std::uint32_t(lane.at(i))) * 0x100000001B3ULL; }
        }
        std::printf("digest of each lane's first %u tokens: %016llx\n", args.warmup + args.rounds, static_cast<unsigned long long>(tokens));
    }
    if (args.digest) { std::printf("digest of every logit: %016llx\n", static_cast<unsigned long long>(digest)); }
    if (file) {
        const auto& s = file->stats();
        std::printf("experts per round: %.1f vram hits, %.1f ram hits, %.1f misses (%.1f MiB read), reads %.2f ms, id waits %.2f ms\n",
                    double(s.vram_hits) / args.rounds, double(s.ram_hits) / args.rounds, double(s.misses) / args.rounds,
                    double(s.bytes_read) / args.rounds / double(1 << 20), 1000.0 * s.read_seconds / args.rounds,
                    1000.0 * s.sync_seconds / args.rounds);
    }
    if (resident) {
        const auto s = resident->stats();
        const double routed = double(s.routed - before.routed);
        if (resident->inclusive()) {
            std::printf("inclusive cache: %u frames, %.1f%% of routed records already there, %.1f copied in a round (%.0f MB), %.1f guessed, %.2f homes swapped, %u records without a home\n", resident->frames(),
                        routed > 0 ? 100.0 * double(s.hits - before.hits) / routed : 0.0, (routed - double(s.hits - before.hits)) / args.rounds,
                        (routed - double(s.hits - before.hits)) / args.rounds * double(resident->slot_bytes()) / 1e6,
                        double(s.guessed - before.guessed) / args.rounds, double(s.home_swaps - before.home_swaps) / args.rounds, resident->keys() - resident->slots());
        } else {
        std::printf("resident: %.1f%% of routed records in VRAM frames, %.1f promotions, %.1f demotions and %.1f drops a round\n",
                    routed > 0 ? 100.0 * double(s.hits - before.hits) / routed : 0.0, double(s.promotions - before.promotions) / args.rounds,
                    double(s.demotions - before.demotions) / args.rounds, double(s.drops - before.drops) / args.rounds);
        }
        if (resident->partial()) {
            std::printf("partial: %u of %u records in RAM slots; %.2f faults (%.2f records) and %.2f ms serving them a round\n", resident->slots(),
                        resident->keys() - resident->frames(), double(s.fault_requests - before.fault_requests) / args.rounds,
                        double(s.faults - before.faults) / args.rounds, 1e3 * (s.fault_seconds - before.fault_seconds) / args.rounds);
        }
    }
    std::fputs(forward->profile_report().c_str(), stdout);
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "ninfer_nemochonk_decode_bench: %s\n", error.what());
    return 1;
}
