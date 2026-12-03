// Written for NInfer-3090.
//
// Inkling-2-Mini end to end on the real artifact against the CPU llama.cpp golden (tools/inkling2/llama_golden.cpp
// on UD-Q8_K_XL, docs/maintainer/inkling2-model.md "Validation"): for every golden prompt, every layer visit's
// attn_out, ffn_inp and l_out and the final norm (relative L2 error), and the logits (KLD of the engine's
// distribution from llama.cpp's per position, and the argmax). The prompt runs whole, then again in chunks of 3
// (state across calls), which must agree with the whole run. Then a greedy continuation from the first prompt,
// timed per decode step.
//
// Needs NINFER_TEST_INKLING2_ARTIFACT (.../inkling2-mini-q8.ninfer) and NINFER_INKLING2_GOLDEN (the driver's
// output directory, holding p0, p1, ...); skips (77) without them. Optional NINFER_INKLING2_DECODE (tokens to
// generate, default 32) and NINFER_INKLING2_DUMP: a directory that receives the engine's own logits, traces and
// routing per prompt in the golden's layout, for tools/inkling2/compare_golden.py (the engine against the FP64
// NumPy reference, optionally with the engine's routing forced: --routes).
//
// Acceptance (correctness first): the argmax agrees at every position; per-position KLD at most 0.05 and its mean
// over a prompt at most 0.01; chunked logits within 1e-3 of the whole run's. The spec's bar of 0.002 is for prompts
// without near-tied routing: on the chat prompt (p2) the engine is 2.1e-2 from llama.cpp at worst, the FP64 NumPy
// reference 2.6e-2, and the engine 3.4e-5 from that reference once both use the same experts
// (docs/maintainer/inkling2-model.md "Validation", item 5).

#include "artifact/reader.h"
#include "artifact/schema.h"
#include "core/arena.h"
#include "core/device.h"
#include "models/inkling2/model.h"
#include "models/inkling2/program/text_program.h"
#include "models/qwen3_5/execution/value_centring.h"
#include "ninfer/ops/tensor_core_fp32.h"

#include <thread>
#include <cuda_profiler_api.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace ink = ninfer::models::inkling2;
namespace fs  = std::filesystem;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

std::vector<float> read_floats(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { throw std::runtime_error("cannot read " + path.string()); }
    in.seekg(0, std::ios::end);
    std::vector<float> out(static_cast<std::size_t>(in.tellg()) / sizeof(float));
    in.seekg(0);
    in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size() * sizeof(float)));
    return out;
}

void write_file(const fs::path& path, const void* data, std::size_t bytes) {
    std::ofstream out(path, std::ios::binary);
    out.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    out.close();
    if (!out) { throw std::runtime_error("cannot write " + path.string()); }
}

std::vector<float> to_host(const ninfer::Tensor& t) {
    std::vector<float> out(static_cast<std::size_t>(t.ne[0]) * t.ne[1]);
    if (cudaMemcpy2D(out.data(), t.ne[0] * sizeof(float), t.data, t.nb[1], t.ne[0] * sizeof(float), t.ne[1], cudaMemcpyDeviceToHost) !=
        cudaSuccess) {
        throw std::runtime_error("device copy failed");
    }
    return out;
}

double rel_error(const std::vector<float>& ours, const std::vector<float>& theirs) {
    double num = 0, den = 0;
    for (std::size_t i = 0; i < ours.size(); ++i) {
        const double d = double(ours[i]) - double(theirs[i]);
        num += d * d;
        den += double(theirs[i]) * double(theirs[i]);
    }
    return std::sqrt(num / den);
}

// Logits of the first `vocab` rows of each column of a [rows, T] device tensor.
std::vector<std::vector<float>> logit_columns(const ninfer::Tensor& logits, std::int32_t vocab) {
    const auto all = to_host(logits);
    std::vector<std::vector<float>> out;
    for (std::int32_t t = 0; t < logits.ne[1]; ++t) {
        out.emplace_back(all.begin() + static_cast<std::ptrdiff_t>(t) * logits.ne[0],
                         all.begin() + static_cast<std::ptrdiff_t>(t) * logits.ne[0] + vocab);
    }
    return out;
}

std::vector<double> log_softmax(const float* x, std::size_t n) {
    const double top = *std::max_element(x, x + n);
    double sum = 0;
    for (std::size_t i = 0; i < n; ++i) { sum += std::exp(double(x[i]) - top); }
    std::vector<double> out(n);
    for (std::size_t i = 0; i < n; ++i) { out[i] = double(x[i]) - top - std::log(sum); }
    return out;
}

// KL(golden || ours).
double kld(const float* golden, const float* ours, std::size_t n) {
    const auto lp = log_softmax(golden, n), lq = log_softmax(ours, n);
    double sum = 0;
    for (std::size_t i = 0; i < n; ++i) { sum += std::exp(lp[i]) * (lp[i] - lq[i]); }
    return sum;
}

std::size_t argmax(const float* x, std::size_t n) { return static_cast<std::size_t>(std::max_element(x, x + n) - x); }

} // namespace

int main() {
    const char* artifact_path = std::getenv("NINFER_TEST_INKLING2_ARTIFACT");
    const char* golden_root   = std::getenv("NINFER_INKLING2_GOLDEN");
    if (artifact_path == nullptr || golden_root == nullptr) {
        std::printf("SKIP: set NINFER_TEST_INKLING2_ARTIFACT and NINFER_INKLING2_GOLDEN\n");
        return 77;
    }
    const char* dump_root = std::getenv("NINFER_INKLING2_DUMP");
    const int decode_tokens = std::getenv("NINFER_INKLING2_DECODE") ? std::atoi(std::getenv("NINFER_INKLING2_DECODE")) : 32;
    // NINFER_INKLING2_PREFILL=N also times an N-token prefill in chunks of 256 (the golden prompts' tokens repeated).
    const int prefill_tokens = std::getenv("NINFER_INKLING2_PREFILL") ? std::atoi(std::getenv("NINFER_INKLING2_PREFILL")) : 0;
    try {
        ninfer::artifact::Reader reader(artifact_path);
        ninfer::DeviceContext device(0);
        const auto t0 = std::chrono::steady_clock::now();
        // The KV KLD trials run several programs side by side: text weights only, so they fit a 24 GB card too.
        ink::LoadComponents components;
        if (std::getenv("NINFER_INKLING2_KVQ_KLD") != nullptr) { components.vision = false, components.dspark = false; }
        auto model    = ink::load_model(reader, device, components);
        std::printf("loaded in %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        const auto& c = model->config();
        const auto vocab = static_cast<std::int32_t>(c.unpadded_vocab_size);
        cudaStream_t stream = nullptr;
        if (cudaStreamCreate(&stream) != cudaSuccess) { throw std::runtime_error("cannot create a stream"); }
        // NINFER_INKLING2_DENSE=head|all runs the main and eager programs over the 8-bit dense re-encoding of the head
        // or of every dense projection (the KLDs below are then those of the lossy form against llama.cpp's BF16).
        const std::string dense_env = std::getenv("NINFER_INKLING2_DENSE") ? std::getenv("NINFER_INKLING2_DENSE") : "";
        std::unique_ptr<ink::DenseWeightsQ8> dense_q8;
        if (dense_env == "all" || dense_env == "head") {
            dense_q8 = std::make_unique<ink::DenseWeightsQ8>(*model, dense_env == "all" ? ink::DenseForm::Q8All : ink::DenseForm::Q8Head, stream);
        }
        const ink::DenseWeightsQ8* dense = dense_q8.get();
        ink::ProgramLimits main_limits{4096, 64};
        main_limits.dense = dense;
        // NINFER_INKLING2_KV=fp16: the FP16 KV rings (the Engine's default) against the golden tolerances; unset, the
        // exact FP32 program (--kv-dtype fp32), whose dumps are byte-stable.
        const bool golden_fp16 = std::getenv("NINFER_INKLING2_KV") != nullptr && std::string(std::getenv("NINFER_INKLING2_KV")) == "fp16";
        main_limits.kv_fp16 = golden_fp16;
        if (golden_fp16) { std::printf("KV rings: FP16\n"); }
        ink::TextProgram program(*model, main_limits, stream);
        if (dense != nullptr) { std::printf("dense projections: 8-bit re-encoding (%s)\n", dense_env.c_str()); }
        // --dense-q8 all re-encodes every weight project() reads, so it takes precedence over the tensor-core dense
        // route at every width: a 128-column prefill with prefill_tc.dense gives the bits of one without.
        if (dense != nullptr && dense->form() == ink::DenseForm::Q8All) {
            ink::ProgramLimits plain_limits{1024, 128};
            plain_limits.dense = dense;
            ink::ProgramLimits tc_limits = plain_limits;
            tc_limits.prefill_tc.dense   = true;
            ink::TextProgram plain(*model, plain_limits, stream), tc(*model, tc_limits, stream);
            std::vector<std::int32_t> ids(128);
            for (std::size_t i = 0; i < ids.size(); ++i) { ids[i] = static_cast<std::int32_t>(1000 + 37 * i); }
            const auto a = logit_columns(plain.forward(ids), vocab), b = logit_columns(tc.forward(ids), vocab);
            bool same = a.size() == b.size();
            for (std::size_t t = 0; same && t < a.size(); ++t) { same = std::memcmp(a[t].data(), b[t].data(), a[t].size() * 4) == 0; }
            check(same, "--dense-q8 all: a wide prefill with the tensor-core dense route differs from the re-encoded one");
            if (same) { std::printf("dense Q8 (all) over a 128-column prefill: the tensor-core dense route defers to it, bit-exact\n"); }
        }

        // NINFER_INKLING2_DENSE_KLD=<file of token ids>: the 8-bit dense forms against the BF16 one over that text,
        // teacher-forced in chunks of 256: KLD(BF16 || Q8) per position and the argmax agreement.
        if (const char* kld_ids = std::getenv("NINFER_INKLING2_DENSE_KLD"); kld_ids != nullptr) {
            std::ifstream in(kld_ids);
            std::vector<std::int32_t> text_ids;
            for (std::int32_t id; in >> id;) { text_ids.push_back(id); }
            constexpr std::int32_t kChunk = 256;
            const auto n = static_cast<std::int32_t>(text_ids.size());
            ink::ProgramLimits limits{n + kChunk, kChunk};
            ink::TextProgram exact(*model, limits, stream);
            std::unique_ptr<ink::DenseWeightsQ8> all;
            if (dense == nullptr) { all = std::make_unique<ink::DenseWeightsQ8>(*model, ink::DenseForm::Q8All, stream); }
            limits.dense = dense != nullptr ? dense : all.get();
            ink::TextProgram eight(*model, limits, stream);
            std::vector<double> klds;
            int agree = 0;
            for (std::int32_t s = 0; s < n; s += kChunk) {
                const std::int32_t len = std::min(kChunk, n - s);
                const auto ids = std::span(text_ids).subspan(static_cast<std::size_t>(s), static_cast<std::size_t>(len));
                const auto a = logit_columns(exact.forward(ids), vocab);
                const auto b = logit_columns(eight.forward(ids), vocab);
                for (std::int32_t t = 0; t < len; ++t) {
                    klds.push_back(kld(a[t].data(), b[t].data(), vocab));
                    agree += argmax(a[t].data(), vocab) == argmax(b[t].data(), vocab);
                }
            }
            std::vector<double> sorted = klds;
            std::sort(sorted.begin(), sorted.end());
            double mean = 0;
            for (double k : klds) { mean += k; }
            mean /= static_cast<double>(klds.size());
            std::printf("dense Q8 (%s) vs BF16 over %d tokens: KLD mean %.3e median %.3e p99 %.3e max %.3e; argmax agrees %d/%d (%.2f%%)\n",
                        limits.dense->form() == ink::DenseForm::Q8All ? "all" : "head", n, mean, sorted[sorted.size() / 2], sorted[sorted.size() * 99 / 100], sorted.back(), agree, n, 100.0 * agree / n);
        }

        // Measurements over a text of token ids (each runs only that, not the golden comparison):
        // NINFER_INKLING2_ATTENTION_KLD=<ids>: the split decode attention against the single block, teacher-forced
        //   through 8-token calls (the split form only differs in calls of at most 8 tokens) over [0, 2048),
        //   [16384, 16896) and [29696, 30208), 256 at a time (not compared) elsewhere; KLD and argmax agreement per
        //   context range.
        // NINFER_INKLING2_DECODE_BENCH=<ids>: prefill (chunks of 256) and decode (64 single-token graph steps after
        //   one untimed step) speed at contexts 1024, 16384 and the whole text less 65 (NINFER_INKLING2_BENCH_CONTEXT:
        //   only that one, the text repeated past its end); NINFER_INKLING2_SINGLE_BLOCK=1 measures the single-block attention, NINFER_INKLING2_KV=fp16
        //   the FP16 KV rings.
        // NINFER_INKLING2_KV_FP16_KLD=<ids>: the FP16 KV rings against the FP32 ones, teacher-forced (split attention
        //   on in both); KLD and argmax agreement per context range, and the FP16 encoding's range and rounding per visit.
        const auto read_ids = [](const char* path) {
            std::ifstream in(path);
            std::vector<std::int32_t> ids;
            for (std::int32_t id; in >> id;) { ids.push_back(id); }
            return ids;
        };
        // NINFER_INKLING2_LAYOUT_HASH=<ids>: byte hashes of everything the Engine's single-sequence program returns, to
        //   compare builds whose workspace layout differs (the bits must not): a prefill of NINFER_INKLING2_LAYOUT_TOKENS
        //   (default 6000; the text repeated) in chunks of NINFER_INKLING2_LAYOUT_CHUNK (default 2048) with an embedding
        //   input over columns [100, 300), every chunk's logits and taps; 24 graph decode steps; a 5-column verify cut
        //   back to 3 and 8 more steps; and a resume from a snapshot at the first chunk (which must equal the cold run).
        //   The Engine's limits (FP16 rings, tensor cores, last logits, DSpark taps and rollback) unless
        //   NINFER_INKLING2_KV=fp32 (FP32 rings and prefill); NINFER_INKLING2_LAYOUT_CONTEXT sets max_context (16384).
        if (const char* hash_ids = std::getenv("NINFER_INKLING2_LAYOUT_HASH"); hash_ids != nullptr) {
            const auto env_int = [](const char* name, std::int32_t fallback) {
                return std::getenv(name) != nullptr ? std::atoi(std::getenv(name)) : fallback;
            };
            const auto text   = read_ids(hash_ids);
            const auto chunk  = env_int("NINFER_INKLING2_LAYOUT_CHUNK", 2048);
            const auto tokens = env_int("NINFER_INKLING2_LAYOUT_TOKENS", 6000);
            const bool fp32   = std::getenv("NINFER_INKLING2_KV") != nullptr && std::string(std::getenv("NINFER_INKLING2_KV")) == "fp32";
            ink::ProgramLimits limits{env_int("NINFER_INKLING2_LAYOUT_CONTEXT", 16384), chunk};
            limits.kv_fp16     = !fp32;
            limits.last_logits = true;
            if (!fp32) { limits.prefill_tc = ink::ProgramLimits::TensorCoreParts::all(); }
            if (model->dspark_config() != nullptr) {
                limits.tap_visits   = model->dspark_config()->target_visits;
                limits.max_rollback = static_cast<std::int32_t>(model->dspark_config()->block_size);
            }
            ink::TextProgram prog(*model, limits, stream);
            std::vector<std::int32_t> ids(static_cast<std::size_t>(tokens));
            for (std::size_t i = 0; i < ids.size(); ++i) { ids[i] = text[i % text.size()]; }
            const std::int32_t h = static_cast<std::int32_t>(c.hidden_size);
            std::vector<float> host_emb(static_cast<std::size_t>(h) * 200);
            for (std::size_t i = 0; i < host_emb.size(); ++i) { host_emb[i] = 0.05F * std::sin(0.001F * static_cast<float>(i)); }
            ninfer::DeviceBuffer emb_memory(host_emb.size() * 4);
            emb_memory.copy_from_host(host_emb.data(), host_emb.size() * 4);
            const ninfer::Tensor emb(emb_memory.p, ninfer::DType::FP32, {h, 200});
            const auto fnv = [](std::uint64_t seed, const std::vector<float>& v) {
                const auto* b = reinterpret_cast<const unsigned char*>(v.data());
                for (std::size_t i = 0; i < v.size() * 4; ++i) { seed = (seed ^ b[i]) * 1099511628211ULL; }
                return seed;
            };
            constexpr std::uint64_t kSeed = 1469598103934665603ULL;
            const auto argmax_of = [&](const ninfer::Tensor& logits) {
                const auto cols = logit_columns(logits, vocab);
                return static_cast<std::int32_t>(argmax(cols.back().data(), static_cast<std::size_t>(vocab)));
            };
            // The cold prefill also saves its first chunk's state with save_async on its own stream, and goes on at once:
            // its next forwards race the copy (they write the ring slots it reads), resumed from below.
            ink::TextProgram::Snapshot raced;
            raced.memory = ninfer::PinnedHostBuffer(prog.snapshot_bytes());
            cudaStream_t copy_stream = nullptr;
            if (cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking) != cudaSuccess) { throw std::runtime_error("copy stream"); }
            // The prefill from position `from` (0 or a snapshot's), hashing each chunk's logits and taps.
            const auto prefill = [&](std::int32_t from, std::vector<std::uint64_t>& per_chunk, bool race = false) {
                ninfer::Tensor logits;
                for (std::int32_t s = from; s < tokens; s += chunk) {
                    const std::int32_t len = std::min(chunk, tokens - s);
                    std::vector<ink::InputEmbeddings> inputs;
                    if (s < 300 && s + len > 100) {
                        const std::int32_t lo = std::max(s, 100), hi = std::min(s + len, 300);
                        inputs.push_back({lo - s, emb.slice(1, lo - 100, hi - lo)});
                    }
                    logits = prog.forward(std::span(ids).subspan(static_cast<std::size_t>(s), static_cast<std::size_t>(len)), inputs);
                    std::uint64_t hc = fnv(kSeed, to_host(logits));
                    for (std::size_t i = 0; i < limits.tap_visits.size(); ++i) { hc = fnv(hc, to_host(prog.tap(i))); }
                    per_chunk.push_back(hc);
                    if (race && s + len == chunk && len < tokens) { prog.save_async(raced, copy_stream); }
                }
                return logits;
            };
            std::vector<std::uint64_t> cold;
            prog.reset();
            ninfer::Tensor logits = prefill(0, cold, true);
            std::uint64_t all = kSeed;
            for (std::size_t i = 0; i < cold.size(); ++i) {
                std::printf("layout hash chunk %zu: %016llx\n", i, static_cast<unsigned long long>(cold[i]));
                all = (all ^ cold[i]) * 1099511628211ULL;
            }
            std::int32_t next = argmax_of(logits);
            std::uint64_t decode = kSeed;
            for (int i = 0; i < 24; ++i) {
                const std::int32_t one[] = {next};
                logits = prog.forward(one);
                const auto v = to_host(logits);
                decode = fnv(decode, v);
                next = argmax_of(logits);
            }
            std::printf("layout hash 24 decode steps: %016llx\n", static_cast<unsigned long long>(decode));
            std::uint64_t verify = kSeed;
            {
                const std::int32_t five[] = {next, ids[7], ids[8], ids[9], ids[10]};
                logits = prog.forward(five);
                verify = fnv(verify, to_host(logits));
                for (std::size_t i = 0; i < limits.tap_visits.size(); ++i) { verify = fnv(verify, to_host(prog.tap(i))); }
                prog.keep(3);
                next = ids[9];
                for (int i = 0; i < 8; ++i) {
                    const std::int32_t one[] = {next};
                    logits = prog.forward(one);
                    verify = fnv(verify, to_host(logits));
                    next = argmax_of(logits);
                }
            }
            std::printf("layout hash verify and 8 steps: %016llx\n", static_cast<unsigned long long>(verify));
            if (tokens > chunk) {
                // The raced copy, restored after the cold run's decode and verification wrote over its source.
                std::vector<std::uint64_t> resumed_raced;
                prog.restore(raced);
                (void)prefill(chunk, resumed_raced);
                bool raced_same = resumed_raced.size() + 1 == cold.size();
                for (std::size_t i = 0; raced_same && i < resumed_raced.size(); ++i) { raced_same = resumed_raced[i] == cold[i + 1]; }
                check(raced_same, "layout hash: a prefill resumed from the save_async snapshot (raced by the cold run) differs from the cold one");
                std::printf("layout hash resume from the raced save_async copy: %s\n", raced_same ? "equal to cold" : "DIFFERS");
                ink::TextProgram::Snapshot snap;
                snap.memory = ninfer::PinnedHostBuffer(prog.snapshot_bytes());
                prog.reset();
                std::vector<ink::InputEmbeddings> inputs{{100, emb.slice(1, 0, std::min(200, chunk - 100))}};
                (void)prog.forward(std::span(ids).subspan(0, static_cast<std::size_t>(chunk)), chunk > 100 ? inputs : std::vector<ink::InputEmbeddings>{});
                prog.save(snap);
                // Three other tokens after the snapshot: the restore must replace their state. (The global caches hold
                // every position, so a snapshot resumes over the same prefix, as the Engine's does.)
                const std::int32_t other[] = {ids[3], ids[4], ids[5]};
                (void)prog.forward(other);
                prog.restore(snap);
                std::vector<std::uint64_t> resumed;
                (void)prefill(chunk, resumed);
                bool same = resumed.size() + 1 == cold.size();
                for (std::size_t i = 0; same && i < resumed.size(); ++i) { same = resumed[i] == cold[i + 1]; }
                check(same, "layout hash: a prefill resumed from the first chunk's snapshot differs from the cold one");
                std::printf("layout hash resume from the first chunk: %s\n", same ? "equal to cold" : "DIFFERS");
            }
            cudaStreamSynchronize(copy_stream);
            cudaStreamDestroy(copy_stream);
            std::printf("layout hash (chunk %d, %d tokens, %s, workspace %.1f of %.1f MiB): prefill %016llx decode %016llx verify %016llx\n",
                        chunk, tokens, fp32 ? "FP32" : "FP16 rings, tensor cores", prog.workspace().peak_used() / 1048576.0,
                        prog.workspace().capacity() / 1048576.0, static_cast<unsigned long long>(all), static_cast<unsigned long long>(decode),
                        static_cast<unsigned long long>(verify));
            return failures == 0 ? 0 : 1;
        }
        // KLD and argmax per range [0, 1024), [1024, 4096), [4096, 16384), [16384, n) of the compared positions.
        const auto report_ranges = [](const char* label, const std::vector<double>& klds, const std::vector<int>& agrees,
                                      const std::vector<char>& compared) {
            const auto n = static_cast<std::int32_t>(klds.size());
            const std::int32_t edges[] = {0, 1024, 4096, 16384, n};
            for (std::size_t e = 0; e + 1 < std::size(edges) && edges[e] < n; ++e) {
                std::vector<double> part;
                int agree = 0;
                double mean = 0;
                for (std::int32_t i = edges[e]; i < std::min(edges[e + 1], n); ++i) {
                    if (compared[static_cast<std::size_t>(i)] == 0) { continue; }
                    part.push_back(klds[static_cast<std::size_t>(i)]);
                    mean += part.back(), agree += agrees[static_cast<std::size_t>(i)];
                }
                if (part.empty()) { continue; }
                std::sort(part.begin(), part.end());
                const auto count = static_cast<int>(part.size());
                std::printf("%s, positions [%d, %d): KLD mean %.3e median %.3e p99 %.3e max %.3e; argmax agrees %d/%d (%.2f%%)\n", label,
                            edges[e], std::min(edges[e + 1], n), mean / count, part[part.size() / 2], part[part.size() * 99 / 100],
                            part.back(), agree, count, 100.0 * agree / count);
            }
        };
        if (const char* kld_ids = std::getenv("NINFER_INKLING2_ATTENTION_KLD"); kld_ids != nullptr) {
            const auto text_ids = read_ids(kld_ids);
            constexpr std::int32_t kChunk = 256;
            const auto n = static_cast<std::int32_t>(text_ids.size());
            ink::ProgramLimits limits{n + kChunk, kChunk};
            limits.decode_graph = false;
            limits.split_attention = false;
            ink::TextProgram single(*model, limits, stream);
            limits.split_attention = true;
            ink::TextProgram split(*model, limits, stream);
            const auto narrow = [](std::int32_t at) { return at < 2048 || (at >= 16384 && at < 16896) || (at >= 29696 && at < 30208); };
            std::vector<double> klds;
            std::vector<int> agrees;
            std::vector<char> compared;
            for (std::int32_t s = 0; s < n;) {
                const std::int32_t len = std::min(narrow(s) ? 8 : kChunk, n - s);
                const auto ids = std::span(text_ids).subspan(static_cast<std::size_t>(s), static_cast<std::size_t>(len));
                const auto a = logit_columns(single.forward(ids), vocab);
                const auto b = logit_columns(split.forward(ids), vocab);
                for (std::int32_t t = 0; t < len; ++t) {
                    klds.push_back(kld(a[t].data(), b[t].data(), vocab));
                    agrees.push_back(argmax(a[t].data(), vocab) == argmax(b[t].data(), vocab) ? 1 : 0);
                    compared.push_back(narrow(s) ? 1 : 0);
                }
                s += len;
            }
            report_ranges("split attention vs single block", klds, agrees, compared);
            return 0;
        }
        if (const char* kld_ids = std::getenv("NINFER_INKLING2_KV_FP16_KLD"); kld_ids != nullptr) {
            // FP16 rings against FP32 ones, split attention on in both: 8-column calls (the split kernel) where
            // NINFER_INKLING2_ATTENTION_KLD runs them, chunks of 256 (the single-block prefill path) elsewhere. Also what
            // the FP16 encoding does to every K and V value the FP32 program stores, per layer visit.
            const auto text_ids = read_ids(kld_ids);
            constexpr std::int32_t kChunk = 256;
            const auto n = static_cast<std::int32_t>(text_ids.size());
            ink::ProgramLimits limits{n + kChunk, kChunk};
            limits.decode_graph = false;
            ink::TextProgram fp32(*model, limits, stream);
            limits.kv_fp16 = true;
            ink::TextProgram fp16(*model, limits, stream);
            const auto narrow = [](std::int32_t at) { return at < 2048 || (at >= 16384 && at < 16896) || (at >= 29696 && at < 30208); };
            const std::uint32_t visits = model->config().num_layer_visits;
            struct Stats {
                std::int64_t values = 0, subnormal = 0, to_zero = 0, overflow = 0, zero = 0, fp16_inf = 0, fp16_sub = 0;
                double max_abs = 0, min_abs = INFINITY, rel16 = 0, rel_bf16 = 0, max_rel16 = 0, max_norm = 0;
            };
            std::vector<Stats> stats(visits * 2);
            // x rounded to nearest even on a grid of 2^(exponent - mantissa_bits), the exponent not below min_exp.
            const auto round_to = [](double x, int mantissa_bits, int min_exp) {
                const int e = std::max(static_cast<int>(std::floor(std::log2(std::fabs(x)))), min_exp);
                const double q = std::ldexp(1.0, e - mantissa_bits);
                return std::nearbyint(x / q) * q;
            };
            const auto columns = [&](const ninfer::Tensor& ring, std::int64_t from, std::int32_t len, std::size_t bytes) {
                std::vector<std::uint8_t> out(static_cast<std::size_t>(ring.ne[0]) * len * bytes);
                const std::int64_t cap = ring.ne[1];
                for (std::int32_t done = 0; done < len;) {
                    const std::int64_t slot = (from + done) % cap;
                    const auto run = static_cast<std::int32_t>(std::min<std::int64_t>(len - done, cap - slot));
                    if (cudaMemcpy2D(out.data() + static_cast<std::size_t>(done) * ring.ne[0] * bytes, ring.ne[0] * bytes,
                                     static_cast<const std::uint8_t*>(ring.data) + slot * ring.nb[1], ring.nb[1], ring.ne[0] * bytes, run,
                                     cudaMemcpyDeviceToHost) != cudaSuccess) {
                        throw std::runtime_error("ring copy failed");
                    }
                    done += run;
                }
                return out;
            };
            const auto head_dim = static_cast<std::int32_t>(model->config().head_dim);
            std::vector<double> klds;
            std::vector<int> agrees;
            std::vector<char> split_calls;
            for (std::int32_t s = 0; s < n;) {
                const std::int32_t len = std::min(narrow(s) ? 8 : kChunk, n - s);
                const auto ids = std::span(text_ids).subspan(static_cast<std::size_t>(s), static_cast<std::size_t>(len));
                const auto a = logit_columns(fp32.forward(ids), vocab);
                const auto b = logit_columns(fp16.forward(ids), vocab);
                for (std::int32_t t = 0; t < len; ++t) {
                    klds.push_back(kld(a[t].data(), b[t].data(), vocab));
                    agrees.push_back(argmax(a[t].data(), vocab) == argmax(b[t].data(), vocab) ? 1 : 0);
                    split_calls.push_back(narrow(s) ? 1 : 0);
                }
                for (std::uint32_t v = 0; v < visits; ++v) {
                    const auto [k32, v32] = fp32.kv_rings(v);
                    const auto [k16, v16] = fp16.kv_rings(v);
                    const ninfer::Tensor* rings32[] = {&k32, &v32};
                    const ninfer::Tensor* rings16[] = {&k16, &v16};
                    for (int kv = 0; kv < 2; ++kv) {
                        Stats& st = stats[v * 2 + kv];
                        const auto raw = columns(*rings32[kv], s, len, 4);
                        const auto* x = reinterpret_cast<const float*>(raw.data());
                        const std::size_t count = raw.size() / 4;
                        for (std::size_t i = 0; i < count; i += static_cast<std::size_t>(head_dim)) {
                            double sq = 0;
                            for (std::int32_t d = 0; d < head_dim; ++d) { sq += double(x[i + d]) * x[i + d]; }
                            st.max_norm = std::max(st.max_norm, std::sqrt(sq));
                        }
                        for (std::size_t i = 0; i < count; ++i) {
                            const double y = x[i], ay = std::fabs(y);
                            ++st.values;
                            if (ay == 0) { ++st.zero; continue; }
                            st.max_abs = std::max(st.max_abs, ay), st.min_abs = std::min(st.min_abs, ay);
                            if (ay >= 65520.0) { ++st.overflow; continue; }
                            if (ay < std::ldexp(1.0, -14)) { ++st.subnormal; }
                            if (ay <= std::ldexp(1.0, -25)) { ++st.to_zero; }
                            const double r16 = std::fabs(round_to(y, 10, -14) - y) / ay, rb = std::fabs(round_to(y, 7, -126) - y) / ay;
                            st.rel16 += r16, st.rel_bf16 += rb, st.max_rel16 = std::max(st.max_rel16, r16);
                        }
                        const auto half = columns(*rings16[kv], s, len, 2);
                        const auto* hbits = reinterpret_cast<const std::uint16_t*>(half.data());
                        for (std::size_t i = 0; i < half.size() / 2; ++i) {
                            const int e = (hbits[i] >> 10) & 31, m = hbits[i] & 1023;
                            st.fp16_inf += e == 31 ? 1 : 0;
                            st.fp16_sub += e == 0 && m != 0 ? 1 : 0;
                        }
                    }
                }
                s += len;
            }
            std::vector<char> chunked(split_calls.size());
            for (std::size_t i = 0; i < chunked.size(); ++i) { chunked[i] = split_calls[i] == 0 ? 1 : 0; }
            report_ranges("FP16 vs FP32 rings, 8-column split calls", klds, agrees, split_calls);
            report_ranges("FP16 vs FP32 rings, 256-column chunks", klds, agrees, chunked);
            std::printf("visit kv: values; max |x|, min |x| != 0, max head L2; FP16 subnormal range / to zero / overflow (from FP32); "
                        "FP16 ring subnormal / inf-nan; mean rel rounding FP16 vs BF16; max rel FP16\n");
            Stats total[2];
            for (std::uint32_t v = 0; v < visits; ++v) {
                for (int kv = 0; kv < 2; ++kv) {
                    const Stats& st = stats[v * 2 + kv];
                    const double nz = static_cast<double>(st.values - st.zero - st.overflow);
                    std::printf("%2u %c: %lld; %.4g %.3g %.4g; %lld / %lld / %lld; %lld / %lld; %.3e vs %.3e; %.3e\n", v, kv == 0 ? 'K' : 'V',
                                static_cast<long long>(st.values), st.max_abs, st.min_abs, st.max_norm, static_cast<long long>(st.subnormal),
                                static_cast<long long>(st.to_zero), static_cast<long long>(st.overflow), static_cast<long long>(st.fp16_sub),
                                static_cast<long long>(st.fp16_inf), st.rel16 / nz, st.rel_bf16 / nz, st.max_rel16);
                    Stats& t = total[kv];
                    t.values += st.values, t.subnormal += st.subnormal, t.to_zero += st.to_zero, t.overflow += st.overflow, t.zero += st.zero;
                    t.fp16_inf += st.fp16_inf, t.fp16_sub += st.fp16_sub, t.rel16 += st.rel16, t.rel_bf16 += st.rel_bf16;
                    t.max_abs = std::max(t.max_abs, st.max_abs), t.min_abs = std::min(t.min_abs, st.min_abs);
                    t.max_rel16 = std::max(t.max_rel16, st.max_rel16), t.max_norm = std::max(t.max_norm, st.max_norm);
                }
            }
            for (int kv = 0; kv < 2; ++kv) {
                const Stats& t = total[kv];
                const double nz = static_cast<double>(t.values - t.zero - t.overflow);
                std::printf("all %c: %lld values; max |x| %.4g, min |x| != 0 %.3g, max head L2 %.4g; FP16 subnormal range %lld, to zero %lld, "
                            "overflow %lld; FP16 ring subnormal %lld, inf/nan %lld; mean rel rounding FP16 %.3e vs BF16 %.3e; max rel FP16 %.3e\n",
                            kv == 0 ? 'K' : 'V', static_cast<long long>(t.values), t.max_abs, t.min_abs, t.max_norm,
                            static_cast<long long>(t.subnormal), static_cast<long long>(t.to_zero), static_cast<long long>(t.overflow),
                            static_cast<long long>(t.fp16_sub), static_cast<long long>(t.fp16_inf), t.rel16 / nz, t.rel_bf16 / nz, t.max_rel16);
            }
            return 0;
        }
        if (const char* kvq_ids = std::getenv("NINFER_INKLING2_KVQ_KLD"); kvq_ids != nullptr) {
            // The low-bit KV trial: KLD(FP16 rings || variant), teacher-forced over the text in chunks of
            // NINFER_INKLING2_KVQ_CHUNK (256), FP32 math. NINFER_INKLING2_KVQ_VARIANTS: ';'-separated parse_kv_quant specs, or
            // "fp32" (FP32 rings: the noise floor), all run in lockstep with the reference.
            const auto text_ids = read_ids(kvq_ids);
            const std::int32_t chunk = std::getenv("NINFER_INKLING2_KVQ_CHUNK") ? std::atoi(std::getenv("NINFER_INKLING2_KVQ_CHUNK")) : 256;
            std::int32_t n = static_cast<std::int32_t>(text_ids.size());
            if (const char* t = std::getenv("NINFER_INKLING2_KVQ_TOKENS"); t != nullptr) { n = std::min(n, std::atoi(t)); }
            const std::string all_specs = std::getenv("NINFER_INKLING2_KVQ_VARIANTS") ? std::getenv("NINFER_INKLING2_KVQ_VARIANTS") : "k4v4";
            std::vector<std::string> specs;
            for (std::size_t from = 0; from <= all_specs.size();) {
                std::size_t to = all_specs.find(';', from);
                if (to == std::string::npos) { to = all_specs.size(); }
                if (to > from) { specs.push_back(all_specs.substr(from, to - from)); }
                from = to + 1;
            }
            ink::ProgramLimits base{n + chunk, chunk};
            base.decode_graph = false;
            base.kv_fp16 = true;
            // NINFER_INKLING2_KVQ_MEANS=<ids>: KV value centring. The global visits' value means over that (other) text,
            // from FP32 rings; a variant spec ending in "@mean" subtracts them before its coding and adds them back.
            float* value_means = nullptr;
            if (const char* mean_ids = std::getenv("NINFER_INKLING2_KVQ_MEANS"); mean_ids != nullptr) {
                const auto& cfg = model->config();
                const auto calib = read_ids(mean_ids);
                const auto cn = static_cast<std::int32_t>(calib.size());
                ink::ProgramLimits cl{cn + chunk, chunk};
                cl.decode_graph = false;
                ink::TextProgram cal(*model, cl, stream);
                for (std::int32_t s0 = 0; s0 < cn; s0 += chunk) {
                    const std::int32_t len = std::min(chunk, cn - s0);
                    (void)cal.forward(std::span(calib).subspan(static_cast<std::size_t>(s0), static_cast<std::size_t>(len)));
                }
                cudaStreamSynchronize(stream);
                const std::size_t row = static_cast<std::size_t>(cfg.kv_heads) * cfg.head_dim;
                std::vector<float> means(row * cfg.num_layer_visits, 0.0F);
                for (std::uint32_t v = 0; v < cfg.num_layer_visits; ++v) {
                    if (cfg.local.at(cfg.physical(v))) { continue; }
                    const ninfer::Tensor vr = cal.kv_rings(v).second;
                    std::vector<float> host(row * static_cast<std::size_t>(cn));
                    if (cudaMemcpy2D(host.data(), row * 4, vr.data, vr.nb[1], row * 4, static_cast<std::size_t>(cn),
                                     cudaMemcpyDeviceToHost) != cudaSuccess) {
                        throw std::runtime_error("value ring copy failed");
                    }
                    std::vector<double> sum(row, 0.0);
                    double energy = 0;
                    for (std::int32_t t = 0; t < cn; ++t) {
                        for (std::size_t r = 0; r < row; ++r) {
                            const double x = host[static_cast<std::size_t>(t) * row + r];
                            sum[r] += x, energy += x * x;
                        }
                    }
                    double mean_sq = 0;
                    for (std::size_t r = 0; r < row; ++r) {
                        const double m = sum[r] / cn;
                        means[v * row + r] = static_cast<float>(m), mean_sq += m * m;
                    }
                    std::printf("visit %u (layer %u): value mean holds %.1f%% of the value energy\n", v, cfg.physical(v),
                                100.0 * mean_sq * cn / energy);
                }
                // NINFER_INKLING2_KVQ_MEANS_WRITE=<file>: also write them as a means file (the global visits in order),
                // the form --kv-value-means reads and src/models/qwen3_5/data/kv_value_means/ bundles.
                if (const char* out = std::getenv("NINFER_INKLING2_KVQ_MEANS_WRITE"); out != nullptr && *out != '\0') {
                    ninfer::models::qwen3_5::execution::ValueMeans file;
                    file.kv_heads = cfg.kv_heads, file.head_dim = cfg.head_dim, file.tokens = static_cast<std::uint64_t>(cn);
                    for (std::uint32_t v = 0; v < cfg.num_layer_visits; ++v) {
                        if (cfg.local.at(cfg.physical(v))) { continue; }
                        ++file.layers;
                        file.values.insert(file.values.end(), means.begin() + static_cast<std::ptrdiff_t>(v * row),
                                           means.begin() + static_cast<std::ptrdiff_t>((v + 1) * row));
                    }
                    ninfer::models::qwen3_5::execution::write_value_means(out, file);
                    std::printf("value means written to %s (%u global visits)\n", out, file.layers);
                }
                if (cudaMalloc(&value_means, means.size() * 4) != cudaSuccess ||
                    cudaMemcpy(value_means, means.data(), means.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
                    throw std::runtime_error("value means upload failed");
                }
                std::printf("value means from %d tokens\n", cn);
            }
            ink::TextProgram ref(*model, base, stream);
            std::vector<std::unique_ptr<ink::TextProgram>> variants;
            for (auto spec : specs) {
                ink::ProgramLimits l = base;
                const bool centred = spec.size() > 5 && spec.ends_with("@mean");
                if (centred) {
                    if (value_means == nullptr) { throw std::runtime_error("@mean needs NINFER_INKLING2_KVQ_MEANS"); }
                    spec.resize(spec.size() - 5);
                    l.kv_value_means = value_means;
                }
                if (spec == "fp32") {
                    l.kv_fp16 = false;
                } else {
                    ink::parse_kv_quant(model->config(), spec, l);
                }
                variants.push_back(std::make_unique<ink::TextProgram>(*model, l, stream));
            }
            const unsigned workers = std::max(1U, std::min(16U, std::thread::hardware_concurrency()));
            std::vector<std::vector<double>> klds(specs.size());
            std::vector<std::vector<int>> agrees(specs.size());
            const auto t0 = std::chrono::steady_clock::now();
            for (std::int32_t s = 0; s < n;) {
                const std::int32_t len = std::min(chunk, n - s);
                const auto ids = std::span(text_ids).subspan(static_cast<std::size_t>(s), static_cast<std::size_t>(len));
                const auto a = to_host(ref.forward(ids));
                const std::size_t rows = a.size() / static_cast<std::size_t>(len);
                for (std::size_t vi = 0; vi < variants.size(); ++vi) {
                    const auto b = to_host(variants[vi]->forward(ids));
                    std::vector<double> part(static_cast<std::size_t>(len));
                    std::vector<int> agree(static_cast<std::size_t>(len));
                    std::vector<std::thread> pool;
                    for (unsigned w = 0; w < workers; ++w) {
                        pool.emplace_back([&, w] {
                            for (std::int32_t t = static_cast<std::int32_t>(w); t < len; t += static_cast<std::int32_t>(workers)) {
                                const float* x = a.data() + static_cast<std::size_t>(t) * rows;
                                const float* y = b.data() + static_cast<std::size_t>(t) * rows;
                                part[static_cast<std::size_t>(t)] = kld(x, y, vocab);
                                agree[static_cast<std::size_t>(t)] = argmax(x, vocab) == argmax(y, vocab) ? 1 : 0;
                            }
                        });
                    }
                    for (auto& th : pool) { th.join(); }
                    klds[vi].insert(klds[vi].end(), part.begin(), part.end());
                    agrees[vi].insert(agrees[vi].end(), agree.begin(), agree.end());
                }
                s += len;
                if ((s / chunk) % 20 == 0) {
                    std::fprintf(stderr, "kvq kld: %d / %d tokens, %.0f s\n", s, n, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
                }
            }
            // NINFER_INKLING2_KVQ_DUMP=<file>: every variant's per-token KLD, one line a token, for paired statistics.
            if (const char* dump = std::getenv("NINFER_INKLING2_KVQ_DUMP"); dump != nullptr) {
                std::ofstream out(dump);
                for (std::size_t vi = 0; vi < specs.size(); ++vi) { out << (vi ? "\t" : "") << specs[vi]; }
                out << '\n';
                for (std::int32_t t = 0; t < n; ++t) {
                    for (std::size_t vi = 0; vi < specs.size(); ++vi) { out << (vi ? "\t" : "") << klds[vi][static_cast<std::size_t>(t)]; }
                    out << '\n';
                }
            }
            const std::int32_t edges[] = {0, 1024, 4096, 16384, n};
            for (std::size_t vi = 0; vi < specs.size(); ++vi) {
                for (int e = -1; e < 4; ++e) {
                    const std::int32_t lo = e < 0 ? 0 : edges[e], hi = e < 0 ? n : std::min(edges[e + 1], n);
                    if (lo >= hi) { continue; }
                    std::vector<double> part(klds[vi].begin() + lo, klds[vi].begin() + hi);
                    double mean = 0;
                    int agree = 0;
                    for (std::int32_t i = lo; i < hi; ++i) { mean += klds[vi][static_cast<std::size_t>(i)], agree += agrees[vi][static_cast<std::size_t>(i)]; }
                    std::sort(part.begin(), part.end());
                    const auto count = static_cast<int>(part.size());
                    std::printf("KVQ %-28s [%5d, %5d): KLD mean %.3e median %.3e p99 %.3e max %.3e; top-1 agrees %.2f%%\n", specs[vi].c_str(), lo, hi,
                                mean / count, part[part.size() / 2], part[part.size() * 99 / 100], part.back(), 100.0 * agree / count);
                }
            }
            return 0;
        }
        // NINFER_INKLING2_TC_COUNT: the weight values the tensor-core route's FP16 row scaling does not carry exactly.
        if (std::getenv("NINFER_INKLING2_TC_COUNT") != nullptr) {
            const std::int32_t h = static_cast<std::int32_t>(c.hidden_size), heads = static_cast<std::int32_t>(c.heads), d = static_cast<std::int32_t>(c.head_dim);
            const std::int32_t qw = heads * d, rel = heads * static_cast<std::int32_t>(c.d_rel), kvw = static_cast<std::int32_t>(c.kv_heads) * d;
            const std::int32_t dyn = static_cast<std::int32_t>(c.kv_heads * c.conv_kernel_size);
            std::uint64_t dense = 0, dense_total = 0, experts = 0, experts_total = 0;
            for (std::uint32_t p = 0; p < c.num_hidden_layers; ++p) {
                const auto& w = model->weights().layers.at(p);
                std::vector<std::pair<ink::WeightId, std::pair<std::int32_t, std::int32_t>>> list = {
                    {w.q, {h, qw}}, {w.rel, {h, rel}}, {w.gate, {h, qw}}, {w.sink, {h, heads}}, {w.k, {h, kvw}}, {w.v, {h, kvw}}, {w.output, {qw, h}}};
                if (!c.local[p]) { list.push_back({w.k_conv_proj, {h, dyn}}), list.push_back({w.v_conv_proj, {h, dyn}}); }
                for (const auto& [id, shape] : list) {
                    dense += ninfer::ops::bf16_fp16_inexact(model->tensor(id, {shape.first, shape.second}), stream);
                    dense_total += static_cast<std::uint64_t>(shape.first) * shape.second;
                }
                const auto& bank = model->expert_bank(p);
                const std::uint64_t values = static_cast<std::uint64_t>(bank.experts) * 3 * bank.hidden * bank.intermediate;
                if (bank.format == ninfer::QType::GGML_REC_NVFP4_NVFP4) {
                    experts += ninfer::ops::nvfp4_bank_fp16_inexact(bank, stream);
                    experts_total += values;
                } else {
                    dense += ninfer::ops::bf16_fp16_inexact(ninfer::Tensor(const_cast<void*>(bank.gate_up), ninfer::DType::BF16,
                                                                           {bank.hidden, 2 * bank.intermediate * bank.experts}), stream);
                    dense += ninfer::ops::bf16_fp16_inexact(ninfer::Tensor(const_cast<void*>(bank.down), ninfer::DType::BF16,
                                                                           {bank.intermediate, bank.hidden * bank.experts}), stream);
                    dense_total += values;
                }
            }
            std::printf("tc FP16 row scaling: BF16 values not exact %llu of %llu (%.3e); NVFP4 values not exact %llu of %llu (%.3e)\n",
                        static_cast<unsigned long long>(dense), static_cast<unsigned long long>(dense_total), double(dense) / double(dense_total),
                        static_cast<unsigned long long>(experts), static_cast<unsigned long long>(experts_total),
                        double(experts) / double(std::max<std::uint64_t>(experts_total, 1)));
        }
        // NINFER_INKLING2_TC_KLD=<file of token ids>: the tensor-core prefill (ProgramLimits::prefill_tc, chunks of
        // NINFER_INKLING2_TC_CHUNK, default 1024) against the FP32 one (chunks of 256) at contexts 2048 and 16384: the
        // logits after the prompt and those of the 64 teacher-forced decode steps after it, and both prefill speeds.
        // NINFER_INKLING2_PREFILL_BENCH=<ids>: one prefill of NINFER_INKLING2_PREFILL_CONTEXT (default 2048) tokens in chunks of
        //   NINFER_INKLING2_PREFILL_CHUNK (default 256), tensor cores with NINFER_INKLING2_TC=1, FP16 rings with
        //   NINFER_INKLING2_KV=fp16; one untimed warm-up prefill, then the timed one inside cudaProfilerStart/Stop.
        // NINFER_INKLING2_TC_PARTS: a comma list of dense, experts, attention, blas (default the first three) for the two harnesses
        //   below.
        const auto tc_parts = [] {
            ink::ProgramLimits::TensorCoreParts parts;
            const char* env = std::getenv("NINFER_INKLING2_TC_PARTS");
            const std::string list = env != nullptr ? env : "dense,experts,attention";
            parts.dense = list.find("dense") != std::string::npos, parts.experts = list.find("experts") != std::string::npos;
            parts.attention = list.find("attention") != std::string::npos;
            parts.blas      = list.find("blas") != std::string::npos; // the controllers and router scores on cuBLAS
            // NINFER_INKLING2_BLAS_EXPERTS=N (with blas): NVFP4 experts with N or more entries on cuBLAS.
            if (const char* n = std::getenv("NINFER_INKLING2_BLAS_EXPERTS"); n != nullptr) { parts.blas_experts = std::atoi(n); }
            // NINFER_INKLING2_BANK_EXPERTS=N (with blas): the BF16 banks' experts with fewer than N entries on the kernels.
            if (const char* n = std::getenv("NINFER_INKLING2_BANK_EXPERTS"); n != nullptr) { parts.bank_experts = std::atoi(n); }
            return parts;
        };
        if (const char* pf_ids = std::getenv("NINFER_INKLING2_PREFILL_BENCH"); pf_ids != nullptr) {
            const auto env_int = [](const char* name, std::int32_t fallback) {
                return std::getenv(name) != nullptr ? std::atoi(std::getenv(name)) : fallback;
            };
            const auto text_ids = read_ids(pf_ids);
            const std::int32_t context = env_int("NINFER_INKLING2_PREFILL_CONTEXT", 2048), chunk = env_int("NINFER_INKLING2_PREFILL_CHUNK", 256);
            ink::ProgramLimits limits{context + chunk, chunk};
            if (std::getenv("NINFER_INKLING2_TC") != nullptr) { limits.prefill_tc = tc_parts(); }
            limits.kv_fp16     = std::getenv("NINFER_INKLING2_KV") != nullptr && std::string(std::getenv("NINFER_INKLING2_KV")) == "fp16";
            limits.last_logits = true;
            if (const char* kvq = std::getenv("NINFER_INKLING2_KVQ"); kvq != nullptr) { ink::parse_kv_quant(model->config(), kvq, limits); }
            ink::TextProgram prog(*model, limits, stream);
            double seconds = 0;
            for (int pass = 0; pass < 2; ++pass) {
                prog.reset();
                cudaStreamSynchronize(stream);
                if (pass == 1) { cudaProfilerStart(); }
                const auto t0 = std::chrono::steady_clock::now();
                for (std::int32_t s = 0; s < context; s += chunk) {
                    const std::int32_t len = std::min(chunk, context - s);
                    (void)prog.forward(std::span(text_ids).subspan(static_cast<std::size_t>(s), static_cast<std::size_t>(len)));
                }
                cudaStreamSynchronize(stream);
                seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (pass == 1) { cudaProfilerStop(); }
            }
            std::printf("prefill %d tokens in chunks of %d (%s, %s rings): %.1f tok/s\n", context, chunk, limits.prefill_tc.any() ? "tensor cores" : "FP32",
                        limits.kv_fp16 ? "FP16" : "FP32", context / seconds);
            return 0;
        }
        if (const char* tc_ids = std::getenv("NINFER_INKLING2_TC_KLD"); tc_ids != nullptr) {
            const auto text_ids = read_ids(tc_ids);
            const std::int32_t tc_chunk = std::getenv("NINFER_INKLING2_TC_CHUNK") ? std::atoi(std::getenv("NINFER_INKLING2_TC_CHUNK")) : 1024;
            constexpr std::int32_t kSteps = 64;
            const std::int32_t longest = std::getenv("NINFER_INKLING2_TC_CONTEXT") ? std::atoi(std::getenv("NINFER_INKLING2_TC_CONTEXT")) : 16384;
            ink::ProgramLimits exact_limits{longest + kSteps + 256, 256};
            ink::ProgramLimits tc_limits{longest + kSteps + tc_chunk, tc_chunk};
            tc_limits.prefill_tc = tc_parts();
            // NINFER_INKLING2_KV=fp16: both on the FP16 rings (the Engine's default).
            exact_limits.kv_fp16 = tc_limits.kv_fp16 =
                std::getenv("NINFER_INKLING2_KV") != nullptr && std::string(std::getenv("NINFER_INKLING2_KV")) == "fp16";
            ink::TextProgram exact(*model, exact_limits, stream);
            ink::TextProgram fast(*model, tc_limits, stream);
            for (const std::int32_t context : {2048, longest}) {
                if (context + kSteps + 1 > static_cast<std::int32_t>(text_ids.size()) || (context != longest && context > longest)) { continue; }
                std::vector<double> klds;
                int agree = 0;
                double seconds[2] = {0, 0};
                std::vector<std::vector<float>> last(2);
                ink::TextProgram* programs[2] = {&exact, &fast};
                for (int which = 0; which < 2; ++which) {
                    ink::TextProgram& prog = *programs[which];
                    const std::int32_t chunk = which == 0 ? 256 : tc_chunk;
                    prog.reset();
                    cudaStreamSynchronize(stream);
                    const auto t0 = std::chrono::steady_clock::now();
                    ninfer::Tensor logits;
                    for (std::int32_t s = 0; s < context; s += chunk) {
                        const std::int32_t len = std::min(chunk, context - s);
                        logits = prog.forward(std::span(text_ids).subspan(static_cast<std::size_t>(s), static_cast<std::size_t>(len)));
                    }
                    cudaStreamSynchronize(stream);
                    seconds[which] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    const auto cols_out = logit_columns(logits, vocab);
                    last[which] = cols_out.back();
                }
                klds.push_back(kld(last[0].data(), last[1].data(), vocab));
                agree += argmax(last[0].data(), vocab) == argmax(last[1].data(), vocab);
                const double after_prompt = klds.back();
                for (std::int32_t i = 0; i < kSteps; ++i) {
                    const auto one = std::span(text_ids).subspan(static_cast<std::size_t>(context + i), 1);
                    const auto a = logit_columns(exact.forward(one), vocab);
                    const auto b = logit_columns(fast.forward(one), vocab);
                    klds.push_back(kld(a[0].data(), b[0].data(), vocab));
                    agree += argmax(a[0].data(), vocab) == argmax(b[0].data(), vocab);
                }
                double mean = 0, worst = 0;
                for (double k : klds) { mean += k, worst = std::max(worst, k); }
                mean /= static_cast<double>(klds.size());
                std::printf("tc prefill context %d (chunks of %d): %.1f tok/s against FP32 %.1f tok/s; KLD after the prompt %.3e; "
                            "over it and %d decode steps: mean %.3e max %.3e, argmax agrees %d/%d\n",
                            context, tc_chunk, context / seconds[1], context / seconds[0], after_prompt, kSteps, mean, worst, agree,
                            static_cast<int>(klds.size()));
            }
            return 0;
        }
        if (const char* bench_ids = std::getenv("NINFER_INKLING2_DECODE_BENCH"); bench_ids != nullptr) {
            auto text_ids = read_ids(bench_ids);
            constexpr std::int32_t kSteps = 64;
            // NINFER_INKLING2_TC=1: the tensor-core prefill, in chunks of NINFER_INKLING2_BENCH_CHUNK (default 256).
            const bool tc = std::getenv("NINFER_INKLING2_TC") != nullptr;
            const std::int32_t kChunk = std::getenv("NINFER_INKLING2_BENCH_CHUNK") ? std::atoi(std::getenv("NINFER_INKLING2_BENCH_CHUNK")) : 256;
            const std::int32_t only = std::getenv("NINFER_INKLING2_BENCH_CONTEXT") ? std::atoi(std::getenv("NINFER_INKLING2_BENCH_CONTEXT")) : 0;
            // A context past the text repeats it.
            for (const std::size_t text = text_ids.size(); text_ids.size() < static_cast<std::size_t>(only) + kSteps + 1;) {
                text_ids.push_back(text_ids[text_ids.size() % text]);
            }
            const auto n = static_cast<std::int32_t>(text_ids.size());
            ink::ProgramLimits limits{n + kChunk, kChunk};
            limits.split_attention = std::getenv("NINFER_INKLING2_SINGLE_BLOCK") == nullptr;
            limits.kv_fp16 = std::getenv("NINFER_INKLING2_KV") != nullptr && std::string(std::getenv("NINFER_INKLING2_KV")) == "fp16";
            limits.last_logits = true;
            if (tc) { limits.prefill_tc = ink::ProgramLimits::TensorCoreParts::all(); }
            const char* kvq = std::getenv("NINFER_INKLING2_KVQ");
            if (kvq != nullptr) { ink::parse_kv_quant(model->config(), kvq, limits); }
            // NINFER_INKLING2_KV_MEANS=<.kvmeans>: KV value centring of the coded global visits (the Engine's
            // --kv-value-means), for its speed beside the uncentred rings.
            ninfer::DeviceBuffer bench_means;
            const char* means_path = std::getenv("NINFER_INKLING2_KV_MEANS");
            if (means_path != nullptr && *means_path != '\0') {
                const auto& cfg = model->config();
                const auto file = ninfer::models::qwen3_5::execution::read_value_means(means_path);
                const std::size_t row = static_cast<std::size_t>(cfg.kv_heads) * cfg.head_dim;
                std::vector<float> rows(row * cfg.num_layer_visits, 0.0F);
                for (std::uint32_t v = 0, global = 0; v < cfg.num_layer_visits; ++v) {
                    if (cfg.local.at(cfg.physical(v))) { continue; }
                    std::copy_n(file.values.begin() + static_cast<std::ptrdiff_t>(global++ * row), row, rows.begin() + static_cast<std::ptrdiff_t>(v * row));
                }
                bench_means = ninfer::DeviceBuffer(rows.size() * sizeof(float));
                bench_means.copy_from_host(rows.data(), rows.size() * sizeof(float));
                limits.kv_value_means = static_cast<const float*>(bench_means.p);
            }
            const std::string form = std::string(limits.split_attention ? "split attention" : "single-block attention") +
                                     (limits.kv_fp16 ? ", FP16 KV" : ", FP32 KV") + (kvq != nullptr ? std::string(", KVQ ") + kvq : std::string()) +
                                     (limits.kv_value_means != nullptr ? ", centred" : "") + (tc ? ", TC prefill" : "") + ", chunks of " +
                                     std::to_string(kChunk);
            ink::TextProgram bench(*model, limits, stream);
            for (const std::int32_t context : {1024, 16384, only > 0 ? only : n - kSteps - 1}) {
                if (context > n - kSteps - 1 || (only > 0 && context != only)) { continue; }
                bench.reset();
                cudaStreamSynchronize(stream);
                const auto p0 = std::chrono::steady_clock::now();
                for (std::int32_t s = 0; s < context; s += kChunk) {
                    const std::int32_t len = std::min(kChunk, context - s);
                    bench.forward(std::span(text_ids).subspan(static_cast<std::size_t>(s), static_cast<std::size_t>(len)));
                }
                cudaStreamSynchronize(stream);
                const auto p1 = std::chrono::steady_clock::now();
                // One untimed step first: the decode graph is captured on the first single-token forward.
                bench.forward(std::span(text_ids).subspan(static_cast<std::size_t>(context), 1));
                cudaStreamSynchronize(stream);
                const auto p1d = std::chrono::steady_clock::now();
                for (std::int32_t i = 1; i <= kSteps; ++i) { bench.forward(std::span(text_ids).subspan(static_cast<std::size_t>(context + i), 1)); }
                cudaStreamSynchronize(stream);
                const auto p2 = std::chrono::steady_clock::now();
                std::printf("%s, context %d: prefill %.1f tok/s, decode %.2f tok/s\n", form.c_str(), context,
                            context / std::chrono::duration<double>(p1 - p0).count(), kSteps / std::chrono::duration<double>(p2 - p1d).count());
            }
            return 0;
        }

        std::vector<std::int32_t> first_prompt;
        int all_agree = 0, all_positions = 0; // over every prompt (the FP16 rings' bound)
        for (int index = 0;; ++index) {
            const fs::path dir = fs::path(golden_root) / ("p" + std::to_string(index));
            if (!fs::exists(dir / "tokens.json")) { break; }
            std::ifstream meta_file(dir / "tokens.json");
            std::stringstream text;
            text << meta_file.rdbuf();
            const auto meta = ninfer::artifact::Json::parse(text.str());
            const auto tokens = meta.at("tokens").get<std::vector<std::int32_t>>();
            const auto n = static_cast<std::int32_t>(tokens.size());
            if (index == 0) { first_prompt = tokens; }

            // Whole prompt with traces.
            std::map<std::string, double> worst; // per trace kind
            std::map<std::string, std::string> worst_at;
            double max_rel = 0;
            const fs::path dump = dump_root != nullptr ? fs::path(dump_root) / dir.filename() : fs::path();
            if (!dump.empty()) {
                fs::create_directories(dump);
                std::ofstream(dump / "tokens.json") << text.str();
            }
            ink::TextProgram::Trace trace = [&](const std::string& name, const ninfer::Tensor& value) {
                if (value.dtype == ninfer::DType::I32) {
                    if (!dump.empty()) {
                        std::vector<std::int32_t> ids(static_cast<std::size_t>(value.numel()));
                        cudaMemcpy(ids.data(), value.data, ids.size() * 4, cudaMemcpyDeviceToHost);
                        write_file(dump / (name + ".i32"), ids.data(), ids.size() * 4);
                    }
                    return;
                }
                if (!dump.empty()) {
                    const auto ours = to_host(value);
                    write_file(dump / (name + ".f32"), ours.data(), ours.size() * 4);
                }
                const fs::path file = dir / (name + ".f32");
                if (!fs::exists(file)) { return; } // llama.cpp names a block-starting visit's attention output ffn_inp
                const auto theirs = read_floats(file);
                const auto ours   = to_host(value);
                check(theirs.size() == ours.size(), name + ": golden size differs");
                if (theirs.size() != ours.size()) { return; }
                const double e   = rel_error(ours, theirs);
                const auto kind  = name.substr(0, name.find('-'));
                if (e > worst[kind]) {
                    worst[kind]    = e;
                    worst_at[kind] = name;
                }
                max_rel = std::max(max_rel, e);
            };
            program.reset();
            const auto whole = logit_columns(program.forward(tokens, &trace), vocab);
            if (!dump.empty()) {
                std::vector<float> flat;
                for (const auto& column : whole) { flat.insert(flat.end(), column.begin(), column.end()); }
                write_file(dump / "logits.f32", flat.data(), flat.size() * 4);
            }
            const auto golden = read_floats(dir / "logits.f32");
            check(golden.size() == static_cast<std::size_t>(n) * vocab, "golden logits size");
            double max_kld = 0, sum_kld = 0;
            int agree = 0;
            std::string argmaxes;
            for (std::int32_t t = 0; t < n; ++t) {
                const float* g = golden.data() + static_cast<std::size_t>(t) * vocab;
                const double k = kld(g, whole[t].data(), vocab);
                max_kld = std::max(max_kld, k);
                sum_kld += k;
                const auto a = argmax(whole[t].data(), vocab), b = argmax(g, vocab);
                agree += a == b;
                argmaxes += (t ? " " : "") + std::to_string(a) + (a == b ? "" : "!=" + std::to_string(b));
            }
            std::printf("p%d (%d tokens): max per-visit rel error %.3e", index, n, max_rel);
            for (const auto& [kind, e] : worst) { std::printf("; %s %.3e (%s)", kind.c_str(), e, worst_at[kind].c_str()); }
            std::printf("\n    KLD mean %.2e max %.2e; argmax %d/%d [%s]\n", sum_kld / n, max_kld, agree, n, argmaxes.c_str());
            all_agree += agree, all_positions += n;
            // The exact FP32 program matches every argmax; the FP16 rings may flip a near tie (bounded below).
            if (!golden_fp16) { check(agree == n, "p" + std::to_string(index) + ": argmax differs from llama.cpp"); }
            check(max_kld <= 0.05, "p" + std::to_string(index) + ": KLD above 0.05");
            check(sum_kld / n <= 0.01, "p" + std::to_string(index) + ": mean KLD above 0.01");

            // The same prompt in chunks of 3.
            program.reset();
            double chunk_diff = 0;
            for (std::int32_t s = 0; s < n; s += 3) {
                const std::int32_t len = std::min(3, n - s);
                const auto part = logit_columns(program.forward(std::span(tokens).subspan(s, len)), vocab);
                for (std::int32_t t = 0; t < len; ++t) {
                    for (std::int32_t i = 0; i < vocab; ++i) {
                        chunk_diff = std::max(chunk_diff, double(std::fabs(part[t][i] - whole[s + t][i])));
                    }
                }
            }
            std::printf("    chunks of 3 vs whole: max |logit difference| %.2e\n", chunk_diff);
            check(chunk_diff <= 1e-3, "p" + std::to_string(index) + ": chunked logits differ from the whole run");
        }
        check(!first_prompt.empty(), "no golden prompts found");
        if (golden_fp16) {
            std::printf("FP16 rings: argmax agrees with llama.cpp at %d of %d positions\n", all_agree, all_positions);
            check(all_agree * 10 >= all_positions * 9, "FP16 rings: argmax agrees with llama.cpp at fewer than 90% of the positions");
        }

        if (prefill_tokens > 0 && !first_prompt.empty()) {
            constexpr std::int32_t kChunk = 256;
            ink::TextProgram long_program(*model, {prefill_tokens + kChunk, kChunk}, stream);
            std::vector<std::int32_t> tokens;
            while (static_cast<int>(tokens.size()) < prefill_tokens) {
                tokens.insert(tokens.end(), first_prompt.begin(), first_prompt.end());
            }
            tokens.resize(static_cast<std::size_t>(prefill_tokens));
            for (int pass = 0; pass < 2; ++pass) { // the first pass warms the kernels
                long_program.reset();
                cudaStreamSynchronize(stream);
                const auto p0 = std::chrono::steady_clock::now();
                for (int s = 0; s < prefill_tokens; s += kChunk) {
                    const int len = std::min<int>(kChunk, prefill_tokens - s);
                    (void)long_program.forward(std::span(tokens).subspan(static_cast<std::size_t>(s), static_cast<std::size_t>(len)));
                }
                cudaStreamSynchronize(stream);
                const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - p0).count();
                if (pass == 1) {
                    std::printf("prefill: %d tokens in chunks of %d in %.2f s = %.1f tok/s\n", prefill_tokens, kChunk, seconds,
                                prefill_tokens / seconds);
                }
            }
        }

        // Greedy continuation of the first prompt.
        if (!first_prompt.empty() && decode_tokens > 0) {
            program.reset();
            auto logits = logit_columns(program.forward(first_prompt), vocab);
            std::int32_t next = static_cast<std::int32_t>(argmax(logits.back().data(), vocab));
            {
                // ProgramLimits::last_logits: the prompt's last column only, the same bits.
                ink::ProgramLimits last_limits{static_cast<std::int32_t>(first_prompt.size()) + 64,
                                               static_cast<std::int32_t>(first_prompt.size())};
                last_limits.last_logits = true;
                last_limits.dense       = dense;
                last_limits.kv_fp16     = golden_fp16;
                ink::TextProgram last(*model, last_limits, stream);
                const auto only = logit_columns(last.forward(first_prompt), vocab);
                check(only.size() == 1 && std::memcmp(only[0].data(), logits.back().data(), vocab * 4) == 0,
                      "last_logits: not the last column of every column's logits");
            }
            std::string ids = std::to_string(next);
            std::vector<float> decoded; // every step's logits, for NINFER_INKLING2_DUMP (bit-exact comparisons of decode)
            cudaDeviceSynchronize();
            const auto d0 = std::chrono::steady_clock::now();
            for (int i = 1; i < decode_tokens; ++i) {
                const std::int32_t one[] = {next};
                logits = logit_columns(program.forward(one), vocab);
                next   = static_cast<std::int32_t>(argmax(logits.back().data(), vocab));
                ids += " " + std::to_string(next);
                if (dump_root != nullptr) { decoded.insert(decoded.end(), logits.back().begin(), logits.back().end()); }
            }
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - d0).count();
            if (dump_root != nullptr) { write_file(fs::path(dump_root) / "decode_logits.f32", decoded.data(), decoded.size() * 4); }
            std::printf("greedy continuation of p0: %s\n", ids.c_str());
            if (golden_fp16) {
                // The FP32 program along the FP16 rings' greedy tokens: its argmax agrees at 90% of the steps or more
                // (a flip may change one token; the generation does not drift away after it).
                std::vector<std::int32_t> greedy;
                {
                    std::istringstream in(ids);
                    for (std::int32_t id; in >> id;) { greedy.push_back(id); }
                }
                ink::ProgramLimits fp32_limits{4096, 64};
                fp32_limits.dense = dense;
                ink::TextProgram fp32(*model, fp32_limits, stream);
                auto ref = logit_columns(fp32.forward(first_prompt), vocab);
                int same = argmax(ref.back().data(), vocab) == static_cast<std::size_t>(greedy[0]) ? 1 : 0;
                for (std::size_t i = 1; i < greedy.size(); ++i) {
                    const std::int32_t one[] = {greedy[i - 1]};
                    ref = logit_columns(fp32.forward(one), vocab);
                    same += argmax(ref.back().data(), vocab) == static_cast<std::size_t>(greedy[i]) ? 1 : 0;
                }
                std::printf("FP16 rings: the FP32 program's argmax along their greedy continuation agrees at %d of %zu steps\n", same,
                            greedy.size());
                check(static_cast<std::size_t>(same) * 10 >= greedy.size() * 9, "FP16 rings: the greedy continuation drifts from the FP32 program's");
            }
            std::printf("decode: %d steps in %.2f s = %.2f tok/s (FP32 correctness kernels, logits copied to the host each step)\n",
                        decode_tokens - 1, seconds, (decode_tokens - 1) / seconds);

            // The decode graph against eager single-token calls: the same tokens give the same bits.
            std::vector<std::int32_t> steps;
            {
                std::istringstream in(ids);
                for (std::int32_t id; in >> id;) { steps.push_back(id); }
            }
            const std::size_t compare_steps = std::min<std::size_t>(steps.size(), 8);
            auto replay = [&](ink::TextProgram& p) {
                std::vector<std::vector<float>> out;
                p.reset();
                (void)p.forward(first_prompt);
                for (std::size_t i = 0; i < compare_steps; ++i) {
                    const std::int32_t one[] = {steps[i]};
                    out.push_back(logit_columns(p.forward(one), vocab).back());
                }
                return out;
            };
            const auto graphed = replay(program);
            ink::ProgramLimits eager_limits{4096, 64};
            eager_limits.dense        = dense;
            eager_limits.decode_graph = false;
            eager_limits.kv_fp16      = golden_fp16;
            ink::TextProgram eager(*model, eager_limits, stream);
            const auto plain = replay(eager);
            float worst = 0.0F;
            for (std::size_t i = 0; i < compare_steps; ++i) {
                for (std::int32_t j = 0; j < vocab; ++j) { worst = std::max(worst, std::fabs(graphed[i][j] - plain[i][j])); }
            }
            std::printf("decode graph vs eager over %zu steps: max |logit difference| %.2e\n", compare_steps, worst);
            if (worst != 0.0F) {
                std::fprintf(stderr, "FAIL: the decode graph differs from eager calls\n");
                ++failures;
            }
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
    if (failures) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
