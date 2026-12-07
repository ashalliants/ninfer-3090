// CPU-only cost of preparing a long agentic chat turn (the work between a request arriving and the
// Engine admitting it): chat template rendering, tokenization, media digests and cache lookups,
// the n-gram copy index. Loads only the frontend resources of a real .ninfer artifact (tokenizer,
// chat template, processor configs); no weight is read and no CUDA call is made.
//
// The synthetic conversation mimics a coding agent's: a system prompt and ten tools, then rounds of
// assistant (reasoning + one tool call) and tool results that are `cat -n` style source listings,
// with screenshots attached to some user turns. It grows until the prompt reaches --tokens.
//
//   CUDA_VISIBLE_DEVICES=-1 ninfer_qwen3_5_frontend_prepare_bench \
//       --artifact /model-data/models/qwen4_35b_a3b_q8_0_vision.ninfer \
//       --images <dir of .png> --tokens 112000 --reps 5
#include "models/qwen3_5/frontend/bundled_templates.h"
#include "models/qwen3_5/frontend/chat_template.h"
#include "models/qwen3_5/frontend/digest.h"
#include "models/qwen3_5/frontend/frontend.h"
#include "models/qwen3_5/frontend/ngram_sources.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "models/qwen3_5/frontend/test_access.h"
#include "models/qwen3_5/program/prefix_identity.h"
#include "models/qwen3_5/program/speculative/ngram_proposer.h"
#include "models/qwen4_exp/model.h"
#include "artifact/reader.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace qwen = ninfer::models::qwen3_5;
using Clock    = std::chrono::steady_clock;

struct Options {
    std::filesystem::path artifact = "/model-data/models/qwen4_35b_a3b_q8_0_vision.ninfer";
    std::filesystem::path images;
    std::filesystem::path sources = "src";
    std::uint32_t tokens          = 112'000;
    std::uint32_t max_context     = 1'048'576;
    int repetitions               = 5;
    bool ngram_index              = true;
};

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string_view a(argv[i]);
        const auto value = [&]() -> std::string {
            if (++i >= argc) throw std::invalid_argument(std::string(a) + " needs a value");
            return argv[i];
        };
        if (a == "--artifact") o.artifact = value();
        else if (a == "--images") o.images = value();
        else if (a == "--sources") o.sources = value();
        else if (a == "--tokens") o.tokens = static_cast<std::uint32_t>(std::stoul(value()));
        else if (a == "--max-context") o.max_context = static_cast<std::uint32_t>(std::stoul(value()));
        else if (a == "--reps") o.repetitions = std::stoi(value());
        else if (a == "--no-ngram-index") o.ngram_index = false;
        else throw std::invalid_argument("unknown option " + std::string(a));
    }
    return o;
}

std::vector<std::uint8_t> read_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

// Source files to list as tool results, `cat -n` style (the n-gram index de-numbers these).
std::vector<std::string> listings(const std::filesystem::path& root) {
    std::vector<std::filesystem::path> paths;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(root)) {
        if (entry.is_regular_file() &&
            (entry.path().extension() == ".cpp" || entry.path().extension() == ".h")) {
            paths.push_back(entry.path());
        }
    }
    std::sort(paths.begin(), paths.end());
    std::vector<std::string> out;
    for (const auto& path : paths) {
        std::ifstream in(path);
        std::ostringstream text;
        std::string line;
        int n = 0;
        while (std::getline(in, line) && n < 160) {
            text << std::string(6 - std::min<std::size_t>(6, std::to_string(n + 1).size()), ' ') << ++n
                 << '\t' << line << '\n';
        }
        if (n > 40) out.push_back(text.str());
    }
    return out;
}

std::string tool_json(const std::string& name, const std::string& description) {
    return R"({"type":"function","function":{"name":")" + name + R"(","description":")" + description +
           R"(","parameters":{"type":"object","properties":{"path":{"type":"string","description":"File or directory path"},"command":{"type":"string","description":"Command or pattern"},"offset":{"type":"integer"},"limit":{"type":"integer"}},"required":["path"]},"strict":false}})";
}

ninfer::MessagePart text_part(std::string text) {
    ninfer::MessagePart part;
    part.text = std::move(text);
    return part;
}

struct Conversation {
    std::vector<ninfer::ChatMessage> messages;
    ninfer::PromptOptions options;
};

// Rounds of user (sometimes with a screenshot) -> assistant (reasoning + tool call) -> tool result.
Conversation conversation(std::size_t rounds, const std::vector<std::string>& files,
                          const std::vector<std::vector<std::uint8_t>>& images) {
    Conversation c;
    for (const char* name : {"read", "bash", "edit", "write", "grep", "find", "ls", "web_fetch", "todo", "task"}) {
        c.options.tool_jsons.push_back(tool_json(name, std::string("The ") + name +
                                                           " tool. Use it to work with the user's project files."));
    }
    c.options.enable_thinking   = true;
    c.options.preserve_thinking = true;
    ninfer::ChatMessage system;
    system.role = ninfer::ChatRole::System;
    system.parts.push_back(text_part(std::string(6000, ' ') + "You are a coding agent working in a C++ repository."));
    c.messages.push_back(std::move(system));
    std::size_t image = 0;
    for (std::size_t r = 0; r < rounds; ++r) {
        if (r % 4 == 0) {
            ninfer::ChatMessage user;
            user.role = ninfer::ChatRole::User;
            user.parts.push_back(text_part("Next step " + std::to_string(r) + ": look at this and continue."));
            if (image < images.size()) {
                ninfer::MessagePart media;
                media.kind              = ninfer::MessagePartKind::Media;
                media.media.kind        = ninfer::MediaKind::Image;
                media.media.bytes       = images[image++];
                media.media.media_type  = "image/png";
                media.media.source_name = "screenshot.png";
                user.parts.push_back(std::move(media));
            }
            c.messages.push_back(std::move(user));
        }
        ninfer::ChatMessage assistant;
        assistant.role              = ninfer::ChatRole::Assistant;
        assistant.reasoning_content = "I should read the next file to see how it handles round " + std::to_string(r) + ".";
        assistant.tool_calls.push_back({.id = "call_" + std::to_string(r), .name = "read",
                                        .arguments_json = R"({"path":"src/file)" + std::to_string(r) + R"(.cpp"})"});
        c.messages.push_back(std::move(assistant));
        ninfer::ChatMessage tool;
        tool.role         = ninfer::ChatRole::Tool;
        tool.tool_call_id = "call_" + std::to_string(r);
        tool.parts.push_back(text_part(files[r % files.size()]));
        c.messages.push_back(std::move(tool));
    }
    return c;
}

double ms(Clock::duration d) { return std::chrono::duration<double, std::milli>(d).count(); }

} // namespace

int main(int argc, char** argv) {
    try {
        const Options o = parse(argc, argv);
        const ninfer::artifact::Reader reader(o.artifact);
        auto started    = Clock::now();
        const auto plan = ninfer::models::qwen4_exp::plan_load(reader, false, true);
        std::cout << "resources bound in " << ms(Clock::now() - started) << " ms\n";
        qwen::FrontendOptions fo;
        fo.architecture = ninfer::models::Architecture::Qwen4Exp;
        fo.max_context  = o.max_context;
        fo.ngram_index  = o.ngram_index;
        const qwen::Frontend frontend = qwen::make_frontend(plan.resources(), fo);

        std::vector<std::vector<std::uint8_t>> images;
        if (!o.images.empty()) {
            std::vector<std::filesystem::path> paths;
            for (const auto& e : std::filesystem::directory_iterator(o.images)) paths.push_back(e.path());
            std::sort(paths.begin(), paths.end());
            for (const auto& p : paths) images.push_back(read_file(p));
        }
        const auto files = listings(o.sources);
        if (files.empty())
            throw std::invalid_argument("--sources " + o.sources.string() +
                                        " has no source files to use as tool results");

        // Grow the conversation until it reaches the token target (counted without images' cost).
        std::size_t rounds = 8;
        std::uint32_t tokens = 0;
        for (;;) {
            Conversation c = conversation(rounds, files, images);
            tokens = frontend.count_tokens({.messages = std::move(c.messages), .options = c.options}, {});
            if (tokens >= o.tokens) break;
            rounds = std::max<std::size_t>(rounds + 1, rounds * o.tokens / std::max<std::uint32_t>(tokens, 1) * 98 / 100);
        }
        const Conversation base = conversation(rounds, files, images);
        std::size_t text_bytes = 0, media_bytes = 0;
        for (const auto& m : base.messages)
            for (const auto& p : m.parts) (p.kind == ninfer::MessagePartKind::Text ? text_bytes : media_bytes) +=
                p.kind == ninfer::MessagePartKind::Text ? p.text.size() : p.media.bytes.size();
        std::cout << base.messages.size() << " messages, " << tokens << " tokens, " << images.size()
                  << " images, " << text_bytes / 1024 << " KiB text, " << media_bytes / 1024 << " KiB media\n";

        for (int rep = 0; rep < o.repetitions; ++rep) {
            Conversation c = conversation(rounds, files, images); // copy cost is the server's parse, not prepare
            started        = Clock::now();
            const auto prompt = frontend.prepare({.messages = std::move(c.messages), .options = c.options}, {});
            const double total = ms(Clock::now() - started);
            const auto stats   = prompt.preparation_stats();
            const auto& data   = qwen::FrontendTestAccess::inspect(prompt);
            std::cout << "prepare " << total << " ms: tokenize " << stats.tokenize_seconds * 1e3 << " ms, media "
                      << stats.media_preprocess_seconds * 1e3 << " ms (hits " << stats.media_cache_hits << ", misses "
                      << stats.media_cache_misses << "), " << data.token_ids.size() << " tokens, "
                      << data.ngram_sources.size() << " n-gram sources\n";
        }

        // Pieces on their own.
        {
            const auto prompt = frontend.prepare(
                [&] { Conversation c = conversation(rounds, files, images); return ninfer::PromptInput{.messages = std::move(c.messages), .options = c.options}; }(), {});
            const auto& data = qwen::FrontendTestAccess::inspect(prompt);
            for (int rep = 0; rep < 3; ++rep) {
                started = Clock::now();
                ninfer::models::qwen3_5::detail::NgramRequestIndex index(
                    ninfer::models::qwen3_5::detail::ngram_index_capacity(o.max_context), {});
                const double alloc = ms(Clock::now() - started);
                index.index_prompt(data.token_ids, 0, data.ngram_sources);
                std::cout << "n-gram index: " << ms(Clock::now() - started) << " ms (" << alloc << " ms allocating, "
                          << index.bytes() / (1 << 20) << " MiB)\n";
            }
            for (int rep = 0; rep < 3; ++rep) {
                started = Clock::now();
                ninfer::models::qwen3_5::detail::ResidentPrefixIdentity identity;
                identity.assign(data);
                const double exact = ms(Clock::now() - started);
                ninfer::models::qwen3_5::detail::PrefixShortlistDigests digests;
                digests.assign(data);
                std::vector<ninfer::TokenId> ledger = data.token_ids;
                std::cout << "admission identity: " << ms(Clock::now() - started) << " ms (exact identity "
                          << exact << " ms, then digests and the ledger copy)\n";
            }
            {
                // The chat template alone, as the Frontend renders it (no media placeholders
                // expanded; images render as their placeholder).
                namespace fi        = qwen::frontend;
                const auto& res     = plan.resources();
                std::string source(res.chat_template_jinja);
                if (auto bundled = qwen::bundled_template_for_stock(source)) source = std::move(*bundled);
                const auto compiled = fi::CompiledChatTemplate::resolve(source);
                std::vector<fi::ChatMessage> fm;
                for (const auto& m : base.messages) {
                    fi::ChatMessage t;
                    t.role              = m.role;
                    t.reasoning_content = m.reasoning_content;
                    t.tool_call_id      = m.tool_call_id;
                    for (const auto& c : m.tool_calls) t.tool_calls.push_back({c.id, c.name, c.arguments_json});
                    for (const auto& p : m.parts) {
                        if (p.kind == ninfer::MessagePartKind::Text) t.parts.push_back(fi::ChatPart::text_part(p.text));
                        else t.parts.push_back(fi::ChatPart::image(fi::MediaData{.bytes = p.media.bytes, .media_type = "image/png", .source_name = "s.png"}));
                    }
                    fm.push_back(std::move(t));
                }
                fi::ChatRenderOptions ro{.enable_thinking = true, .preserve_thinking = true,
                                         .tool_jsons = base.options.tool_jsons};
                for (int rep = 0; rep < 3; ++rep) {
                    started            = Clock::now();
                    const auto rendered = compiled.render(fm, ro);
                    std::cout << "render chat template (" << rendered.text.size() / 1024 << " KiB): "
                              << ms(Clock::now() - started) << " ms\n";
                }
                std::size_t sources = 0;
                started = Clock::now();
                for (const auto& m : base.messages) {
                    if (m.role != ninfer::ChatRole::Tool) continue;
                    for (const auto& p : m.parts)
                        fi::for_each_ngram_numbered_source(p.text, [&](std::string&& text) {
                            sources += plan.resources().tokenizer->encode(text).size();
                            return true;
                        });
                }
                std::cout << "n-gram sources: de-number and tokenize " << sources << " tokens: "
                          << ms(Clock::now() - started) << " ms\n";
            }
            std::string all_text;
            for (const auto& m : base.messages)
                for (const auto& p : m.parts)
                    if (p.kind == ninfer::MessagePartKind::Text) all_text += p.text;
            const auto tokenizer = plan.resources().tokenizer;
            for (int rep = 0; rep < 3; ++rep) {
                started        = Clock::now();
                const auto ids = tokenizer->encode(all_text);
                std::cout << "tokenize message text (" << all_text.size() / 1024 << " KiB): "
                          << ms(Clock::now() - started) << " ms, " << ids.size() << " tokens\n";
            }
            for (int rep = 0; rep < 3 && !images.empty(); ++rep) {
                started = Clock::now();
                for (const auto& image : images) (void)qwen::frontend::sha256(std::span<const std::uint8_t>(image));
                std::cout << "sha256 of " << images.size() << " images (" << media_bytes / 1024
                          << " KiB): " << ms(Clock::now() - started) << " ms\n";
            }
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
