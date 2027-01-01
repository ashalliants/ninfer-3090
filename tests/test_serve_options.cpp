#include "artifact/fixture.h"
#include "product/speculative_options.h"
#include "ninfer/kv_format.h"
#include "serve/generation_service.h"
#include "serve/operational_log.h"
#include "serve/props.h"
#include "serve/serve_config_file.h"
#include "serve/serve_options.h"
#include "serve/serving_profile.h"
#include "serve/translate.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace ninfer::serve;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

ServeOptions parse(std::vector<std::string> arguments) {
    std::vector<char*> argv;
    argv.reserve(arguments.size());
    for (std::string& argument : arguments) { argv.push_back(argument.data()); }
    return parse_serve_options(static_cast<int>(argv.size()), argv.data());
}

// --config FILE through parse_serve_options. Each case returns its failures.
std::filesystem::path config_directory() {
    return std::filesystem::temp_directory_path() / "ninfer_serve_options_config_test";
}

std::string config_file(const std::string& name, const std::string& text) {
    const std::filesystem::path path = config_directory() / name;
    std::filesystem::create_directories(path.parent_path());
    std::ofstream(path, std::ios::binary) << text;
    return path.string();
}

// The message parse_serve_options throws for these arguments, or "" when it accepts them.
std::string refusal(std::vector<std::string> arguments) {
    try {
        (void)parse(std::move(arguments));
    } catch (const std::invalid_argument& error) { return error.what(); }
    return "";
}

int config_strings_numbers_bools_arrays() {
    const std::string path = config_file(
        "shapes.json", R"({"max-context": 16384, "kv-dtype": "int8", "top-p": 0.9, "vision": true,
                          "cors": false, "graft": ["a=a.safetensors", "b=b.safetensors"],
                          "allowed-host": ["gpubox.lan"], "relaxed-drafting": 0.25,
                          "spec": "mtp", "draft-tokens": 3})");
    const ServeOptions options = parse({"ninfer-serve", "model.ninfer", "--config", path});
    int failures = 0;
    failures += check(options.max_context == 16384 && options.kv_capacity.explicit_tokens == 16384,
                      "config: a number did not reach its option");
    failures += check(options.kv_cache == ninfer::KvCacheStorage::Int8Group64,
                      "config: a string did not reach its option");
    failures += check(options.sampling_overrides.top_p == 0.9f && options.relaxed_drafting == 0.25f,
                      "config: a decimal did not reach its option");
    failures += check(options.enable_vision && !options.enable_cors,
                      "config: true did not set a switch, or false did");
    failures += check(options.grafts.size() == 2 && options.grafts[0].name == "a" &&
                          options.grafts[1].name == "b" &&
                          options.allowed_hosts == std::vector<std::string>{"gpubox.lan"},
                      "config: an array did not repeat its flag");
    // Every option that collects its occurrences takes an array (the reader's list matches).
    const ServeOptions repeated = parse(
        {"ninfer-serve", "model.ninfer", "--config",
         config_file("repeated.json",
                     R"({"allowed-host": ["a.lan", "b.lan"], "context-store": "store",
                        "context-store-peer": ["peer-a", "peer-b"]})")});
    failures += check(repeated.allowed_hosts.size() == 2 &&
                          repeated.context_store_peers.size() == 2,
                      "config: a repeatable option kept only one array element");
    return failures;
}

int config_refuses_api_key() {
    const std::string path = config_file("secret.json", R"({"api-key": "sk-secret"})");
    const std::string message = refusal({"ninfer-serve", "model.ninfer", "--config", path});
    int failures = 0;
    failures += check(message.find(path) != std::string::npos &&
                          message.find("\"api-key\"") != std::string::npos &&
                          message.find("sk-secret") == std::string::npos,
                      "config: an api-key in the file was not refused naming file and key");
    // --admin-key: read, redacted, and refused when it would protect nothing.
    const ServeOptions admin =
        parse({"ninfer-serve", "model.ninfer", "--api-key", "sk-cli", "--admin-key", "sk-admin"});
    failures += check(admin.admin_key == "sk-admin", "--admin-key was not read");
    for (const auto* argv : {&admin.startup_argv, &admin.effective_argv}) {
        failures += check(std::find(argv->begin(), argv->end(), "sk-admin") == argv->end(),
                          "the admin key was not redacted from the logged arguments");
    }
    failures += check(!parse({"ninfer-serve", "model.ninfer"}).open_chat &&
                          parse({"ninfer-serve", "model.ninfer", "--open-chat"}).open_chat,
                      "--open-chat was not read, or is on without being asked for");
    // --history: off by default, its limit only with it.
    failures += check(parse({"ninfer-serve", "model.ninfer"}).history_path.empty(),
                      "history is on by default");
    const ServeOptions history =
        parse({"ninfer-serve", "model.ninfer", "--history", "h.db", "--history-max-mib", "64"});
    failures += check(history.history_path == "h.db" && history.history_max_bytes == 64ULL << 20,
                      "--history was not read");
    failures +=
        check(!refusal({"ninfer-serve", "model.ninfer", "--history-max-mib", "64"}).empty() &&
                  !refusal({"ninfer-serve", "model.ninfer", "--history", "h.db",
                            "--history-max-mib", "1"})
                       .empty(),
              "a --history setting that cannot work was accepted");
    failures += check(!refusal({"ninfer-serve", "model.ninfer", "--admin-key", ""}).empty() &&
                          !refusal({"ninfer-serve", "model.ninfer", "--api-key", "same",
                                    "--admin-key", "same"}).empty(),
                      "an empty admin key, or one equal to the API key, was accepted");
    // The key stays a command-line option beside a file, and stays redacted.
    const std::string port = config_file("port.json", R"({"port": 9000})");
    const ServeOptions keyed =
        parse({"ninfer-serve", "model.ninfer", "--config", port, "--api-key", "sk-cli"});
    failures += check(keyed.api_key == "sk-cli" && keyed.port == 9000,
                      "config: --api-key on the command line beside a file was lost");
    for (const auto* argv : {&keyed.startup_argv, &keyed.effective_argv}) {
        failures += check(std::find(argv->begin(), argv->end(), "sk-cli") == argv->end() &&
                              std::find(argv->begin(), argv->end(), "<redacted>") != argv->end(),
                          "config: the API key was not redacted from the logged arguments");
    }
    return failures;
}

int config_unknown_key_names_file() {
    int failures = 0;
    const std::string typo = config_file("typo.json", R"({"max-contxt": 4096})");
    failures += check(refusal({"ninfer-serve", "model.ninfer", "--config", typo}) ==
                          typo + ": unknown key \"max-contxt\"",
                      "config: an unknown key was not refused naming the file and key");
    // A key set to false adds no word, but is still checked.
    const std::string false_typo = config_file("false-typo.json", R"({"visoin": false})");
    failures += check(refusal({"ninfer-serve", "model.ninfer", "--config", false_typo}) ==
                          false_typo + ": unknown key \"visoin\"",
                      "config: an unknown key set to false was accepted");
    // The command line's own unknown flags keep their message.
    const std::string empty = config_file("empty.json", "{}");
    failures += check(refusal({"ninfer-serve", "model.ninfer", "--config", empty, "--max-contxt",
                               "1"}) == "unknown argument: --max-contxt",
                      "config: an unknown command-line flag was blamed on the file");
    // Values of the wrong kind name the file and the key.
    const auto refused = [&](const std::string& name, const std::string& text, const char* what) {
        const std::string path    = config_file(name, text);
        const std::string message = refusal({"ninfer-serve", "model.ninfer", "--config", path});
        const std::string key     = text.substr(2, text.find('"', 2) - 2);
        const std::string failure =
            std::string("config: ") + what + " was not refused naming the file and key: " + message;
        failures += check(message.rfind(path + ": \"" + key + "\"", 0) == 0, failure.c_str());
    };
    refused("switch-value.json", R"({"vision": "yes"})", "a value for a switch");
    refused("missing-value.json", R"({"port": true, "host": "0.0.0.0"})",
            "true for an option with a value");
    refused("false-value.json", R"({"max-context": false})", "false for an option with a value");
    refused("bad-value.json", R"({"port": "eighty"})", "an invalid value");
    // One file per command line, and none inside a file.
    failures += check(refusal({"ninfer-serve", "model.ninfer", "--config", typo, "--config",
                               typo}) == "--config may be given once",
                      "config: a second --config was accepted");
    failures += check(refusal({"ninfer-serve", "model.ninfer", "--config"}) ==
                          "--config needs a value",
                      "config: --config without a file was accepted");
    return failures;
}

int cli_overrides_file() {
    const std::string path = config_file(
        "override.json", R"({"max-context": 4096, "port": 9000, "graft": ["a=a.safetensors"]})");
    // The command line wins wherever it stands, before --config or after it.
    const ServeOptions options = parse({"ninfer-serve", "model.ninfer", "--max-context", "8192",
                                        "--config", path, "--graft", "b=b.safetensors"});
    int failures = 0;
    failures += check(options.max_context == 8192, "config: the file overrode the command line");
    failures += check(options.port == 9000, "config: the file did not override the default");
    failures += check(options.host == "127.0.0.1", "config: a default changed");
    failures += check(options.grafts.size() == 2 && options.grafts[0].name == "a" &&
                          options.grafts[1].name == "b",
                      "config: a repeatable option did not add the command line's to the file's");
    return failures;
}

int bool_without_negation_errors() {
    int failures = 0;
    const std::string cors = config_file("cors.json", R"({"cors": true})");
    failures += check(refusal({"ninfer-serve", "model.ninfer", "--config", cors, "--no-cors"}) ==
                          cors + ": \"cors\" is set and has no command-line override",
                      "config: a switch the command line cannot negate was not refused");
    const std::string thinking = config_file("no-thinking.json", R"({"no-thinking": true})");
    failures += check(refusal({"ninfer-serve", "model.ninfer", "--config", thinking,
                               "--thinking"}) ==
                          thinking + ": \"no-thinking\" is set and has no command-line override",
                      "config: a negation the command line cannot undo was not refused");
    // Without the file the same flag is an unknown argument.
    failures += check(refusal({"ninfer-serve", "model.ninfer", "--no-cors"}) ==
                          "unknown argument: --no-cors",
                      "config: --no-cors changed meaning without a file");
    // Where the negation exists, the command line resolves it.
    const std::string autoload = config_file("autoload.json", R"({"models-autoload": true})");
    failures += check(!parse({"ninfer-serve", "--models-dir", "models", "--config", autoload,
                              "--no-models-autoload"})
                           .models_autoload,
                      "config: the command line's negation did not win over the file");
    return failures;
}

int sources_recorded() {
    const std::string path =
        config_file("sources.json", R"({"max-context": 4096, "vision": true, "cors": false})");
    const ServeOptions options = parse({"ninfer-serve", "model.ninfer", "--config", path,
                                        "--max-context", "8192", "--port", "9000"});
    const std::map<std::string, std::string> expected{{"--config", "cli"},
                                                      {"--cors", "default"},
                                                      {"--max-context", "cli"},
                                                      {"--port", "cli"},
                                                      {"--vision", path}};
    int failures = 0;
    failures += check(options.setting_sources == expected,
                      "config: the setting sources are not the file's, the command line's and the "
                      "defaults'");
    failures += check(options.effective_argv ==
                          std::vector<std::string>{"ninfer-serve", "model.ninfer", "--max-context",
                                                   "4096", "--vision", "--max-context", "8192",
                                                   "--port", "9000"},
                      "config: the effective arguments are not the file's words then the command "
                      "line's");
    failures += check(parse({"ninfer-serve", "model.ninfer"}).setting_sources.empty(),
                      "config: a source was recorded for an option nobody set");
    const std::optional<OperationalRecord> line = render_setting_sources(options.setting_sources);
    failures += check(line && line->message == "settings | command line: --config, --max-context, "
                                               "--port | " +
                                                   path + ": --vision",
                      "config: the startup line does not name each setting's source");
    failures += check(!render_setting_sources({{"--cors", "default"}}),
                      "config: a startup line was rendered with nothing set");
    return failures;
}

// A path in the file is read as the same word on the command line would be: against the working
// directory, not the file's own directory.
int config_relative_paths_follow_cwd() {
    const std::string path =
        config_file("profiles/relative.json", R"({"chat-template": "templates/chat.jinja"})");
    return check(parse({"ninfer-serve", "model.ninfer", "--config", path}).chat_template_path ==
                     std::filesystem::path("templates/chat.jinja"),
                 "config: a relative path was not kept as written");
}

// Router mode: the file is expanded before the per-model arguments are split off.
int config_router_model_arguments() {
    const std::string path =
        config_file("router.json", R"({"models-dir": "models", "max-context": 4096})");
    const ServeOptions options =
        parse({"ninfer-serve", "--config", path, "--max-concurrency", "2"});
    return check(options.router() && options.models_dir == std::filesystem::path("models") &&
                     options.model_arguments == std::vector<std::string>{"--max-context", "4096",
                                                                         "--max-concurrency", "2"},
                 "config: router mode did not pass the file's options on to each model");
}

// --no-X leaves out a setting the tuned settings or a file would turn on; it is not an option of its own.
int dropped_settings() {
    const std::string file = config_file("drop.json", R"({"vision": true, "min-p": 0.1, "max-context": 4096})");
    const ServeOptions options =
        parse({"ninfer-serve", "model.ninfer", "--config", file, "--no-vision", "--no-min-p"});
    int failures = 0;
    failures += check(!options.enable_vision && options.max_context == 4096 &&
                          options.setting_sources.count("--min-p") == 0,
                      "--no-X did not undo the file's option");
    failures += check(!parse({"ninfer-serve", "model.ninfer", "--no-vision"}).enable_vision,
                      "--no-vision was refused with nothing to drop");
    failures += check(refusal({"ninfer-serve", "model.ninfer", "--vision", "--no-vision"}).find("cannot be combined") !=
                          std::string::npos,
                      "--vision and --no-vision were accepted together");
    // Both of these are options of their own, so the later one wins.
    const auto cublas = [](const std::vector<std::string>& words) {
        std::vector<std::string> all{"ninfer-serve", "model.ninfer"};
        all.insert(all.end(), words.begin(), words.end());
        return make_engine_options(parse(all)).prefill_cublas;
    };
    const auto off = cublas({"--no-prefill-cublas"});
    const auto on  = cublas({"--prefill-cublas"});
    failures += check(on != off && cublas({"--prefill-cublas", "--no-prefill-cublas"}) == off &&
                          cublas({"--no-prefill-cublas", "--prefill-cublas"}) == on,
                      "--no-prefill-cublas: the later option did not win");
    return failures;
}

// A file holding a model with measured settings: its directory is all --profile reads.
struct TunedArtifact : ninfer::test::artifact_fixture::Fixture {
    explicit TunedArtifact(const char* model_type) {
        root["components"]["text"]["config"] = {{"model_type", model_type}};
        root["components"]["mtp"]            = {{"config", {{"model_type", "unused"}}}, {"target", "text"}};
        write(true);
    }
};

int tuned_profile() {
    const TunedArtifact model("qwen3_5_moe_text");
    const std::string path = model.entry.string();
    int failures           = 0;
    // On by default; an option about the server rather than the engine leaves them on.
    const ServeOptions automatic = parse({"ninfer-serve", path, "--port", "9000"});
    failures += check(automatic.prefill_chunk == 4096 && automatic.speculative.draft_tokens == 3 && automatic.enable_vision &&
                          automatic.port == 9000 && !automatic.tuned_settings.empty() && automatic.profile_notice.empty(),
                      "profile: the tuned settings are not the default");
    failures += check(automatic.setting_sources.at("--spec") == kTunedSettingsSource &&
                          automatic.setting_sources.at("--port") == "cli",
                      "profile: the settings' source is not recorded");
    // A command line that shapes the engine means what it says, and the log says why.
    const ServeOptions written = parse({"ninfer-serve", path, "--max-concurrency", "4"});
    failures += check(written.tuned_settings.empty() && !written.enable_vision && written.max_concurrency == 4 &&
                          written.profile_notice.find("--max-concurrency") != std::string::npos,
                      "profile: a written-out command line gained settings");
    const std::string shaped = config_file("shaped.json", R"({"max-context": 4096})");
    failures += check(parse({"ninfer-serve", path, "--config", shaped}).tuned_settings.empty(),
                      "profile: a written-out file gained settings");
    // Asked for, they fill in around the user's options, whichever source those come from.
    const ServeOptions asked = parse({"ninfer-serve", path, "--profile", "tuned", "--config", shaped, "--no-vision",
                                      "--draft-tokens", "2"});
    failures += check(asked.max_context == 4096 && asked.speculative.draft_tokens == 2 && !asked.enable_vision &&
                          asked.prefill_chunk == 4096,
                      "profile: a tuned setting beat one the user gave");
    failures += check(parse({"ninfer-serve", path, "--profile", "none"}).tuned_settings.empty(), "profile: none added settings");

    // Each setting can be left out without the rest being refused. A backend needs its draft count.
    for (const char* type : {"qwen3_5_moe_text", "muse_glimmer_text", "nemochonk_text"}) {
        const TunedArtifact each(type);
        const std::string file = each.entry.string();
        std::istringstream settings(parse({"ninfer-serve", file, "--profile", "tuned"}).tuned_settings);
        for (std::string word; settings >> word;) {
            if (word.rfind("--", 0) != 0 || word == "--draft-tokens") { continue; }
            const std::string drop = "--no-" + word.substr(2);
            try {
                (void)parse({"ninfer-serve", file, "--profile", "tuned", drop});
            } catch (const std::exception& error) {
                failures += check(false, (std::string(type) + " " + drop + ": " + error.what()).c_str());
            }
        }
    }
    // A flag with an optional value: the words after it still count, and its value is printed.
    const ServeOptions relaxed = parse({"ninfer-serve", path, "--profile", "tuned", "--relaxed-drafting", "0.25", "--no-vision"});
    failures += check(!relaxed.enable_vision && relaxed.relaxed_drafting == 0.25F &&
                          settings_json(relaxed).find("\"relaxed-drafting\": 0.25") != std::string::npos,
                      "profile: --relaxed-drafting lost its value or the options after it");

    // What --print-settings writes serves the same thing when it is read back.
    const std::string printed = config_file("printed.json", settings_json(asked));
    const ServeOptions again  = parse({"ninfer-serve", path, "--config", printed});
    failures += check(settings_json(again) == settings_json(asked) && again.tuned_settings.empty(),
                      "profile: the printed settings do not read back as the same settings");
    failures += check(settings_json(parse({"ninfer-serve", path, "--api-key", "secret"})).find("secret") == std::string::npos,
                      "profile: the API key was printed");

    const TunedArtifact other("inkling2_text");
    failures += check(parse({"ninfer-serve", other.entry.string()}).tuned_settings.empty(),
                      "profile: a model without measured settings gained some");
    failures += check(refusal({"ninfer-serve", other.entry.string(), "--profile", "tuned"}).find("without measured settings") !=
                          std::string::npos,
                      "profile: tuned was accepted for a model without measured settings");
    failures += check(refusal({"ninfer-serve", path, "--profile", "fast"}) == "--profile takes auto, tuned or none",
                      "profile: an unknown profile was accepted");
    return failures;
}

// --prefer: a setting shared by several models applies where the model can use it.
int preferences() {
    int failures = 0;
    const std::vector<std::string> shared{"--profile", "tuned", "--prefer", "spec=mtp", "--prefer", "draft-tokens=2",
                                          "--prefer", "model-suspend", "--prefer", "sleep-idle-seconds=60"};
    const auto serve = [&](const std::string& file, std::vector<std::string> more = {}) {
        std::vector<std::string> words{"ninfer-serve", file};
        words.insert(words.end(), shared.begin(), shared.end());
        words.insert(words.end(), more.begin(), more.end());
        return parse(words);
    };
    const TunedArtifact moe("qwen3_5_moe_text");
    const std::string path  = moe.entry.string();
    const ServeOptions used = serve(path);
    failures += check(used.speculative.backend == ninfer::SpeculativeBackend::Mtp && used.speculative.draft_tokens == 2 &&
                          used.suspend.enabled && used.sleep_idle_seconds == 60 && used.unused_preferences.empty(),
                      "prefer: a setting the model can use was not applied");
    // This Glimmer file has no MTP drafter; a preference for one leaves the model's own settings.
    TunedArtifact glimmer("muse_glimmer_text");
    glimmer.root["components"].erase("mtp");
    glimmer.root["components"]["dflash2"] = {{"config", {{"model_type", "unused"}}}, {"target", "text"}};
    glimmer.write(true);
    const ServeOptions other = serve(glimmer.entry.string());
    failures += check(other.speculative.backend == ninfer::SpeculativeBackend::DFlash2 && other.speculative.draft_tokens == 15 &&
                          other.unused_preferences.size() == 2 &&
                          other.unused_preferences[0] == "left out spec=mtp: this model file has no mtp drafter",
                      "prefer: a missing drafter did not leave the tuned one");
    // An option given outright wins, in a file too, and a file can hold preferences.
    failures += check(serve(path, {"--spec", "none"}).speculative.backend == ninfer::SpeculativeBackend::None,
                      "prefer: it beat an option given outright");
    const std::string file = config_file("prefer.json", R"({"prefer": ["draft-tokens=1", "model-suspend"], "spec": "mtp"})");
    const ServeOptions from_file = parse({"ninfer-serve", path, "--config", file});
    failures += check(from_file.suspend.enabled && from_file.speculative.draft_tokens == 1, "prefer: a file's preferences were lost");
    failures += check(from_file.setting_sources.at("--model-suspend") == file && used.setting_sources.at("--model-suspend") == "cli",
                      "prefer: the source of a preference is wrong");
    // One that depends on another setting is left out without it, instead of failing the start.
    const auto alone = [](const std::string& artifact, const std::string& preference) {
        return parse({"ninfer-serve", artifact, "--profile", "tuned", "--prefer", preference});
    };
    const ServeOptions sleep = alone(path, "sleep-idle-seconds=60");
    failures += check(sleep.sleep_idle_seconds == 0 && sleep.unused_preferences.size() == 1, "prefer: idle sleep without suspend");
    const TunedArtifact nemochonk("nemochonk_text");
    const ServeOptions count = alone(nemochonk.entry.string(), "draft-tokens=2");
    failures += check(count.speculative.draft_tokens == 0 && count.max_concurrency == 4 && count.unused_preferences.size() == 1,
                      "prefer: a draft count with nothing to draft with");
    // Under the default profile too: a preference leaves the tuned settings on.
    const ServeOptions automatic = parse({"ninfer-serve", path, "--prefer", "draft-tokens=2", "--prefer", "model-suspend"});
    failures += check(automatic.speculative.draft_tokens == 2 && automatic.suspend.enabled && automatic.prefill_chunk == 4096 &&
                          automatic.unused_preferences.empty() && automatic.profile_notice.empty(),
                      "prefer: it turned the tuned settings off");
    const ServeOptions no_count = parse({"ninfer-serve", path, "--profile", "none", "--prefer", "spec=mtp"});
    failures += check(no_count.speculative.backend == ninfer::SpeculativeBackend::None && no_count.unused_preferences.size() == 1,
                      "prefer: a drafter without a draft count");
    failures += check(alone(path, "draft-tokens=2").speculative.draft_tokens == 2, "prefer: a draft count for the tuned drafter was lost");
    failures += check(settings_json(used).find("prefer") == std::string::npos &&
                          settings_json(used).find("\"model-suspend\": true") != std::string::npos,
                      "prefer: the printed settings are not the ones in force");
    // No mix of them stops a model from starting, whatever it holds and whichever profile is on.
    const std::vector<std::string> every{"spec=mtp", "spec=dflash2", "spec=none", "draft-tokens=2", "model-suspend", "sleep-idle-seconds=60"};
    for (const char* type : {"qwen3_5_moe_text", "muse_glimmer_text", "nemochonk_text", "inkling2_text"}) {
        const TunedArtifact each(type);
        for (const char* profile : {"auto", "tuned", "none"}) {
            if (std::string_view(profile) == "tuned" && std::string_view(type) == "inkling2_text") { continue; } // refused by itself
            for (unsigned mix = 0; mix < 1U << every.size(); ++mix) {
                std::vector<std::string> words{"ninfer-serve", each.entry.string(), "--profile", profile};
                for (std::size_t i = 0; i < every.size(); ++i) {
                    if ((mix >> i & 1U) != 0) { words.insert(words.end(), {"--prefer", every[i]}); }
                }
                const std::string refused = refusal(words);
                if (!refused.empty()) {
                    std::string what = std::string("prefer: ") + type;
                    for (std::size_t i = 2; i < words.size(); ++i) { what += " " + words[i]; }
                    failures += check(false, (what + ": " + refused).c_str());
                }
            }
        }
    }
    // A router leaves the choice to each model.
    const std::vector<std::string> passed = parse({"ninfer-serve", "--models-dir", "models", "--prefer", "spec=mtp"}).model_arguments;
    failures += check(passed == std::vector<std::string>{"--prefer", "spec=mtp"}, "prefer: a router did not pass it on");
    for (const char* wrong : {"vision", "spec", "spec=", "model-suspend=on"}) {
        failures += check(refusal({"ninfer-serve", path, "--prefer", wrong}).find("--prefer") != std::string::npos,
                          "prefer: a malformed preference was accepted");
    }
    return failures;
}

// The launchers' fixed profiles (scripts/profiles/, shipped in both release archives): every file there but launcher-flags.txt
// is a JSON profile with at least one option, and every key in it is a serve option this parser
// takes, so a typo or a renamed flag fails here instead of at a user's first start.
int shipped_profiles_parse() {
    const std::filesystem::path directory =
        std::filesystem::path(NINFER_SOURCE_DIR) / "scripts" / "profiles";
    int failures = 0;
    int profiles = 0;
    if (std::filesystem::is_directory(directory)) {
        for (const auto& entry : std::filesystem::directory_iterator(directory)) {
            const std::string name = entry.path().filename().string();
            if (name == "launcher-flags.txt") { continue; } // the launchers' list of settings, not a profile
            if (!entry.is_regular_file() || entry.path().extension() != ".json") {
                std::cerr << "shipped profiles: " << name << " is not a .json file\n";
                ++failures;
                continue;
            }
            ++profiles;
            try {
                if (read_serve_config(entry.path()).words.empty()) {
                    std::cerr << "shipped profiles: " << name << " sets no option\n";
                    ++failures;
                }
                // A profile need not choose the speculation backend: the launcher does. The
                // Flash-Next profile sets MTP options, which are only valid once it has said
                // --spec mtp, so supply that here.
                std::vector<std::string> arguments{"ninfer-serve", "model.ninfer", "--config",
                                                   entry.path().string()};
                const auto& words = read_serve_config(entry.path()).words;
                const bool sets_spec = std::find(words.begin(), words.end(), "--spec") != words.end();
                const bool sets_mtp  = std::any_of(words.begin(), words.end(), [](const std::string& word) {
                    return word.rfind("--mtp-", 0) == 0;
                });
                if (!sets_spec && sets_mtp) {
                    arguments.insert(arguments.end(), {"--spec", "mtp", "--draft-tokens", "3"});
                }
                (void)parse(arguments);
            } catch (const std::invalid_argument& error) {
                std::cerr << "shipped profiles: " << error.what() << '\n';
                ++failures;
            }
        }
    }
    failures += check(profiles > 0, "shipped profiles: scripts/profiles/ holds no profile");
    return failures;
}

} // namespace

int main() {
    int failures = 0;

    const ServeOptions defaults = parse({"ninfer-serve", "model.ninfer"});
    failures += check(defaults.allow_prefix_reuse, "prefix reuse is not enabled by default");
    failures +=
        check(!defaults.preserve_thinking, "thinking history is unexpectedly preserved by default");
    failures += check(!defaults.tolerant_tool_calls, "tolerant tool calls are on by default");
    failures += check(defaults.progress_anchor_tokens == 0, "progress anchors are on by default");
    failures += check(!defaults.numeric_tripwire && !make_engine_options(defaults).numeric_tripwire.enabled,
                      "the numeric tripwire is on by default");
    {
        const ServeOptions tripwire = parse({"ninfer-serve", "model.ninfer", "--numeric-tripwire"});
        const ninfer::EngineOptions engine = make_engine_options(tripwire);
        failures += check(engine.numeric_tripwire.enabled && engine.numeric_tripwire.abs_limit == 65504.0F,
                          "--numeric-tripwire did not reach the Engine with the FP16 maximum limit");
        const ServeOptions limited =
            parse({"ninfer-serve", "model.ninfer", "--numeric-tripwire-limit", "inf"});
        failures += check(make_engine_options(limited).numeric_tripwire.enabled &&
                              std::isinf(make_engine_options(limited).numeric_tripwire.abs_limit),
                          "--numeric-tripwire-limit inf did not reach the Engine");
        bool rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--numeric-tripwire-limit", "0"});
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "a zero tripwire limit was accepted");
    }
    failures += check(parse({"ninfer-serve", "model.ninfer", "--progress-anchor-tokens", "16384"})
                              .progress_anchor_tokens == 16384,
                      "--progress-anchor-tokens did not reach serving options");
    for (const auto& bad : {std::vector<std::string>{"--progress-anchor-tokens", "1000"},
                            std::vector<std::string>{"--progress-anchor-tokens", "4096",
                                                     "--no-prefix-reuse"},
                            std::vector<std::string>{"--progress-anchors-shared"}}) {
        std::vector<std::string> args{"ninfer-serve", "model.ninfer"};
        args.insert(args.end(), bad.begin(), bad.end());
        bool rejected = false;
        try {
            (void)parse(args);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "an unusable --progress-anchor-tokens was accepted");
    }
    failures += check(!defaults.admission_fit_check, "the admission fit check is on by default");
    failures += check(parse({"ninfer-serve", "model.ninfer", "--admission-fit-check"})
                          .admission_fit_check,
                      "--admission-fit-check did not reach serving options");
    failures += check(!defaults.admission_affinity, "the cache-affinity overtake is on by default");
    failures += check(parse({"ninfer-serve", "model.ninfer", "--admission-affinity"})
                          .admission_affinity,
                      "--admission-affinity did not reach serving options");
    failures += check(!defaults.progress_anchors_shared, "shared progress anchors are on by default");
    failures += check(parse({"ninfer-serve", "model.ninfer", "--progress-anchor-tokens", "4096",
                             "--progress-anchors-shared"})
                          .progress_anchors_shared,
                      "--progress-anchors-shared did not reach serving options");
    failures += check(!defaults.enable_vision, "Vision is not disabled by default");
    failures += check(defaults.request_log_jsonl.empty(),
                      "request JSONL logging is not disabled by default");
    failures += check(defaults.context_cost_presets.empty(),
                      "external context-cost presets are unexpectedly configured by default");
    failures += check(defaults.log_stats_interval_ms == 5000,
                      "periodic throughput interval default mismatch");
    failures += check(defaults.media_cache_bytes == ninfer::kDefaultMediaCacheBytes &&
                          defaults.media_live_bytes == ninfer::kDefaultMediaLiveBytes &&
                          defaults.media_preprocess_threads == 0,
                      "media preparation resource defaults mismatch");
    failures += check(defaults.kv_capacity.mode == ninfer::KvCapacityMode::Explicit &&
                          defaults.kv_capacity.explicit_tokens == defaults.max_context,
                      "default KV capacity does not follow max context");
    failures += check(!defaults.context_cache.host_capacity_bytes.has_value(),
                      "default Host context capacity was resolved before Engine startup");
    failures += check(defaults.speculative.backend == ninfer::SpeculativeBackend::None,
                      "speculative decoding is not disabled by default");
    failures += check(defaults.response_store_max_records == kDefaultResponseStoreRecords &&
                          defaults.response_store_max_bytes == kDefaultResponseStoreBytes,
                      "Responses store defaults mismatch");
    failures += check(!defaults.model_id_override.has_value(),
                      "model id override is unexpectedly configured by default");
    failures += check(!defaults.default_thinking_budget,
                      "thinking budget is unexpectedly limited by default");
    failures += check(
        !defaults.sampling_overrides.temperature && !defaults.sampling_overrides.top_p &&
            !defaults.sampling_overrides.top_k && !defaults.sampling_overrides.presence_penalty &&
            !defaults.sampling_overrides.frequency_penalty,
        "server defaults unexpectedly override registered model sampling");
    failures += check(resolve_public_model_id(defaults, "artifact-model") == "artifact-model",
                      "artifact model id was not selected by default");

    // Qwen3.8-Flash-Next options: defaults leave every path and headroom to the Engine; each flag
    // reaches EngineOptions::flash_next.
    failures += check(defaults.flash_next.ngram_volume_path.empty() &&
                          defaults.flash_next.expert_state_path.empty() &&
                          defaults.flash_next.save_expert_state && !defaults.flash_next.vram_headroom_bytes &&
                          !defaults.flash_next.expert_cache_bytes &&
                          defaults.flash_next.ram_headroom_bytes == (2ULL << 30) &&
                          defaults.flash_next.ngram_keepalive_ms == 40 && !defaults.flash_next.shared_expert_stream,
                      "Flash-Next defaults mismatch");
    const ServeOptions flash = parse({"ninfer-serve", "model.ninfer", "--ngram-volume", "K:/v.ngram",
                                      "--expert-state", "K:/s.state", "--vram-headroom-mib", "300",
                                      "--ram-headroom-mib", "4096", "--expert-cache-mib", "1024"});
    failures += check(flash.flash_next.ngram_volume_path == "K:/v.ngram" &&
                          flash.flash_next.expert_state_path == "K:/s.state" &&
                          flash.flash_next.vram_headroom_bytes == (300ULL << 20) &&
                          flash.flash_next.ram_headroom_bytes == (4096ULL << 20) &&
                          flash.flash_next.expert_cache_bytes == (1024ULL << 20),
                      "Flash-Next flags were not parsed");
    failures += check(make_engine_options(flash).flash_next.expert_cache_bytes == (1024ULL << 20),
                      "Flash-Next options do not reach the Engine");
    failures += check(defaults.flash_next.default_expert_state_path.empty(),
                      "--default-expert-state holds a path before the flag is given");
    failures += check(make_engine_options(parse({"ninfer-serve", "model.ninfer", "--default-expert-state", "K:/d.default"}))
                              .flash_next.default_expert_state_path == "K:/d.default",
                      "--default-expert-state does not reach the Engine");
    {
        bool empty_rejected = false;
        try { (void)parse({"ninfer-serve", "model.ninfer", "--default-expert-state", ""}); }
        catch (const std::invalid_argument&) { empty_rejected = true; }
        failures += check(empty_rejected, "--default-expert-state accepted an empty path");
    }
    failures += check(!parse({"ninfer-serve", "model.ninfer", "--no-expert-state"}).flash_next.save_expert_state,
                      "--no-expert-state did not turn the saved state off");
    failures += check(make_engine_options(parse({"ninfer-serve", "model.ninfer", "--shared-expert-stream"}))
                          .flash_next.shared_expert_stream,
                      "--shared-expert-stream does not reach the Engine");
    failures += check(!defaults.flash_next.gdn_head_map, "the GDN head map is on by default");
    failures += check(make_engine_options(parse({"ninfer-serve", "model.ninfer", "--gdn-head-map"})).flash_next.gdn_head_map,
                      "--gdn-head-map does not reach the Engine");
    failures += check(!defaults.flash_next.moe_precast_input, "the MoE precast input is on by default");
    failures += check(make_engine_options(parse({"ninfer-serve", "model.ninfer", "--moe-precast-input"}))
                          .flash_next.moe_precast_input,
                      "--moe-precast-input does not reach the Engine");
    failures += check(!defaults.flash_next.moe_gate_up_registers, "the register gate/up kernel is on by default");
    {
        const ninfer::EngineOptions both = make_engine_options(
            parse({"ninfer-serve", "model.ninfer", "--moe-precast-input", "--moe-gate-up-registers"}));
        failures += check(both.flash_next.moe_gate_up_registers && both.flash_next.moe_precast_input,
                          "--moe-gate-up-registers does not reach the Engine");
        bool refused = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--moe-gate-up-registers"});
        } catch (const std::invalid_argument& error) {
            refused = std::string(error.what()).find("--moe-gate-up-registers") != std::string::npos &&
                      std::string(error.what()).find("--moe-precast-input") != std::string::npos;
        }
        failures += check(refused, "--moe-gate-up-registers without --moe-precast-input was not refused naming both flags");
    }
    failures += check(!defaults.flash_next.moe_fused_route, "the one-launch MoE route and dispatch is on by default");
    failures += check(make_engine_options(parse({"ninfer-serve", "model.ninfer", "--moe-fused-route"}))
                          .flash_next.moe_fused_route,
                      "--moe-fused-route does not reach the Engine");
    failures += check(!defaults.flash_next.cpu_verify_misses && defaults.flash_next.cpu_verify_workers == 6,
                      "the CPU leg for verification misses is on by default, or its team is not 6 threads");
    {
        const ninfer::EngineOptions on = make_engine_options(parse({"ninfer-serve", "model.ninfer", "--spec", "mtp",
                                                                    "--draft-tokens", "3", "--cpu-verify-misses",
                                                                    "--cpu-verify-workers", "12"}));
        failures += check(on.flash_next.cpu_verify_misses && on.flash_next.cpu_verify_workers == 12,
                          "--cpu-verify-misses --cpu-verify-workers 12 does not reach the Engine");
        const auto refused = [](std::vector<std::string> args, std::vector<std::string> names) {
            try {
                (void)parse(std::move(args));
            } catch (const std::invalid_argument& error) {
                for (const auto& name : names) {
                    if (std::string(error.what()).find(name) == std::string::npos) { return false; }
                }
                return true;
            }
            return false;
        };
        failures += check(refused({"ninfer-serve", "model.ninfer", "--cpu-verify-misses"},
                                  {"--cpu-verify-misses", "--spec mtp"}),
                          "--cpu-verify-misses without --spec mtp was not refused naming both flags");
        failures += check(refused({"ninfer-serve", "model.ninfer", "--spec", "mtp", "--draft-tokens", "3",
                                   "--cpu-verify-workers", "8"},
                                  {"--cpu-verify-workers", "--cpu-verify-misses", "--prefill-cpu-share"}),
                          "--cpu-verify-workers without --cpu-verify-misses or --prefill-cpu-share was not refused "
                          "naming the flags");
        for (const char* bad : {"0", "65"}) {
            failures += check(refused({"ninfer-serve", "model.ninfer", "--spec", "mtp", "--draft-tokens", "3",
                                       "--cpu-verify-misses", "--cpu-verify-workers", bad},
                                      {"--cpu-verify-workers"}),
                              (std::string("--cpu-verify-workers ") + bad + " was not refused").c_str());
        }
    }
    {
        // --prefill-cpu-share F: off by default (0 / 1); a decimal of at most two places is kept as the
        // reduced fraction; needs no MTP, and --cpu-verify-workers then sizes its team.
        failures += check(defaults.flash_next.prefill_cpu_share.num == 0 && defaults.flash_next.prefill_cpu_share.den == 1,
                          "the prefill CPU share is on by default");
        const auto share = [](const char* value) {
            return make_engine_options(parse({"ninfer-serve", "model.ninfer", "--prefill-cpu-share", value}))
                .flash_next.prefill_cpu_share;
        };
        const struct {
            const char* text;
            std::uint32_t num, den;
        } kept[] = {{"0.6", 3, 5}, {"0.60", 3, 5}, {".6", 3, 5}, {"0.55", 11, 20}, {"0.5", 1, 2},
                    {"1", 1, 1},   {"1.00", 1, 1}, {"0", 0, 1},  {"0.01", 1, 100}, {"0.25", 1, 4}};
        for (const auto& k : kept) {
            const auto got = share(k.text);
            failures += check(got.num == k.num && got.den == k.den,
                              (std::string("--prefill-cpu-share ") + k.text + " is not kept as " +
                               std::to_string(k.num) + " / " + std::to_string(k.den))
                                  .c_str());
        }
        for (const char* bad : {"0.125", "1.01", "2", "-0.5", "0.6.1", ".", "", "abc", "0,6", "1e-1"}) {
            bool refused = false;
            try {
                (void)parse({"ninfer-serve", "model.ninfer", "--prefill-cpu-share", bad});
            } catch (const std::invalid_argument& error) {
                refused = std::string(error.what()).find("--prefill-cpu-share") != std::string::npos;
            }
            failures += check(refused, (std::string("--prefill-cpu-share '") + bad + "' was not refused").c_str());
        }
        const ninfer::EngineOptions workers = make_engine_options(
            parse({"ninfer-serve", "model.ninfer", "--prefill-cpu-share", "0.6", "--cpu-verify-workers", "16"}));
        failures += check(workers.flash_next.prefill_cpu_share.num == 3 && workers.flash_next.cpu_verify_workers == 16 &&
                              !workers.flash_next.cpu_verify_misses,
                          "--prefill-cpu-share 0.6 --cpu-verify-workers 16 does not reach the Engine without MTP");
        failures += check(serve_usage_text("ninfer-serve").find("--prefill-cpu-share") != std::string::npos,
                          "the usage text does not list --prefill-cpu-share");
    }
    failures += check(!defaults.flash_next.hc_int8, "the int8 hyper-connection copies are on by default");
    failures += check(make_engine_options(parse({"ninfer-serve", "model.ninfer", "--hc-int8"})).flash_next.hc_int8,
                      "--hc-int8 does not reach the Engine");
    failures += check(make_engine_options(parse({"ninfer-serve", "model.ninfer", "--spec", "mtp", "--draft-tokens", "3",
                                                 "--max-concurrency", "2", "--hc-int8"}))
                          .flash_next.hc_int8,
                      "--hc-int8 with MTP and two lanes does not reach the Engine");
    failures += check(serve_usage_text("ninfer-serve").find("--hc-int8") != std::string::npos,
                      "the usage text does not name --hc-int8");
    failures += check(!defaults.flash_next.hc_fused_read, "the fused hyper-connection read is on by default");
    {
        const ninfer::EngineOptions both =
            make_engine_options(parse({"ninfer-serve", "model.ninfer", "--hc-int8", "--hc-fused-read"}));
        failures += check(both.flash_next.hc_fused_read && both.flash_next.hc_int8,
                          "--hc-fused-read does not reach the Engine");
        failures += check(make_engine_options(parse({"ninfer-serve", "model.ninfer", "--spec", "mtp", "--draft-tokens",
                                                     "3", "--max-concurrency", "2", "--hc-int8", "--hc-fused-read"}))
                              .flash_next.hc_fused_read,
                          "--hc-fused-read with MTP and two lanes does not reach the Engine");
        bool refused = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--hc-fused-read"});
        } catch (const std::invalid_argument& error) {
            refused = std::string(error.what()).find("--hc-fused-read") != std::string::npos &&
                      std::string(error.what()).find("--hc-int8") != std::string::npos;
        }
        failures += check(refused, "--hc-fused-read without --hc-int8 was not refused naming both flags");
        failures += check(serve_usage_text("ninfer-serve").find("--hc-fused-read") != std::string::npos,
                          "the usage text does not name --hc-fused-read");
    }
    {
        failures += check(!defaults.flash_next.no_hc_int8, "--no-hc-int8 is on by default");
        failures += check(make_engine_options(parse({"ninfer-serve", "model.ninfer", "--no-hc-int8"})).flash_next.no_hc_int8,
                          "--no-hc-int8 does not reach the Engine");
        for (const char* other : {"--hc-int8", "--hc-fused-read"}) {
            bool refused = false;
            try {
                (void)parse({"ninfer-serve", "model.ninfer", "--no-hc-int8", other});
            } catch (const std::invalid_argument& error) {
                refused = std::string(error.what()).find("--no-hc-int8") != std::string::npos;
            }
            failures += check(refused, (std::string("--no-hc-int8 beside ") + other + " was not refused").c_str());
        }
        failures += check(serve_usage_text("ninfer-serve").find("--no-hc-int8") != std::string::npos,
                          "the usage text does not name --no-hc-int8");
    }
    failures += check(!defaults.flash_next.ngram_flag_wait, "the in-graph n-gram flag wait is on by default");
    failures += check(make_engine_options(parse({"ninfer-serve", "model.ninfer", "--ngram-flag-wait"}))
                          .flash_next.ngram_flag_wait,
                      "--ngram-flag-wait does not reach the Engine");
    failures += check(make_engine_options(parse({"ninfer-serve", "model.ninfer", "--spec", "mtp", "--draft-tokens", "3",
                                                 "--max-concurrency", "2", "--ngram-flag-wait"}))
                          .flash_next.ngram_flag_wait,
                      "--ngram-flag-wait with MTP and two lanes does not reach the Engine");
    failures += check(serve_usage_text("ninfer-serve").find("--ngram-flag-wait") != std::string::npos,
                      "the usage text does not name --ngram-flag-wait");
    failures += check(!defaults.flash_next.ggml_decode_mma, "the GGML int8 tensor-core decode route is on by default");
    failures += check(make_engine_options(parse({"ninfer-serve", "model.ninfer", "--ggml-decode-mma"}))
                          .flash_next.ggml_decode_mma,
                      "--ggml-decode-mma does not reach the Engine");
    failures += check(make_engine_options(parse({"ninfer-serve", "model.ninfer", "--spec", "mtp", "--draft-tokens", "3",
                                                 "--max-concurrency", "2", "--partial-ram-residency",
                                                 "--ggml-decode-mma"}))
                          .flash_next.ggml_decode_mma,
                      "--ggml-decode-mma with MTP, two lanes and partial RAM residency does not reach the Engine");
    failures += check(serve_usage_text("ninfer-serve").find("--ggml-decode-mma") != std::string::npos,
                      "the usage text does not name --ggml-decode-mma");
    failures += check(!defaults.flash_next.partial_ram_residency, "partial RAM residency is on by default");
    failures += check(make_engine_options(parse({"ninfer-serve", "model.ninfer", "--partial-ram-residency"}))
                          .flash_next.partial_ram_residency,
                      "--partial-ram-residency does not reach the Engine");
    failures += check(serve_usage_text("ninfer-serve").find("--partial-ram-residency") != std::string::npos,
                      "the usage text does not name --partial-ram-residency");
    failures += check(defaults.flash_next.resident_resume, "resident resume is off by default");
    failures += check(!make_engine_options(parse({"ninfer-serve", "model.ninfer", "--no-resident-resume"}))
                           .flash_next.resident_resume,
                      "--no-resident-resume does not reach the Engine");
    failures += check(serve_usage_text("ninfer-serve").find("--no-resident-resume") != std::string::npos,
                      "the usage text does not name --no-resident-resume");
    failures += check(!defaults.flash_next.gdn_async_commit, "the GDN commit on a side stream is on by default");
    failures += check(make_engine_options(parse({"ninfer-serve", "model.ninfer", "--spec", "mtp", "--draft-tokens", "3",
                                                 "--gdn-async-commit"}))
                          .flash_next.gdn_async_commit,
                      "--gdn-async-commit does not reach the Engine");
    for (const auto& spec : {std::vector<std::string>{}, std::vector<std::string>{"--spec", "dflash"}}) {
        std::vector<std::string> args{"ninfer-serve", "model.ninfer", "--gdn-async-commit"};
        args.insert(args.end(), spec.begin(), spec.end());
        bool named = false;
        try {
            (void)parse(std::move(args));
        } catch (const std::invalid_argument& error) {
            const std::string what = error.what();
            named = what.find("--gdn-async-commit") != std::string::npos &&
                    what.find("--spec mtp") != std::string::npos;
        }
        failures += check(named, "--gdn-async-commit without --spec mtp was not refused naming both flags");
    }
    failures += check(!defaults.flash_next.mtp_constrained.has_value(),
                      "MTP for constrained requests is not left to the --spec default");
    failures += check(make_engine_options(parse({"ninfer-serve", "model.ninfer", "--spec", "mtp", "--draft-tokens", "3",
                                                 "--no-mtp-constrained"}))
                              .flash_next.mtp_constrained == std::optional<bool>{false},
                      "--no-mtp-constrained does not reach the Engine");
    failures += check(!make_engine_options(parse({"ninfer-serve", "model.ninfer", "--no-mtp-constrained"}))
                           .flash_next.mtp_constrained.value_or(true),
                      "--no-mtp-constrained without --spec mtp was refused or lost");
    failures += check(make_engine_options(parse({"ninfer-serve", "model.ninfer", "--spec", "mtp", "--draft-tokens", "3",
                                                 "--mtp-constrained"}))
                          .flash_next.mtp_constrained.value_or(false),
                      "--mtp-constrained does not reach the Engine");
    for (const auto& spec : {std::vector<std::string>{}, std::vector<std::string>{"--spec", "dflash"}}) {
        std::vector<std::string> args{"ninfer-serve", "model.ninfer", "--mtp-constrained"};
        args.insert(args.end(), spec.begin(), spec.end());
        bool refused = false;
        try {
            (void)parse(args);
        } catch (const std::invalid_argument& error) {
            refused = std::string(error.what()).find("--mtp-constrained") != std::string::npos &&
                      std::string(error.what()).find("--spec mtp") != std::string::npos;
        }
        failures += check(refused, "--mtp-constrained without --spec mtp was not refused naming both flags");
    }
    failures += check(!defaults.flash_next.mtp_joint_acceptance, "the joint-acceptance draft length is on by default");
    failures += check(make_engine_options(parse({"ninfer-serve", "model.ninfer", "--spec", "mtp", "--draft-tokens", "7",
                                                 "--mtp-joint-acceptance"}))
                          .flash_next.mtp_joint_acceptance,
                      "--mtp-joint-acceptance does not reach the Engine");
    for (const auto& spec : {std::vector<std::string>{}, std::vector<std::string>{"--spec", "dflash"}}) {
        std::vector<std::string> args{"ninfer-serve", "model.ninfer", "--mtp-joint-acceptance"};
        args.insert(args.end(), spec.begin(), spec.end());
        bool refused = false;
        try {
            (void)parse(args);
        } catch (const std::invalid_argument& error) {
            refused = std::string(error.what()).find("--mtp-joint-acceptance") != std::string::npos &&
                      std::string(error.what()).find("--spec mtp") != std::string::npos;
        }
        failures += check(refused, "--mtp-joint-acceptance without --spec mtp was not refused naming both flags");
    }
    failures += check(!defaults.flash_next.mtp_rows_verify, "batched rows verification is off by default");
    failures += check(make_engine_options(parse({"ninfer-serve", "model.ninfer", "--spec", "mtp", "--draft-tokens", "7",
                                                 "--mtp-joint-acceptance", "--mtp-rows-verify"}))
                          .flash_next.mtp_rows_verify,
                      "--mtp-rows-verify does not reach the Engine");
    for (const auto& spec : {std::vector<std::string>{"--spec", "mtp", "--draft-tokens", "7"},
                             std::vector<std::string>{"--spec", "dflash"}}) {
        std::vector<std::string> args{"ninfer-serve", "model.ninfer", "--mtp-rows-verify"};
        args.insert(args.end(), spec.begin(), spec.end());
        bool refused = false;
        try {
            (void)parse(args);
        } catch (const std::invalid_argument& error) {
            refused = std::string(error.what()).find("--mtp-rows-verify") != std::string::npos &&
                      std::string(error.what()).find("--mtp-joint-acceptance") != std::string::npos;
        }
        failures += check(refused, "--mtp-rows-verify without --mtp-joint-acceptance was not refused naming both flags");
    }
    failures += check(!defaults.flash_next.ngram_prefetch, "the n-gram prefetch is on by default");
    failures += check(make_engine_options(parse({"ninfer-serve", "model.ninfer", "--spec", "mtp", "--draft-tokens", "3",
                                                 "--ngram-prefetch"}))
                          .flash_next.ngram_prefetch,
                      "--ngram-prefetch does not reach the Engine");
    for (const auto& spec : {std::vector<std::string>{}, std::vector<std::string>{"--spec", "dflash"}}) {
        std::vector<std::string> args{"ninfer-serve", "model.ninfer", "--ngram-prefetch"};
        args.insert(args.end(), spec.begin(), spec.end());
        bool refused = false;
        try {
            (void)parse(args);
        } catch (const std::invalid_argument& error) {
            refused = std::string(error.what()).find("--ngram-prefetch") != std::string::npos &&
                      std::string(error.what()).find("--spec mtp") != std::string::npos;
        }
        failures += check(refused, "--ngram-prefetch without --spec mtp was not refused naming both flags");
    }
    failures += check(defaults.flash_next.hot_embedding_rows == 0, "hot embedding rows are on by default");
    failures += check(make_engine_options(parse({"ninfer-serve", "model.ninfer", "--hot-embedding-rows", "8192"}))
                              .flash_next.hot_embedding_rows == 8192,
                      "--hot-embedding-rows does not reach the Engine");
    failures += check(parse({"ninfer-serve", "model.ninfer", "--hot-embedding-rows", "0"})
                              .flash_next.hot_embedding_rows == 0,
                      "--hot-embedding-rows 0 did not keep the whole table in VRAM");
    {
        bool negative_rejected = false;
        try { (void)parse({"ninfer-serve", "model.ninfer", "--hot-embedding-rows", "-1"}); }
        catch (const std::invalid_argument&) { negative_rejected = true; }
        failures += check(negative_rejected, "--hot-embedding-rows accepted a negative count");
    }
    failures += check(parse({"ninfer-serve", "model.ninfer", "--ngram-keepalive-ms", "25"})
                              .flash_next.ngram_keepalive_ms == 25,
                      "--ngram-keepalive-ms was not parsed");
    failures += check(parse({"ninfer-serve", "model.ninfer", "--ngram-keepalive-ms", "0"})
                              .flash_next.ngram_keepalive_ms == 0,
                      "--ngram-keepalive-ms 0 did not turn the keep-alive off");
    {
        // Flags typed with their own default value are still recorded as set.
        const auto same = make_engine_options(parse({"ninfer-serve", "model.ninfer", "--ngram-keepalive-ms", "40",
                                                     "--ram-headroom-mib", "2048", "--spec", "mtp", "--draft-tokens", "3", "--cpu-verify-misses",
                                                     "--cpu-verify-workers", "6"}))
                              .flash_next;
        failures += check(same.ngram_keepalive_ms_set && same.ram_headroom_bytes_set && same.cpu_verify_workers_set,
                          "default-valued Flash-Next flags were not recorded as set");
        const auto none = make_engine_options(parse({"ninfer-serve", "model.ninfer"})).flash_next;
        failures += check(!none.ngram_keepalive_ms_set && !none.ram_headroom_bytes_set && !none.cpu_verify_workers_set,
                          "omitted Flash-Next flags were recorded as set");
    }
    failures += check(make_engine_options(parse({"ninfer-serve", "model.ninfer", "--ngram-keepalive-ms", "25"}))
                              .flash_next.ngram_keepalive_ms == 25,
                      "--ngram-keepalive-ms does not reach the Engine");
    {
        bool negative_rejected = false, huge_rejected = false;
        try { (void)parse({"ninfer-serve", "model.ninfer", "--ngram-keepalive-ms", "-1"}); }
        catch (const std::invalid_argument&) { negative_rejected = true; }
        try { (void)parse({"ninfer-serve", "model.ninfer", "--ngram-keepalive-ms", "60001"}); }
        catch (const std::invalid_argument&) { huge_rejected = true; }
        failures += check(negative_rejected && huge_rejected, "--ngram-keepalive-ms accepted a value outside [0, 60000]");
    }

    // Without --default-max-tokens an omitted request limit is derived per request as the prompt's
    // remaining context, bounded above by --max-context; the flag replaces it with a fixed cap.
    const ServeOptions long_context =
        parse({"ninfer-serve", "model.ninfer", "--max-context", "262144"});
    const RequestLimits derived = request_limits(long_context);
    failures += check(!derived.default_max_tokens && derived.max_context == 262144,
                      "omitted --default-max-tokens did not select the derived lane budget");
    GenerationRequest omitted;
    apply_default_output_limit(omitted, derived);
    failures += check(omitted.derive_output_budget && omitted.max_tokens == 262144,
                      "an omitted limit was not marked for derivation under the context bound");
    const ServeOptions capped = parse(
        {"ninfer-serve", "model.ninfer", "--max-context", "262144", "--default-max-tokens", "4096"});
    GenerationRequest fixed;
    apply_default_output_limit(fixed, request_limits(capped));
    failures += check(!fixed.derive_output_budget && fixed.max_tokens == 4096,
                      "explicit --default-max-tokens was not the default output limit");
    bool zero_default_output_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--default-max-tokens", "0"});
    } catch (const std::invalid_argument&) { zero_default_output_rejected = true; }
    failures += check(zero_default_output_rejected, "--default-max-tokens 0 was accepted");

    // --max-output-tokens bounds every request's budget, stated or derived, and is off by default.
    failures += check(!defaults.max_output_tokens &&
                          bounded_output_budget(200000, defaults.max_output_tokens) == 200000,
                      "an output bound applied without --max-output-tokens");
    const ServeOptions bounded =
        parse({"ninfer-serve", "model.ninfer", "--max-output-tokens", "16384"});
    failures += check(bounded_output_budget(200000, bounded.max_output_tokens) == 16384 &&
                          bounded_output_budget(500, bounded.max_output_tokens) == 500,
                      "--max-output-tokens did not bound large budgets only");
    bool zero_output_bound_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--max-output-tokens", "0"});
    } catch (const std::invalid_argument&) { zero_output_bound_rejected = true; }
    failures += check(zero_output_bound_rejected, "--max-output-tokens 0 was accepted");

    failures += check(!defaults.default_reasoning_effort,
                      "a reasoning effort is unexpectedly configured by default");
    failures += check(parse({"ninfer-serve", "model.ninfer", "--reasoning-effort", "high"})
                              .default_reasoning_effort == RequestedReasoningEffort::High,
                      "--reasoning-effort high was not parsed");
    for (const char* rejected : {"none", "extreme"}) {
        bool effort_rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--reasoning-effort", rejected});
        } catch (const std::invalid_argument&) { effort_rejected = true; }
        const std::string message = std::string("--reasoning-effort ") + rejected + " was accepted";
        failures += check(effort_rejected, message.c_str());
    }

    const ServeOptions fp8 = parse({"ninfer-serve", "model.ninfer", "--kv-dtype", "fp8"});
    failures += check(fp8.kv_cache == ninfer::KvCacheStorage::Fp8E4M3Row256,
                      "--kv-dtype fp8 did not select row-scaled E4M3 KV");
    const ServeOptions nvfp4 = parse({"ninfer-serve", "model.ninfer", "--kv-dtype", "nvfp4"});
    failures += check(nvfp4.kv_cache == ninfer::KvCacheStorage::Nvfp4Group16,
                      "--kv-dtype nvfp4 did not select group-16 NVFP4 KV");
    const ServeOptions k8v4 = parse({"ninfer-serve", "model.ninfer", "--kv-dtype", "k8v4"});
    failures += check(k8v4.kv_cache == ninfer::KvCacheStorage::Fp8KeyNvfp4Value,
                      "--kv-dtype k8v4 did not select asymmetric K8V4 KV");
    const ServeOptions k8i4 = parse({"ninfer-serve", "model.ninfer", "--kv-dtype", "k8i4"});
    failures += check(k8i4.kv_cache == ninfer::KvCacheStorage::Int8KeyInt4Value,
                      "--kv-dtype k8i4 did not select asymmetric K8I4 KV");
    {
        // A per-layer INT8-family spec: runs FORMATxCOUNT in layer order, canonicalised by
        // format_kv_layer_spec, with the MTP cache at int8; a uniform spec is the plain format.
        using ninfer::KvCacheStorage;
        const ServeOptions mixed = parse({"ninfer-serve", "model.ninfer", "--kv-dtype", "rk4v4x8,int8x4,int8x4"});
        std::vector<KvCacheStorage> expected(8, KvCacheStorage::RotatedLloyd4KeyInt4Value);
        expected.insert(expected.end(), 8, KvCacheStorage::Int8Group64);
        failures += check(mixed.kv_cache == KvCacheStorage::Int8Group64 && mixed.kv_layers == expected &&
                              mixed.kv_cache_explicit && make_engine_options(mixed).kv_layers == expected &&
                              ninfer::format_kv_layer_spec(mixed.kv_layers) == "rk4v4x8,int8x8",
                          "--kv-dtype rk4v4x8,int8x4,int8x4 did not select the per-layer cache");
        const ServeOptions uniform = parse({"ninfer-serve", "model.ninfer", "--kv-dtype", "rk8v4x16"});
        failures += check(uniform.kv_cache == KvCacheStorage::RotatedInt8KeyInt4ValueGroup64 && uniform.kv_layers.empty(),
                          "--kv-dtype rk8v4x16 is not plain rk8v4");
        const ServeOptions last = parse({"ninfer-serve", "model.ninfer", "--kv-dtype", "rk4v4x8,int8x8", "--kv-dtype", "rk8v4"});
        failures += check(last.kv_cache == KvCacheStorage::RotatedInt8KeyInt4ValueGroup64 && last.kv_layers.empty(),
                          "a later plain --kv-dtype did not replace a per-layer spec");
        for (const char* bad : {"fp8x16", "int8x0", "int8x", "x4", "int8x4,", "int8x4,,rk4v4x4", "int8x4y", "int8x2000",
                                "nvfp4x8,int8x8", "rk4v4x8;int8x8",
                                "int8x18446744073709551632"}) {
            failures += check(refusal({"ninfer-serve", "model.ninfer", "--kv-dtype", bad}).find("per-layer --kv-dtype") !=
                                  std::string::npos,
                              "a malformed per-layer --kv-dtype was accepted");
        }
    }
    const std::string kv_help = serve_usage_text("ninfer-serve");
    failures += check(kv_help.find("nvfp4") != std::string::npos &&
                          kv_help.find("k8v4") != std::string::npos,
                      "serve help omits a production KV storage mode");

    // Every one of these parses without error whether or not the service carries it to the Engine,
    // so the mapping from parsed options to Engine options is what has to be checked.
    const ninfer::EngineOptions default_engine = make_engine_options(defaults);
    failures += check(default_engine.prefill_cublas == ninfer::kPrefillCublasDefault &&
                          default_engine.prefill_cublas_projections,
                      "the cuBLAS prefill route does not start at the build's default in serving");
    const ninfer::EngineOptions route_off =
        make_engine_options(parse({"ninfer-serve", "model.ninfer", "--no-prefill-cublas"}));
    failures += check(!route_off.prefill_cublas,
                      "--no-prefill-cublas did not reach the Engine options");
    const ServeOptions route =
        parse({"ninfer-serve", "model.ninfer", "--spec", "mtp", "--draft-tokens", "3",
               "--prefill-cublas", "--no-prefill-cublas-projections"});
    const ninfer::EngineOptions route_engine = make_engine_options(route);
    failures += check(route_engine.speculative.backend == ninfer::SpeculativeBackend::Mtp &&
                          route_engine.speculative.draft_tokens == 3,
                      "--spec and --draft-tokens did not reach the Engine options");
    failures += check(route_engine.prefill_cublas && !route_engine.prefill_cublas_projections,
                      "the cuBLAS prefill controls did not reach the Engine options");
    for (const char* flag :
         {"--prefill-cublas", "--no-prefill-cublas", "--no-prefill-cublas-projections"}) {
        failures += check(kv_help.find(flag) != std::string::npos,
                          "serve help omits an accepted prefill control");
    }
    // --dense-q8 head|all reaches the Engine options (Inkling-2's opt-in 8-bit dense re-encoding).
    failures += check(make_engine_options(parse({"ninfer-serve", "model.ninfer", "--dense-q8", "head"})).dense_q8 == ninfer::DenseQ8::Head &&
                          make_engine_options(parse({"ninfer-serve", "model.ninfer", "--dense-q8", "all"})).dense_q8 == ninfer::DenseQ8::All &&
                          make_engine_options(parse({"ninfer-serve", "model.ninfer"})).dense_q8 == ninfer::DenseQ8::Off,
                      "--dense-q8 did not reach the Engine options");
    // --speed fast (Inkling-2, lossy) sets what the command line left: DSpark, 7 drafts, the greedy keep fraction,
    // prompt lookup and the 8-bit dense head; --speed exact (the default) sets none of them.
    {
        const ninfer::EngineOptions fast = make_engine_options(parse({"ninfer-serve", "model.ninfer", "--speed", "fast"}));
        failures += check(fast.speculative.backend == ninfer::SpeculativeBackend::DSpark && fast.speculative.draft_tokens == 7 &&
                              fast.speculative.dspark_greedy_keep == 0.1F && fast.speculative.dspark_lookup_match == 3 &&
                              fast.dense_q8 == ninfer::DenseQ8::Head,
                          "--speed fast did not set its preset");
        const ninfer::EngineOptions own =
            make_engine_options(parse({"ninfer-serve", "model.ninfer", "--speed", "fast", "--draft-tokens", "3", "--dense-q8", "all"}));
        failures += check(own.speculative.draft_tokens == 3 && own.dense_q8 == ninfer::DenseQ8::All,
                          "--speed fast overrode an explicit --draft-tokens or --dense-q8");
        for (const auto& args : {std::vector<std::string>{"ninfer-serve", "model.ninfer"},
                                 std::vector<std::string>{"ninfer-serve", "model.ninfer", "--speed", "exact", "--spec", "dspark"}}) {
            const ninfer::EngineOptions exact = make_engine_options(parse(args));
            failures += check(exact.speculative.dspark_greedy_keep == 0.0F && exact.speculative.dspark_lookup_match == 0 &&
                                  exact.dense_q8 == ninfer::DenseQ8::Off,
                              "--speed exact changed the output settings");
        }
        for (const auto& args : {std::vector<std::string>{"ninfer-serve", "model.ninfer", "--speed", "quick"},
                                 std::vector<std::string>{"ninfer-serve", "model.ninfer", "--speed", "fast", "--spec", "mtp"},
                                 std::vector<std::string>{"ninfer-serve", "model.ninfer", "--speed", "fast", "--max-concurrency", "2"}}) {
            bool refused = false;
            try {
                (void)parse(args);
            } catch (const std::invalid_argument&) {
                refused = true;
            }
            failures += check(refused, "an invalid --speed was accepted");
        }
        failures += check(kv_help.find("--speed exact|fast") != std::string::npos, "serve help omits --speed");
    }
    // --max-concurrency takes up to 16 (Inkling-2, and Qwen3.5-family models whose rounds above eight requests
    // draft nothing; startup refuses the rest), not 0 or 17.
    failures += check(parse({"ninfer-serve", "model.ninfer", "--max-concurrency", "16"}).max_concurrency == 16,
                      "--max-concurrency 16 was refused");
    // Whether it was given decides if a model's own default (NemoChonk: 4 lanes) applies.
    failures += check(parse({"ninfer-serve", "model.ninfer", "--max-concurrency", "1"}).max_concurrency_given,
                      "--max-concurrency 1 was not recorded as given");
    failures += check(!parse({"ninfer-serve", "model.ninfer"}).max_concurrency_given,
                      "--max-concurrency was recorded as given when it was not");
    // Without --spec a model's own default (NemoChonk's MTP drafts) may apply; --spec none is speculation refused, and
    // --speed fast does not override it.
    {
        const auto none = parse({"ninfer-serve", "model.ninfer", "--spec", "none"});
        failures += check(none.spec_given && none.speculative.backend == ninfer::SpeculativeBackend::None &&
                              make_engine_options(none).speculative.backend == ninfer::SpeculativeBackend::None,
                          "--spec none did not mean no speculation");
        failures += check(!parse({"ninfer-serve", "model.ninfer"}).spec_given, "--spec was recorded as given when it was not");
        const auto one = make_engine_options(parse({"ninfer-serve", "model.ninfer", "--max-concurrency", "1"})).speculative;
        failures += check(one.backend == ninfer::SpeculativeBackend::None && !one.backend_by_default, "an unreadable artifact drafts by default");
        for (const auto& args : {std::vector<std::string>{"ninfer-serve", "model.ninfer", "--spec", "none", "--draft-tokens", "2"},
                                 std::vector<std::string>{"ninfer-serve", "model.ninfer", "--spec", "none", "--speed", "fast"}}) {
            bool refused = false;
            try {
                (void)parse(args);
            } catch (const std::invalid_argument&) { refused = true; }
            failures += check(refused, "--spec none was accepted with an option that drafts");
        }
    }
    for (const char* n : {"0", "17"}) {
        bool refused = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--max-concurrency", n});
        } catch (const std::invalid_argument&) { refused = true; }
        failures += check(refused, (std::string("--max-concurrency ") + n + " was accepted").c_str());
    }
    // --mxfp8-experts auto|on|off reaches the Engine options (Inkling-2's exact MXFP8 experts); auto by default.
    failures += check(make_engine_options(parse({"ninfer-serve", "model.ninfer", "--mxfp8-experts", "on"})).experts_mxfp8 == ninfer::ExpertsMxfp8::On &&
                          make_engine_options(parse({"ninfer-serve", "model.ninfer", "--mxfp8-experts", "off"})).experts_mxfp8 == ninfer::ExpertsMxfp8::Off &&
                          make_engine_options(parse({"ninfer-serve", "model.ninfer", "--mxfp8-experts", "auto"})).experts_mxfp8 == ninfer::ExpertsMxfp8::Auto &&
                          make_engine_options(parse({"ninfer-serve", "model.ninfer"})).experts_mxfp8 == ninfer::ExpertsMxfp8::Auto,
                      "--mxfp8-experts did not reach the Engine options");
    {
        bool refused = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--mxfp8-experts", "yes"});
        } catch (const std::invalid_argument&) { refused = true; }
        failures += check(refused, "--mxfp8-experts accepted an unknown form");
    }
    // --no-split-attention reaches the Engine options (Inkling-2's single-block attention, the earlier bits).
    failures += check(!make_engine_options(parse({"ninfer-serve", "model.ninfer", "--no-split-attention"})).split_attention &&
                          make_engine_options(parse({"ninfer-serve", "model.ninfer"})).split_attention,
                      "--no-split-attention did not reach the Engine options");
    // --kv-dtype fp16|fp32 are Inkling-2's KV rings: kv_rings, the KV cache storage left at its default.
    {
        using ninfer::KvRings;
        const auto fp16 = make_engine_options(parse({"ninfer-serve", "model.ninfer", "--kv-dtype", "fp16"}));
        const auto fp32 = make_engine_options(parse({"ninfer-serve", "model.ninfer", "--kv-dtype", "fp32"}));
        failures += check(fp16.kv_rings == KvRings::FP16 && fp16.kv_cache == ninfer::KvCacheStorage::BFloat16 &&
                              fp32.kv_rings == KvRings::FP32 && fp32.kv_cache == ninfer::KvCacheStorage::BFloat16 &&
                              make_engine_options(parse({"ninfer-serve", "model.ninfer"})).kv_rings == KvRings::Default &&
                              make_engine_options(parse({"ninfer-serve", "model.ninfer", "--kv-dtype", "int8"})).kv_rings == KvRings::Default,
                          "--kv-dtype fp16|fp32 did not reach the Engine options");
        // The last --kv-dtype wins, and an explicit bf16 is marked as such (Inkling-2 refuses it).
        const auto bf16      = make_engine_options(parse({"ninfer-serve", "model.ninfer", "--kv-dtype", "bf16"}));
        const auto to_int8   = make_engine_options(parse({"ninfer-serve", "model.ninfer", "--kv-dtype", "fp32", "--kv-dtype", "int8"}));
        const auto to_fp16   = make_engine_options(parse({"ninfer-serve", "model.ninfer", "--kv-dtype", "int8", "--kv-dtype", "fp16"}));
        failures += check(bf16.kv_cache_explicit && bf16.kv_rings == KvRings::Default && !fp16.kv_cache_explicit &&
                              !make_engine_options(parse({"ninfer-serve", "model.ninfer"})).kv_cache_explicit &&
                              to_int8.kv_rings == KvRings::Default && to_int8.kv_cache == ninfer::KvCacheStorage::Int8Group64 && to_int8.kv_cache_explicit &&
                              to_fp16.kv_rings == KvRings::FP16 && to_fp16.kv_cache == ninfer::KvCacheStorage::BFloat16 && !to_fp16.kv_cache_explicit,
                          "--kv-dtype: the last form does not win, or an explicit bf16 is not marked");
    }
    // --prefill-math tc|fp32 is Inkling-2's prefill arithmetic; --prefill-chunk marks the chunk as given.
    {
        using ninfer::PrefillMath;
        failures += check(make_engine_options(parse({"ninfer-serve", "model.ninfer", "--prefill-math", "fp32"})).prefill_math == PrefillMath::FP32 &&
                              make_engine_options(parse({"ninfer-serve", "model.ninfer", "--prefill-math", "tc"})).prefill_math ==
                                  PrefillMath::TensorCores &&
                              make_engine_options(parse({"ninfer-serve", "model.ninfer"})).prefill_math == PrefillMath::Default,
                          "--prefill-math did not reach the Engine options");
        failures += check(!make_engine_options(parse({"ninfer-serve", "model.ninfer", "--prefill-chunk", "512"})).prefill_chunk_auto &&
                              make_engine_options(parse({"ninfer-serve", "model.ninfer"})).prefill_chunk_auto,
                          "the auto chunk is on only when --prefill-chunk is omitted");
        bool refused = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--prefill-math", "fp16"});
        } catch (const std::exception&) { refused = true; }
        failures += check(refused, "--prefill-math accepted an unknown form");
    }
    // --spec dspark drafts the build's default per round (7 on sm_70, else 3) unless --draft-tokens says otherwise (1..7).
    const ninfer::EngineOptions dspark = make_engine_options(parse({"ninfer-serve", "model.ninfer", "--spec", "dspark"}));
    failures += check(dspark.speculative.backend == ninfer::SpeculativeBackend::DSpark &&
                          dspark.speculative.draft_tokens == ninfer::product::kDSparkDefaultDraftTokens,
                      "--spec dspark does not take the default draft count");
    const ninfer::EngineOptions dspark2 =
        make_engine_options(parse({"ninfer-serve", "model.ninfer", "--spec", "dspark", "--draft-tokens", "2"}));
    failures += check(dspark2.speculative.draft_tokens == 2, "--spec dspark --draft-tokens 2 did not reach the Engine options");
    // --spec dspark: drafts under 0.5 cut and adaptive widths by default; --draft-min-p 0 and --dspark-adaptive off
    // restore a fixed width of every draft; both need --spec dspark.
    failures += check(dspark.speculative.draft_min_p == 0.5F && dspark.speculative.dspark_adaptive,
                      "--spec dspark does not default to --draft-min-p 0.5 and adaptive widths");
    {
        const ninfer::EngineOptions fixed = make_engine_options(
            parse({"ninfer-serve", "model.ninfer", "--spec", "dspark", "--draft-min-p", "0", "--dspark-adaptive", "off"}));
        failures += check(fixed.speculative.draft_min_p == 0.0F && !fixed.speculative.dspark_adaptive,
                          "--draft-min-p 0 --dspark-adaptive off did not reach the Engine options");
        const auto refused = [&](std::vector<std::string> args) {
            try {
                (void)make_engine_options(parse(std::move(args)));
            } catch (const std::invalid_argument&) { return true; }
            return false;
        };
        failures += check(refused({"ninfer-serve", "model.ninfer", "--draft-min-p", "0.3"}) &&
                              refused({"ninfer-serve", "model.ninfer", "--dspark-adaptive", "on"}) &&
                              refused({"ninfer-serve", "model.ninfer", "--draft-min-p", "0"}) &&
                              refused({"ninfer-serve", "model.ninfer", "--dspark-adaptive", "off"}) &&
                              refused({"ninfer-serve", "model.ninfer", "--spec", "dspark", "--draft-min-p", "1"}) &&
                              refused({"ninfer-serve", "model.ninfer", "--spec", "dspark", "--dspark-adaptive", "yes"}),
                          "--draft-min-p and --dspark-adaptive accepted without --spec dspark or out of range");
    }
    // --dspark-window auto|N: auto by default, 0 for the whole context.
    {
        const auto window = [&](std::vector<std::string> args) { return make_engine_options(parse(std::move(args))).speculative.dspark_window; };
        failures += check(window({"ninfer-serve", "model.ninfer", "--spec", "dspark"}) == ninfer::SpeculativeOptions::kDSparkWindowAuto &&
                              window({"ninfer-serve", "model.ninfer", "--spec", "dspark", "--dspark-window", "auto"}) ==
                                  ninfer::SpeculativeOptions::kDSparkWindowAuto &&
                              window({"ninfer-serve", "model.ninfer", "--spec", "dspark", "--dspark-window", "0"}) == 0 &&
                              window({"ninfer-serve", "model.ninfer", "--spec", "dspark", "--dspark-window", "32768"}) == 32768,
                          "--dspark-window did not reach the Engine options");
        bool refused = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--dspark-window", "-1"});
        } catch (const std::exception&) { refused = true; }
        failures += check(refused, "--dspark-window accepted a negative window");
        // Given without --spec dspark (auto included) it is refused, not stored and ignored.
        for (const char* form : {"0", "auto"}) {
            bool alone = false;
            try {
                (void)parse({"ninfer-serve", "model.ninfer", "--dspark-window", form});
            } catch (const std::invalid_argument&) { alone = true; }
            failures += check(alone, (std::string("--dspark-window ") + form + " without --spec dspark was accepted").c_str());
        }
        failures += check(make_engine_options(parse({"ninfer-serve", "model.ninfer", "--spec", "dspark", "--dspark-window", "auto"}))
                                  .speculative.dspark_window_explicit &&
                              !make_engine_options(parse({"ninfer-serve", "model.ninfer", "--spec", "dspark"})).speculative.dspark_window_explicit,
                          "--dspark-window's presence did not reach the Engine options");
    }
    // N-gram copy drafting: 0 or 15 beside DFlash2 at one lane, carried into the Engine options.
    const ServeOptions ngram =
        parse({"ninfer-serve", "model.ninfer", "--spec", "dflash2", "--draft-tokens", "7",
               "--ngram-draft-tokens", "15", "--ngram-min-match", "16"});
    const ninfer::EngineOptions ngram_engine = make_engine_options(ngram);
    failures += check(ngram_engine.speculative.ngram_draft_tokens == 15 &&
                          ngram_engine.speculative.ngram_min_match == 16 &&
                          default_engine.speculative.ngram_draft_tokens == 0 &&
                          default_engine.speculative.ngram_min_match == 12,
                      "the n-gram copy controls did not reach the Engine options");
    failures += check(kv_help.find("--ngram-draft-tokens") != std::string::npos &&
                          kv_help.find("--ngram-min-match") != std::string::npos,
                      "serve help omits the n-gram copy controls");
    // Tree verification: auto unless asked, each form carried into the Engine options.
    using DraftTree = ninfer::SpeculativeOptions::DraftTree;
    failures += check(default_engine.speculative.draft_tree == DraftTree::Auto,
                      "--draft-tree is not auto by default");
    for (const auto& [form, mode] : {std::pair{"auto", DraftTree::Auto}, std::pair{"on", DraftTree::On},
                                     std::pair{"off", DraftTree::Off}}) {
        failures += check(make_engine_options(parse({"ninfer-serve", "model.ninfer", "--spec", "dflash2",
                                                     "--draft-tokens", "15", "--draft-tree", form}))
                                  .speculative.draft_tree == mode,
                          "--draft-tree did not reach the Engine options");
    }
    {
        bool refused = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--draft-tree", "yes"});
        } catch (const std::invalid_argument& error) {
            refused = std::string(error.what()).find("--draft-tree") != std::string::npos;
        }
        failures += check(refused, "--draft-tree accepted a form other than auto, on or off");
    }
    failures += check(kv_help.find("--draft-tree") != std::string::npos, "serve help omits --draft-tree");
    // Adaptive draft window: off unless asked, 3 beside DFlash2 K above it, carried into the Engine.
    const ServeOptions adaptive =
        parse({"ninfer-serve", "model.ninfer", "--spec", "dflash2", "--draft-tokens", "7",
               "--adaptive-draft-tokens", "3"});
    failures += check(make_engine_options(adaptive).speculative.adaptive_draft_tokens == 3 &&
                          default_engine.speculative.adaptive_draft_tokens == 0,
                      "the adaptive draft window did not reach the Engine options");
    // Any narrow window below the wide one (Muse Glimmer pairs 15 with 7); not at or above it.
    failures += check(make_engine_options(parse({"ninfer-serve", "model.ninfer", "--spec", "dflash2",
                                                 "--draft-tokens", "15", "--adaptive-draft-tokens", "7"}))
                              .speculative.adaptive_draft_tokens == 7,
                      "--adaptive-draft-tokens 7 beside --draft-tokens 15 did not reach the Engine options");
    {
        bool at_wide = false, without_dflash2 = false;
        try {
            (void)make_engine_options(parse({"ninfer-serve", "model.ninfer", "--spec", "dflash2", "--draft-tokens",
                                             "7", "--adaptive-draft-tokens", "7"}));
        } catch (const std::invalid_argument&) { at_wide = true; }
        try {
            (void)make_engine_options(parse({"ninfer-serve", "model.ninfer", "--adaptive-draft-tokens", "3"}));
        } catch (const std::invalid_argument&) { without_dflash2 = true; }
        failures += check(at_wide && without_dflash2,
                          "--adaptive-draft-tokens at the wide window or without --spec dflash2 was accepted");
    }
    failures += check(kv_help.find("--adaptive-draft-tokens") != std::string::npos,
                      "serve help omits the adaptive draft control");
    // MTP drafts by batch width: auto (the measured table) unless asked, off, or a list.
    failures += check(default_engine.speculative.mtp_batch_drafts.empty() &&
                          !default_engine.speculative.mtp_batch_drafts_off,
                      "the MTP batch drafts did not default to auto");
    const ServeOptions batch_list =
        parse({"ninfer-serve", "model.ninfer", "--spec", "mtp", "--draft-tokens", "3",
               "--mtp-batch-drafts", "3,3,1,0"});
    failures += check(make_engine_options(batch_list).speculative.mtp_batch_drafts ==
                          std::vector<std::uint32_t>{3, 3, 1, 0},
                      "the MTP batch drafts list did not reach the Engine options");
    const ServeOptions batch_off = parse({"ninfer-serve", "model.ninfer", "--spec", "mtp",
                                          "--draft-tokens", "3", "--mtp-batch-drafts", "off"});
    failures += check(make_engine_options(batch_off).speculative.mtp_batch_drafts_off,
                      "--mtp-batch-drafts off did not reach the Engine options");
    // An explicit setting, even auto or off, is visible to the guards that refuse it off MTP, with
    // pipeline stages and on Inkling-2 and Flash-Next; leaving the flag out is not.
    const ServeOptions batch_auto = parse({"ninfer-serve", "model.ninfer", "--spec", "dflash2", "--draft-tokens", "7",
                                           "--mtp-batch-drafts", "auto"});
    failures += check(ninfer::mtp_batch_drafts_requested(make_engine_options(batch_auto).speculative) &&
                          ninfer::mtp_batch_drafts_requested(make_engine_options(batch_off).speculative) &&
                          ninfer::mtp_batch_drafts_requested(make_engine_options(batch_list).speculative) &&
                          !ninfer::mtp_batch_drafts_requested(default_engine.speculative),
                      "an explicit --mtp-batch-drafts auto or off is not seen as requested");
    for (const char* bad : {"", "3,,1", "x", "3,-1", "1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17"}) {
        bool threw = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--spec", "mtp", "--draft-tokens", "3",
                         "--mtp-batch-drafts", bad});
        } catch (const std::invalid_argument&) { threw = true; }
        failures += check(threw, (std::string("--mtp-batch-drafts accepted ") + bad).c_str());
    }
    failures += check(kv_help.find("--mtp-batch-drafts") != std::string::npos,
                      "serve help omits the MTP batch drafts control");
    const auto serve_rejects = [&](std::vector<std::string> arguments, const char* fragment) {
        try {
            (void)parse(std::move(arguments));
        } catch (const std::invalid_argument& error) {
            return std::string(error.what()).find(fragment) != std::string::npos;
        }
        return false;
    };
    failures += check(serve_rejects({"ninfer-serve", "model.ninfer", "--spec", "dspark", "--draft-tokens", "8"}, "[1,7]"),
                      "--spec dspark accepted 8 drafts");
    // Inkling-2's DFlash2 (--spec dflash2 --draft-model DIR) takes DSpark's round options and defaults; --draft-model
    // needs --spec dflash2, and Qwen's DFlash2 still needs its explicit --draft-tokens.
    {
        const ninfer::EngineOptions df2 =
            make_engine_options(parse({"ninfer-serve", "model.ninfer", "--spec", "dflash2", "--draft-model", "/drafter"}));
        failures += check(df2.speculative.backend == ninfer::SpeculativeBackend::DFlash2 && df2.speculative.draft_model == "/drafter" &&
                              ninfer::is_block_drafter(df2.speculative) &&
                              df2.speculative.draft_tokens == ninfer::product::kDSparkDefaultDraftTokens &&
                              df2.speculative.draft_min_p == 0.5F && df2.speculative.dspark_adaptive,
                          "--spec dflash2 --draft-model does not take DSpark's round defaults");
        const ninfer::EngineOptions df2_fixed = make_engine_options(parse({"ninfer-serve", "model.ninfer", "--spec", "dflash2", "--draft-model",
                                                                           "/drafter", "--draft-tokens", "4", "--draft-min-p", "0",
                                                                           "--dspark-adaptive", "off"}));
        failures += check(df2_fixed.speculative.draft_tokens == 4 && df2_fixed.speculative.draft_min_p == 0.0F &&
                              !df2_fixed.speculative.dspark_adaptive,
                          "--spec dflash2 --draft-model's round options did not reach the Engine options");
        failures += check(serve_rejects({"ninfer-serve", "model.ninfer", "--spec", "dflash2", "--draft-model", "/drafter", "--draft-tokens", "8"},
                                        "[1,7]"),
                          "--spec dflash2 --draft-model accepted 8 drafts");
        failures += check(serve_rejects({"ninfer-serve", "model.ninfer", "--spec", "dspark", "--draft-model", "/drafter"}, "--spec dflash2") &&
                              serve_rejects({"ninfer-serve", "model.ninfer", "--draft-model", "/drafter"}, "--spec dflash2"),
                          "--draft-model accepted without --spec dflash2");
        failures += check(serve_rejects({"ninfer-serve", "model.ninfer", "--spec", "dflash2"}, "[1,15]") &&
                              serve_rejects({"ninfer-serve", "model.ninfer", "--spec", "dflash2", "--draft-tokens", "4", "--draft-min-p", "0.3"},
                                            "--draft-min-p"),
                          "Qwen's --spec dflash2 lost its own validation");
        // Qwen4-35B-A3B's DFlash2 drafts beside MTP, so the MTP verification options ride with --draft-model too
        // (Inkling-2 refuses them itself, as Flash-Next options); without one they still need --spec mtp.
        const ninfer::EngineOptions q4 = make_engine_options(
            parse({"ninfer-serve", "model.ninfer", "--spec", "dflash2", "--draft-model", "/drafter", "--draft-tokens", "7", "--mtp-joint-acceptance",
                   "--mtp-staged-drafts", "--gdn-async-commit", "--cpu-verify-misses", "--ngram-prefetch"}));
        failures += check(q4.flash_next.mtp_joint_acceptance && q4.flash_next.mtp_staged_drafts && q4.flash_next.gdn_async_commit &&
                              q4.flash_next.cpu_verify_misses && q4.flash_next.ngram_prefetch && q4.speculative.draft_tokens == 7,
                          "--spec dflash2 --draft-model refused or dropped MTP's verification options");
        // Qwen4-35B-A3B copies n-gram matches beside its DFlash2 drafter; --draft-model still takes no adaptive window.
        const ninfer::EngineOptions q4_copies = make_engine_options(parse(
            {"ninfer-serve", "model.ninfer", "--spec", "dflash2", "--draft-model", "/drafter", "--draft-tokens", "7", "--ngram-draft-tokens", "15"}));
        failures += check(q4_copies.speculative.ngram_draft_tokens == 15,
                          "--spec dflash2 --draft-model refused or dropped --ngram-draft-tokens");
        failures += check(serve_rejects({"ninfer-serve", "model.ninfer", "--spec", "dflash2", "--draft-model", "/drafter", "--draft-tokens", "7",
                                         "--adaptive-draft-tokens", "3"},
                                        "adaptive"),
                          "--spec dflash2 --draft-model accepted an adaptive draft window");
        failures += check(serve_rejects({"ninfer-serve", "model.ninfer", "--spec", "dflash2", "--draft-tokens", "4", "--mtp-joint-acceptance"},
                                        "--spec mtp"),
                          "Qwen's --spec dflash2 without --draft-model accepted --mtp-joint-acceptance");
    }
    failures += check(serve_rejects({"ninfer-serve", "model.ninfer", "--spec", "dspark", "--draft-tokens", "0"}, "[1,7]"),
                      "--spec dspark accepted an explicit 0 drafts");
    failures += check(serve_rejects({"ninfer-serve", "model.ninfer", "--spec", "dflash2",
                                     "--draft-tokens", "7", "--ngram-draft-tokens", "31"},
                                    "31, 63"),
                      "serve accepted a copy window other than 15, or did not name the wider ones");
    failures += check(serve_rejects({"ninfer-serve", "model.ninfer", "--spec", "mtp", "--draft-tokens",
                                     "3", "--adaptive-draft-tokens", "3"},
                                    "--spec dflash2"),
                      "serve accepted adaptive drafting without DFlash2");
    // Relaxed drafting: off by default, bare is 0.5, a value in [0,1] is kept, the next flag is
    // never taken as its value, and it needs a speculative backend.
    failures += check(!default_engine.relaxed_drafting, "relaxed drafting is on by default");
    const auto relaxed = [&](std::vector<std::string> extra) {
        std::vector<std::string> args{"ninfer-serve", "model.ninfer", "--spec", "mtp",
                                      "--draft-tokens", "3"};
        args.insert(args.end(), extra.begin(), extra.end());
        return make_engine_options(parse(std::move(args))).relaxed_drafting;
    };
    failures += check(relaxed({"--relaxed-drafting"}) == 0.5F, "bare --relaxed-drafting is not 0.5");
    failures += check(relaxed({"--relaxed-drafting", "0.3"}) == 0.3F &&
                          relaxed({"--relaxed-drafting", "0"}) == 0.0F &&
                          relaxed({"--relaxed-drafting", "1"}) == 1.0F,
                      "a --relaxed-drafting value did not reach the Engine");
    const ninfer::EngineOptions followed = make_engine_options(
        parse({"ninfer-serve", "model.ninfer", "--spec", "mtp", "--relaxed-drafting",
               "--draft-tokens", "3"}));
    failures += check(followed.relaxed_drafting == 0.5F && followed.speculative.draft_tokens == 3,
                      "--relaxed-drafting took the next flag as its value");
    for (const char* bad : {"-1", "2", "1.5"}) {
        failures += check(serve_rejects({"ninfer-serve", "model.ninfer", "--spec", "mtp",
                                         "--draft-tokens", "3", "--relaxed-drafting", bad},
                                        "relaxed-drafting"),
                          "an out-of-range --relaxed-drafting was accepted");
    }
    failures += check(serve_rejects({"ninfer-serve", "model.ninfer", "--relaxed-drafting"},
                                    "--relaxed-drafting changes which drafts"),
                      "--relaxed-drafting without --spec was not refused naming the flag");
    failures += check(kv_help.find("--relaxed-drafting") != std::string::npos,
                      "serve help omits --relaxed-drafting");
    // Draft-head context rows: off by default, a count in [0,2048] reaches the Engine, and it needs
    // a speculative backend.
    failures += check(default_engine.draft_context_rows == 0, "draft context rows are on by default");
    failures += check(make_engine_options(parse({"ninfer-serve", "model.ninfer", "--spec", "mtp",
                                                 "--draft-tokens", "3", "--draft-context-rows",
                                                 "512"}))
                              .draft_context_rows == 512,
                      "--draft-context-rows did not reach the Engine");
    failures += check(make_engine_options(parse({"ninfer-serve", "model.ninfer", "--spec", "dflash2",
                                                 "--draft-tokens", "7", "--draft-context-rows",
                                                 "2048"}))
                              .draft_context_rows == 2048,
                      "--draft-context-rows 2048 was not accepted");
    failures += check(serve_rejects({"ninfer-serve", "model.ninfer", "--spec", "mtp", "--draft-tokens",
                                     "3", "--draft-context-rows", "2049"},
                                    "--draft-context-rows N must be in [0,2048]"),
                      "--draft-context-rows above 2048 was accepted");
    failures += check(serve_rejects({"ninfer-serve", "model.ninfer", "--draft-context-rows", "512"},
                                    "--draft-context-rows adds rows"),
                      "--draft-context-rows without --spec was not refused naming the flag");
    failures += check(kv_help.find("--draft-context-rows") != std::string::npos,
                      "serve help omits --draft-context-rows");
    // 2^44 MiB shifted by 20 bits wraps a uint64_t to 0; it must be refused, not wrapped.
    for (const char* flag : {"--vram-headroom-mib", "--ram-headroom-mib", "--expert-cache-mib"}) {
        failures += check(serve_rejects({"ninfer-serve", "model.ninfer", flag, "17592186044416"}, "out of range"),
                          "a MiB flag accepted a value whose byte count wraps");
    }
    // Above 1 TiB the planners' signed and 32-bit frame-count arithmetic is no longer safe.
    for (const char* flag : {"--vram-headroom-mib", "--ram-headroom-mib", "--expert-cache-mib"}) {
        failures += check(serve_rejects({"ninfer-serve", "model.ninfer", flag, "1048577"}, "out of range"),
                          "a MiB flag accepted a value above the planners' arithmetic domain");
    }
    const auto lookup_engine =
        make_engine_options(parse({"ninfer-serve", "model.ninfer", "--ngram-draft-tokens", "3",
                                   "--max-concurrency", "1"}));
    failures += check(lookup_engine.speculative.ngram_draft_tokens == 3 &&
                          lookup_engine.speculative.backend == ninfer::SpeculativeBackend::None,
                      "standalone MiniCPM5 lookup options did not reach the engine");
    failures += check(serve_rejects({"ninfer-serve", "model.ninfer", "--ngram-draft-tokens", "15"},
                                    "--spec dflash2"),
                      "serve accepted n-gram copy drafting without a drafter");
    failures += check([] {
        try {
            const auto parsed = parse({"ninfer-serve", "model.ninfer", "--spec", "mtp", "--draft-tokens", "3",
                                       "--ngram-draft-tokens", "15"});
            return parsed.speculative.ngram_draft_tokens == 15;
        } catch (const std::exception&) { return false; }
    }(), "serve refused n-gram copy drafting beside MTP");
    const auto ngram_lanes =
        parse({"ninfer-serve", "model.ninfer", "--spec", "dflash2", "--draft-tokens", "7",
               "--ngram-draft-tokens", "15", "--max-concurrency", "2"});
    failures +=
        check(ngram_lanes.speculative.ngram_draft_tokens == 15 && ngram_lanes.max_concurrency == 2,
              "serve rejected n-gram copy drafting above one lane");
    // The MTP-only context lookup was removed with no alias; n-gram copy drafting replaces it.
    bool lookup_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--lookup-ngram", "5"});
    } catch (const std::invalid_argument&) { lookup_rejected = true; }
    failures += check(lookup_rejected && kv_help.find("--lookup-ngram") == std::string::npos,
                      "serve still accepts or advertises the removed --lookup-ngram");

    // rk8v4 still parses to its storage value; the engine rejects it in
    // target_kv_cache_profile so the failure names the unported feature rather than an
    // unknown --kv-dtype token.
    const ServeOptions rotor = parse({"ninfer-serve", "model.ninfer", "--kv-dtype", "rk8v4"});
    failures += check(rotor.kv_cache == ninfer::KvCacheStorage::RotatedInt8KeyInt4ValueGroup64,
                      "--kv-dtype rk8v4 did not select rotated K8/V4 storage");
    failures += check(defaults.kv_cache == ninfer::KvCacheStorage::BFloat16,
                      "rk8v4 unexpectedly changed the default KV storage");
    const ServeOptions lloyd = parse({"ninfer-serve", "model.ninfer", "--kv-dtype", "rk4v4"});
    failures += check(lloyd.kv_cache == ninfer::KvCacheStorage::RotatedLloyd4KeyInt4Value,
                      "--kv-dtype rk4v4 did not select rotated Lloyd-Max K4/V4 storage");

    const ServeOptions model_alias =
        parse({"ninfer-serve", "model.ninfer", "--model-id", "deployment-alias"});
    failures +=
        check(model_alias.model_id_override == "deployment-alias" &&
                  resolve_public_model_id(model_alias, "artifact-model") == "deployment-alias",
              "explicit model id did not override the artifact identity");

    const ServeOptions context_cost =
        parse({"ninfer-serve", "model.ninfer", "--context-cost-presets", "local-costs.json"});
    failures += check(context_cost.context_cost_presets == "local-costs.json",
                      "--context-cost-presets did not preserve its path");

    const ServeOptions thinking_budget =
        parse({"ninfer-serve", "model.ninfer", "--default-thinking-budget", "37"});
    failures += check(thinking_budget.default_thinking_budget == 37,
                      "--default-thinking-budget did not preserve its positive value");
    bool zero_thinking_budget_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--default-thinking-budget", "0"});
    } catch (const std::invalid_argument&) { zero_thinking_budget_rejected = true; }
    failures += check(zero_thinking_budget_rejected, "zero --default-thinking-budget was accepted");

    failures += check(parse({"ninfer-serve", "model.ninfer"}).reasoning_loop ==
                          ninfer::ReasoningLoopAction::Off,
                      "the reasoning-loop guard is not off by default");
    failures += check(parse({"ninfer-serve", "model.ninfer", "--reasoning-loop", "stop"})
                                  .reasoning_loop == ninfer::ReasoningLoopAction::Stop &&
                          parse({"ninfer-serve", "model.ninfer", "--reasoning-loop", "conclude"})
                                  .reasoning_loop == ninfer::ReasoningLoopAction::Conclude &&
                          parse({"ninfer-serve", "model.ninfer", "--reasoning-loop", "off"})
                                  .reasoning_loop == ninfer::ReasoningLoopAction::Off,
                      "--reasoning-loop did not select its action");
    bool bad_reasoning_loop_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--reasoning-loop", "on"});
    } catch (const std::invalid_argument&) { bad_reasoning_loop_rejected = true; }
    failures += check(bad_reasoning_loop_rejected, "--reasoning-loop on was accepted");

    bool empty_model_id_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--model-id", ""});
    } catch (const std::invalid_argument&) { empty_model_id_rejected = true; }
    failures += check(empty_model_id_rejected, "empty --model-id was accepted");

    const ServeOptions dflash = parse({"ninfer-serve", "model.ninfer", "--spec", "dflash",
                                       "--draft-tokens", "15", "--lm-head-draft"});
    failures += check(dflash.speculative.backend == ninfer::SpeculativeBackend::DFlash,
                      "--spec dflash did not select DFlash");
    failures += check(dflash.speculative.draft_tokens == 15,
                      "--draft-tokens did not preserve the DFlash window");
    failures += check(dflash.speculative.proposal_head == ninfer::ProposalHead::Optimized,
                      "--lm-head-draft did not select the optimized proposal head");

    for (const char* backend : {"mtp", "dflash", "dflash2"}) {
        const ServeOptions implied =
            parse({"ninfer-serve", "model.ninfer", "--spec", backend, "--draft-tokens", "3"});
        failures += check(implied.speculative.proposal_head == ninfer::ProposalHead::Optimized,
                          "--spec did not imply the optimized proposal head");
    }

    for (const auto k : {1U, 2U, 7U, 15U}) {
        const auto options = parse({"ninfer-serve", "model.ninfer", "--spec", "dflash2",
                                    "--draft-tokens", std::to_string(k), "--lm-head-draft"});
        failures += check(options.speculative.backend == ninfer::SpeculativeBackend::DFlash2 &&
                              options.speculative.draft_tokens == k &&
                              options.speculative.proposal_head == ninfer::ProposalHead::Optimized,
                          "serve options did not preserve DFlash2 configuration");
    }

    const ServeOptions dflash_vision = parse(
        {"ninfer-serve", "model.ninfer", "--spec", "dflash", "--draft-tokens", "15", "--vision"});
    failures += check(dflash_vision.enable_vision &&
                          dflash_vision.speculative.backend == ninfer::SpeculativeBackend::DFlash &&
                          dflash_vision.speculative.draft_tokens == 15,
                      "serve options did not preserve combined DFlash and Vision features");

    bool implicit_backend_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--draft-tokens", "3"});
    } catch (const std::invalid_argument&) { implicit_backend_rejected = true; }
    failures += check(implicit_backend_rejected, "--draft-tokens selected a backend implicitly");

    const ServeOptions configured = parse({"ninfer-serve",
                                           "model.ninfer",
                                           "--no-prefix-reuse",
                                           "--vision",
                                           "--max-concurrency",
                                           "4",
                                           "--max-pending-requests",
                                           "12",
                                           "--pending-timeout-ms",
                                           "2500",
                                           "--max-context",
                                           "4096",
                                           "--kv-capacity",
                                           "8192",
                                           "--log-stats-interval-ms",
                                           "0",
                                           "--preserve-thinking",
                                           "--tolerant-tool-calls",
                                           "--media-cache-mib",
                                           "256",
                                           "--media-live-mib",
                                           "512",
                                           "--media-preprocess-threads",
                                           "6"});
    failures += check(!configured.allow_prefix_reuse,
                      "--no-prefix-reuse did not disable server prefix reuse");
    failures += check(!configured.context_cache.enabled &&
                          configured.context_cache.host_capacity_bytes ==
                              defaults.context_cache.host_capacity_bytes &&
                          configured.context_cache.device_state_slots ==
                              defaults.context_cache.device_state_slots,
                      "--no-prefix-reuse changed context capacities or retained cache enablement");
    failures += check(configured.enable_vision, "--vision did not enable Vision");
    failures += check(configured.preserve_thinking == true,
                      "--preserve-thinking did not reach serving options");
    failures += check(configured.tolerant_tool_calls,
                      "--tolerant-tool-calls did not reach serving options");
    failures +=
        check(configured.max_concurrency == 4, "--max-concurrency did not reach serving options");
    failures += check(configured.max_context == 4096 &&
                          configured.kv_capacity.mode == ninfer::KvCapacityMode::Explicit &&
                          configured.kv_capacity.explicit_tokens == 8192,
                      "context and KV capacity options were not kept distinct");
    failures += check(configured.max_pending_requests == 12,
                      "--max-pending-requests did not reach serving options");
    failures += check(configured.pending_timeout_ms == 2500,
                      "--pending-timeout-ms did not reach serving options");
    failures += check(configured.log_stats_interval_ms == 0,
                      "--log-stats-interval-ms did not disable periodic reporting");
    failures += check(configured.media_cache_bytes == (256ULL << 20) &&
                          configured.media_live_bytes == (512ULL << 20) &&
                          configured.media_preprocess_threads == 6,
                      "media preparation limits did not reach serving options");

    const ServeOptions logging = parse({"ninfer-serve", "model.ninfer", "--log-level", "debug"});
    failures += check(logging.log_level == ninfer::product::LogLevel::Debug,
                      "log level did not reach serving options");

    const ServeOptions context_cache = parse(
        {"ninfer-serve", "model.ninfer", "--device-state-slots", "3", "--host-context-mib", "64"});
    failures += check(context_cache.context_cache.enabled &&
                          context_cache.context_cache.device_state_slots == 3 &&
                          context_cache.context_cache.host_capacity_bytes == (64ULL << 20),
                      "context-cache capacities did not reach serving options");

    failures += check(defaults.prefill_schedule.stall_budget_ms == 0,
                      "the prefill stall budget is not off by default");
    failures += check(parse({"ninfer-serve", "model.ninfer", "--prefill-stall-budget-ms", "300"})
                              .prefill_schedule.stall_budget_ms == 300,
                      "--prefill-stall-budget-ms did not reach serving options");
    failures += check(defaults.prefill_schedule.yield_remaining_ms == 0,
                      "yielding a long prefill is not off by default");
    failures += check(parse({"ninfer-serve", "model.ninfer", "--yield-long-prefill-ms", "5000"})
                              .prefill_schedule.yield_remaining_ms == 5000,
                      "--yield-long-prefill-ms did not reach serving options");
    {
        bool oversized_yield_rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--yield-long-prefill-ms", "3600001"});
        } catch (const std::invalid_argument&) { oversized_yield_rejected = true; }
        failures += check(oversized_yield_rejected, "--yield-long-prefill-ms accepted over an hour");
    }
    failures += check(defaults.context_cache.host_pause_reserve_bytes == 0,
                      "the pause snapshot reserve is not off by default");
    failures += check(parse({"ninfer-serve", "model.ninfer", "--host-context-mib", "8192",
                             "--host-pause-reserve-mib", "2048"})
                              .context_cache.host_pause_reserve_bytes == (std::size_t{2048} << 20),
                      "--host-pause-reserve-mib did not reach serving options");
    {
        bool whole_budget_rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--host-context-mib", "2048",
                         "--host-pause-reserve-mib", "2048"});
        } catch (const std::invalid_argument&) { whole_budget_rejected = true; }
        failures += check(whole_budget_rejected,
                          "--host-pause-reserve-mib accepted the whole Host context budget");
    }
    failures += check(defaults.prefill_schedule.order == ninfer::PrefillOrder::Rotate,
                      "prefills do not rotate by default");
    failures += check(parse({"ninfer-serve", "model.ninfer", "--prefill-order", "shortest"})
                              .prefill_schedule.order == ninfer::PrefillOrder::Shortest,
                      "--prefill-order shortest did not reach serving options");
    {
        bool unknown_order_rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--prefill-order", "fifo"});
        } catch (const std::invalid_argument&) { unknown_order_rejected = true; }
        failures += check(unknown_order_rejected, "--prefill-order accepted an unknown order");
    }
    failures += check(defaults.prefill_schedule.decode_share_percent == 0,
                      "the prefill decode share is not off by default");
    failures += check(parse({"ninfer-serve", "model.ninfer", "--prefill-decode-share", "50"})
                              .prefill_schedule.decode_share_percent == 50,
                      "--prefill-decode-share did not reach serving options");
    {
        bool oversized_share_rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--prefill-decode-share", "91"});
        } catch (const std::invalid_argument&) { oversized_share_rejected = true; }
        failures += check(oversized_share_rejected, "--prefill-decode-share accepted more than 90");
    }
    failures += check(defaults.prefill_schedule.layer_slices == 0,
                      "layer slicing is not off by default");
    failures += check(parse({"ninfer-serve", "model.ninfer", "--prefill-layer-slices", "4"})
                              .prefill_schedule.layer_slices == 4,
                      "--prefill-layer-slices did not reach serving options");
    {
        bool oversized_slices_rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--prefill-layer-slices", "17"});
        } catch (const std::invalid_argument&) { oversized_slices_rejected = true; }
        failures += check(oversized_slices_rejected, "--prefill-layer-slices accepted more than 16");
    }
    {
        bool oversized_budget_rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--prefill-stall-budget-ms", "60001"});
        } catch (const std::invalid_argument&) { oversized_budget_rejected = true; }
        failures += check(oversized_budget_rejected,
                          "--prefill-stall-budget-ms accepted more than a minute");
    }

    // Lossy long-prompt prefill: off by default, every flag reaches the options, bad values name
    // their flag.
    {
        const auto& l = defaults.lossy_prefill;
        failures += check(!l.enabled() && l.min_tokens == 0, "lossy prefill is not off by default");
        failures += check(l.keep_fraction == 0.3F && l.filter_layer == 7 && l.block_tokens == 64 &&
                              l.recent_tokens == 4096 && l.head_tokens == 256 && l.query_rows == 64 &&
                              l.pool_window == 33 && l.skip_fraction == 0.8F && !l.scout_a4 &&
                              l.strategy == ninfer::LossyStrategy::Select && l.summary_max_tokens == 8000,
                          "lossy prefill defaults are not the documented ones");
        const ServeOptions all = parse(
            {"ninfer-serve", "model.ninfer", "--lossy-prefill-min-tokens", "30000",
             "--lossy-prefill-keep", "0.5", "--lossy-prefill-filter-layer", "11",
             "--lossy-prefill-block", "128", "--lossy-prefill-recent", "2048",
             "--lossy-prefill-head", "512", "--lossy-prefill-query-rows", "32",
             "--lossy-prefill-pool-window", "17", "--lossy-prefill-skip", "0.5",
             "--lossy-prefill-scout-a4"});
        const auto& a = all.lossy_prefill;
        failures += check(a.enabled() && a.min_tokens == 30000 && a.keep_fraction == 0.5F &&
                              a.filter_layer == 11 && a.block_tokens == 128 &&
                              a.recent_tokens == 2048 && a.head_tokens == 512 &&
                              a.query_rows == 32 && a.pool_window == 17 && a.skip_fraction == 0.5F &&
                              a.scout_a4,
                          "a --lossy-prefill-* flag did not reach serving options");
        // The summary strategy: opt-in, spelled exactly as the sweep passes it.
        const ServeOptions summary =
            parse({"ninfer-serve", "model.ninfer", "--lossy-prefill-min-tokens", "30000",
                   "--lossy-prefill-strategy", "summary", "--lossy-prefill-summary-max-tokens",
                   "4000"});
        failures += check(summary.lossy_prefill.strategy == ninfer::LossyStrategy::Summary &&
                              summary.lossy_prefill.summary_max_tokens == 4000 &&
                              summary.lossy_prefill.enabled(),
                          "--lossy-prefill-strategy summary or its budget did not parse");
        failures += check(parse({"ninfer-serve", "model.ninfer", "--lossy-prefill-strategy",
                                 "select"})
                                  .lossy_prefill.strategy == ninfer::LossyStrategy::Select,
                          "--lossy-prefill-strategy select did not parse");
        failures += check(!defaults.request_log_lossy_detail &&
                              parse({"ninfer-serve", "model.ninfer", "--request-log-lossy-detail"})
                                  .request_log_lossy_detail,
                          "--request-log-lossy-detail is not off by default or did not parse");
        const std::vector<std::vector<std::string>> bad = {
            {"--lossy-prefill-keep", "0"},        {"--lossy-prefill-keep", "1.5"},
            {"--lossy-prefill-block", "24"},      {"--lossy-prefill-pool-window", "32"},
            {"--lossy-prefill-query-rows", "0"},  {"--lossy-prefill-skip", "0"},
            {"--lossy-prefill-strategy", "tokens"},
            {"--lossy-prefill-strategy", "Summary"},
            {"--lossy-prefill-summary-max-tokens", "0"},
            {"--lossy-prefill-pool-window", "2"},
            // A keep share above the skip share: the message names the keep flag.
            {"--lossy-prefill-keep", "0.9", "--lossy-prefill-skip", "0.8"},
        };
        // Equal shares are allowed (a selection at the skip share is not skipped).
        failures += check(parse({"ninfer-serve", "model.ninfer", "--lossy-prefill-min-tokens", "30000",
                                 "--lossy-prefill-keep", "0.5", "--lossy-prefill-skip", "0.5"})
                                  .lossy_prefill.keep_fraction == 0.5F,
                          "--lossy-prefill-keep equal to --lossy-prefill-skip was rejected");
        for (const auto& extra : bad) {
            std::vector<std::string> args = {"ninfer-serve", "model.ninfer", "--lossy-prefill-min-tokens",
                                             "30000"};
            args.insert(args.end(), extra.begin(), extra.end());
            bool named = false;
            try {
                (void)parse(args);
            } catch (const std::invalid_argument& e) {
                named = std::string(e.what()).find(extra[0].substr(2)) != std::string::npos;
            }
            failures += check(named, ("bad value not rejected naming " + extra[0]).c_str());
        }
    }

    const ServeOptions zero_host_context =
        parse({"ninfer-serve", "model.ninfer", "--host-context-mib", "0"});
    failures += check(zero_host_context.context_cache.enabled &&
                          zero_host_context.context_cache.host_capacity_bytes == 0,
                      "zero Host context capacity was not retained as an explicit budget");

    for (const auto& [mib, bytes] : std::vector<std::pair<std::string, std::size_t>>{
             {"146.822265625", 153954304},
             {"587.2890625", 615817216},
             {"186.822265625", 195897344},
             {"0.00000095367431640625", 1},
             {"0.000000953674316406250000", 1},
             {"000146.822265625000", 153954304},
             {"64.0000", 64ULL << 20},
             {"000.0000", 0},
         }) {
        const ServeOptions exact_host_context =
            parse({"ninfer-serve", "model.ninfer", "--host-context-mib", mib});
        failures += check(exact_host_context.context_cache.host_capacity_bytes == bytes,
                          ("Host context MiB did not preserve exact bytes: " + mib).c_str());
    }

    constexpr std::size_t bytes_per_mib  = 1ULL << 20;
    constexpr std::size_t max_host_bytes = std::numeric_limits<std::size_t>::max();
    std::string maximum_host_mib         = std::to_string(max_host_bytes / bytes_per_mib);
    std::size_t fractional_bytes         = max_host_bytes % bytes_per_mib;
    if (fractional_bytes != 0) { maximum_host_mib += '.'; }
    while (fractional_bytes != 0) {
        fractional_bytes *= 10;
        maximum_host_mib += static_cast<char>('0' + fractional_bytes / bytes_per_mib);
        fractional_bytes %= bytes_per_mib;
    }
    const ServeOptions maximum_host_context =
        parse({"ninfer-serve", "model.ninfer", "--host-context-mib", maximum_host_mib});
    failures += check(maximum_host_context.context_cache.host_capacity_bytes == max_host_bytes,
                      "maximum size_t Host context capacity was not accepted exactly");

    bool overflowing_host_context_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--host-context-mib",
                     std::to_string(std::numeric_limits<std::size_t>::max() / (1ULL << 20) + 1)});
    } catch (const std::invalid_argument&) { overflowing_host_context_rejected = true; }
    failures +=
        check(overflowing_host_context_rejected, "overflowing Host context capacity was accepted");

    for (const std::string mib : {"0.1", "0.0000001", "0.000000476837158203125", "-1", "-0", "+1",
                                  "nan", "inf", "1e3", "1.", ".5", "", " 1", "1 ", "1.2.3"}) {
        bool invalid_host_context_rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--host-context-mib", mib});
        } catch (const std::invalid_argument&) { invalid_host_context_rejected = true; }
        failures +=
            check(invalid_host_context_rejected,
                  ("invalid or fractional-byte Host context MiB was accepted: " + mib).c_str());
    }

    for (const std::string option : {"--max-request-mib", "--media-cache-mib", "--media-live-mib",
                                     "--response-store-max-mib", "--reply-replay-mib"}) {
        bool fractional_mib_rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", option, "1.5"});
        } catch (const std::invalid_argument&) { fractional_mib_rejected = true; }
        failures += check(fractional_mib_rejected,
                          ("integer-only MiB option accepted a fraction: " + option).c_str());
    }

    for (const bool disable_first : {false, true}) {
        std::vector<std::string> arguments = {"ninfer-serve", "model.ninfer"};
        if (disable_first) { arguments.push_back("--no-prefix-reuse"); }
        arguments.insert(arguments.end(),
                         {"--device-state-slots", "3", "--host-context-mib", "64"});
        if (!disable_first) { arguments.push_back("--no-prefix-reuse"); }
        const ServeOptions disabled_cache = parse(std::move(arguments));
        failures +=
            check(!disabled_cache.allow_prefix_reuse && !disabled_cache.context_cache.enabled &&
                      disabled_cache.context_cache.device_state_slots == 3 &&
                      disabled_cache.context_cache.host_capacity_bytes == (64ULL << 20),
                  "--no-prefix-reuse did not preserve independently configured capacities");
    }

    const ServeOptions auto_cache = parse({"ninfer-serve", "model.ninfer", "--auto-host-cache"});
    failures += check(auto_cache.context_cache.auto_host_cache && auto_cache.context_cache.enabled &&
                          !defaults.context_cache.auto_host_cache,
                      "--auto-host-cache did not reach serving options or is on by default");
    bool conflict_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--auto-host-cache", "--host-context-mib", "16"});
    } catch (const std::invalid_argument&) { conflict_rejected = true; }
    failures += check(conflict_rejected, "--auto-host-cache accepted an explicit --host-context-mib");
    const ServeOptions reserve = parse(
        {"ninfer-serve", "model.ninfer", "--auto-host-cache", "--host-cache-reserve-mib", "512"});
    failures += check(reserve.context_cache.host_cache_reserve_bytes == (512ULL << 20) &&
                          auto_cache.context_cache.host_cache_reserve_bytes ==
                              ninfer::kDefaultHostCacheReserveBytes,
                      "--host-cache-reserve-mib did not reach serving options or has no default");
    bool reserve_without_auto_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--host-cache-reserve-mib", "512"});
    } catch (const std::invalid_argument&) { reserve_without_auto_rejected = true; }
    failures += check(reserve_without_auto_rejected,
                      "--host-cache-reserve-mib was accepted without --auto-host-cache");
    const ServeOptions host_capped = parse(
        {"ninfer-serve", "model.ninfer", "--auto-host-cache", "--host-cache-max-mib", "10240"});
    failures += check(host_capped.context_cache.host_cache_max_bytes == (10240ULL << 20) &&
                          !auto_cache.context_cache.host_cache_max_bytes,
                      "--host-cache-max-mib did not reach serving options or has a default");
    bool max_without_auto_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--host-cache-max-mib", "1024"});
    } catch (const std::invalid_argument&) { max_without_auto_rejected = true; }
    failures += check(max_without_auto_rejected,
                      "--host-cache-max-mib was accepted without --auto-host-cache");
    const ServeOptions host_percent = parse(
        {"ninfer-serve", "model.ninfer", "--auto-host-cache", "--host-cache-percent", "50"});
    failures += check(host_percent.context_cache.host_cache_percent == 50U &&
                          !auto_cache.context_cache.host_cache_percent,
                      "--host-cache-percent did not reach serving options or has a default");
    for (const char* bad : {"0", "101", "x"}) {
        bool rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--auto-host-cache",
                         "--host-cache-percent", bad});
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "--host-cache-percent accepted a value outside [1,100]");
    }
    bool percent_without_auto_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--host-cache-percent", "50"});
    } catch (const std::invalid_argument&) { percent_without_auto_rejected = true; }
    failures += check(percent_without_auto_rejected,
                      "--host-cache-percent was accepted without --auto-host-cache");
    // Request pause/replay still uses the Host budget when history is off, so sizing it stays valid.
    const ServeOptions auto_root_only =
        parse({"ninfer-serve", "model.ninfer", "--no-prefix-reuse", "--auto-host-cache"});
    failures += check(auto_root_only.context_cache.auto_host_cache &&
                          !auto_root_only.context_cache.enabled,
                      "--auto-host-cache was not kept with --no-prefix-reuse");

    failures += check(defaults.exit_on_engine_failure &&
                          !parse({"ninfer-serve", "model.ninfer", "--no-exit-on-engine-failure"})
                               .exit_on_engine_failure,
                      "exit-on-engine-failure must default on and be disabled by its flag");
    const auto rejected = [&](std::vector<std::string> argv) {
        try {
            (void)parse(std::move(argv));
        } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    // Options of the previous context-cache engine are gone; a stale launcher must fail loudly
    // rather than run with a silently different configuration.
    for (const std::vector<std::string>& removed : {
             std::vector<std::string>{"--host-kv-mib", "64"},
             std::vector<std::string>{"--host-state-slots", "8"},
             std::vector<std::string>{"--max-private-continuations", "4"},
             std::vector<std::string>{"--max-shared-prefixes", "4"},
             std::vector<std::string>{"--max-long-anchors-per-continuation", "2"},
             std::vector<std::string>{"--max-cache-markers-per-request", "4"},
             std::vector<std::string>{"--auto-long-anchors", "2"},
             std::vector<std::string>{"--auto-prefix-grid"},
             std::vector<std::string>{"--max-prefill-lanes", "2"},
             std::vector<std::string>{"--prefill-max-skip", "8"},
             std::vector<std::string>{"--decode-rounds-per-prefill", "4"},
             std::vector<std::string>{"--output-reservation-tokens", "4096"},
             std::vector<std::string>{"--slot-save-path", "sessions"},
             std::vector<std::string>{"--auto-save-evicted"}}) {
        std::vector<std::string> argv{"ninfer-serve", "model.ninfer"};
        argv.insert(argv.end(), removed.begin(), removed.end());
        failures += check(rejected(argv), ("removed option was accepted: " + removed[0]).c_str());
        failures += check(serve_usage_text("ninfer-serve").find(removed[0] + " ") ==
                                  std::string::npos &&
                              serve_usage_text("ninfer-serve").find(removed[0] + "]") ==
                                  std::string::npos,
                          ("serve help still lists a removed option: " + removed[0]).c_str());
    }

    // The context store is off unless a directory is named; its tuning flags need the directory.
    const ServeOptions no_store = parse({"ninfer-serve", "model.ninfer"});
    failures += check(no_store.context_store_path.empty() && !no_store.context_store_max_gib &&
                          no_store.context_store_ttl_hours == 24 * 7 &&
                          no_store.context_store_idle_seconds == 30 &&
                          no_store.context_store_restore_seconds == 120 &&
                          no_store.context_store_flush_seconds == 60,
                      "the context store was on by default or its defaults changed");
    const ServeOptions store = parse({"ninfer-serve", "model.ninfer", "--context-store", "cache",
                                      "--context-store-max-gib", "40", "--context-store-ttl-hours",
                                      "48", "--context-store-idle-seconds", "10",
                                      "--context-store-restore-seconds", "0",
                                      "--context-store-flush-seconds", "7"});
    failures += check(store.context_store_path == "cache" && store.context_store_max_gib == 40 &&
                          store.context_store_ttl_hours == 48 &&
                          store.context_store_idle_seconds == 10 &&
                          store.context_store_restore_seconds == 0 &&
                          store.context_store_flush_seconds == 7,
                      "context store options did not reach serving options");
    failures += check(!no_store.context_store_compress && !store.context_store_compress,
                      "context store compression was on by default");
    failures += check(parse({"ninfer-serve", "model.ninfer", "--context-store", "cache",
                             "--context-store-compress"})
                          .context_store_compress,
                      "--context-store-compress did not reach serving options");
    const ServeOptions peered = parse({"ninfer-serve", "model.ninfer", "--context-store", "cache0",
                                       "--context-store-peer", "cache1", "--context-store-peer",
                                       "cache2", "--context-store-peer-poll-ms", "40"});
    failures += check(peered.context_store_peers.size() == 2 &&
                          peered.context_store_peers[0] == "cache1" &&
                          peered.context_store_peers[1] == "cache2" &&
                          peered.context_store_peer_poll_ms == 40,
                      "--context-store-peer options did not reach serving options");
    failures += check(no_store.context_store_peers.empty() && no_store.context_store_peer_poll_ms == 250,
                      "context store peers were on by default");
    failures += check(rejected({"ninfer-serve", "model.ninfer", "--context-store-peer", "cache1"}),
                      "--context-store-peer was accepted without --context-store");
    failures += check(rejected({"ninfer-serve", "model.ninfer", "--context-store", "cache0",
                                "--context-store-peer", "cache0"}),
                      "a store was accepted as its own peer");
    failures += check(rejected({"ninfer-serve", "model.ninfer", "--context-store", "cache0",
                                "--context-store-peer-poll-ms", "0"}),
                      "a zero --context-store-peer-poll-ms was accepted");
    failures += check(rejected({"ninfer-serve", "model.ninfer", "--context-store-compress"}),
                      "--context-store-compress was accepted without --context-store");
    failures += check(rejected({"ninfer-serve", "model.ninfer", "--context-store-max-gib", "4"}),
                      "--context-store-max-gib was accepted without --context-store");
    failures += check(rejected({"ninfer-serve", "model.ninfer", "--context-store-idle-seconds", "5"}),
                      "--context-store-idle-seconds was accepted without --context-store");
    {
        const auto plain = make_engine_options(parse({"ninfer-serve", "model.ninfer", "--context-store", "cache"}));
        failures += check(plain.context_store.quiet == std::chrono::seconds(0) && !plain.context_store.buffer_bytes,
                          "the context store is quiet, or its writer budget set, by default");
        const auto quiet = make_engine_options(parse({"ninfer-serve", "model.ninfer", "--context-store", "cache",
                                                      "--context-store-quiet-seconds", "900",
                                                      "--context-store-buffer-mib", "512"}));
        failures += check(quiet.context_store.quiet == std::chrono::seconds(900) &&
                              quiet.context_store.buffer_bytes == std::uint64_t{512} << 20U,
                          "--context-store-quiet-seconds or --context-store-buffer-mib does not reach the Engine");
        failures += check(rejected({"ninfer-serve", "model.ninfer", "--context-store-quiet-seconds", "900"}),
                          "--context-store-quiet-seconds was accepted without --context-store");
        failures += check(rejected({"ninfer-serve", "model.ninfer", "--context-store-buffer-mib", "512"}),
                          "--context-store-buffer-mib was accepted without --context-store");
        failures += check(rejected({"ninfer-serve", "model.ninfer", "--context-store", "cache",
                                    "--context-store-buffer-mib", "99999999"}),
                          "an out-of-range --context-store-buffer-mib was accepted");
        failures += check(make_engine_options(parse({"ninfer-serve", "model.ninfer", "--context-store", "store",
                                                     "--context-store-memory-mib", "8192"}))
                                  .context_store.memory_bytes == std::uint64_t{8} << 30U,
                          "--context-store-memory-mib does not reach the Engine");
        failures += check(rejected({"ninfer-serve", "model.ninfer", "--context-store", "store",
                                    "--context-store-memory-mib", "0"}),
                          "--context-store-memory-mib 0 was accepted");
    }
    failures += check(rejected({"ninfer-serve", "model.ninfer", "--context-store", ""}),
                      "an empty --context-store was accepted");
    failures += check(rejected({"ninfer-serve", "model.ninfer", "--context-store", "cache",
                                "--context-store-max-gib", "0"}),
                      "a zero --context-store-max-gib was accepted");
    failures += check(rejected({"ninfer-serve", "model.ninfer", "--no-prefix-reuse",
                                "--context-store", "cache"}),
                      "--context-store was accepted with prefix reuse disabled");
    failures += check(serve_usage_text("ninfer-serve").find("--context-store DIR") !=
                          std::string::npos,
                      "serve help omits --context-store");

    // --allowed-host: repeatable, appended in order; a name, never a URL or name:port.
    failures += check(defaults.allowed_hosts.empty(), "--allowed-host names are set by default");
    const ServeOptions hosts = parse({"ninfer-serve", "model.ninfer", "--allowed-host",
                                      "gpubox.lan", "--allowed-host", "[fe80::5]"});
    failures += check(hosts.allowed_hosts == std::vector<std::string>{"gpubox.lan", "[fe80::5]"},
                      "--allowed-host did not append each name");
    for (const char* bad : {"", "http://gpubox", "gpubox:8080", "gpubox/v1", "fe80::5", "a b",
                            "*", "*.lan", "gpu%box", "gpubox?", "user@gpubox"}) {
        failures += check(rejected({"ninfer-serve", "model.ninfer", "--allowed-host", bad}),
                          "--allowed-host accepted something that is not a host name");
    }
    failures += check(rejected({"ninfer-serve", "model.ninfer", "--allowed-host"}),
                      "--allowed-host without a value was accepted");
    failures += check(serve_usage_text("ninfer-serve").find("--allowed-host NAME") !=
                          std::string::npos,
                      "serve help omits --allowed-host");

    // Model suspend.
    failures += check(!defaults.suspend.enabled && defaults.sleep_idle_seconds == 0 &&
                          defaults.suspend.auto_resume,
                      "model suspend must be off by default");
    const ServeOptions suspended = parse({"ninfer-serve", "model.ninfer", "--model-suspend",
                                          "--suspend-snapshot", "pinned", "--suspend-weights",
                                          "host", "--no-auto-resume", "--sleep-idle-seconds", "90"});
    failures += check(suspended.suspend.enabled &&
                          suspended.suspend.snapshot_memory == ninfer::SuspendSnapshotMemory::Pinned &&
                          suspended.suspend.weights == ninfer::SuspendWeightSource::Host &&
                          !suspended.suspend.auto_resume && suspended.sleep_idle_seconds == 90,
                      "the model suspend flags were not parsed");
    failures += check(rejected({"ninfer-serve", "model.ninfer", "--sleep-idle-seconds", "30"}),
                      "--sleep-idle-seconds was accepted without --model-suspend");
    failures += check(rejected({"ninfer-serve", "model.ninfer", "--model-suspend",
                                "--suspend-weights", "disk"}),
                      "an unknown --suspend-weights value was accepted");
    failures += check(rejected({"ninfer-serve", "model.ninfer", "--model-suspend",
                                "--suspend-snapshot", "mapped"}),
                      "an unknown --suspend-snapshot value was accepted");
    failures += check(!rejected({"ninfer-serve", "model.ninfer", "--model-suspend", "--vision",
                                 "--vision-residency", "overlay"}),
                      "--model-suspend was refused with overlay Vision");

    // Router mode: no artifact, models from a directory or a preset; every other option goes on to
    // each model, the router's own options do not.
    const ServeOptions routed =
        parse({"ninfer-serve", "--models-dir", "models", "--models-max", "2", "--kv-dtype", "rk8v4",
               "--sleep-idle-seconds", "60", "--unload-idle-seconds", "600", "--no-models-autoload",
               "--model-suspend"});
    failures += check(routed.router() && routed.models_dir && *routed.models_dir == "models" &&
                          routed.models_max == 2 && !routed.models_autoload &&
                          routed.sleep_idle_seconds == 60 && routed.unload_idle_seconds == 600 &&
                          routed.artifact_path.empty(),
                      "the router options were not parsed");
    failures += check(routed.model_arguments ==
                          std::vector<std::string>{"--kv-dtype", "rk8v4", "--model-suspend"},
                      "the router's own options leaked into the per-model arguments");
    failures += check(!defaults.router() && defaults.models_max == 1 && defaults.models_autoload,
                      "router mode must be off by default");
    failures += check(rejected({"ninfer-serve", "--port", "9000"}),
                      "no artifact and no router models was accepted");
    failures += check(rejected({"ninfer-serve", "model.ninfer", "--models-dir", "models"}),
                      "an artifact path was accepted together with --models-dir");
    for (const char* flag : {"--models-max", "--unload-idle-seconds"}) {
        failures += check(rejected({"ninfer-serve", "model.ninfer", flag, "2"}),
                          "a router-only flag was silently accepted in single-model mode");
    }
    failures += check(rejected({"ninfer-serve", "model.ninfer", "--no-models-autoload"}),
                      "--no-models-autoload was silently accepted in single-model mode");
    // The S3 copy of the context store is off unless both the endpoint and the bucket are given,
    // needs the store, and normalises its key prefix.
    const ServeOptions s3 = parse({"ninfer-serve", "model.ninfer", "--context-store", "dir",
                                   "--context-store-s3-endpoint", "https://s3.example.com",
                                   "--context-store-s3-bucket", "cache", "--context-store-s3-prefix",
                                   "prod"});
    failures += check(s3.context_store_s3_endpoint == "https://s3.example.com" &&
                          s3.context_store_s3_bucket == "cache" &&
                          s3.context_store_s3_prefix == "prod/" &&
                          s3.context_store_s3_region == "us-east-1" &&
                          s3.context_store_s3_upload_delay_seconds == 30 &&
                          parse({"ninfer-serve", "model.ninfer", "--context-store", "dir"})
                              .context_store_s3_endpoint.empty(),
                      "S3 context store options were not parsed or are not off by default");
    failures += check(parse({"ninfer-serve", "model.ninfer", "--context-store", "dir",
                             "--context-store-s3-endpoint", "https://s3.example.com",
                             "--context-store-s3-bucket", "cache",
                             "--context-store-s3-upload-delay-seconds", "0"})
                              .context_store_s3_upload_delay_seconds == 0 &&
                          rejected({"ninfer-serve", "model.ninfer", "--context-store", "dir",
                                    "--context-store-s3-upload-delay-seconds", "5"}),
                      "--context-store-s3-upload-delay-seconds was not parsed or needs no bucket");
    failures += check(
        rejected({"ninfer-serve", "model.ninfer", "--context-store", "dir",
                  "--context-store-s3-endpoint", "https://s3.example.com"}) &&
            rejected({"ninfer-serve", "model.ninfer", "--context-store-s3-endpoint",
                      "https://s3.example.com", "--context-store-s3-bucket", "cache"}) &&
            rejected({"ninfer-serve", "model.ninfer", "--context-store", "dir",
                      "--context-store-s3-endpoint", "ftp://s3.example.com",
                      "--context-store-s3-bucket", "cache"}) &&
            rejected({"ninfer-serve", "model.ninfer", "--context-store", "dir",
                      "--context-store-s3-endpoint", "https://s3.example.com",
                      "--context-store-s3-bucket", "cache", "--context-store-s3-prefix", "a b"}),
        "an invalid S3 context store configuration was accepted");

    const ServeOptions response_store =
        parse({"ninfer-serve", "model.ninfer", "--response-store-max-records", "42",
               "--response-store-max-mib", "8"});
    failures += check(response_store.response_store_max_records == 42 &&
                          response_store.response_store_max_bytes == (8ULL << 20),
                      "Responses store limits did not reach serving options");
    failures += check(parse({"ninfer-serve", "model.ninfer"}).reply_replay_bytes == (64ULL << 20) &&
                          parse({"ninfer-serve", "model.ninfer", "--reply-replay-mib", "0"})
                                  .reply_replay_bytes == 0,
                      "the reply replay limit did not reach serving options");

    const ServeOptions sampling =
        parse({"ninfer-serve", "model.ninfer", "--temperature", "0", "--top-p", "0.9", "--top-k",
               "20", "--min-p", "0.1", "--presence-penalty", "1.25", "--frequency-penalty", "-0.5",
               "--seed", "0"});
    failures += check(sampling.sampling_overrides.temperature == 0.0F &&
                          sampling.sampling_overrides.top_p == 0.9F &&
                          sampling.sampling_overrides.top_k == 20 &&
                          sampling.sampling_overrides.min_p == 0.1F &&
                          sampling.sampling_overrides.presence_penalty == 1.25F &&
                          sampling.sampling_overrides.frequency_penalty == -0.5F &&
                          sampling.sampling_overrides.seed == 0,
                      "server sampling flags did not preserve explicit values and zeros");
    bool oversized_top_k_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--top-k", "65"});
    } catch (const std::invalid_argument&) { oversized_top_k_rejected = true; }
    failures += check(oversized_top_k_rejected,
                      "server accepted top_k beyond the executable candidate domain");
    failures += check(parse({"ninfer-serve", "model.ninfer", "--top-k", "64"}).sampling_overrides.top_k == 64,
                      "server refused the widest top_k (64)");

    GenerationRequest request;
    request.max_tokens   = 1;
    const auto semantics = resolve_prompt_semantics(request, defaults);
    failures += check(!semantics.reasoning_effort && !semantics.enable_thinking &&
                          !semantics.reasoning_effort,
                      "omitted reasoning effort did not resolve to the template default");
    failures +=
        check(to_request_options(request, defaults, semantics, true).execution.allow_prefix_reuse,
              "resolved read-write cache policy did not reach Engine options");
    failures +=
        check(!to_request_options(request, defaults, semantics, false).execution.allow_prefix_reuse,
              "resolved disabled cache policy inherited external enablement");
    failures += check(
        !to_request_options(request, defaults, semantics, true).output.tolerant_tool_calls &&
            to_request_options(request, configured, semantics, true).output.tolerant_tool_calls,
        "--tolerant-tool-calls did not reach Engine output options");
    const ninfer::RequestOptions inherited_sampling =
        to_request_options(request, sampling, semantics, sampling.allow_prefix_reuse);
    failures += check(inherited_sampling.execution.sampling.temperature == 0.0F &&
                          inherited_sampling.execution.sampling.top_p == 0.9F &&
                          inherited_sampling.execution.sampling.seed == 0,
                      "server sampling overrides did not reach Engine options");
    request.sampling.temperature = 1.1;
    failures += check(to_request_options(request, sampling, semantics, sampling.allow_prefix_reuse)
                              .execution.sampling.temperature == 1.1F,
                      "request sampling override did not win over the server override");
    failures += check(
        to_request_options(request, thinking_budget, semantics, thinking_budget.allow_prefix_reuse)
                .execution.thinking.budget == 37,
        "thinking-enabled request did not inherit the server budget");
    request.enable_thinking = false;
    const auto non_thinking = resolve_prompt_semantics(request, thinking_budget);
    failures += check(!non_thinking.reasoning_effort,
                      "disabled thinking retained an effective reasoning effort");
    failures += check(!to_request_options(request, thinking_budget, non_thinking,
                                          thinking_budget.allow_prefix_reuse)
                           .execution.thinking.budget,
                      "non-thinking request inherited the server thinking budget");
    request.enable_thinking.reset();
    request.reasoning_effort   = RequestedReasoningEffort::Low;
    const auto explicit_effort = resolve_prompt_semantics(request, defaults);
    failures += check(explicit_effort.reasoning_effort == ninfer::ReasoningEffort::Low &&
                          explicit_effort.enable_thinking == true,
                      "explicit reasoning effort did not remain the effective effort");
    request.reasoning_effort.reset();
    failures += check(resolve_prompt_semantics(request, configured).preserve_thinking == true,
                      "server preserve-thinking default was not resolved");
    request.preserve_thinking = false;
    failures += check(resolve_prompt_semantics(request, configured).preserve_thinking == false,
                      "request preserve-thinking override did not win");

    // Client effort vocabularies are wider than the three rungs the maintained Qwen templates
    // accept: OpenAI and Claude Code send 'high', pi sends 'minimal' and 'max'. Those collapse
    // onto the nearest rung rather than making the template raise.
    const auto collapses = [&](RequestedReasoningEffort wire) {
        GenerationRequest aliased = GenerationRequest{};
        aliased.max_tokens        = 1;
        aliased.reasoning_effort  = wire;
        return resolve_prompt_semantics(aliased, defaults).reasoning_effort;
    };
    failures += check(collapses(RequestedReasoningEffort::Minimal) == ninfer::ReasoningEffort::Low,
                      "'minimal' did not collapse onto the template's low rung");
    failures += check(collapses(RequestedReasoningEffort::High) == ninfer::ReasoningEffort::XHigh,
                      "'high' did not collapse onto the template's xhigh rung");
    failures += check(collapses(RequestedReasoningEffort::Max) == ninfer::ReasoningEffort::XHigh,
                      "'max' did not collapse onto the template's xhigh rung");
    failures += check(collapses(RequestedReasoningEffort::Medium) == ninfer::ReasoningEffort::Medium,
                      "'medium' did not pass through unchanged");
    failures += check(collapses(RequestedReasoningEffort::None) == ninfer::ReasoningEffort::None,
                      "'none' did not pass through unchanged");

    failures +=
        check(serve_usage_text("ninfer-serve").find("--no-prefix-reuse") != std::string::npos,
              "serve help omits --no-prefix-reuse");
    failures +=
        check(serve_usage_text("ninfer-serve").find("--host-context-mib") != std::string::npos,
              "serve help omits context-cache capacities");

    // --devices selects the ordered CUDA devices the model's pipeline stages run on. Only the shape
    // is parsed here; matching compute capability is the engine's to validate, because it needs real
    // devices.
    failures += check(parse({"ninfer-serve", "model.ninfer"}).devices.empty(),
                      "devices defaulted to a non-empty list");
    const ServeOptions one_device = parse({"ninfer-serve", "model.ninfer", "--devices", "3"});
    failures += check(one_device.devices.size() == 1 && one_device.devices[0] == 3,
                      "--devices with one entry did not reach serving options");
    const ServeOptions pair = parse({"ninfer-serve", "model.ninfer", "--devices", "1,2"});
    failures += check(pair.devices.size() == 2 && pair.devices[0] == 1 && pair.devices[1] == 2,
                      "--devices did not preserve the ordered pair");
    const ServeOptions triple = parse({"ninfer-serve", "model.ninfer", "--devices", "0,1,2"});
    failures += check(triple.devices.size() == 3 && triple.devices[2] == 2,
                      "--devices did not accept more than two stages");

    for (const auto& [value, why] : std::vector<std::pair<std::string, const char*>>{
             {"0,1,2,3,4,5,6,7,8", "more devices than a context holds"},
             {"", "an empty list"},
             {"1,", "a trailing comma"}}) {
        bool rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--devices", value});
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, why);
    }

    // "0,0" is deliberately permitted: it puts both ranks on one card so the split path can be
    // exercised on a single-GPU machine.
    const ServeOptions same_card = parse({"ninfer-serve", "model.ninfer", "--devices", "0,0"});
    failures += check(same_card.devices.size() == 2 && same_card.devices[0] == 0 &&
                           same_card.devices[1] == 0,
                      "--devices 0,0 was not accepted for single-card split coverage");

    // --stage-layers gives the layers per stage, one count per device.
    const ServeOptions staged =
        parse({"ninfer-serve", "model.ninfer", "--devices", "0,0", "--stage-layers", "20,44"});
    failures += check(staged.stage_layers == std::vector<std::uint32_t>({20, 44}),
                      "--stage-layers did not reach serving options");
    bool stage_layers_alone_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--stage-layers", "20,44"});
    } catch (const std::invalid_argument&) { stage_layers_alone_rejected = true; }
    failures += check(stage_layers_alone_rejected,
                      "--stage-layers without a multi-device split was accepted");
    bool zero_stage_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--devices", "0,0", "--stage-layers", "0,64"});
    } catch (const std::invalid_argument&) { zero_stage_rejected = true; }
    failures += check(zero_stage_rejected, "a stage with no layers was accepted");

    bool exclusive_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--device", "0", "--devices", "0,1"});
    } catch (const std::invalid_argument&) { exclusive_rejected = true; }
    failures += check(exclusive_rejected, "--device and --devices were accepted together");

    failures += check(serve_usage_text("ninfer-serve").find("--devices") != std::string::npos,
                      "serve help omits --devices");
    failures += check(serve_usage_text("ninfer-serve").find("device-state=max-concurrency") !=
                          std::string::npos,
                      "serve help omits context-cache defaults");
    failures +=
        check(serve_usage_text("ninfer-serve").find("--preserve-thinking") != std::string::npos,
              "serve help omits --preserve-thinking");
    failures +=
        check(serve_usage_text("ninfer-serve").find("--tolerant-tool-calls repairs") !=
                  std::string::npos,
              "serve help does not explain --tolerant-tool-calls");
    failures += check(serve_usage_text("ninfer-serve").find("--default-thinking-budget") !=
                          std::string::npos,
                      "serve help omits --default-thinking-budget");
    failures += check(serve_usage_text("ninfer-serve").find("--vision") != std::string::npos,
                      "serve help omits --vision");
    failures +=
        check(serve_usage_text("ninfer-serve").find("--log-stats-interval-ms") != std::string::npos,
              "serve help omits --log-stats-interval-ms");
    failures += check(serve_usage_text("ninfer-serve").find("--log-level") != std::string::npos,
                      "serve help omits the log-level control");
    failures += check(serve_usage_text("ninfer-serve").find("--media-preprocess-threads") !=
                          std::string::npos,
                      "serve help omits media preparation controls");
    failures += check(serve_usage_text("ninfer-serve").find("--kv-capacity") != std::string::npos,
                      "serve help omits --kv-capacity");
    failures += check(serve_usage_text("ninfer-serve").find("--response-store-max-mib") !=
                          std::string::npos,
                      "serve help omits Responses store limits");
    failures +=
        check(serve_usage_text("ninfer-serve").find("--context-cost-presets") != std::string::npos,
              "serve help omits external context-cost presets");
    failures += check(serve_usage_text("ninfer-serve").find("metadata.name") != std::string::npos,
                      "serve help omits the artifact-derived model id default");

    const ServeOptions inherited =
        parse({"ninfer-serve", "model.ninfer", "--max-context", "16384"});
    failures += check(inherited.kv_capacity.mode == ninfer::KvCapacityMode::Explicit &&
                          inherited.kv_capacity.explicit_tokens == 16384,
                      "omitted --kv-capacity did not follow --max-context");

    const ServeOptions automatic = parse({"ninfer-serve", "model.ninfer", "--kv-capacity", "auto"});
    failures += check(automatic.kv_capacity.mode == ninfer::KvCapacityMode::Automatic &&
                          automatic.kv_capacity.explicit_tokens == 0 &&
                          automatic.kv_capacity.automatic_headroom_bytes ==
                              ninfer::kDefaultKvCapacityHeadroomBytes,
                      "--kv-capacity auto did not select automatic sizing");

    const ServeOptions fitted =
        parse({"ninfer-serve", "model.ninfer", "--max-context", "188416", "--kv-capacity", "188416",
               "--fit-context", "32768"});
    failures += check(fitted.fit_context_floor == 32768 &&
                          make_engine_options(fitted).fit_context_floor == 32768 &&
                          parse({"ninfer-serve", "model.ninfer"}).fit_context_floor == 0,
                      "--fit-context did not reach the Engine options or is on by default");
    const ServeOptions headroom_fit =
        parse({"ninfer-serve", "model.ninfer", "--max-context", "188416", "--kv-capacity", "188416",
               "--fit-context", "32768", "--vram-headroom-mib", "64"});
    failures += check(ninfer::fit_context_headroom_bytes(make_engine_options(headroom_fit)) ==
                              (64ULL << 20) &&
                          ninfer::fit_context_headroom_bytes(make_engine_options(fitted)) ==
                              ninfer::kFitContextHeadroomBytes,
                      "--vram-headroom-mib did not replace the context fit's spare memory");
    failures += check(serve_rejects({"ninfer-serve", "model.ninfer", "--max-context", "16384",
                                     "--fit-context", "32768"},
                                    "must not exceed --max-context"),
                      "--fit-context accepted a floor above the context");
    failures += check(serve_rejects({"ninfer-serve", "model.ninfer", "--max-context", "65536",
                                     "--kv-capacity", "auto", "--fit-context", "32768"},
                                    "--kv-capacity"),
                      "--fit-context accepted an automatic KV pool");
    failures += check(serve_rejects({"ninfer-serve", "model.ninfer", "--max-context", "65536",
                                     "--kv-capacity", "131072", "--fit-context", "32768"},
                                    "--kv-capacity"),
                      "--fit-context accepted a KV pool other than the context");
    failures += check(serve_rejects({"ninfer-serve", "model.ninfer", "--fit-context", "0"},
                                    "positive"),
                      "--fit-context accepted zero");
    failures += check(serve_usage_text("ninfer-serve").find("--fit-context") != std::string::npos,
                      "serve help omits --fit-context");

    const ServeOptions logged = parse({"ninfer-serve", "model.ninfer", "--request-log-jsonl",
                                       "requests.jsonl", "--api-key", "do-not-log"});
    failures += check(logged.request_log_jsonl == "requests.jsonl",
                      "--request-log-jsonl did not preserve its path");
    failures +=
        check(serve_usage_text("ninfer-serve").find("--request-log-jsonl") != std::string::npos,
              "serve help omits --request-log-jsonl");
    bool secret_present    = false;
    bool redaction_present = false;
    for (const std::string& argument : logged.startup_argv) {
        secret_present    = secret_present || argument == "do-not-log";
        redaction_present = redaction_present || argument == "<redacted>";
    }
    failures += check(!secret_present, "startup argv retained the API key");
    failures += check(redaction_present, "startup argv omitted the API-key redaction marker");

    if (failures == 0) { std::cout << "ok\n"; }

    {
        const ServeOptions overlay =
            parse({"ninfer-serve", "model.ninfer", "--vision", "--vision-residency", "overlay",
                   "--vision-max-merged", "12288"});
        failures += check(overlay.vision_residency == ninfer::VisionResidency::Overlay,
                          "--vision-residency overlay did not select overlay residency");
        failures += check(overlay.vision_max_merged_tokens == 12288U,
                          "--vision-max-merged did not set the merged-token budget");
        const ServeOptions resident = parse({"ninfer-serve", "model.ninfer", "--vision"});
        failures += check(resident.vision_residency == ninfer::VisionResidency::Resident,
                          "vision residency does not default to resident");
        failures += check(resident.vision_max_merged_tokens == 16384U,
                          "vision merged-token budget does not default to the item maximum");
        bool overlay_without_vision_rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--vision-residency", "overlay"});
        } catch (const std::invalid_argument&) { overlay_without_vision_rejected = true; }
        failures += check(overlay_without_vision_rejected,
                          "--vision-residency overlay without --vision was accepted");
        bool small_budget_rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--vision", "--vision-max-merged", "32"});
        } catch (const std::invalid_argument&) { small_budget_rejected = true; }
        failures += check(small_budget_rejected, "--vision-max-merged 32 was accepted");
        bool unknown_mode_rejected = false;
        try {
            (void)parse(
                {"ninfer-serve", "model.ninfer", "--vision", "--vision-residency", "sometimes"});
        } catch (const std::invalid_argument&) { unknown_mode_rejected = true; }
        failures += check(unknown_mode_rejected, "--vision-residency sometimes was accepted");
    }

    {
        const ServeOptions grafted = parse({"ninfer-serve", "model.ninfer", "--graft",
                                            "product=C:/grafts/p.bin", "--graft", "b=b.bin"});
        failures += check(grafted.grafts.size() == 2 && grafted.grafts[0].name == "product" &&
                              grafted.grafts[0].path == "C:/grafts/p.bin" &&
                              grafted.grafts[1].name == "b",
                          "--graft NAME=PATH was not parsed in order");
        for (const char* malformed : {"product", "=p.bin", "product="}) {
            bool rejected = false;
            try {
                (void)parse({"ninfer-serve", "model.ninfer", "--graft", malformed});
            } catch (const std::invalid_argument&) { rejected = true; }
            failures += check(rejected, "malformed --graft was accepted");
        }

        GenerationRequest graft_request;
        graft_request.max_tokens = 1;
        graft_request.graft      = "product";
        failures += check(resolve_prompt_semantics(graft_request, grafted).graft == "product" &&
                              to_prompt_input(graft_request,
                                              resolve_prompt_semantics(graft_request, grafted), {})
                                      .options.graft == "product",
                          "a loaded graft did not reach the Engine prompt options");
        std::string unknown_code;
        try {
            (void)resolve_prompt_semantics(graft_request, defaults);
        } catch (const ApiException& error) { unknown_code = error.error().code; }
        failures += check(unknown_code == "unknown_graft",
                          "a graft the server did not load was not rejected");

        // Inkling-2 serves one graft per request: a '+'-joined default is refused at startup there,
        // kept for other routes, and a single default is fine everywhere.
        const ServeOptions combined = parse({"ninfer-serve", "model.ninfer", "--graft", "a=a.bin",
                                             "--graft", "b=b.bin", "--default-graft", "a+b"});
        bool combined_refused = false;
        try {
            validate_route_defaults(combined, "inkling2");
        } catch (const std::invalid_argument&) { combined_refused = true; }
        bool others_ok = true, single_ok = true;
        try {
            validate_route_defaults(combined, "qwen3_5");
        } catch (const std::invalid_argument&) { others_ok = false; }
        const ServeOptions single = parse({"ninfer-serve", "model.ninfer", "--graft", "a=a.bin",
                                           "--default-graft", "a"});
        try {
            validate_route_defaults(single, "inkling2");
        } catch (const std::invalid_argument&) { single_ok = false; }
        failures += check(combined_refused && others_ok && single_ok,
                          "an Inkling-2 '+' --default-graft was not refused, or another default was");
        graft_request.graft.reset();
        failures += check(resolve_prompt_semantics(graft_request, grafted).graft.empty(),
                          "a request without a graft selected one with no default configured");
        graft_request.graft = "";
        failures += check(resolve_prompt_semantics(graft_request, grafted).graft.empty(),
                          "an empty graft selected one");
    }

    {
        const ServeOptions with_default =
            parse({"ninfer-serve", "model.ninfer", "--default-graft", "b", "--graft",
                   "product=p.bin", "--graft", "b=b.bin"});
        failures += check(with_default.default_graft == "b",
                          "--default-graft was not parsed independent of --graft order");

        GenerationRequest request;
        request.max_tokens = 1;
        failures += check(resolve_prompt_semantics(request, with_default).graft == "b",
                          "a request without a graft did not take the server default");
        request.graft = std::string{};
        failures += check(resolve_prompt_semantics(request, with_default).graft.empty(),
                          "an empty graft did not opt out of the server default");
        request.graft = "product";
        failures += check(resolve_prompt_semantics(request, with_default).graft == "product",
                          "an explicit graft did not override the server default");
        request.graft = "missing";
        std::string unknown_code;
        try {
            (void)resolve_prompt_semantics(request, with_default);
        } catch (const ApiException& error) { unknown_code = error.error().code; }
        failures += check(unknown_code == "unknown_graft",
                          "an unknown explicit graft was accepted under a server default");

        for (const std::vector<std::string>& invalid : {
                 std::vector<std::string>{"ninfer-serve", "model.ninfer", "--default-graft", "b"},
                 std::vector<std::string>{"ninfer-serve", "model.ninfer", "--graft", "a=a.bin",
                                          "--default-graft", "b"},
                 std::vector<std::string>{"ninfer-serve", "model.ninfer", "--graft", "a=a.bin",
                                          "--default-graft", ""}}) {
            bool rejected = false;
            try {
                (void)parse(invalid);
            } catch (const std::invalid_argument&) { rejected = true; }
            failures += check(rejected, "--default-graft naming no loaded graft was accepted");
        }
    }
    {
        // '+' joins graft names (a prompt graft and a control vector): every name must be loaded;
        // which kinds may combine is the model's to decide. '+' is never part of a name.
        const ServeOptions joined =
            parse({"ninfer-serve", "model.ninfer", "--graft", "persona=p.bin", "--graft",
                   "uncensored=u.gguf", "--default-graft", "persona+uncensored"});
        failures += check(joined.default_graft == "persona+uncensored",
                          "a '+' --default-graft was not kept as given");
        GenerationRequest request;
        request.max_tokens = 1;
        failures += check(resolve_prompt_semantics(request, joined).graft == "persona+uncensored",
                          "a request without a graft did not take a '+' server default");
        request.graft = "uncensored+persona";
        failures += check(resolve_prompt_semantics(request, joined).graft == "uncensored+persona",
                          "a '+' request selection did not reach the Engine");
        request.graft = "persona+missing";
        std::string unknown_code;
        try {
            (void)resolve_prompt_semantics(request, joined);
        } catch (const ApiException& error) { unknown_code = error.error().code; }
        failures += check(unknown_code == "unknown_graft",
                          "a '+' selection with an unloaded name was accepted");
        failures += check(graft_selection_names("a+b") == std::vector<std::string>{"a", "b"} &&
                              graft_selection_names("a") == std::vector<std::string>{"a"} &&
                              graft_selection_names("").empty() &&
                              graft_selection_names("a+") == std::vector<std::string>{"a", ""},
                          "graft_selection_names split wrongly");
        for (const std::vector<std::string>& invalid : {
                 std::vector<std::string>{"ninfer-serve", "model.ninfer", "--graft", "a+b=a.bin"},
                 std::vector<std::string>{"ninfer-serve", "model.ninfer", "--graft", "a=a.bin",
                                          "--graft", "a=b.gguf"},
                 std::vector<std::string>{"ninfer-serve", "model.ninfer", "--graft", "a=a.bin",
                                          "--default-graft", "a+"},
                 std::vector<std::string>{"ninfer-serve", "model.ninfer", "--graft", "a=a.bin",
                                          "--default-graft", "a+b"}}) {
            bool rejected = false;
            try {
                (void)parse(invalid);
            } catch (const std::invalid_argument&) { rejected = true; }
            failures += check(rejected, "a '+' graft name, a duplicate --graft or a bad '+' default was accepted");
        }
    }


    {
        // --lora NAME=PATH (repeatable) and --default-lora, resolved like grafts.
        const ServeOptions adapted =
            parse({"ninfer-serve", "model.ninfer", "--default-lora", "pi", "--lora",
                   "pi=/m/loras/pi", "--lora", "other=o"});
        failures += check(adapted.loras.size() == 2 && adapted.loras[0].name == "pi" &&
                              adapted.loras[0].path == "/m/loras/pi" &&
                              adapted.loras[1].name == "other" && adapted.default_lora == "pi",
                          "--lora NAME=PATH / --default-lora were not parsed in order");
        for (const std::vector<std::string>& invalid : {
                 std::vector<std::string>{"ninfer-serve", "model.ninfer", "--lora", "pi"},
                 std::vector<std::string>{"ninfer-serve", "model.ninfer", "--lora", "=p"},
                 std::vector<std::string>{"ninfer-serve", "model.ninfer", "--lora", "pi="},
                 std::vector<std::string>{"ninfer-serve", "model.ninfer", "--lora", "a=a", "--lora",
                                          "a=b"},
                 std::vector<std::string>{"ninfer-serve", "model.ninfer", "--default-lora", "pi"},
                 std::vector<std::string>{"ninfer-serve", "model.ninfer", "--lora", "a=a",
                                          "--default-lora", ""}}) {
            bool rejected = false;
            try {
                (void)parse(invalid);
            } catch (const std::invalid_argument&) { rejected = true; }
            failures += check(rejected, "an invalid --lora / --default-lora was accepted");
        }
        {
            std::vector<std::string> nine{"ninfer-serve", "model.ninfer"};
            for (int i = 0; i < 9; ++i) {
                nine.push_back("--lora");
                nine.push_back("a" + std::to_string(i) + "=p");
            }
            bool rejected = false;
            try {
                (void)parse(nine);
            } catch (const std::invalid_argument&) { rejected = true; }
            failures += check(rejected, "a ninth --lora was accepted");
        }

        GenerationRequest request;
        request.max_tokens = 1;
        failures += check(resolve_prompt_semantics(request, adapted).lora == "pi" &&
                              to_prompt_input(request, resolve_prompt_semantics(request, adapted), {})
                                      .options.lora == "pi",
                          "a request without a lora did not take the server default to the Engine");
        request.lora = std::string{};
        failures += check(resolve_prompt_semantics(request, adapted).lora.empty(),
                          "an empty lora did not opt out of the server default");
        request.lora = "other";
        failures += check(resolve_prompt_semantics(request, adapted).lora == "other",
                          "an explicit lora did not override the server default");
        request.lora = "missing";
        std::string unknown_code;
        try {
            (void)resolve_prompt_semantics(request, adapted);
        } catch (const ApiException& error) { unknown_code = error.error().code; }
        failures += check(unknown_code == "unknown_lora", "an unknown lora was accepted");
        request.lora.reset();
        failures += check(resolve_prompt_semantics(request, defaults).lora.empty(),
                          "a server without adapters selected one");
    }

    {
        // /props reports what a request that states nothing actually inherits.
        const ninfer::ModelSamplingDefaults presets{
            .thinking     = {.temperature = 1.0F, .top_k = 20, .top_p = 0.95F},
            .non_thinking = {.temperature = 0.7F, .top_k = 20, .top_p = 0.8F,
                             .presence_penalty = 1.5F}};
        const ServeOptions served =
            parse({"ninfer-serve", "model.ninfer", "--max-context", "65536", "--max-concurrency",
                   "2", "--top-p", "0.9"});
        const nlohmann::json props = nlohmann::json::parse(make_props(
            served, ModelDescription{.id = "qwen", .max_model_len = 65536, .vision = true},
            presets));
        const nlohmann::json& settings = props.at("default_generation_settings");
        const nlohmann::json& params   = settings.at("params");
        failures += check(settings.at("n_ctx") == 65536 && props.at("total_slots") == 2 &&
                              props.at("model_alias") == "qwen" &&
                              props.at("model_path") == "model.ninfer",
                          "/props context, slots or identity mismatch");
        failures += check(params.at("n_predict") == -1 && params.at("max_tokens") == -1,
                          "/props did not report the remaining-context output default as -1");
        failures += check(params.at("temperature") == 1.0 && params.at("top_k") == 20 &&
                              params.at("top_p") == 0.9F && !params.contains("seed"),
                          "/props sampler is not the thinking preset under process overrides");
        failures += check(props.at("modalities") ==
                              nlohmann::json{{"vision", true}, {"audio", false}},
                          "/props modalities mismatch");

        const ServeOptions capped =
            parse({"ninfer-serve", "model.ninfer", "--no-thinking", "--default-max-tokens",
                   "2048", "--greedy", "--seed", "7"});
        const nlohmann::json capped_params =
            nlohmann::json::parse(
                make_props(capped, ModelDescription{.id = "qwen", .max_model_len = 8192}, presets))
                .at("default_generation_settings")
                .at("params");
        failures += check(capped_params.at("n_predict") == 2048 &&
                              capped_params.at("temperature") == 0.0 &&
                              capped_params.at("presence_penalty") == 1.5F &&
                              capped_params.at("seed") == 7,
                          "/props did not follow --default-max-tokens, --no-thinking, --greedy "
                          "and --seed");

        // --max-output-tokens bounds every budget, so /props reports it as the effective cap.
        const auto predict = [&](std::vector<std::string> extra) {
            std::vector<std::string> args{"ninfer-serve", "model.ninfer"};
            args.insert(args.end(), extra.begin(), extra.end());
            return nlohmann::json::parse(
                       make_props(parse(args), ModelDescription{.id = "qwen", .max_model_len = 8192},
                                  presets))
                .at("default_generation_settings")
                .at("params")
                .at("n_predict");
        };
        failures += check(predict({"--max-output-tokens", "4096"}) == 4096 &&
                              predict({"--default-max-tokens", "2048", "--max-output-tokens",
                                       "4096"}) == 2048 &&
                              predict({"--default-max-tokens", "8000", "--max-output-tokens",
                                       "4096"}) == 4096,
                          "/props did not report the effective --max-output-tokens cap");
    }

    failures += config_strings_numbers_bools_arrays();
    failures += config_refuses_api_key();
    failures += config_unknown_key_names_file();
    failures += cli_overrides_file();
    failures += bool_without_negation_errors();
    failures += sources_recorded();
    failures += dropped_settings();
    failures += tuned_profile();
    failures += preferences();
    failures += config_relative_paths_follow_cwd();
    failures += config_router_model_arguments();
    failures += shipped_profiles_parse();
    std::filesystem::remove_all(config_directory());

    return failures == 0 ? 0 : 1;
}
