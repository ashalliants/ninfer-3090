#include "serve/model_catalog.h"

#include <algorithm>
#include <cctype>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>

namespace ninfer::serve {
namespace {

std::string trim(std::string text) {
    const auto first = std::find_if_not(text.begin(), text.end(),
                                        [](unsigned char c) { return std::isspace(c) != 0; });
    const auto last  = std::find_if_not(text.rbegin(), text.rend(), [](unsigned char c) {
                          return std::isspace(c) != 0;
                       }).base();
    return first < last ? std::string(first, last) : std::string();
}

std::string lower(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return text;
}

std::string unquote(std::string value) {
    if (value.size() >= 2 && ((value.front() == '"' && value.back() == '"') ||
                              (value.front() == '\'' && value.back() == '\''))) {
        return value.substr(1, value.size() - 2);
    }
    return value;
}

bool is_artifact(const std::filesystem::path& path) {
    return path.extension() == ".ninfer" && std::filesystem::is_regular_file(path);
}

std::vector<std::string> split_aliases(const std::string& value) {
    std::vector<std::string> out;
    std::stringstream stream(value);
    for (std::string item; std::getline(stream, item, ',');) {
        item = trim(item);
        if (!item.empty()) { out.push_back(std::move(item)); }
    }
    return out;
}

// Keys a preset uses that are not serve options.
bool catalog_key(const std::string& key) {
    return key == "model" || key == "artifact" || key == "alias" || key == "alias-lora" ||
           key == "alias-graft" || key == "load-on-startup" || key == "stop-timeout" ||
           key == "version";
}

// Options the router itself owns. The registry applies them to every model alike, so a preset
// cannot set them per model (and a model's own option parser never sees them).
bool router_key(const std::string& key) {
    return key == "models-dir" || key == "models-preset" || key == "models-max" ||
           key == "models-autoload" || key == "no-models-autoload" ||
           key == "sleep-idle-seconds" || key == "unload-idle-seconds";
}

void check_key(const std::string& section, const std::string& key) {
    if (key.empty() || key.front() == '-') {
        throw std::invalid_argument("preset [" + section + "]: option '" + key +
                                    "' must be written without leading dashes");
    }
    // The router decides these for every model (main.cpp overwrites them), so a preset value
    // would be dropped silently -- an api-key most of all, leaving the router open.
    if (key == "api-key" || key == "admin-key" || key == "host" || key == "port" ||
        key == "model-id" || key == "allowed-host" || key == "history" ||
        key == "history-max-mib" || key == "reply-replay-mib") {
        throw std::invalid_argument("preset [" + section + "]: '" + key +
                                    "' is owned by the router; give it on the command line"
                                    " (a model's id is its section name)");
    }
    if (router_key(key)) {
        throw std::invalid_argument("preset [" + section + "]: '" + key +
                                    "' is a router option; give it on the command line");
    }
}

// Options whose value is itself a word like on or off (ninfer-serve parses it), so a preset's value is
// passed as given rather than read as a boolean flag.
bool takes_on_off_value(const std::string& key) {
    return key == "mxfp8-experts" || key == "dspark-adaptive";
}

void append_option(std::vector<std::string>& arguments, const std::string& key,
                   const std::string& value) {
    const std::string flag = "--" + key;
    const std::string word = lower(value);
    if (takes_on_off_value(key)) {
        arguments.push_back(flag);
        arguments.push_back(word);
    } else if (word == "true" || word == "on" || word == "yes") {
        arguments.push_back(flag);
    } else if (word == "false" || word == "off" || word == "no") {
        // A false flag leaves the option out; an explicit negation is its own key (no-...).
    } else {
        arguments.push_back(flag);
        arguments.push_back(value);
    }
}

// The names a model's arguments load with `flag` (--lora NAME=PATH, --graft NAME=PATH).
std::set<std::string> loaded_names(const std::vector<std::string>& arguments, const std::string& flag) {
    std::set<std::string> out;
    for (std::size_t i = 0; i < arguments.size(); ++i) {
        std::string value;
        if (arguments[i] == flag && i + 1 < arguments.size()) {
            value = arguments[i + 1];
        } else if (arguments[i].rfind(flag + "=", 0) == 0) {
            value = arguments[i].substr(flag.size() + 1);
        } else {
            continue;
        }
        const auto equals = value.find('=');
        if (equals != std::string::npos && equals > 0) { out.insert(value.substr(0, equals)); }
    }
    return out;
}

bool parse_bool(const std::string& section, const std::string& key, const std::string& value) {
    const std::string word = lower(value);
    if (word == "true" || word == "on" || word == "yes" || word == "1") { return true; }
    if (word == "false" || word == "off" || word == "no" || word == "0") { return false; }
    throw std::invalid_argument("preset [" + section + "]: " + key + " must be a boolean");
}

} // namespace

PresetFile parse_preset_file(const std::string& text) {
    PresetFile out;
    std::stringstream stream(text);
    std::size_t line_number      = 0;
    PresetFile::Section* current = nullptr;
    PresetFile::Section top{.name = "*", .entries = {}};
    for (std::string line; std::getline(stream, line);) {
        ++line_number;
        line = trim(line);
        if (line.empty() || line.front() == ';' || line.front() == '#') { continue; }
        if (line.front() == '[') {
            if (line.back() != ']' || line.size() < 3) {
                throw std::invalid_argument("preset line " + std::to_string(line_number) +
                                            ": malformed section header");
            }
            const std::string name = trim(line.substr(1, line.size() - 2));
            if (name.empty()) {
                throw std::invalid_argument("preset line " + std::to_string(line_number) +
                                            ": empty section name");
            }
            auto existing = std::find_if(out.sections.begin(), out.sections.end(),
                                         [&](const auto& section) { return section.name == name; });
            if (existing != out.sections.end()) {
                throw std::invalid_argument("preset line " + std::to_string(line_number) +
                                            ": duplicate section [" + name + "]");
            }
            out.sections.push_back({.name = name, .entries = {}});
            current = &out.sections.back();
            continue;
        }
        const auto equals = line.find('=');
        if (equals == std::string::npos) {
            throw std::invalid_argument("preset line " + std::to_string(line_number) +
                                        ": expected key = value");
        }
        const std::string key   = lower(trim(line.substr(0, equals)));
        const std::string value = unquote(trim(line.substr(equals + 1)));
        (current != nullptr ? *current : top).entries.emplace_back(key, value);
    }
    // Entries before any section (llama.cpp's `version = 1`) belong to the global section.
    if (!top.entries.empty()) {
        auto global = std::find_if(out.sections.begin(), out.sections.end(),
                                   [](const auto& section) { return section.name == "*"; });
        if (global == out.sections.end()) {
            out.sections.insert(out.sections.begin(), std::move(top));
        } else {
            global->entries.insert(global->entries.begin(), top.entries.begin(), top.entries.end());
        }
    }
    return out;
}

std::vector<CatalogModel> discover_models(const std::filesystem::path& directory) {
    if (!std::filesystem::is_directory(directory)) {
        throw std::invalid_argument("--models-dir is not a directory: " + directory.string());
    }
    std::vector<CatalogModel> out;
    for (const auto& entry : std::filesystem::directory_iterator(directory)) {
        if (is_artifact(entry.path())) {
            out.push_back({.id = entry.path().stem().string(), .artifact = entry.path()});
            continue;
        }
        if (!entry.is_directory()) { continue; }
        std::vector<std::filesystem::path> artifacts;
        for (const auto& inner : std::filesystem::directory_iterator(entry.path())) {
            if (is_artifact(inner.path())) { artifacts.push_back(inner.path()); }
        }
        if (artifacts.size() == 1) {
            out.push_back({.id = entry.path().filename().string(), .artifact = artifacts.front()});
        }
    }
    std::sort(out.begin(), out.end(),
              [](const CatalogModel& a, const CatalogModel& b) { return a.id < b.id; });
    return out;
}

std::vector<CatalogModel> build_catalog(const std::optional<std::filesystem::path>& models_dir,
                                        const std::optional<PresetFile>& preset,
                                        const std::vector<std::string>& command_line) {
    std::vector<CatalogModel> models;
    if (models_dir) { models = discover_models(*models_dir); }
    // Preset options as written, so a model's section can override the global one by key: a false
    // boolean emits no flag, so once flattened to arguments it could not undo an inherited true.
    using Entries = std::vector<std::pair<std::string, std::string>>;
    Entries global_entries;
    std::map<std::string, Entries> own_entries;
    if (preset) {
        for (const auto& section : preset->sections) {
            if (section.name != "*") { continue; }
            for (const auto& [key, value] : section.entries) {
                if (key == "alias-lora" || key == "alias-graft") {
                    throw std::invalid_argument("preset [*]: '" + key +
                                                "' belongs in a model's own section");
                }
                if (catalog_key(key)) { continue; }
                check_key(section.name, key);
                global_entries.emplace_back(key, value);
            }
        }
        for (const auto& section : preset->sections) {
            if (section.name == "*") { continue; }
            auto model = std::find_if(models.begin(), models.end(),
                                      [&](const CatalogModel& m) { return m.id == section.name; });
            if (model == models.end()) {
                models.push_back({.id = section.name});
                model = std::prev(models.end());
            }
            for (const auto& [key, value] : section.entries) {
                if (key == "model" || key == "artifact") {
                    model->artifact = value;
                } else if (key == "alias") {
                    const auto aliases = split_aliases(value);
                    model->aliases.insert(model->aliases.end(), aliases.begin(), aliases.end());
                } else if (key == "alias-lora" || key == "alias-graft") {
                    const auto equals = value.find('=');
                    const std::string alias =
                        equals == std::string::npos ? std::string() : trim(value.substr(0, equals));
                    const std::string name =
                        equals == std::string::npos ? std::string() : trim(value.substr(equals + 1));
                    if (alias.empty() || name.empty()) {
                        throw std::invalid_argument("preset [" + section.name + "]: " + key +
                                                    " must be ALIAS=NAME");
                    }
                    AliasFields& fields = model->alias_fields[alias];
                    std::optional<std::string>& slot =
                        key == "alias-lora" ? fields.lora : fields.graft;
                    if (slot) {
                        throw std::invalid_argument("preset [" + section.name + "]: " + key +
                                                    " sets '" + alias + "' twice");
                    }
                    slot = name;
                    if (std::find(model->aliases.begin(), model->aliases.end(), alias) ==
                        model->aliases.end()) {
                        model->aliases.push_back(alias);
                    }
                } else if (key == "load-on-startup") {
                    model->load_on_startup = parse_bool(section.name, key, value);
                } else if (!catalog_key(key)) {
                    check_key(section.name, key);
                    own_entries[model->id].emplace_back(key, value);
                }
            }
            if (model->artifact.empty()) {
                throw std::invalid_argument("preset [" + section.name +
                                            "] names no artifact (model = PATH) and no such model "
                                            "is in --models-dir");
            }
        }
    }
    std::set<std::string> seen;
    for (CatalogModel& model : models) {
        for (const std::string& name : [&] {
                 std::vector<std::string> names{model.id};
                 names.insert(names.end(), model.aliases.begin(), model.aliases.end());
                 return names;
             }()) {
            if (!seen.insert(name).second) {
                throw std::invalid_argument("model id or alias '" + name + "' is used twice");
            }
        }
        // Precedence, lowest first: the preset's global section, the model's own section, then the
        // command line. The option parser keeps the last value an option is given.
        const Entries& own = own_entries[model.id];
        std::vector<std::string> arguments;
        for (const auto& [key, value] : global_entries) {
            const bool overridden = std::any_of(
                own.begin(), own.end(), [&](const auto& entry) { return entry.first == key; });
            if (!overridden) { append_option(arguments, key, value); }
        }
        for (const auto& [key, value] : own) { append_option(arguments, key, value); }
        arguments.insert(arguments.end(), command_line.begin(), command_line.end());
        model.arguments = std::move(arguments);
        // An alias that names a LoRA or graft the model does not load would fail every request
        // that uses it, so it is refused here, before anything starts.
        const std::set<std::string> loras  = loaded_names(model.arguments, "--lora");
        const std::set<std::string> grafts = loaded_names(model.arguments, "--graft");
        for (const auto& [alias, fields] : model.alias_fields) {
            if (fields.lora && loras.count(*fields.lora) == 0) {
                throw std::invalid_argument("preset [" + model.id + "]: alias-lora " + alias + "=" +
                                            *fields.lora + " names a LoRA the model does not load"
                                            " (add lora = " + *fields.lora + "=PATH)");
            }
            if (fields.graft) {
                // A graft selection may join a prompt graft and a vector with '+'. Every part
                // counts, empty ones included ("u+", "+u", "u++v"): a request would refuse them.
                const std::string& selection = *fields.graft;
                for (std::size_t begin = 0;;) {
                    const std::size_t plus = selection.find('+', begin);
                    const std::string part =
                        selection.substr(begin, plus == std::string::npos ? plus : plus - begin);
                    if (part.empty()) {
                        throw std::invalid_argument("preset [" + model.id + "]: alias-graft " +
                                                    alias + "=" + selection +
                                                    " has an empty part around '+'");
                    }
                    if (grafts.count(part) == 0) {
                        throw std::invalid_argument(
                            "preset [" + model.id + "]: alias-graft " + alias + "=" + *fields.graft +
                            " names a graft the model does not load (add graft = " + part + "=PATH)");
                    }
                    if (plus == std::string::npos) { break; }
                    begin = plus + 1;
                }
            }
        }
    }
    if (models.empty()) {
        throw std::invalid_argument(
            "router mode found no models in --models-dir or --models-preset");
    }
    // An id travels in URL paths (the model's residency endpoint, /v1/models/{id}), so the
    // characters that would end or split a path segment are refused rather than escaped.
    for (const CatalogModel& model : models) {
        if (model.id.find_first_of("/?#%\\") != std::string::npos) {
            throw std::invalid_argument("model id '" + model.id +
                                        "' must not contain any of / ? # % \\");
        }
    }
    return models;
}

std::string store_directory_name(const std::string& id, bool escape_capitals) {
    std::string out;
    for (const char raw : id) {
        const unsigned char c = static_cast<unsigned char>(raw);
        const bool plain = (std::isalnum(c) != 0 && !(escape_capitals && std::isupper(c) != 0)) ||
                           c == '-' || c == '_';
        if (plain) {
            out.push_back(raw);
        } else {
            constexpr char kHex[] = "0123456789ABCDEF";
            out.push_back('%');
            out.push_back(kHex[c >> 4]);
            out.push_back(kHex[c & 15]);
        }
    }
    return out;
}

} // namespace ninfer::serve
