#include "config/options.h"

#include <cstdlib>
#include <optional>
#include <string_view>

namespace laoyao::infer {

YAML::Node Options::as_node(const Input& input, bool scalar) {
    if (const auto* node = std::get_if<YAML::Node>(&input)) {
        return *node;
    }
    const auto& text = std::get<std::string>(input);
    return scalar ? YAML::Node(text) : YAML::Load(text);
}

void Options::parse(int argc, const char* const argv[]) const {
    Inputs inputs;
    std::optional<std::string> config_path;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        const auto equal = arg.find('=');
        const std::string name(arg.substr(0, equal));
        const auto binding = bindings_.find(name);
        if (name != "--config" && (binding == bindings_.end() || binding->second.source != Source::Argument)) {
            throw std::invalid_argument("unknown option: " + name);
        }

        std::string value;
        if (equal != std::string_view::npos) {
            value = arg.substr(equal + 1);
        } else {
            if (i + 1 == argc || std::string_view(argv[i + 1]).starts_with("--")) {
                throw std::invalid_argument("missing value for " + name);
            }
            value = argv[++i];
        }
        if (name == "--config") {
            config_path = std::move(value);
        } else {
            inputs.insert_or_assign(name, std::move(value));
        }
    }

    if (config_path) {
        // merge 只填入命令行未指定的字段，与 --config 在命令行中的位置无关。
        inputs.merge(read_yaml(*config_path));
    }

    for (const auto& [name, binding] : bindings_) {
        if (binding.source == Source::Environment) {
            if (const char* value = std::getenv(name.c_str())) {
                inputs.emplace(name, std::string(value));
            }
        }
    }
    for (const auto& [name, value] : inputs) {
        try {
            if (!bindings_.at(name).decode(value)) {
                throw std::invalid_argument("invalid value for " + name);
            }
        } catch (const YAML::Exception& error) {
            throw std::invalid_argument(name + ": " + error.what());
        }
    }
}

void Options::check_yaml_group(const std::string& group, std::string_view root_key) const {
    const auto entry = yaml_keys_.find(group);
    if (group.empty() || group == root_key || (entry != yaml_keys_.end() && entry->second.empty())) {
        throw std::logic_error("invalid or conflicting YAML group: " + group);
    }
}

Options::Inputs Options::read_yaml(const std::string& path) const {
    try {
        const auto documents = YAML::LoadAllFromFile(path);
        if (documents.size() != 1 || !documents.front().IsMap()) {
            throw std::invalid_argument(path + ": expected one YAML configuration mapping");
        }
        Inputs inputs;
        auto store = [&](const std::string& name, const YAML::Node& value) {
            if (!inputs.emplace("--" + name, value).second) {
                throw std::invalid_argument(path + ": duplicate option " + name);
            }
        };
        for (const auto& section : documents.front()) {
            const auto name = section.first.as<std::string>();
            const auto entry = yaml_keys_.find(name);
            if (entry == yaml_keys_.end()) {
                throw std::invalid_argument(path + ": unknown configuration key " + name);
            }
            if (entry->second.empty()) {
                store(name, section.second);
                continue;
            }
            if (!section.second.IsMap()) {
                throw std::invalid_argument(path + ": expected a mapping for " + name);
            }
            for (const auto& item : section.second) {
                const auto key = item.first.as<std::string>();
                if (!entry->second.contains(key)) {
                    throw std::invalid_argument(path + ": unknown option " + name + "." + key);
                }
                store(key, item.second);
            }
        }
        return inputs;
    } catch (const YAML::Exception& error) {
        throw std::invalid_argument(path + ": " + error.what());
    }
}

}  // namespace laoyao::infer
