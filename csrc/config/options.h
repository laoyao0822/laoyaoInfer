#pragma once

#include <yaml-cpp/yaml.h>

#include <functional>
#include <initializer_list>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>

namespace laoyao::infer {

// 注册项借用字段引用，字段自身持有最终配置值。
class Options {
public:
    template <class T>
    void add_arg(std::string group, std::string name, T& field) {
        check_yaml_group(group);
        bind("--" + name, Source::Argument, field);
        yaml_keys_[std::move(group)].insert(std::move(name));
    }

    template <class T>
    void add_arg(std::string name, T& field, std::initializer_list<std::string> former_groups = {}) {
        if (yaml_keys_.contains(name)) {
            throw std::logic_error("YAML key is already registered: " + name);
        }
        for (const auto& group : former_groups) {
            check_yaml_group(group, name);
        }
        bind("--" + name, Source::Argument, field);
        yaml_keys_.try_emplace(name);
        for (const auto& group : former_groups) {
            yaml_keys_[group].insert(name);
        }
    }

    template <class T>
    void add_env(std::string name, T& field) {
        bind(std::move(name), Source::Environment, field);
    }

    void parse(int argc, const char* const argv[]) const;

private:
    using Input = std::variant<std::string, YAML::Node>;
    using Inputs = std::map<std::string, Input>;
    enum class Source { Argument, Environment };
    struct Binding {
        Source source;
        std::function<bool(const Input&)> decode;
    };

    template <class T>
    void bind(std::string name, Source source, T& field) {
        static_assert(!std::is_same_v<T, std::string_view>, "configuration fields must own their strings");
        if (name == "--config" || bindings_.contains(name)) {
            throw std::logic_error("duplicate or reserved configuration binding: " + name);
        }
        if (!fields_.insert(&field).second) {
            throw std::logic_error("configuration field already has an input: " + name);
        }
        auto decode = [&field](const Input& input) {
            constexpr bool scalar = std::is_arithmetic_v<T> || std::is_enum_v<T> || std::is_same_v<T, std::string>;
            return YAML::convert<T>::decode(as_node(input, scalar), field);
        };
        bindings_.emplace(std::move(name), Binding{source, decode});
    }

    static YAML::Node as_node(const Input& input, bool scalar);
    void check_yaml_group(const std::string& group, std::string_view root_key = {}) const;
    Inputs read_yaml(const std::string& path) const;

    std::map<std::string, Binding> bindings_;
    // 根键对应一个字段时集合为空，对应分组时集合保存该组的字段名。
    std::map<std::string, std::set<std::string>> yaml_keys_;
    std::set<const void*> fields_;
};

}  // namespace laoyao::infer
