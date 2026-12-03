#pragma once

#include <cstdio>
#include <cstdlib>

namespace laoyao::infer::test {

inline void check(bool ok, const char* expression, const char* file, int line) {
    if (!ok) {
        std::fprintf(stderr, "%s:%d: %s\n", file, line, expression);
        std::abort();
    }
}

}  // namespace laoyao::infer::test

#define CHECK(...) ::laoyao::infer::test::check(static_cast<bool>((__VA_ARGS__)), #__VA_ARGS__, __FILE__, __LINE__)
