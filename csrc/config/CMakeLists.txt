find_package(yaml-cpp CONFIG QUIET)
if(NOT TARGET yaml-cpp::yaml-cpp AND NOT TARGET yaml-cpp)
    include(FetchContent)
    if(POLICY CMP0135)
        cmake_policy(SET CMP0135 NEW)
    endif()
    set(YAML_CPP_BUILD_TESTS OFF)
    set(YAML_CPP_BUILD_TOOLS OFF)
    set(YAML_CPP_BUILD_CONTRIB OFF)
    FetchContent_Declare(yaml-cpp
        URL https://codeload.github.com/jbeder/yaml-cpp/tar.gz/refs/tags/yaml-cpp-0.9.0
        URL_HASH SHA256=25cb043240f828a8c51beb830569634bc7ac603978e0f69d6b63558dadefd49a
    )
    FetchContent_MakeAvailable(yaml-cpp)
endif()
if(NOT TARGET yaml-cpp::yaml-cpp)
    add_library(yaml-cpp::yaml-cpp ALIAS yaml-cpp)
endif()

add_library(laoyao_config STATIC server_args.cpp options.cpp groups/scheduler_args.cpp groups/parallel_args.cpp groups/monitor_args.cpp groups/engine_args.cpp groups/kv_manager_args.cpp groups/kv_transfer_args.cpp)
target_compile_features(laoyao_config PUBLIC cxx_std_20)
target_include_directories(laoyao_config PUBLIC "${PROJECT_SOURCE_DIR}/csrc")
target_link_libraries(laoyao_config PUBLIC yaml-cpp::yaml-cpp)
set_target_properties(laoyao_config PROPERTIES CXX_EXTENSIONS OFF)

if(BUILD_TESTING)
    add_executable(server_args_test "${PROJECT_SOURCE_DIR}/tests/config/server_args_test.cpp")
    target_link_libraries(server_args_test PRIVATE laoyao_config)
    add_test(NAME config.server_args COMMAND server_args_test
        "${PROJECT_SOURCE_DIR}/tests/config/server_args_test.yaml"
        "${PROJECT_SOURCE_DIR}/tests/config/grouped_args_test.yaml")
    set_tests_properties(config.server_args PROPERTIES ENVIRONMENT "LAOYAO_CONFIG_TEST_COUNT=7")
endif()
