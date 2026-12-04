find_package(OpenSSL REQUIRED COMPONENTS Crypto)

add_library(laoyao_prefix_manager STATIC
    block_hash.cpp
    eviction_policy/lru_policy.cpp
    prefix_manager.cpp
    ../components/cache_group.cpp
    ../kv_lease/prefix_pin.cpp
)
target_compile_features(laoyao_prefix_manager PUBLIC cxx_std_20)
target_include_directories(laoyao_prefix_manager PUBLIC "${PROJECT_SOURCE_DIR}/csrc")
target_link_libraries(laoyao_prefix_manager PRIVATE OpenSSL::Crypto Threads::Threads)
set_target_properties(laoyao_prefix_manager PROPERTIES CXX_EXTENSIONS OFF)

if(BUILD_TESTING)
    add_executable(prefix_manager_test "${PROJECT_SOURCE_DIR}/tests/kv_manager/prefix_manager_test.cpp")
    target_link_libraries(prefix_manager_test PRIVATE laoyao_prefix_manager)
    add_test(NAME kv_manager.prefix_manager COMMAND prefix_manager_test)
endif()
