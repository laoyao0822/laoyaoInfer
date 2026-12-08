add_subdirectory(prefix_manager)

add_library(laoyao_kv_manager STATIC
    kv_layout.cpp
    kv_manager.cpp
    pool_reserver.cpp
    tiered_migrator.cpp
    kv_lease/migration_lease.cpp
    kv_lease/pending_kv.cpp
    kv_allocator/kv_allocator.cpp
    kv_allocator/gpu_allocator.cpp
)
target_link_libraries(laoyao_kv_manager PUBLIC laoyao_prefix_manager)
set_target_properties(laoyao_kv_manager PROPERTIES CXX_EXTENSIONS OFF)

if(BUILD_TESTING)
    add_executable(kv_allocator_test "${PROJECT_SOURCE_DIR}/tests/kv_manager/kv_allocator_test.cpp")
    target_link_libraries(kv_allocator_test PRIVATE laoyao_kv_manager)
    add_test(NAME kv_manager.allocator COMMAND kv_allocator_test)

    add_executable(request_kv_test "${PROJECT_SOURCE_DIR}/tests/kv_manager/request_kv_test.cpp")
    target_link_libraries(request_kv_test PRIVATE laoyao_kv_manager)
    add_test(NAME kv_manager.request_kv COMMAND request_kv_test)

    add_executable(kv_manager_test "${PROJECT_SOURCE_DIR}/tests/kv_manager/kv_manager_test.cpp")
    target_link_libraries(kv_manager_test PRIVATE laoyao_kv_manager)
    add_test(NAME kv_manager.requests COMMAND kv_manager_test)

    add_executable(tiered_allocator_eviction_test "${PROJECT_SOURCE_DIR}/tests/kv_manager/tiered_allocator_eviction_test.cpp")
    target_link_libraries(tiered_allocator_eviction_test PRIVATE laoyao_kv_manager)
    add_test(NAME kv_manager.tiered_eviction COMMAND tiered_allocator_eviction_test)
endif()
