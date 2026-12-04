cmake_minimum_required(VERSION 3.20)
project(laoyaoInfer LANGUAGES CXX)

find_package(Threads REQUIRED)
add_library(laoyao_request STATIC
    csrc/scheduler/request/active_request/active_request.cpp
    csrc/scheduler/request/active_request/active_request_table.cpp
    csrc/scheduler/request/request_io/request_io.cpp
)
target_compile_features(laoyao_request PUBLIC cxx_std_20)
target_include_directories(laoyao_request PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/csrc")
target_link_libraries(laoyao_request PRIVATE Threads::Threads)
set_target_properties(laoyao_request PROPERTIES CXX_EXTENSIONS OFF)

include(CTest)
add_subdirectory(csrc/config)
add_subdirectory(csrc/kv_manager)
add_subdirectory(csrc/scheduler/request/request_io/server)

add_library(laoyao_scheduler STATIC
    csrc/scheduler/scheduler.cpp
    csrc/scheduler/batching/scheduling_policy.cpp
    csrc/scheduler/in_flight_steps.cpp
)
target_link_libraries(laoyao_scheduler PUBLIC laoyao_request laoyao_kv_manager)
set_target_properties(laoyao_scheduler PROPERTIES CXX_EXTENSIONS OFF)

add_executable(laoyao-infer csrc/main.cpp)
target_link_libraries(laoyao-infer PRIVATE laoyao_config laoyao_request_server laoyao_scheduler)
set_target_properties(laoyao-infer PROPERTIES CXX_EXTENSIONS OFF)

if(BUILD_TESTING)
    add_executable(scheduling_policy_test tests/scheduler/batching/scheduling_policy_test.cpp)
    target_link_libraries(scheduling_policy_test PRIVATE laoyao_scheduler)
    add_test(NAME scheduler.scheduling_policy COMMAND scheduling_policy_test)

    add_executable(in_flight_steps_test tests/scheduler/in_flight_steps_test.cpp)
    target_link_libraries(in_flight_steps_test PRIVATE laoyao_scheduler)
    add_test(NAME scheduler.in_flight_steps COMMAND in_flight_steps_test)

    add_executable(scheduler_step_test tests/scheduler/scheduler_step_test.cpp)
    target_link_libraries(scheduler_step_test PRIVATE laoyao_scheduler)
    add_test(NAME scheduler.step COMMAND scheduler_step_test)

    add_executable(request_test tests/scheduler/request/active_request_test.cpp)
    target_link_libraries(request_test PRIVATE laoyao_request)
    add_test(NAME scheduler.request COMMAND request_test)

    add_executable(request_io_test tests/scheduler/request/request_io_test.cpp)
    target_link_libraries(request_io_test PRIVATE laoyao_request Threads::Threads)
    add_test(NAME scheduler.request_io COMMAND request_io_test)
    set_tests_properties(scheduler.request_io PROPERTIES TIMEOUT 30)

    if(UNIX)
        add_executable(scheduler_test tests/scheduler/scheduler_test.cpp)
        target_link_libraries(scheduler_test PRIVATE laoyao_request_proto)
        add_dependencies(scheduler_test laoyao-infer)
        add_test(NAME scheduler.instance COMMAND sh "${CMAKE_CURRENT_SOURCE_DIR}/tests/scheduler/run_instance_test.sh"
            "$<TARGET_FILE:laoyao-infer>" "$<TARGET_FILE:scheduler_test>")
        set_tests_properties(scheduler.instance PROPERTIES TIMEOUT 30)
    endif()
endif()
