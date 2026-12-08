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
    csrc/scheduler/routing/dp_load_balancer.cpp
    csrc/scheduler/routing/domain_placement.cpp
    csrc/scheduler/routing/dp_router.cpp
    csrc/scheduler/in_flight_steps.cpp
)
target_link_libraries(laoyao_scheduler PUBLIC laoyao_request laoyao_kv_manager)
set_target_properties(laoyao_scheduler PROPERTIES CXX_EXTENSIONS OFF)

add_library(laoyao_engine STATIC
    csrc/engine/engine.cpp
    csrc/engine/topology/parallel_topology.cpp
    csrc/engine/topology/kv_pool_builder.cpp
    csrc/engine/planner/cuda_graph_planner.cpp
    csrc/engine/planner/kv_delta_planner.cpp
    csrc/engine/planner/kv_transfer_planner.cpp
    csrc/engine/planner/step_plan_pipeline.cpp
    csrc/engine/result/step_result_collector.cpp
    csrc/engine/worker_channel/in_process_worker_channel.cpp
    csrc/engine/worker_channel/wire_codec.cpp
)
if(UNIX)
    target_sources(laoyao_engine PRIVATE
        csrc/engine/worker_channel/ipc_worker_channel.cpp
        csrc/engine/worker_channel/shared_memory_region.cpp
    )
endif()
target_link_libraries(laoyao_engine PUBLIC laoyao_scheduler laoyao_kv_manager Threads::Threads)
set_target_properties(laoyao_engine PROPERTIES CXX_EXTENSIONS OFF)

add_library(laoyao_monitor STATIC
    csrc/monitor/instance_monitor.cpp
)
if(UNIX)
    target_sources(laoyao_monitor PRIVATE csrc/monitor/monitor_http_server.cpp)
endif()
target_compile_features(laoyao_monitor PUBLIC cxx_std_20)
target_include_directories(laoyao_monitor PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/csrc")
target_link_libraries(laoyao_monitor PRIVATE Threads::Threads)
set_target_properties(laoyao_monitor PROPERTIES CXX_EXTENSIONS OFF)

add_library(laoyao_runtime STATIC
    csrc/runtime/instance_runtime.cpp
)
target_link_libraries(laoyao_runtime PUBLIC laoyao_scheduler laoyao_engine laoyao_request_server laoyao_monitor Threads::Threads)
set_target_properties(laoyao_runtime PROPERTIES CXX_EXTENSIONS OFF)

add_executable(laoyao-infer csrc/main.cpp)
target_link_libraries(laoyao-infer PRIVATE laoyao_config laoyao_runtime)
set_target_properties(laoyao-infer PROPERTIES CXX_EXTENSIONS OFF)

if(BUILD_TESTING)
    add_executable(scheduling_policy_test tests/scheduler/batching/scheduling_policy_test.cpp)
    target_link_libraries(scheduling_policy_test PRIVATE laoyao_scheduler)
    add_test(NAME scheduler.scheduling_policy COMMAND scheduling_policy_test)

    add_executable(dp_load_balancer_test tests/scheduler/routing/dp_load_balancer_test.cpp)
    target_link_libraries(dp_load_balancer_test PRIVATE laoyao_scheduler)
    add_test(NAME scheduler.dp_load_balancer COMMAND dp_load_balancer_test)

    add_executable(in_flight_steps_test tests/scheduler/in_flight_steps_test.cpp)
    target_link_libraries(in_flight_steps_test PRIVATE laoyao_scheduler)
    add_test(NAME scheduler.in_flight_steps COMMAND in_flight_steps_test)

    add_executable(scheduler_step_test tests/scheduler/scheduler_step_test.cpp)
    target_link_libraries(scheduler_step_test PRIVATE laoyao_scheduler)
    add_test(NAME scheduler.step COMMAND scheduler_step_test)

    add_executable(multi_dp_scheduler_test tests/scheduler/multi_dp_scheduler_test.cpp)
    target_link_libraries(multi_dp_scheduler_test PRIVATE laoyao_runtime)
    add_test(NAME scheduler.multi_dp COMMAND multi_dp_scheduler_test)

    add_executable(runtime_test tests/runtime/runtime_test.cpp)
    target_link_libraries(runtime_test PRIVATE laoyao_runtime laoyao_request_proto)
    add_test(NAME runtime.instance COMMAND runtime_test)
    set_tests_properties(runtime.instance PROPERTIES TIMEOUT 30)

    add_executable(kv_pool_builder_test tests/engine/kv_pool_builder_test.cpp)
    target_link_libraries(kv_pool_builder_test PRIVATE laoyao_engine)
    add_test(NAME engine.kv_pool_builder COMMAND kv_pool_builder_test)

    add_executable(kv_delta_planner_test tests/engine/kv_delta_planner_test.cpp)
    target_link_libraries(kv_delta_planner_test PRIVATE laoyao_engine)
    add_test(NAME engine.kv_delta_planner COMMAND kv_delta_planner_test)

    add_executable(kv_transfer_planner_test tests/engine/kv_transfer_planner_test.cpp)
    target_link_libraries(kv_transfer_planner_test PRIVATE laoyao_engine laoyao_monitor)
    add_test(NAME engine.kv_transfer_planner COMMAND kv_transfer_planner_test)

    add_executable(cuda_graph_planner_test tests/engine/cuda_graph_planner_test.cpp)
    target_link_libraries(cuda_graph_planner_test PRIVATE laoyao_engine)
    add_test(NAME engine.cuda_graph_planner COMMAND cuda_graph_planner_test)

    add_executable(engine_test tests/engine/engine_test.cpp)
    target_link_libraries(engine_test PRIVATE laoyao_engine)
    add_test(NAME engine.engine COMMAND engine_test)

    add_executable(request_test tests/scheduler/request/active_request_test.cpp)
    target_link_libraries(request_test PRIVATE laoyao_request)
    add_test(NAME scheduler.request COMMAND request_test)

    add_executable(request_io_test tests/scheduler/request/request_io_test.cpp)
    target_link_libraries(request_io_test PRIVATE laoyao_request Threads::Threads)
    add_test(NAME scheduler.request_io COMMAND request_io_test)
    set_tests_properties(scheduler.request_io PROPERTIES TIMEOUT 30)

    if(UNIX)
        add_executable(monitor_test tests/monitor/monitor_test.cpp)
        target_link_libraries(monitor_test PRIVATE laoyao_runtime laoyao_request_proto)
        add_test(NAME monitor.instance COMMAND monitor_test)
        set_tests_properties(monitor.instance PROPERTIES TIMEOUT 30)

        add_executable(ipc_worker_channel_test tests/engine/ipc_worker_channel_test.cpp)
        target_link_libraries(ipc_worker_channel_test PRIVATE laoyao_runtime laoyao_request_proto)
        add_test(NAME engine.ipc_worker COMMAND ipc_worker_channel_test
            "${CMAKE_CURRENT_SOURCE_DIR}/python"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/engine/fake_worker.py")
        set_tests_properties(engine.ipc_worker PROPERTIES TIMEOUT 30)

        # 真实 GPU 端到端测试二进制（默认始终编译，在具备 CUDA GPU 的节点由 tests/worker/test_gpu_worker.py 调用）。
        add_executable(gpu_worker_e2e_test tests/engine/gpu_worker_e2e_test.cpp)
        target_link_libraries(gpu_worker_e2e_test PRIVATE laoyao_runtime laoyao_request_proto)

        add_executable(scheduler_test tests/scheduler/scheduler_test.cpp)
        target_link_libraries(scheduler_test PRIVATE laoyao_request_proto)
        add_dependencies(scheduler_test laoyao-infer)
        add_test(NAME scheduler.instance COMMAND sh "${CMAKE_CURRENT_SOURCE_DIR}/tests/scheduler/run_instance_test.sh"
            "$<TARGET_FILE:laoyao-infer>" "$<TARGET_FILE:scheduler_test>")
        set_tests_properties(scheduler.instance PROPERTIES TIMEOUT 30)

        add_executable(main_binary_e2e_test tests/runtime/main_binary_e2e_test.cpp)
        target_link_libraries(main_binary_e2e_test PRIVATE laoyao_runtime laoyao_request_proto)
        add_dependencies(main_binary_e2e_test laoyao-infer)
        add_test(NAME runtime.main_binary COMMAND main_binary_e2e_test
            "$<TARGET_FILE:laoyao-infer>"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/engine:${CMAKE_CURRENT_SOURCE_DIR}/python")
        set_tests_properties(runtime.main_binary PROPERTIES TIMEOUT 30)
    endif()
endif()
