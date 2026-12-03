find_package(Protobuf CONFIG REQUIRED)
find_package(gRPC CONFIG REQUIRED)

if(CMAKE_CROSSCOMPILING)
    find_program(request_protoc protoc REQUIRED NO_CMAKE_FIND_ROOT_PATH)
    find_program(request_grpc_plugin grpc_cpp_plugin REQUIRED NO_CMAKE_FIND_ROOT_PATH)
else()
    set(request_protoc "$<TARGET_FILE:protobuf::protoc>")
    set(request_grpc_plugin "$<TARGET_FILE:gRPC::grpc_cpp_plugin>")
endif()

set(proto_file "${CMAKE_CURRENT_SOURCE_DIR}/request_service.proto")
set(generated_dir "${CMAKE_CURRENT_BINARY_DIR}/generated")
set(proto_base "${generated_dir}/request_service")
add_custom_command(
    OUTPUT "${proto_base}.pb.cc" "${proto_base}.pb.h"
           "${proto_base}.grpc.pb.cc" "${proto_base}.grpc.pb.h"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${generated_dir}"
    COMMAND "${request_protoc}"
        "--proto_path=${CMAKE_CURRENT_SOURCE_DIR}"
        "--cpp_out=${generated_dir}" "--grpc_out=${generated_dir}"
        "--plugin=protoc-gen-grpc=${request_grpc_plugin}" "${proto_file}"
    DEPENDS "${proto_file}" "${request_protoc}" "${request_grpc_plugin}"
    VERBATIM
)
add_library(laoyao_request_proto STATIC "${proto_base}.pb.cc" "${proto_base}.grpc.pb.cc")
target_compile_features(laoyao_request_proto PUBLIC cxx_std_20)
target_include_directories(laoyao_request_proto PUBLIC "${generated_dir}")
target_link_libraries(laoyao_request_proto PUBLIC gRPC::grpc++ protobuf::libprotobuf)
install(FILES "${proto_file}" DESTINATION share/laoyaoInfer/proto)

add_library(laoyao_request_server STATIC request_server.cpp)
target_link_libraries(laoyao_request_server PUBLIC laoyao_request PRIVATE laoyao_request_proto Threads::Threads)

if(BUILD_TESTING)
    add_executable(request_server_test "${PROJECT_SOURCE_DIR}/tests/scheduler/request/request_server_test.cpp")
    target_link_libraries(request_server_test PRIVATE laoyao_request_server laoyao_request_proto)
    add_test(NAME scheduler.request_server COMMAND request_server_test)
    set_tests_properties(scheduler.request_server PROPERTIES TIMEOUT 35)
endif()
