find_package(Protobuf CONFIG REQUIRED)
find_package(gRPC CONFIG REQUIRED)

if(CMAKE_CROSSCOMPILING)
    find_program(kv_transfer_protoc protoc REQUIRED NO_CMAKE_FIND_ROOT_PATH)
    find_program(kv_transfer_grpc_plugin grpc_cpp_plugin REQUIRED NO_CMAKE_FIND_ROOT_PATH)
else()
    set(kv_transfer_protoc "$<TARGET_FILE:protobuf::protoc>")
    set(kv_transfer_grpc_plugin "$<TARGET_FILE:gRPC::grpc_cpp_plugin>")
endif()

set(proto_file "${CMAKE_CURRENT_SOURCE_DIR}/kv_transfer_service.proto")
set(generated_dir "${CMAKE_CURRENT_BINARY_DIR}/generated")
set(proto_base "${generated_dir}/kv_transfer_service")
add_custom_command(
    OUTPUT "${proto_base}.pb.cc" "${proto_base}.pb.h"
           "${proto_base}.grpc.pb.cc" "${proto_base}.grpc.pb.h"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${generated_dir}"
    COMMAND "${kv_transfer_protoc}"
        "--proto_path=${CMAKE_CURRENT_SOURCE_DIR}"
        "--cpp_out=${generated_dir}" "--grpc_out=${generated_dir}"
        "--plugin=protoc-gen-grpc=${kv_transfer_grpc_plugin}" "${proto_file}"
    DEPENDS "${proto_file}" "${kv_transfer_protoc}" "${kv_transfer_grpc_plugin}"
    VERBATIM
)

add_library(laoyao_kv_transfer_proto STATIC "${proto_base}.pb.cc" "${proto_base}.grpc.pb.cc")
target_compile_features(laoyao_kv_transfer_proto PUBLIC cxx_std_20)
target_include_directories(laoyao_kv_transfer_proto PUBLIC "${generated_dir}")
target_link_libraries(laoyao_kv_transfer_proto PUBLIC gRPC::grpc++ protobuf::libprotobuf)
install(FILES "${proto_file}" DESTINATION share/laoyaoInfer/proto)

add_library(laoyao_kv_transfer STATIC
    fake_transfer_coordinator.cpp
    transfer_planner.cpp
    mock_transport.cpp
    wire_convert.cpp
    kv_transfer_client.cpp
    transfer_manager.cpp
)
if(UNIX)
    target_sources(laoyao_kv_transfer PRIVATE ipc_transport_backend.cpp)
endif()
target_link_libraries(laoyao_kv_transfer PUBLIC laoyao_engine laoyao_kv_manager laoyao_kv_transfer_proto Threads::Threads)
set_target_properties(laoyao_kv_transfer PROPERTIES CXX_EXTENSIONS OFF)
