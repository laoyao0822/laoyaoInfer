#include "check.h"
#include "request_service.grpc.pb.h"

#include <grpcpp/create_channel.h>
#include <grpcpp/security/credentials.h>

#include <chrono>

namespace wire = laoyao::infer::v1;

namespace {

void submit_and_cancel(wire::RequestService::Stub& gateway, wire::Stage stage) {
    grpc::ClientContext context;
    context.set_wait_for_ready(true);
    context.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(8));
    auto stream = gateway.Run(&context);
    wire::RequestCommand command;
    auto* submit = command.mutable_submit();
    submit->set_request_id("same");
    submit->add_prompt_token_ids(31);
    submit->set_max_new_tokens(8);
    submit->set_entry_stage(stage);
    CHECK(stream->Write(command));
    command.mutable_cancel()->set_request_id("same");
    CHECK(stream->Write(command));

    wire::RequestEvent reply;
    CHECK(stream->Read(&reply));
    CHECK(reply.request_id() == "same" && reply.new_token_ids().empty());
    CHECK(reply.finish_reason() == wire::FINISH_CANCELLED);
    CHECK(!stream->Read(&reply));
    CHECK(stream->Finish().ok());
}

}  // namespace

int main(int argc, char** argv) {
    CHECK(argc == 2);
    auto gateway = wire::RequestService::NewStub(grpc::CreateChannel(argv[1], grpc::InsecureChannelCredentials()));
    submit_and_cancel(*gateway, wire::STAGE_PREFILL);
    submit_and_cancel(*gateway, wire::STAGE_DECODE);
}
