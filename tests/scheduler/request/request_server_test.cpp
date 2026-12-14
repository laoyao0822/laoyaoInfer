#include "../check.h"
#include "request_service.grpc.pb.h"
#include "scheduler/request/request_io/request_io.h"
#include "scheduler/request/request_io/server/request_server.h"

#include <grpcpp/create_channel.h>
#include <grpcpp/security/credentials.h>

#include <algorithm>
#include <chrono>
#include <deque>
#include <initializer_list>
#include <limits>
#include <memory>
#include <semaphore>
#include <string>
#include <utility>
#include <variant>
#include <vector>

using namespace laoyao::infer;
using namespace std::chrono_literals;
namespace wire = laoyao::infer::v1;

namespace {

struct Instance {
    std::counting_semaphore<> input_ready{0};
    RequestIO io{[this] { input_ready.release(); }};
    RequestServer server{io};
    std::unique_ptr<wire::RequestService::Stub> gateway;
    std::deque<RequestIO::InboundMessage> received;
    std::uint64_t step = 0;

    Instance() {
        int port = 0;
        CHECK(server.start("127.0.0.1:0", &port) && port > 0);
        gateway = wire::RequestService::NewStub(grpc::CreateChannel(
            "127.0.0.1:" + std::to_string(port), grpc::InsecureChannelCredentials()));
    }

    template <class Message>
    Message next() {
        const auto until = std::chrono::steady_clock::now() + 5s;
        while (received.empty()) {
            CHECK(input_ready.try_acquire_until(until));
            for (auto& message : io.take_for_step(step++)) {
                received.push_back(std::move(message));
            }
        }
        auto message = std::get<Message>(std::move(received.front()));
        received.pop_front();
        return message;
    }
};

struct ClientCall {
    std::string id;
    grpc::ClientContext context;
    std::unique_ptr<grpc::ClientReaderWriter<wire::RequestCommand, wire::RequestEvent>> stream;

    ClientCall(Instance& instance, std::string request_id, wire::Stage stage = wire::STAGE_PREFILL)
        : id(std::move(request_id)) {
        context.set_deadline(std::chrono::system_clock::now() + 10s);
        stream = instance.gateway->Run(&context);
        wire::RequestCommand command;
        auto* request = command.mutable_submit();
        request->set_request_id(id);
        request->add_prompt_token_ids(31);
        request->add_eos_token_ids(99);
        request->set_max_new_tokens(8);
        request->set_entry_stage(stage);
        CHECK(stream->Write(command));
    }

    wire::RequestEvent read(std::initializer_list<TokenId> tokens) {
        wire::RequestEvent reply;
        CHECK(stream->Read(&reply));
        CHECK(reply.request_id() == id && std::ranges::equal(reply.new_token_ids(), tokens));
        return reply;
    }

    grpc::Status finish() {
        wire::RequestEvent extra;
        CHECK(!stream->Read(&extra));
        return stream->Finish();
    }
};

void routes_outputs_and_preserves_cancel_order() {
    Instance instance;
    const auto before_submit = std::chrono::steady_clock::now();
    ClientCall a(instance, "A", wire::STAGE_DECODE);
    auto submit = instance.next<GatewayRequest>();
    CHECK(before_submit <= submit.received_at && submit.received_at <= std::chrono::steady_clock::now());
    CHECK(submit.request_id == "A" && submit.entry_stage == GatewayRequest::Stage::Decode);
    CHECK(submit.prompt_token_ids == std::vector<TokenId>{31} && submit.max_new_tokens == 8);
    CHECK(submit.eos_token_ids == std::vector<TokenId>{99});

    ClientCall b(instance, "B");
    CHECK(b.stream->WritesDone());
    auto prefill = instance.next<GatewayRequest>();
    CHECK(prefill.request_id == "B" && prefill.entry_stage == GatewayRequest::Stage::Prefill);
    wire::RequestCommand stop;
    stop.mutable_cancel()->set_request_id("A");
    CHECK(a.stream->Write(stop));
    CHECK(instance.next<CancelRequest>().request_id == "A");

    instance.io.enqueue_output({"A", {41, 42}, {}});
    instance.io.enqueue_output({"B", {51}, {}, true});
    instance.io.enqueue_output({"A", {}, FinishReason::Cancelled});
    CHECK(a.read({41, 42}).completion_case() == wire::RequestEvent::COMPLETION_NOT_SET);
    CHECK(b.read({51}).has_handoff_complete());
    CHECK(b.finish().ok());
    CHECK(a.read({}).finish_reason() == wire::FINISH_CANCELLED);
    CHECK(a.finish().ok());
}

void disconnect_keeps_id_until_terminal_output() {
    Instance instance;
    ClientCall original(instance, "same");
    CHECK(instance.next<GatewayRequest>().request_id == "same");
    ClientCall other(instance, "other");
    CHECK(instance.next<GatewayRequest>().request_id == "other");

    original.context.TryCancel();
    instance.io.enqueue_output({"other", {50}, {}});
    CHECK(other.read({50}).completion_case() == wire::RequestEvent::COMPLETION_NOT_SET);
    CHECK(original.finish().error_code() == grpc::StatusCode::CANCELLED);
    CHECK(instance.next<CancelRequest>().request_id == "same");

    ClientCall duplicate(instance, "same");
    CHECK(duplicate.finish().error_code() == grpc::StatusCode::ALREADY_EXISTS);
    instance.io.enqueue_output({"same", {999}, FinishReason::Cancelled});
    // 另一条流收到下一份输出时，前面的旧终态已经被消费，可以复用 ID。
    instance.io.enqueue_output({"other", {99}, FinishReason::Eos});
    CHECK(other.read({99}).finish_reason() == wire::FINISH_EOS);
    CHECK(other.finish().ok());

    ClientCall reused(instance, "same");
    CHECK(instance.next<GatewayRequest>().request_id == "same");
    instance.io.enqueue_output({"same", {7}, FinishReason::Length});
    CHECK(reused.read({7}).finish_reason() == wire::FINISH_LENGTH);
    CHECK(reused.finish().ok());
}

void instance_shutdown_delivers_final_cancels() {
    Instance instance;
    RequestServer competing_server(instance.io);
    CHECK(!competing_server.start("127.0.0.1:0"));
    ClientCall a(instance, "A");
    CHECK(instance.next<GatewayRequest>().request_id == "A");
    ClientCall b(instance, "B");
    // 等 B 入队，停机后再一起取出它和两条取消。
    CHECK(instance.input_ready.try_acquire_for(5s));
    grpc::ClientContext waiting_for_submit;
    waiting_for_submit.set_deadline(std::chrono::system_clock::now() + 10s);
    auto unbound = instance.gateway->Run(&waiting_for_submit);
    instance.server.stop();
    CHECK(!a.finish().ok());
    CHECK(!b.finish().ok());
    CHECK(!unbound->Finish().ok());
    CHECK(instance.next<GatewayRequest>().request_id == "B");
    auto cancel1 = instance.next<CancelRequest>().request_id;
    auto cancel2 = instance.next<CancelRequest>().request_id;
    CHECK((cancel1 == "A" && cancel2 == "B") || (cancel1 == "B" && cancel2 == "A"));
    CHECK(instance.io.take_for_step(instance.step++).empty());
    CHECK(!instance.io.try_submit({"late", {1}, 8, {}}));
    instance.io.enqueue_output({"A", {42}, FinishReason::Cancelled});
    CHECK(instance.io.take_outputs().empty());
    CHECK(!competing_server.start("127.0.0.1:0"));
    instance.server.stop();

    Instance fresh_instance;
    fresh_instance.server.stop();
    CHECK(fresh_instance.io.take_for_step(0).empty());
}

void sampling_params_decode_defaults_and_reject_invalid() {
    Instance instance;

    auto send = [&](const std::string& id, auto configure) {
        auto ctx = std::make_unique<grpc::ClientContext>();
        ctx->set_deadline(std::chrono::system_clock::now() + 10s);
        auto stream = instance.gateway->Run(ctx.get());
        wire::RequestCommand cmd;
        auto* req = cmd.mutable_submit();
        req->set_request_id(id);
        req->add_prompt_token_ids(1);
        req->set_max_new_tokens(4);
        req->set_entry_stage(wire::STAGE_PREFILL);
        configure(*req);
        CHECK(stream->Write(cmd));
        return std::pair{std::move(ctx), std::move(stream)};
    };
    auto check_valid = [&](const std::string& id, const SamplingParams& expected, auto configure) {
        auto [ctx, s] = send(id, configure);
        CHECK(instance.next<GatewayRequest>().sampling == expected);
        instance.io.enqueue_output({id, {7}, FinishReason::Length});
        wire::RequestEvent ev;
        CHECK(s->Read(&ev) && !s->Read(&ev) && s->Finish().ok());
    };
    auto check_invalid = [&](const std::string& id, auto configure) {
        auto [ctx, s] = send(id, configure);
        wire::RequestEvent ev;
        CHECK(!s->Read(&ev) && s->Finish().error_code() == grpc::StatusCode::INVALID_ARGUMENT);
    };

    check_valid("sp-default", {0.0f, 1.0f, 0, std::nullopt}, [](wire::SubmitRequest&) {});
    check_valid("sp-partial", {0.7f, 1.0f, 0, std::nullopt},
                [](wire::SubmitRequest& r) { r.mutable_sampling()->set_temperature(0.7f); });
    check_valid("sp-full", {0.8f, 0.9f, 40, -123456789LL}, [](wire::SubmitRequest& r) {
        auto* sp = r.mutable_sampling();
        sp->set_temperature(0.8f);
        sp->set_top_p(0.9f);
        sp->set_top_k(40);
        sp->set_seed(-123456789LL);
    });

    const float nan_f = std::numeric_limits<float>::quiet_NaN();
    const float inf_f = std::numeric_limits<float>::infinity();
    check_invalid("bad-t-neg", [](wire::SubmitRequest& r) { r.mutable_sampling()->set_temperature(-0.1f); });
    check_invalid("bad-t-nan", [&](wire::SubmitRequest& r) { r.mutable_sampling()->set_temperature(nan_f); });
    check_invalid("bad-t-inf", [&](wire::SubmitRequest& r) { r.mutable_sampling()->set_temperature(inf_f); });
    check_invalid("bad-p-zero", [](wire::SubmitRequest& r) { r.mutable_sampling()->set_top_p(0.0f); });
    check_invalid("bad-p-hi", [](wire::SubmitRequest& r) { r.mutable_sampling()->set_top_p(1.01f); });
    check_invalid("bad-p-nan", [&](wire::SubmitRequest& r) { r.mutable_sampling()->set_top_p(nan_f); });
    check_invalid("bad-k-neg", [](wire::SubmitRequest& r) { r.mutable_sampling()->set_top_k(-1); });
}

void multimodal_items_decode_and_reject_invalid() {
    Instance instance;
    const std::string h32(32, '\x5A');

    auto send = [&](const std::string& id, wire::Stage stage, auto configure) {
        auto ctx = std::make_unique<grpc::ClientContext>();
        ctx->set_deadline(std::chrono::system_clock::now() + 10s);
        auto stream = instance.gateway->Run(ctx.get());
        wire::RequestCommand cmd;
        auto* req = cmd.mutable_submit();
        req->set_request_id(id);
        for (int t = 0; t < 8; ++t) req->add_prompt_token_ids(100 + t);
        req->set_max_new_tokens(4);
        req->set_entry_stage(stage);
        configure(*req);
        CHECK(stream->Write(cmd));
        return std::pair{std::move(ctx), std::move(stream)};
    };
    auto check_invalid = [&](const std::string& id, wire::Stage stage, auto configure) {
        auto [ctx, s] = send(id, stage, configure);
        wire::RequestEvent ev;
        CHECK(!s->Read(&ev) && s->Finish().error_code() == grpc::StatusCode::INVALID_ARGUMENT);
    };

    // Prefill 带有效 payload 通过。
    {
        auto [ctx, s] = send("mm-prefill-ok", wire::STAGE_PREFILL, [&](wire::SubmitRequest& r) {
            auto* m = r.add_multimodal_items();
            m->set_mm_hash(h32);
            m->set_offset(2);
            m->set_length(3);
            m->set_payload("patch-bytes");
        });
        const auto got = instance.next<GatewayRequest>();
        CHECK(got.multimodal_items.size() == 1);
        CHECK(got.multimodal_items[0].span.offset == 2 && got.multimodal_items[0].span.length == 3);
        CHECK(got.multimodal_items[0].payload == "patch-bytes");
        instance.io.enqueue_output({"mm-prefill-ok", {7}, FinishReason::Length});
        wire::RequestEvent ev;
        CHECK(s->Read(&ev) && !s->Read(&ev) && s->Finish().ok());
    }

    // Decode 仅带 MultimodalSpan（payload 允许为空）通过。
    {
        auto [ctx, s] = send("mm-decode-ok", wire::STAGE_DECODE, [&](wire::SubmitRequest& r) {
            auto* m = r.add_multimodal_items();
            m->set_mm_hash(h32);
            m->set_offset(1);
            m->set_length(4);
        });
        const auto got = instance.next<GatewayRequest>();
        CHECK(got.multimodal_items.size() == 1 && got.multimodal_items[0].payload.empty());
        instance.io.enqueue_output({"mm-decode-ok", {7}, FinishReason::Length});
        wire::RequestEvent ev;
        CHECK(s->Read(&ev) && !s->Read(&ev) && s->Finish().ok());
    }

    // Prefill 空 payload、非法 hash 长度、越界、零长、重叠均拒绝。
    check_invalid("mm-empty-payload", wire::STAGE_PREFILL, [&](wire::SubmitRequest& r) {
        auto* m = r.add_multimodal_items();
        m->set_mm_hash(h32);
        m->set_offset(1);
        m->set_length(2);
    });
    check_invalid("mm-bad-hash", wire::STAGE_PREFILL, [&](wire::SubmitRequest& r) {
        auto* m = r.add_multimodal_items();
        m->set_mm_hash("short");
        m->set_offset(1);
        m->set_length(2);
        m->set_payload("x");
    });
    check_invalid("mm-oob", wire::STAGE_PREFILL, [&](wire::SubmitRequest& r) {
        auto* m = r.add_multimodal_items();
        m->set_mm_hash(h32);
        m->set_offset(6);
        m->set_length(3);
        m->set_payload("x");
    });
    check_invalid("mm-overlap", wire::STAGE_PREFILL, [&](wire::SubmitRequest& r) {
        auto* m0 = r.add_multimodal_items();
        m0->set_mm_hash(h32);
        m0->set_offset(1);
        m0->set_length(3);
        m0->set_payload("a");
        auto* m1 = r.add_multimodal_items();
        m1->set_mm_hash(h32);
        m1->set_offset(3);
        m1->set_length(2);
        m1->set_payload("b");
    });
}

}  // namespace

int main() {
    routes_outputs_and_preserves_cancel_order();
    disconnect_keeps_id_until_terminal_output();
    instance_shutdown_delivers_final_cancels();
    sampling_params_decode_defaults_and_reject_invalid();
    multimodal_items_decode_and_reject_invalid();
}
