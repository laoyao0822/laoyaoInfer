#include "scheduler/request/request_io/server/request_server.h"

#include "request_service.grpc.pb.h"
#include "scheduler/request/request_io/request_io.h"

#include <grpcpp/alarm.h>
#include <grpcpp/security/server_credentials.h>
#include <grpcpp/server_builder.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <deque>
#include <limits>
#include <thread>
#include <unordered_map>
#include <utility>

namespace laoyao::infer {
namespace {

namespace wire = v1;
using grpc::Status;
using grpc::StatusCode;

bool decode_submit(const wire::SubmitRequest& src, GatewayRequest& dst) {
    if (src.request_id().empty() || !wire::Stage_IsValid(src.entry_stage()) ||
        src.max_new_tokens() > std::numeric_limits<std::size_t>::max()) {
        return false;
    }
    dst.request_id = src.request_id();
    dst.prompt_token_ids.assign(src.prompt_token_ids().begin(), src.prompt_token_ids().end());
    dst.max_new_tokens = static_cast<std::size_t>(src.max_new_tokens());
    dst.eos_token_ids.assign(src.eos_token_ids().begin(), src.eos_token_ids().end());
    dst.entry_stage = src.entry_stage() == wire::STAGE_DECODE ? GatewayRequest::Stage::Decode
                                                              : GatewayRequest::Stage::Prefill;
    if (src.has_remote_kv()) {
        const auto& rk = src.remote_kv();
        if (rk.source_address().empty() || !wire::RemoteKVHint::Mode_IsValid(rk.mode())) return false;
        const auto mode = rk.mode() == wire::RemoteKVHint::MODE_REQUEST_HANDOFF
                              ? RemoteKVHint::Mode::RequestHandoff
                              : RemoteKVHint::Mode::PrefixPull;
        if (mode == RemoteKVHint::Mode::RequestHandoff && rk.export_id().empty()) return false;
        dst.remote_kv = RemoteKVHint{rk.source_address(), rk.export_id(), mode};
    }
    if (src.has_sampling()) {
        const auto& sp = src.sampling();
        if (sp.has_temperature()) dst.sampling.temperature = sp.temperature();
        if (sp.has_top_p()) dst.sampling.top_p = sp.top_p();
        if (sp.has_top_k()) dst.sampling.top_k = sp.top_k();
        if (sp.has_seed()) dst.sampling.seed = sp.seed();
    }
    if (!is_valid_sampling_params(dst.sampling)) return false;
    dst.multimodal_items.reserve(static_cast<std::size_t>(src.multimodal_items_size()));
    for (const auto& mm : src.multimodal_items()) {
        if (mm.mm_hash().size() != sizeof(BlockHash) ||
            mm.offset() > std::numeric_limits<std::size_t>::max() ||
            mm.length() > std::numeric_limits<std::size_t>::max()) {
            return false;
        }
        MultimodalItem item;
        std::memcpy(item.span.mm_hash.data(), mm.mm_hash().data(), sizeof(BlockHash));
        item.span.offset = static_cast<std::size_t>(mm.offset());
        item.span.length = static_cast<std::size_t>(mm.length());
        item.payload = mm.payload();
        dst.multimodal_items.push_back(std::move(item));
    }
    const bool require_payload = dst.entry_stage == GatewayRequest::Stage::Prefill;
    if (!is_valid_multimodal_items(dst.multimodal_items, dst.prompt_token_ids.size(), require_payload)) {
        return false;
    }
    return true;
}

wire::FinishReason wire_reason(FinishReason reason) {
    switch (reason) {
    case FinishReason::Eos:       return wire::FINISH_EOS;
    case FinishReason::Length:    return wire::FINISH_LENGTH;
    case FinishReason::Cancelled: return wire::FINISH_CANCELLED;
    case FinishReason::Error:     return wire::FINISH_ERROR;
    }
    return wire::FINISH_ERROR;
}

wire::RequestEvent encode_output(RequestOutput&& output) {
    wire::RequestEvent event;
    event.set_request_id(std::move(output.request_id));
    event.mutable_new_token_ids()->Add(output.new_token_ids.begin(), output.new_token_ids.end());
    if (output.finish_reason) {
        event.set_finish_reason(wire_reason(*output.finish_reason));
    } else if (output.handoff_complete) {
        auto* hc = event.mutable_handoff_complete();
        if (output.handoff_meta) {
            hc->set_source_address(output.handoff_meta->source_address);
            hc->set_export_id(output.handoff_meta->export_id);
        }
    }
    return event;
}

struct Call;
using CallPtr = std::shared_ptr<Call>;
enum class Op { Accept, Read, Write, Finish, Done };
struct Tag {
    Op op;
    CallPtr owner{};
};

struct Call {
    grpc::ServerContext context;
    grpc::ServerAsyncReaderWriter<wire::RequestEvent, wire::RequestCommand> rpc{&context};
    wire::RequestCommand input;
    std::string id;
    std::deque<wire::RequestEvent> outbox;
    bool cancel_queued = false;
    bool terminal_seen = false;
    std::optional<Status> closing;

    // tag 按调用复用。异步操作持有 Call，直到收发线程取回对应的完成事件。
    Tag accept{Op::Accept}, read{Op::Read}, write{Op::Write}, finish{Op::Finish}, done{Op::Done};
};

}  // namespace

class RequestServer::Impl {
public:
    explicit Impl(RequestIO& io) : io_(io) {}

    ~Impl() {
        stopping_.store(true);
        if (server_) server_->Shutdown(std::chrono::system_clock::now());
        if (thread_.joinable()) thread_.join();
        if (cq_) {
            cq_->Shutdown();
            void* tag;
            bool ok;
            while (cq_->Next(&tag, &ok)) {}  // 收回可能已经排队的唤醒通知。
        }
    }

    bool start(const std::string& address, const std::vector<grpc::Service*>& extra_services, int* bound_port) {
        grpc::ServerBuilder builder;
        builder.SetMaxReceiveMessageSize(-1);
        int port = 0;
        builder.AddListeningPort(address, grpc::InsecureServerCredentials(), &port);
        builder.RegisterService(&service_);
        for (auto* extra : extra_services) {
            if (extra) builder.RegisterService(extra);
        }
        cq_ = builder.AddCompletionQueue();
        server_ = builder.BuildAndStart();
        if (!server_ || !io_.attach_server([this] { wake(); })) return false;
        try {
            thread_ = std::thread(&Impl::run, this);
        } catch (...) {
            io_.release_server(RequestIO::ServerState::Idle);
            throw;
        }
        if (bound_port) *bound_port = port;
        return true;
    }

private:
    void wake() {
        if (!wake_pending_.exchange(true, std::memory_order_acq_rel)) {
            wake_alarm_.Set(cq_.get(), std::chrono::system_clock::now(), &wake_alarm_);
        }
    }

    Tag* begin_op(const CallPtr& call, Tag& tag) {
        ++pending_ops_;
        tag.owner = call;
        return &tag;
    }

    void accept_next() {
        auto call = std::make_shared<Call>();
        call->context.AsyncNotifyWhenDone(begin_op(call, call->done));
        service_.RequestRun(&call->context, &call->rpc, cq_.get(), cq_.get(), begin_op(call, call->accept));
    }

    void read_next(const CallPtr& call) {
        call->rpc.Read(&call->input, begin_op(call, call->read));
    }

    void queue_cancel(const CallPtr& call) {
        if (!call->id.empty() && !call->terminal_seen && !call->cancel_queued) {
            call->cancel_queued = true;
            (void)io_.try_cancel({call->id});
        }
    }

    void send_final_status(const CallPtr& call) {
        call->outbox.clear();
        call->rpc.Finish(*call->closing, begin_op(call, call->finish));
    }

    void close(const CallPtr& call, Status status) {
        if (call->closing) return;
        call->closing = std::move(status);
        if (!call->closing->ok()) queue_cancel(call);
        if (call->terminal_seen) routes_.erase(call->id);
        if (call->write.owner) {
            call->context.TryCancel();
        } else if (!call->accept.owner) {
            send_final_status(call);
        }
    }

    void on_read(const CallPtr& call, bool ok) {
        if (call->closing || call->terminal_seen) return;
        if (!ok) {
            // 客户端可以半关闭写端后继续等 token，真正的断线由 Done 事件处理。
            if (call->id.empty()) close(call, {StatusCode::INVALID_ARGUMENT, "missing submit"});
            return;
        }
        if (call->id.empty() && call->input.has_submit()) {
            GatewayRequest request;
            request.received_at = std::chrono::steady_clock::now();
            if (!decode_submit(call->input.submit(), request)) {
                close(call, {StatusCode::INVALID_ARGUMENT, "invalid submit"});
                return;
            }
            if (!routes_.try_emplace(request.request_id, call).second) {
                close(call, {StatusCode::ALREADY_EXISTS, "request ID is still in use"});
                return;
            }
            call->id = request.request_id;
            (void)io_.try_submit(std::move(request));
            call->input.clear_submit();  // 释放已转成 GatewayRequest 的长 prompt。
            read_next(call);
            return;
        }
        if (!call->id.empty() && call->input.has_cancel() && call->input.cancel().request_id() == call->id) {
            queue_cancel(call);
            return;
        }
        close(call, {StatusCode::INVALID_ARGUMENT, "expected one submit followed by cancellation of the same ID"});
    }

    void write_next(const CallPtr& call) {
        if (!call->outbox.empty() && !call->write.owner) {
            call->rpc.Write(call->outbox.front(), begin_op(call, call->write));
        }
    }

    void route_output(RequestOutput&& output) {
        auto it = routes_.find(output.request_id);
        if (it == routes_.end()) return;
        const bool terminal = output.finish_reason.has_value() || output.handoff_complete;
        auto call = it->second.lock();
        if (!call || call->closing) {
            // 断流只保留 ID，直到旧请求的最后一份结果到达。
            if (terminal) {
                if (call) call->terminal_seen = true;
                routes_.erase(it);
            }
            return;
        }
        if (call->terminal_seen) return;
        call->terminal_seen = terminal;
        call->outbox.push_back(encode_output(std::move(output)));
        write_next(call);
    }

    void on_write(const CallPtr& call, bool ok) {
        if (call->closing) {
            send_final_status(call);
        } else if (!ok) {
            close(call, {StatusCode::CANCELLED, "stream write failed"});
        } else {
            call->outbox.pop_front();
            if (call->outbox.empty() && call->terminal_seen) {
                close(call, Status::OK);
            } else {
                write_next(call);
            }
        }
    }

    void dispatch(Tag& tag, bool ok) {
        auto call = std::move(tag.owner);
        --pending_ops_;
        switch (tag.op) {
        case Op::Accept:
            if (!ok) {
                // 未匹配到 RPC 的 accept 不会收到 AsyncNotifyWhenDone。
                call->done.owner.reset();
                --pending_ops_;
                return;
            }
            if (!stopping_.load()) accept_next();
            if (call->closing) send_final_status(call);
            else read_next(call);
            break;
        case Op::Read:   on_read(call, ok); break;
        case Op::Write:  on_write(call, ok); break;
        case Op::Finish: break;
        case Op::Done:
            if (call->context.IsCancelled()) close(call, {StatusCode::CANCELLED, "RPC cancelled"});
            break;
        }
    }

    void flush_outputs() {
        for (auto& output : io_.take_outputs()) route_output(std::move(output));
    }

    void run() {
        flush_outputs();
        if (!stopping_.load()) accept_next();
        void* raw;
        bool ok;
        // 运行时始终挂着下一次 Accept。停机后，最后一个在途操作完成即退出。
        while (pending_ops_ != 0 && cq_->Next(&raw, &ok)) {
            if (raw == &wake_alarm_) {
                // 先重新允许唤醒，再取队列。已合并到本事件的发布也对本轮可见。
                wake_pending_.exchange(false, std::memory_order_acq_rel);
                flush_outputs();
            } else {
                dispatch(*static_cast<Tag*>(raw), ok);
            }
        }
        io_.release_server(RequestIO::ServerState::Closed);
    }

    RequestIO& io_;
    wire::RequestService::AsyncService service_;
    std::unique_ptr<grpc::ServerCompletionQueue> cq_;
    std::unique_ptr<grpc::Server> server_;
    std::thread thread_;
    grpc::Alarm wake_alarm_;
    std::atomic<bool> wake_pending_{false}, stopping_{false};
    std::size_t pending_ops_ = 0;
    std::unordered_map<std::string, std::weak_ptr<Call>> routes_;
};

RequestServer::RequestServer(RequestIO& io) : io_(io) {}

RequestServer::~RequestServer() = default;

void RequestServer::add_service(grpc::Service* service) {
    if (service) extra_services_.push_back(service);
}

bool RequestServer::start(const std::string& listen_address, int* bound_port) {
    if (bound_port) *bound_port = 0;
    if (impl_) return false;
    auto impl = std::make_unique<Impl>(io_);
    if (!impl->start(listen_address, extra_services_, bound_port)) return false;
    impl_ = std::move(impl);
    return true;
}

void RequestServer::stop() { impl_.reset(); }

}  // namespace laoyao::infer
