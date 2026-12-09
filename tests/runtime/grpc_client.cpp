// Minimal bidirectional-streaming gRPC client for RequestService::Run E2E verification & benchmarking.
//
// Reads one request per line from stdin (TSV, 6 or 7 fields):
//   <req_id>\t<stage:prefill|decode>\t<max_new>\t<eos_csv>\t<cancel_after>\t<prompt_csv>[\t<temp>,<top_p>,<top_k>,<seed>]
// Launches all requests concurrently on one shared gRPC channel and writes one TSV result line per request:
//   <req_id>\t<finish_reason>\t<handoff:0|1>\t<ttft_ms>\t<total_ms>\t<tokens_csv>

#include "request_service.grpc.pb.h"

#include <grpcpp/create_channel.h>
#include <grpcpp/security/credentials.h>

#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace wire = laoyao::infer::v1;
using Clock = std::chrono::steady_clock;

struct SamplingSpec {
    std::optional<float> temperature;
    std::optional<float> top_p;
    std::optional<std::int32_t> top_k;
    std::optional<std::int64_t> seed;
};

struct RequestSpec {
    std::string id;
    wire::Stage stage = wire::STAGE_PREFILL;
    std::uint64_t max_new = 1;
    std::vector<std::int32_t> eos_ids;
    std::size_t cancel_after = 0;
    std::vector<std::int32_t> prompt_ids;
    std::optional<SamplingSpec> sampling;
};

struct RequestResult {
    std::string id;
    std::string reason = "NONE";
    bool handoff = false;
    double ttft_ms = -1.0;
    double total_ms = 0.0;
    std::vector<std::int32_t> tokens;
    std::string error;
};

std::vector<std::int32_t> parse_csv_i32(const std::string& csv) {
    std::vector<std::int32_t> out;
    if (csv.empty()) return out;
    std::stringstream ss(csv);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(static_cast<std::int32_t>(std::stoi(item)));
    }
    return out;
}

std::vector<std::string> split_char(const std::string& line, char delim) {
    std::vector<std::string> fields;
    std::size_t pos = 0;
    while (true) {
        const auto next = line.find(delim, pos);
        if (next == std::string::npos) {
            fields.push_back(line.substr(pos));
            break;
        }
        fields.push_back(line.substr(pos, next - pos));
        pos = next + 1;
    }
    return fields;
}

std::string reason_name(wire::FinishReason r) {
    switch (r) {
    case wire::FINISH_EOS:       return "EOS";
    case wire::FINISH_LENGTH:    return "LENGTH";
    case wire::FINISH_CANCELLED: return "CANCELLED";
    case wire::FINISH_ERROR:     return "ERROR";
    default:                     return "UNSPECIFIED";
    }
}

RequestResult run_one(const std::shared_ptr<grpc::Channel>& channel, const RequestSpec& spec) {
    RequestResult res;
    res.id = spec.id;

    auto stub = wire::RequestService::NewStub(channel);
    grpc::ClientContext ctx;
    auto stream = stub->Run(&ctx);

    wire::RequestCommand cmd;
    auto* submit = cmd.mutable_submit();
    submit->set_request_id(spec.id);
    submit->set_entry_stage(spec.stage);
    submit->set_max_new_tokens(spec.max_new);
    for (std::int32_t tok : spec.eos_ids) submit->add_eos_token_ids(tok);
    for (std::int32_t tok : spec.prompt_ids) submit->add_prompt_token_ids(tok);
    if (spec.sampling) {
        auto* sp = submit->mutable_sampling();
        if (spec.sampling->temperature) sp->set_temperature(*spec.sampling->temperature);
        if (spec.sampling->top_p) sp->set_top_p(*spec.sampling->top_p);
        if (spec.sampling->top_k) sp->set_top_k(*spec.sampling->top_k);
        if (spec.sampling->seed) sp->set_seed(*spec.sampling->seed);
    }

    const auto t0 = Clock::now();
    if (!stream->Write(cmd)) {
        res.error = "stream Write(submit) failed";
        return res;
    }

    bool cancel_sent = false;
    wire::RequestEvent ev;
    while (stream->Read(&ev)) {
        if (ev.new_token_ids_size() > 0) {
            if (res.ttft_ms < 0.0) {
                res.ttft_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            }
            res.tokens.insert(res.tokens.end(), ev.new_token_ids().begin(), ev.new_token_ids().end());
            if (!cancel_sent && spec.cancel_after > 0 && res.tokens.size() >= spec.cancel_after) {
                wire::RequestCommand cancel_cmd;
                cancel_cmd.mutable_cancel()->set_request_id(spec.id);
                if (!stream->Write(cancel_cmd)) {
                    res.error = "stream Write(cancel) failed";
                    break;
                }
                cancel_sent = true;
            }
        }
        if (ev.has_finish_reason()) res.reason = reason_name(ev.finish_reason());
        if (ev.has_handoff_complete()) res.handoff = true;
    }

    const auto status = stream->Finish();
    res.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    if (!status.ok()) {
        res.error = "gRPC status " + std::to_string(status.error_code()) + ": " + status.error_message();
    }
    return res;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: " << argv[0] << " <host:port>\n";
        return 2;
    }

    std::vector<RequestSpec> specs;
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        const auto f = split_char(line, '\t');
        if (f.size() != 6 && f.size() != 7) {
            std::cerr << "invalid TSV line (expected 6 or 7 fields, got " << f.size() << ")\n";
            return 2;
        }
        RequestSpec s;
        s.id = f[0];
        if (f[1] == "prefill") {
            s.stage = wire::STAGE_PREFILL;
        } else if (f[1] == "decode") {
            s.stage = wire::STAGE_DECODE;
        } else {
            std::cerr << "invalid stage: " << f[1] << '\n';
            return 2;
        }
        s.max_new = std::stoull(f[2]);
        s.eos_ids = parse_csv_i32(f[3]);
        s.cancel_after = std::stoull(f[4]);
        s.prompt_ids = parse_csv_i32(f[5]);
        if (f.size() == 7 && !f[6].empty()) {
            const auto sp = split_char(f[6], ',');
            if (sp.size() != 4) {
                std::cerr << "invalid sampling field (expected temp,top_p,top_k,seed)\n";
                return 2;
            }
            SamplingSpec spec;
            if (!sp[0].empty()) spec.temperature = std::stof(sp[0]);
            if (!sp[1].empty()) spec.top_p = std::stof(sp[1]);
            if (!sp[2].empty()) spec.top_k = std::stoi(sp[2]);
            if (!sp[3].empty()) spec.seed = std::stoll(sp[3]);
            s.sampling = spec;
        }
        specs.push_back(std::move(s));
    }

    auto channel = grpc::CreateChannel(argv[1], grpc::InsecureChannelCredentials());
    std::vector<RequestResult> results(specs.size());
    std::vector<std::thread> threads;
    threads.reserve(specs.size());
    for (std::size_t i = 0; i < specs.size(); ++i) {
        threads.emplace_back([&, i] { results[i] = run_one(channel, specs[i]); });
    }
    for (auto& t : threads) t.join();

    bool failed = false;
    std::cout << std::fixed << std::setprecision(2);
    for (const auto& r : results) {
        if (!r.error.empty()) {
            std::cerr << "[" << r.id << "] ERROR: " << r.error << '\n';
            failed = true;
            continue;
        }
        std::cout << r.id << '\t' << r.reason << '\t' << (r.handoff ? 1 : 0) << '\t' << r.ttft_ms << '\t' << r.total_ms
                  << '\t';
        for (std::size_t i = 0; i < r.tokens.size(); ++i) {
            if (i > 0) std::cout << ',';
            std::cout << r.tokens[i];
        }
        std::cout << '\n';
    }
    return failed ? 1 : 0;
}
