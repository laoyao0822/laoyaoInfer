#include "../scheduler/check.h"
#include "config/options.h"
#include "config/server_args.h"

#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

using namespace laoyao::infer;

namespace {

ServerArgs parse(std::initializer_list<const char*> argv) {
    return ServerArgs::parse(static_cast<int>(argv.size()), argv.begin());
}

template <class Error, class Operation>
bool rejects(Operation operation) {
    try {
        operation();
    } catch (const Error&) {
        return true;
    }
    return false;
}

void parse_instance_args(const char* config_path, const char* grouped_path) {
    const auto defaults = parse({"infer"});
    CHECK(defaults.listen_address == "127.0.0.1:50051");
    CHECK(defaults.role == InstanceRole::Prefill);
    CHECK(defaults.scheduler.schedule_policy == SchedulePolicyKind::Fcfs);
    const auto configured = parse({"infer", "--config", config_path});
    CHECK(configured.listen_address == "127.0.0.1:0");
    CHECK(configured.role == InstanceRole::Decode);
    CHECK(configured.scheduler.schedule_policy == SchedulePolicyKind::FcfsMaxBatch);
    CHECK(parse({"infer", "--config", grouped_path}).listen_address == "127.0.0.1:7001");
    const auto overridden = parse({"infer", "--listen", "[::1]:9001", "--role", "prefill",
                                   "--schedule_policy=fcfs", "--config", config_path});
    CHECK(overridden.listen_address == "[::1]:9001");
    CHECK(overridden.role == InstanceRole::Prefill);
    CHECK(overridden.scheduler.schedule_policy == SchedulePolicyKind::Fcfs);
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--schedule_policy", "other"}); }));
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--role", "other"}); }));
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--listen="}); }));
    CHECK(rejects<std::invalid_argument>([] { parse({"infer", "--unknown", "value"}); }));
}

void register_group_fields(const char* config_path) {
    std::string address;
    std::vector<int> order;
    int count = 0;
    Options options;
    options.add_arg("request_io", "listen", address);
    options.add_arg("test", "order", order);
    options.add_env("LAOYAO_CONFIG_TEST_COUNT", count);
    const char* argv[] = {"infer", "--config", config_path, "--order=[2, 1]"};
    options.parse(4, argv);
    CHECK(address == "127.0.0.1:7001" && count == 7);
    CHECK(order == std::vector<int>{2, 1});
    CHECK(rejects<std::logic_error>([&] { options.add_arg("other", "count", count); }));
    const char* as_flag[] = {"infer", "--LAOYAO_CONFIG_TEST_COUNT", "8"};
    CHECK(rejects<std::invalid_argument>([&] { options.parse(3, as_flag); }));
}

}  // namespace

int main(int argc, char** argv) {
    CHECK(argc == 3);
    parse_instance_args(argv[1], argv[2]);
    register_group_fields(argv[2]);
}
