#include "config/server_args.h"
#include "scheduler/request/request_io/request_io.h"
#include "scheduler/request/request_io/server/request_server.h"
#include "scheduler/scheduler.h"

#include <cstdlib>
#include <exception>
#include <iostream>

int main(int argc, char** argv) {
    using namespace laoyao::infer;

    try {
        const auto args = ServerArgs::parse(argc, argv);
        RequestIO io;
        RequestServer server(io);
        if (!server.start(args.listen_address)) {
            std::cerr << "Failed to listen on " << args.listen_address << '\n';
            return EXIT_FAILURE;
        }

        Scheduler scheduler(io, args.scheduler, args.role);
        scheduler.run();
    } catch (const std::exception& error) {
        std::cerr << "laoyao-infer: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
