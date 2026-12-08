#pragma once

#include "engine/worker_channel/wire_codec.h"

#include <chrono>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace laoyao::infer::ipc {

using SteadyClock = std::chrono::steady_clock;

enum class RecvStatus { Ok, Stopped, Timeout, Eof, Error };

void set_cloexec(int fd);
void set_nonblock(int fd);
void disable_sigpipe(int fd);
void close_fd(int& fd);

[[nodiscard]] bool send_all(int fd, std::span<const std::uint8_t> data);

[[nodiscard]] RecvStatus recv_frame(int fd, int stop_fd, std::optional<SteadyClock::time_point> deadline,
                                    wire::MsgType& out_type, std::vector<std::uint8_t>& out_payload);

}  // namespace laoyao::infer::ipc
