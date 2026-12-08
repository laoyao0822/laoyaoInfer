#pragma once

#include <chrono>
#include <condition_variable>
#include <mutex>

namespace laoyao::infer {

// 多源粘性唤醒信号：支持外部线程（RequestIO / 未来 Engine / 停机信号）安全唤醒控制线程，无丢唤醒竞态。
class WakeupSignal {
public:
    void notify() {
        {
            std::lock_guard lock(mutex_);
            notified_ = true;
        }
        cv_.notify_one();
    }

    void stop() {
        {
            std::lock_guard lock(mutex_);
            stopped_ = true;
        }
        cv_.notify_all();
    }

    // 控制线程每轮开始前调用，清除上一轮标记，确保此后到达的事件都能唤醒。
    void clear() {
        std::lock_guard lock(mutex_);
        notified_ = false;
    }

    // 本轮无可推进工作时阻塞，直到 clear() 后收到新 notify() 或 stop()。
    void wait() {
        std::unique_lock lock(mutex_);
        cv_.wait(lock, [this] { return notified_ || stopped_; });
    }

    // 限时等待唤醒或到期（供 TransferManager TTL 回收定时唤醒）。
    void wait_until(std::chrono::steady_clock::time_point deadline) {
        std::unique_lock lock(mutex_);
        cv_.wait_until(lock, deadline, [this] { return notified_ || stopped_; });
    }

    [[nodiscard]] bool stopped() const {
        std::lock_guard lock(mutex_);
        return stopped_;
    }

private:
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    bool notified_ = false;
    bool stopped_ = false;
};

}  // namespace laoyao::infer
