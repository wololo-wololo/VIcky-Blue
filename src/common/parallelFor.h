#ifndef KYTY_COMMON_PARALLELFOR_H_
#define KYTY_COMMON_PARALLELFOR_H_

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stop_token>
#include <thread>
#include <vector>

namespace Common {

// Half the hardware threads, at least one.
inline size_t ParallelThreads() {
	return std::max(1u, std::thread::hardware_concurrency() / 2);
}

enum class ParallelPhase { Start, Running, Done };

// Writes the progress of a ParallelFor run to the log (stallReport.cpp): a start line, a line per period while it
// runs, and a last line. Its only caller is the shader cache warm-up, so the lines speak of pipelines.
void ReportParallelProgress(ParallelPhase phase, size_t done, size_t count, size_t threads, int64_t elapsed_ms);

// A window thread that calls ParallelFor must keep answering the OS: a warm-up of more than 5 s on it otherwise gets
// the window closed as "not responding" (Windows AppHang). SetParallelWaitPump(pump) registers the calling thread;
// a ParallelFor on that thread then runs no jobs itself and calls pump() every 100 ms until the helpers finish.
// SetParallelWaitPump(nullptr) ends it.
struct ParallelWaitPumpState {
	std::mutex      mutex;
	void            (*pump)() = nullptr;
	std::thread::id thread;
};

inline ParallelWaitPumpState& ParallelWaitPumpGlobal() {
	static ParallelWaitPumpState state;
	return state;
}

inline void SetParallelWaitPump(void (*pump)()) {
	auto&           state = ParallelWaitPumpGlobal();
	std::lock_guard lock(state.mutex);
	state.pump   = pump;
	state.thread = std::this_thread::get_id();
}

// The pump registered for the calling thread, or null.
inline auto ParallelWaitPumpForThisThread() -> void (*)() {
	auto&           state = ParallelWaitPumpGlobal();
	std::lock_guard lock(state.mutex);
	return state.thread == std::this_thread::get_id() ? state.pump : nullptr;
}

// Calls job(i) for every i below count on up to ParallelThreads() threads, the caller included (unless it has a
// wait pump, see above). A reporter thread logs the progress every report_every, so a long run (a driver cache that
// misses) shows in the log.
template <typename Job>
void ParallelFor(size_t count, const Job& job,
                 std::chrono::milliseconds report_every = std::chrono::seconds {10}) {
	if (count == 0) {
		return;
	}
	const auto threads    = std::min(count, ParallelThreads());
	const auto start      = std::chrono::steady_clock::now();
	const auto elapsed_ms = [start] {
		return static_cast<int64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
		                                std::chrono::steady_clock::now() - start)
		                                .count());
	};
	std::atomic_size_t next = 0;
	std::atomic_size_t done = 0;
	const auto         work = [&] {
		for (auto i = next++; i < count; i = next++) {
			job(i);
			done.fetch_add(1, std::memory_order_relaxed);
		}
	};
	ReportParallelProgress(ParallelPhase::Start, 0, count, threads, 0);
	{
		std::mutex                  mutex;
		std::condition_variable_any wake;
		std::jthread                reporter([&](std::stop_token stop) {
			std::unique_lock lock(mutex);
			// Nothing notifies: each wait ends at the period or at the stop request.
			while (!wake.wait_for(lock, stop, report_every, [] { return false; }) &&
			       !stop.stop_requested()) {
				ReportParallelProgress(ParallelPhase::Running, done.load(std::memory_order_relaxed),
				                       count, threads, elapsed_ms());
			}
		});
		if (const auto pump = ParallelWaitPumpForThisThread(); pump != nullptr) {
			std::vector<std::jthread> helpers;
			for (auto i = threads; i > 0; i--) {
				helpers.emplace_back(work);
			}
			while (done.load(std::memory_order_acquire) < count) {
				pump();
				std::this_thread::sleep_for(std::chrono::milliseconds {100});
			}
		} else {
			std::vector<std::jthread> helpers;
			for (auto i = threads; i > 1; i--) {
				helpers.emplace_back(work);
			}
			work();
		} // The helpers join here.
		reporter.request_stop();
	} // The reporter joins here.
	ReportParallelProgress(ParallelPhase::Done, count, count, threads, elapsed_ms());
}

} // namespace Common

#endif // KYTY_COMMON_PARALLELFOR_H_
