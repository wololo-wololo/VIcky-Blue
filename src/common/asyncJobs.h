#ifndef KYTY_COMMON_ASYNCJOBS_H_
#define KYTY_COMMON_ASYNCJOBS_H_

#include "common/uniqueFunction.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <stop_token>
#include <thread>
#include <vector>

namespace Common {

// A flag that one thread sets once and other threads can test, or wait for with a time limit.
class Completion {
public:
	void Set() {
		{
			std::scoped_lock lock(m_mutex);
			m_set.store(true, std::memory_order_release);
		}
		m_changed.notify_all();
	}
	[[nodiscard]] bool IsSet() const { return m_set.load(std::memory_order_acquire); }
	// True when the flag is set before the limit ends.
	bool WaitFor(std::chrono::nanoseconds limit) {
		if (IsSet()) return true;
		std::unique_lock lock(m_mutex);
		return m_changed.wait_for(lock, limit, [this] { return m_set.load(std::memory_order_relaxed); });
	}

private:
	std::mutex              m_mutex;
	std::condition_variable m_changed;
	std::atomic<bool>       m_set {false};
};

// Runs posted jobs on a fixed number of worker threads, oldest job first. Stop() (and the
// destructor) drops the jobs that have not started and waits for the running ones.
class AsyncJobs {
public:
	explicit AsyncJobs(uint32_t workers) {
		m_workers.reserve(workers);
		for (uint32_t i = 0; i < workers; ++i) {
			m_workers.emplace_back([this](std::stop_token stop) { Work(stop); });
		}
	}
	~AsyncJobs() { Stop(); }
	AsyncJobs(const AsyncJobs&)            = delete;
	AsyncJobs& operator=(const AsyncJobs&) = delete;

	// Ignored after Stop().
	void Post(UniqueFunction<void>&& job) {
		{
			std::scoped_lock lock(m_mutex);
			if (m_stopped) return;
			m_jobs.push_back(std::move(job));
		}
		m_ready.notify_one();
	}
	// Jobs posted and not started yet.
	[[nodiscard]] size_t Queued() {
		std::scoped_lock lock(m_mutex);
		return m_jobs.size();
	}
	// Drops the queued jobs, waits for the running ones and returns the number dropped. Safe to
	// call again; later calls drop nothing.
	size_t Stop() {
		std::deque<UniqueFunction<void>> dropped;
		{
			std::scoped_lock lock(m_mutex);
			m_stopped = true;
			dropped.swap(m_jobs);
		}
		for (auto& worker: m_workers) worker.request_stop();
		m_workers.clear(); // joins
		return dropped.size();
	}

private:
	void Work(std::stop_token stop) {
		for (;;) {
			UniqueFunction<void> job;
			{
				std::unique_lock lock(m_mutex);
				if (!m_ready.wait(lock, stop, [this] { return !m_jobs.empty(); })) return;
				job = std::move(m_jobs.front());
				m_jobs.pop_front();
			}
			job();
		}
	}

	std::mutex                       m_mutex;
	std::condition_variable_any      m_ready;
	std::deque<UniqueFunction<void>> m_jobs;
	bool                             m_stopped = false;
	// Declared last, so the workers stop before the queue they read is destroyed.
	std::vector<std::jthread>        m_workers;
};

} // namespace Common

#endif // KYTY_COMMON_ASYNCJOBS_H_
