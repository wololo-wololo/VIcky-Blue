#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_GPUTIMES_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_GPUTIMES_H_

// Where the host GPU's time goes (KYTY_GPU_TIMES=1). Bottom-of-pipe timestamps around each
// dispatch and each render pass; the time up to a stamp belongs to the stamp's label. GPU thread only.

#include "common/logging/log.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/host_gpu/graphicContext.h"

#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace Libs::Graphics {

class GpuTimes {
public:
	enum class Kind : uint8_t { Start, Other, Dispatch, Pass };

	static GpuTimes& Get() {
		static GpuTimes times;
		return times;
	}
	static bool Enabled() {
		static const bool on = [] {
			const char* value = std::getenv("KYTY_GPU_TIMES");
			return value != nullptr && (*value == '1' || *value == '2');
		}();
		return on && GuestGpu::IsGpuThread(); // The present thread has its own scheduler.
	}
	// KYTY_GPU_TIMES=2: only the ends of the command buffers, which does not slow the calls.
	static bool Detailed() {
		static const bool on = [] {
			const char* value = std::getenv("KYTY_GPU_TIMES");
			return value != nullptr && *value == '1';
		}();
		return on && Enabled();
	}

	void Begin(GraphicContext& graphics, vk::CommandBuffer command) {
		if (!m_pool) {
			m_device = graphics.device;
			m_period = graphics.physical_device_properties.limits.timestampPeriod;
			const vk::QueryPoolCreateInfo info {.queryType = vk::QueryType::eTimestamp, .queryCount = Count};
			if (m_device.createQueryPool(&info, nullptr, &m_pool) != vk::Result::eSuccess) return;
			m_device.resetQueryPool(m_pool, 0, Count);
			m_results.resize(Count);
		}
		m_open = true;
		m_current.clear();
		Stamp(command, Kind::Start, 0);
	}

	void Stamp(vk::CommandBuffer command, Kind kind, uint64_t hash) {
		if (!m_open) return;
		if (m_used + 1 >= Count) {
			++m_lost;
			return;
		}
		command.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, m_pool, static_cast<uint32_t>(m_next));
		m_current.push_back({kind, hash});
		m_next = (m_next + 1) % Count;
		++m_used;
	}

	// The command buffer ends: its stamps are ready once `tick` has run.
	void End(vk::CommandBuffer command, uint64_t tick) {
		if (!m_open) return;
		Stamp(command, Kind::Other, 0);
		m_open = false;
		m_batches.push_back({tick, m_start, std::move(m_current)});
		m_current = {};
		m_start   = m_next;
	}

	template <typename IsFree>
	void Poll(IsFree&& is_free) {
		while (!m_batches.empty() && is_free(m_batches.front().tick)) {
			Read(m_batches.front());
			m_batches.pop_front();
		}
		const auto now     = std::chrono::steady_clock::now();
		const auto seconds = std::chrono::duration<double>(now - m_report).count();
		if (seconds < 5.0) return;
		m_report = now;
		Report(seconds);
	}

private:
	static constexpr uint32_t Count = 1u << 17u;

	struct Entry {
		Kind     kind;
		uint64_t hash;
	};
	struct Batch {
		uint64_t           tick;
		uint64_t           first;
		std::vector<Entry> entries;
	};
	struct Sum {
		double   ms    = 0;
		uint64_t count = 0;
	};

	void Read(const Batch& batch) {
		const auto total = static_cast<uint32_t>(batch.entries.size());
		for (uint32_t done = 0; done < total;) {
			const auto at   = static_cast<uint32_t>((batch.first + done) % Count);
			const auto part = std::min(total - done, Count - at);
			if (m_device.getQueryPoolResults(m_pool, at, part, part * sizeof(uint64_t), m_results.data() + done,
			                                 sizeof(uint64_t), vk::QueryResultFlagBits::e64) != vk::Result::eSuccess) {
				++m_failed;
			}
			m_device.resetQueryPool(m_pool, at, part);
			done += part;
		}
		m_used -= total;
		for (uint32_t i = 1; i < total; ++i) {
			const auto& entry = batch.entries[i];
			const auto  ms    = m_results[i] > m_results[i - 1]
			                        ? static_cast<double>(m_results[i] - m_results[i - 1]) * m_period / 1e6
			                        : 0.0;
			auto&       sum   = m_sums[{static_cast<int>(entry.kind), entry.hash}];
			sum.ms += ms;
			++sum.count;
			auto& kind = m_kinds[static_cast<int>(entry.kind)];
			kind.ms += ms;
			++kind.count;
		}
		if (total != 0) {
			const auto first = m_results[0], last = m_results[total - 1];
			// Command buffers overlap at their edges; the time is counted one time.
			const auto from = std::max(first, m_last);
			if (last > from) m_busy += static_cast<double>(last - from) * m_period / 1e6;
			m_last = std::max(m_last, last);
		}
		++m_buffers;
	}

	void Report(double seconds) {
		std::vector<std::pair<std::pair<int, uint64_t>, Sum>> sums(m_sums.begin(), m_sums.end());
		std::ranges::sort(sums, [](const auto& a, const auto& b) { return a.second.ms > b.second.ms; });
		auto text = fmt::format(
		    "GPUTIMES {:.1f} s: busy {:.0f} ms in {} command buffers | dispatches {} in {:.0f} ms, passes {} in {:.0f} ms, "
		    "other {} in {:.0f} ms | lost {} failed {}",
		    seconds, m_busy, m_buffers, m_kinds[2].count, m_kinds[2].ms, m_kinds[3].count, m_kinds[3].ms, m_kinds[1].count,
		    m_kinds[1].ms, m_lost, m_failed);
		for (size_t i = 0; i < sums.size() && i < 30; ++i) {
			const auto& [key, sum] = sums[i];
			text += fmt::format(" | {} {:016x}: {} in {:.1f} ms", key.first == 2 ? "CS" : key.first == 3 ? "pass" : "other",
			                    key.second, sum.count, sum.ms);
		}
		std::ranges::sort(sums, [](const auto& a, const auto& b) { return a.second.count > b.second.count; });
		text += "\nGPUCOUNTS";
		for (size_t i = 0; i < sums.size() && i < 40; ++i) {
			const auto& [key, sum] = sums[i];
			if (key.first == 1) continue;
			text += fmt::format(" | {} {:016x}: {}", key.first == 2 ? "CS" : "pass", key.second, sum.count);
		}
		text += fmt::format(" | {} in all", sums.size());
		Log::WriteToConsoleAndLog(text + "\n");
		m_sums.clear();
		m_kinds   = {};
		m_busy    = 0;
		m_buffers = m_lost = m_failed = 0;
	}

	vk::Device                                m_device;
	vk::QueryPool                             m_pool;
	double                                    m_period = 1;
	bool                                      m_open   = false;
	uint64_t                                  m_next = 0, m_start = 0, m_used = 0, m_last = 0;
	std::vector<Entry>                        m_current;
	std::deque<Batch>                         m_batches;
	std::vector<uint64_t>                     m_results;
	std::map<std::pair<int, uint64_t>, Sum>   m_sums;
	std::array<Sum, 4>                        m_kinds {};
	double                                    m_busy    = 0;
	uint64_t                                  m_buffers = 0, m_lost = 0, m_failed = 0;
	std::chrono::steady_clock::time_point     m_report = std::chrono::steady_clock::now();
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_GPUTIMES_H_
