#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_INDIRECTARGS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_INDIRECTARGS_H_

#include "common/logging/log.h"
#include "common/stallReport.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "kernel/memory.h"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fmt/format.h>
#include <unordered_map>

namespace Libs::Graphics {

// Indirect calls that draw or dispatch nothing. The guest records many of them (one for each bin)
// and the GPU decides which ones are empty, so a call costs the host its whole preparation for nothing.
// KYTY_ARGS_READ=1 (default 0): where the GPU wrote the arguments, read them back first: one readback
// brings a window of 512 KB, which serves the calls behind it. A window whose readbacks take longer than
// the calls they save (KYTY_ARGS_CALL_US each, default 40) gets no more of them for 100 frames. 0: only arguments that the CPU can read without a wait.
class IndirectArgs {
public:
	static IndirectArgs& Get() {
		static IndirectArgs args;
		return args;
	}

	// All records are empty: the call does nothing. On the GPU thread, with the context locked.
	bool Empty(RenderContext& context, uint64_t address, uint32_t stride, uint32_t count, bool dispatch) {
		auto& stats = m_stats[dispatch ? 0 : 1];
		Report();
		++stats.calls;
		stats.records += count;
		if (count == 0 || count > 256u || !context.HasGpu()) return false;
		const uint32_t words = dispatch ? 3u : 2u;
		const auto     size  = uint64_t {count - 1u} * stride + words * sizeof(uint32_t);
		auto&          cache = context.GetBufferCache();
		const auto     frame = context.GetGpu().GetFrameNum();
		auto&          block = m_blocks[address >> 19u];
		if (cache.HasGpuDirtyBytes(address, size)) {
			++stats.dirty;
			uint32_t direct[MaxDirect / sizeof(uint32_t)];
			if (size <= MaxDirect && cache.TryReadDirect(address, direct, size, true)) {
				++stats.direct;
				for (uint32_t i = 0; i < count; ++i) {
					uint32_t record[3];
					std::memcpy(record, reinterpret_cast<const uint8_t*>(direct) + uint64_t {i} * stride, words * sizeof(uint32_t));
					if (record[0] != 0 && record[1] != 0 && (!dispatch || record[2] != 0)) {
						++stats.full;
						return false;
					}
				}
				++stats.empty;
				++stats.direct_empty;
				return true;
			}
			static const bool on = [] {
				const char* value = std::getenv("KYTY_ARGS_READ");
				return value != nullptr && *value == '1';
			}();
			if (!on || frame < block.stop) return false;
			static const int64_t call_ns = [] {
				const char* value = std::getenv("KYTY_ARGS_CALL_US");
				return (value == nullptr ? 40 : std::atoll(value)) * 1000;
			}();
			if (block.reads >= 8u || block.nanoseconds > 10'000'000) {
				const bool pays = block.saved * call_ns >= block.nanoseconds;
				block           = {};
				if (!pays) {
					++m_stops;
					block.stop = frame + 100;
					return false;
				}
			}
			const auto start = Common::StallReport::FastTime();
			cache.ReadMemory(address, size);
			const auto took = (Common::StallReport::FastTime() - start).count();
			stats.nanoseconds += took;
			block.nanoseconds += took;
			++block.reads;
			++stats.reads;
		}
		for (uint32_t i = 0; i < count; ++i) {
			uint32_t record[3];
			if (!LibKernel::Memory::TryReadBacking(address + uint64_t {i} * stride, record, words * sizeof(uint32_t))) return false;
			if (record[0] != 0 && record[1] != 0 && (!dispatch || record[2] != 0)) {
				++stats.full;
				return false;
			}
		}
		++stats.empty;
		++block.saved;
		return true;
	}

private:
	static constexpr uint64_t MaxDirect = 256; // BufferCache::TryReadDirect
	struct Stats {
		uint64_t direct = 0, direct_empty = 0;
		uint64_t calls = 0, records = 0, dirty = 0, reads = 0, empty = 0, full = 0;
		int64_t  nanoseconds = 0;
	};
	struct Block {
		uint32_t reads       = 0;
		int64_t  saved       = 0;
		int64_t  nanoseconds = 0;
		int      stop        = 0;
	};

	void Report() {
		const auto now = Common::StallReport::FastTime();
		if (now - m_report < std::chrono::seconds(5)) return;
		m_report  = now;
		auto text = std::string("INDIRECT");
		for (int i = 0; i < 2; ++i) {
			const auto& s = m_stats[i];
			text += fmt::format(" {} {} calls ({} records): empty {}, not empty {}, GPU-written {}, direct {} (empty {}), reads {} in {:.1f} ms |",
			                    i == 0 ? "dispatches" : "draws", s.calls, s.records, s.empty, s.full, s.dirty, s.direct, s.direct_empty, s.reads,
			                    static_cast<double>(s.nanoseconds) / 1e6);
		}
		text += fmt::format(" blocks {}, stopped {}", m_blocks.size(), m_stops);
		Log::WriteToConsoleAndLog(text + "\n");
		m_stats[0] = m_stats[1] = {};
		m_stops = 0;
		if (m_blocks.size() > 65536u) m_blocks.clear();
	}

	Stats                                  m_stats[2];
	std::unordered_map<uint64_t, Block>    m_blocks;
	uint64_t                               m_stops = 0;
	std::chrono::steady_clock::time_point  m_report = Common::StallReport::FastTime();
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_INDIRECTARGS_H_
