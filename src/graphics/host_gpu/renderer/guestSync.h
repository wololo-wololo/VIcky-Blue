#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_GUESTSYNC_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_GUESTSYNC_H_

// Shader memory barriers where the guest asks for them, not around each call. The guest's own
// packets (partial flushes, acquire_mem, waits, queue changes) order its calls on the console; a
// barrier is recorded before the first call after such a packet, and when compute and graphics calls
// alternate. Copies, uploads and image transitions have barriers of their own against all earlier
// commands. GPU thread only. KYTY_GUEST_SYNC=0: the old barriers around each call.

#include "common/logging/log.h"
#include "common/stallReport.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/host_gpu/renderer/render.h"

#include <fmt/format.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace Libs::Graphics {

class GuestSync {
public:
	static GuestSync& Get() {
		static GuestSync sync;
		return sync;
	}

	// The phase changes between calls only, so a call sees one answer.
	[[nodiscard]] static bool Enabled() {
		static const bool on = [] {
			const char* value = std::getenv("KYTY_GUEST_SYNC");
			return value == nullptr || *value != '0';
		}();
		return on && GuestGpu::IsGpuThread();
	}

	// A guest packet (or a queue change: opcode 256) that orders GPU work.
	void Note(uint32_t opcode) {
		m_asked = true;
		++m_packets[opcode];
	}

	// Before a call is recorded, once its resources are ready.
	void Before(CommandBuffer& buffer, bool graphics, bool writes, bool shared) {
		++m_calls[graphics];
		const bool enabled = Enabled();
		bool       need    = !enabled && m_was;
		m_was              = enabled;
		if (enabled) {
			if (m_compute) {
				const bool asked = m_asked, kind = graphics, scratch = shared && m_shared;
				m_reasons[0] += asked;
				m_reasons[1] += !asked && kind;
				m_reasons[2] += !asked && !kind && scratch;
				need |= asked || kind || scratch;
			}
			if (m_graphics && !graphics) {
				m_reasons[1] += !need;
				need = true;
			}
			if (graphics && m_asked && (m_graphics_writes || (writes && m_graphics))) {
				m_reasons[0] += !need;
				need = true;
			}
		}
		if (need) {
			buffer.EndRendering();
			const vk::MemoryBarrier barrier {
			    .srcAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite,
			    .dstAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite};
			buffer.Handle().pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands, vk::PipelineStageFlagBits::eAllCommands,
			                                vk::DependencyFlags {}, 1, &barrier, 0, nullptr, 0, nullptr);
			m_compute = m_graphics = m_graphics_writes = m_shared = false;
			++m_barriers;
		}
		if (need || (!m_compute && !m_graphics)) m_asked = false;
		if (enabled) {
			m_compute |= !graphics;
			m_graphics |= graphics;
			m_graphics_writes |= graphics && writes;
			m_shared |= shared;
			m_shared_calls += shared;
		}
		Report();
	}

private:
	void Report() {
		if ((++m_count & 255u) != 0) return;
		const auto now     = std::chrono::steady_clock::now();
		const auto seconds = std::chrono::duration<double>(now - m_report).count();
		if (seconds < 5.0) return;
		m_report  = now;
		auto text = fmt::format("GUESTSYNC {:.1f} s: {} dispatches, {} draws, {} barriers (asked {}, kind change {}, shared memory {}), "
		                        "{} calls with shared memory | packets",
		                        seconds, m_calls[0], m_calls[1], m_barriers, m_reasons[0], m_reasons[1], m_reasons[2], m_shared_calls);
		for (uint32_t i = 0; i < m_packets.size(); ++i) {
			if (m_packets[i] != 0) text += fmt::format(" {:02x}: {}", i, m_packets[i]);
		}
		Log::WriteToConsoleAndLog(text + "\n");
		m_packets  = {};
		m_reasons  = {};
		m_calls    = {};
		m_barriers = m_shared_calls = 0;
	}

	bool m_asked = true, m_was = true;
	bool m_compute = false, m_graphics = false, m_graphics_writes = false, m_shared = false;
	std::array<uint64_t, 257>             m_packets {};
	std::array<uint64_t, 3>               m_reasons {};
	std::array<uint64_t, 2>               m_calls {};
	uint64_t                              m_barriers = 0, m_shared_calls = 0, m_count = 0;
	std::chrono::steady_clock::time_point m_report = std::chrono::steady_clock::now();
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_GUESTSYNC_H_
