#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_REGIONMANAGER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_REGIONMANAGER_H_

#include "common/assert.h"
#include "graphics/host_gpu/pageManager.h"
#include "graphics/host_gpu/regionDefinitions.h"

#include <array>
#include <atomic>
#include <mutex>
#include <utility>

#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__)
#include <xmmintrin.h>
#endif

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h>
#undef MemoryBarrier
#elif defined(__APPLE__)
#include <pthread.h>
#elif defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace Libs::Graphics {

// The changes of the 64 KB counters (RegionManager::BumpEpochs) in order, so that a reader with
// many counters looks only at those that changed. A reader that is too late reads all counters.
class EpochJournal final {
public:
	static constexpr uint64_t SIZE = 1ull << 16u;
	struct Change {
		uint64_t first; // Address / 64 KB.
		uint64_t count;
	};

	void Push(uint64_t first, uint64_t count) noexcept {
		const auto index = m_head.fetch_add(1, std::memory_order_acq_rel);
		auto&      slot  = m_slots[static_cast<size_t>(index & (SIZE - 1u))];
		slot.sequence.store(0, std::memory_order_seq_cst);
		slot.value.store((first << 16u) | count, std::memory_order_release);
		slot.sequence.store(index + 1u, std::memory_order_release);
	}
	[[nodiscard]] uint64_t Head() const noexcept { return m_head.load(std::memory_order_acquire); }
	[[nodiscard]] bool     Read(uint64_t index, Change& change) const noexcept {
		const auto& slot = m_slots[static_cast<size_t>(index & (SIZE - 1u))];
		if (slot.sequence.load(std::memory_order_acquire) != index + 1u) return false;
		const auto value = slot.value.load(std::memory_order_acquire);
		if (slot.sequence.load(std::memory_order_acquire) != index + 1u) return false;
		change = {value >> 16u, value & 0xffffu};
		return true;
	}

private:
	struct Slot {
		std::atomic<uint64_t> sequence {0};
		std::atomic<uint64_t> value {0};
	};
	std::atomic<uint64_t>    m_head {0};
	std::array<Slot, SIZE> m_slots {};
};

inline EpochJournal g_epoch_journal;

class TrackingSpinLock final {
public:
	void lock() noexcept {
		const auto thread = CurrentThread();
		while (m_lock.test_and_set(std::memory_order_acquire)) {
			EXIT_NOT_IMPLEMENTED(m_owner.load(std::memory_order_relaxed) == thread);
			// Wait on reads, so the holder's cache line is not written until the lock is free.
			while (m_lock.test(std::memory_order_relaxed)) {
#if defined(__x86_64__) || defined(_M_X64)
				_mm_pause();
#elif defined(_M_ARM64)
				__yield();
#elif defined(__aarch64__)
				asm volatile("yield");
#endif
			}
		}
		m_owner.store(thread, std::memory_order_relaxed);
	}
	void unlock() noexcept {
		EXIT_NOT_IMPLEMENTED(m_owner.load(std::memory_order_relaxed) != CurrentThread());
		m_owner.store(0, std::memory_order_relaxed);
		m_lock.clear(std::memory_order_release);
	}

private:
	static uint32_t CurrentThread() noexcept {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
		return GetCurrentThreadId();
#elif defined(__APPLE__)
		// mach thread port is a nonzero per-thread id (0 is the "no owner" sentinel).
		static thread_local const uint32_t tid =
		    static_cast<uint32_t>(pthread_mach_thread_np(pthread_self()));
		return tid;
#elif defined(__linux__)
		static thread_local const uint32_t tid = static_cast<uint32_t>(::syscall(SYS_gettid));
		return tid;
#else
		EXIT("region tracking thread identity is unsupported on this platform\n");
#endif
	}

	std::atomic_flag     m_lock = ATOMIC_FLAG_INIT;
	std::atomic_uint32_t m_owner {0};
};

static_assert(std::atomic_uint32_t::is_always_lock_free);

class RegionManager final {
public:
	RegionManager(PageManager& page_manager, uint64_t cpu_addr)
	    : m_page_manager(page_manager), m_cpu_addr(cpu_addr) {
		m_cpu_dirty.Fill();
	}

	KYTY_CLASS_NO_COPY(RegionManager);

	template <DirtySource source>
	[[nodiscard]] bool IsModified(uint64_t offset, uint64_t size) const {
		const auto [start, end] = GetPageRange(offset, size);
		return GetBits<source>().Any(start, end);
	}

	template <DirtySource source, bool enable>
	void ChangeState(uint64_t offset, uint64_t size) {
		const auto [start, end] = GetPageRange(offset, size);
		if constexpr (source == DirtySource::Cpu && enable) {
			if (m_gpu_dirty.Any(start, end)) {
				EXIT("CPU dirty state conflicts with GPU dirty state\n");
			}
		}
		auto&      bits = GetBits<source>();
		RegionBits changed = enable ? RegionBits(~bits, start, end) : RegionBits(bits, start, end);
		if constexpr (enable) {
			bits.SetRange(start, end);
		} else {
			bits.UnsetRange(start, end);
		}
		// A CPU write or the end of GPU ownership makes a remembered bind of these pages stale.
		// The caller holds the lock and the pages are still protected, so a bind that reads the old
		// value ran before the write.
		if constexpr ((source == DirtySource::Cpu && enable) || (source == DirtySource::Gpu && !enable)) {
			if (!changed.None()) BumpEpochs(offset, size);
		}
		if constexpr (source == DirtySource::Cpu) {
			UpdateProtection<!enable, false>(changed);
		} else {
			UpdateProtection<enable, true>(changed);
		}
	}

	// A change counter per EPOCH_BYTES, read by the big-table bind memo (descriptors.cpp).
	static constexpr uint64_t EPOCH_BYTES = 64ull * 1024ull;

	void BumpEpochs(uint64_t offset, uint64_t size) noexcept {
		const auto last = (offset + size - 1u) / EPOCH_BYTES;
		for (auto i = offset / EPOCH_BYTES; i <= last; ++i) {
			m_epochs[static_cast<size_t>(i)].fetch_add(1, std::memory_order_acq_rel);
		}
		g_epoch_journal.Push((m_cpu_addr + offset) / EPOCH_BYTES, last - offset / EPOCH_BYTES + 1u);
	}
	[[nodiscard]] const std::atomic_uint32_t& Epoch(uint64_t offset) const noexcept {
		return m_epochs[static_cast<size_t>(offset / EPOCH_BYTES)];
	}

	template <DirtySource source, bool clear, typename Func>
	void ForEachModifiedRange(uint64_t offset, uint64_t size, Func&& func) {
		const auto [start, end] = GetPageRange(offset, size);
		auto&      bits         = GetBits<source>();
		if (!bits.Any(start, end)) {
			return;
		}
		RegionBits mask(bits, start, end);
		if constexpr (clear) {
			if constexpr (source == DirtySource::Gpu) BumpEpochs(offset, size);
			bits.UnsetRange(start, end);
			if constexpr (source == DirtySource::Cpu) {
				UpdateProtection<true, false>(mask);
			} else {
				UpdateProtection<false, true>(mask);
			}
		}
		for (const auto [first, last]: mask) {
			func(m_cpu_addr + first * TRACKER_PAGE_SIZE, (last - first) * TRACKER_PAGE_SIZE);
		}
	}

	TrackingSpinLock lock;

private:
	// CPU-dirty pages are not write-watched; GPU-dirty pages are read-watched.
	template <bool track, bool is_read>
	void UpdateProtection(RegionBits& changed) {
		if (!changed.None()) {
			m_page_manager.UpdatePageWatchersForRegion<track, is_read>(m_cpu_addr, changed);
		}
	}

	template <DirtySource source>
	RegionBits& GetBits() {
		if constexpr (source == DirtySource::Cpu) {
			return m_cpu_dirty;
		} else {
			return m_gpu_dirty;
		}
	}

	template <DirtySource source>
	const RegionBits& GetBits() const {
		if constexpr (source == DirtySource::Cpu) {
			return m_cpu_dirty;
		} else {
			return m_gpu_dirty;
		}
	}

	[[nodiscard]] static std::pair<size_t, size_t> GetPageRange(uint64_t offset, uint64_t size) {
		return {static_cast<size_t>(offset / TRACKER_PAGE_SIZE),
		        static_cast<size_t>((offset + size + TRACKER_PAGE_SIZE - 1) / TRACKER_PAGE_SIZE)};
	}

	PageManager& m_page_manager;
	uint64_t     m_cpu_addr = 0;
	RegionBits   m_cpu_dirty;
	RegionBits   m_gpu_dirty;
	std::array<std::atomic_uint32_t, TRACKER_REGION_SIZE / EPOCH_BYTES> m_epochs {};
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_REGIONMANAGER_H_
