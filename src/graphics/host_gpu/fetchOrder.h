#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_FETCHORDER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_FETCHORDER_H_

#include "graphics/host_gpu/rangeSet.h"

#include <cstdint>

namespace Libs::Graphics {

// The command processor fetches packets ahead of the shader work it launches, so on the GPU a
// shader write is visible to command fetch only after the guest makes the fetcher wait for it: a
// PFP_SYNC_ME after a wait in the micro engine, a WAIT_REG_MEM on the prefetch parser, or a REWIND
// that reloads the command data. ACQUIRE_MEM and CS_PARTIAL_FLUSH do not hold back the fetcher.
//
// Between two such packets (one fetch epoch), bytes whose only pending GPU-write markings were
// recorded in the current epoch can be fetched with the contents the guest last wrote, without
// waiting for the GPU. A marking of bytes that are already GPU-modified keeps the older marking.
class FetchOrderTracker final {
public:
	// Call before `gpu_modified` takes the new range.
	void NoteMarking(const RangeSet& gpu_modified, uint64_t vaddr, uint64_t size) {
		if (m_current.Contains(vaddr, size)) {
			return;
		}
		const auto end = vaddr + size;
		auto       at  = vaddr;
		gpu_modified.ForEachInRange(vaddr, size, [&](uint64_t begin, uint64_t last) {
			if (begin > at) {
				m_current.Add(at, begin - at);
			}
			at = last;
		});
		if (at < end) {
			m_current.Add(at, end - at);
		}
	}

	// The same for sorted and disjoint ranges that have no GPU-modified bytes, in linear time.
	template <typename Ranges>
	void NoteNewMarkings(const Ranges& ranges) {
		m_current.AddSorted(ranges);
	}

	// A packet that orders command fetch after earlier GPU work.
	void Advance() {
		if (!m_current.Empty()) {
			m_current = {};
		}
	}

	// True when every GPU-modified byte of the range was marked in the current epoch.
	[[nodiscard]] bool IsUnordered(const RangeSet& gpu_modified, uint64_t vaddr,
	                               uint64_t size) const {
		bool unordered = true;
		gpu_modified.ForEachInRange(vaddr, size, [&](uint64_t begin, uint64_t last) {
			if (unordered && !m_current.Contains(begin, last - begin)) {
				unordered = false;
			}
		});
		return unordered;
	}

private:
	// Bytes first marked GPU-modified in the current epoch.
	RangeSet m_current;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_FETCHORDER_H_
