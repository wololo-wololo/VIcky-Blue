#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_ACCESSBITMAP_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_ACCESSBITMAP_H_

#include <atomic>
#include <cstdint>

namespace Libs::Graphics {

// One bit for each 4 KB guest page below 2^44: the page has no host access (the GPU wrote it), so
// a load from it faults. The SRT walkers look here first and call g_walker_read for such a page; a
// fault costs some microseconds. A stale bit is harmless: the load faults as before, or the call reads
// the same memory.
inline constexpr uint64_t     ACCESS_BITMAP_DWORDS = 1ull << 27u;
inline std::atomic<uint32_t>* g_access_bitmap      = nullptr;
// WALKCOST (GPU thread): walks, their processor-counter ticks, the words they read, and the reads by a call.
inline uint64_t g_walks = 0, g_walk_ticks = 0, g_walk_reads = 0, g_walk_calls = 0;
// Words in grouped reads, and differences found by KYTY_WALK_GROUP_CHECK=1.
inline uint64_t g_walk_grouped = 0, g_walk_checked = 0, g_walk_differences = 0;
// Differences: the result, the flat words, the number of reads, a descriptor, the addresses.
inline uint64_t g_walk_difference_kinds[5] = {};
// Words of the plans by kind, once a walk: grouped, used more than once, vector, variable offset, few, other.
inline uint64_t g_walk_words[7] = {};
// The value; bit 32 set: not read.
inline uint64_t (*g_walker_read)(uint64_t address) = nullptr;
// tableWatch.h: two calls that give the same value, not 0, have the same bytes in the range.
// Taken before a read. GPU thread.
inline uint64_t (*g_table_version)(uint64_t address, uint64_t size) = nullptr;
// The backing store was written without a fault.
inline void (*g_backing_written)(uint64_t address, uint64_t size) noexcept = nullptr;

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_ACCESSBITMAP_H_
