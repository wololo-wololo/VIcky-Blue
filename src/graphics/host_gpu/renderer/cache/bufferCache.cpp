#include "graphics/host_gpu/renderer/cache/bufferCache.h"

#include "common/alignment.h"
#include "common/assert.h"
#include "common/debugCounters.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/stallReport.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/host_gpu/commandRecorder.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "kernel/memory.h"

#include <cstdlib>
#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include <fmt/format.h>
#include <smmintrin.h>

namespace Libs::Graphics {

namespace {

// Who makes the CPU wait for GPU data, each 5 s (GPU thread only).
struct ReadbackSite {
	uint64_t count = 0, ns = 0, bytes = 0, first = ~uint64_t {0}, last = 0;
	std::unordered_map<uint64_t, uint32_t> pages; // Of 64 KB.
	uint64_t same = 0, clean = 0;
};
std::unordered_map<std::string, ReadbackSite> g_readbacks;
uint64_t                                      g_readback_bytes = 0; // The last download's.

// A readback also downloads the windows that were read back before and are GPU-modified
// again, with one wait for all of them (KYTY_READBACK_PREFETCH, 0 = off). A window's own readback
// adds to its score and each prefetch takes from it: a useful prefetch makes no readback, so the
// score runs out and one readback renews it. GPU thread only.
std::unordered_map<uint64_t, int32_t> g_hot_windows; // Window index -> score.
struct PrefetchStats {
	uint64_t batches = 0, windows = 0, bytes = 0;
};
PrefetchStats g_prefetch_stats;
constexpr int32_t  HotScore          = 6;
constexpr int32_t  MaxHotScore       = 24;
constexpr uint64_t MaxPrefetchBytes  = 8 * 1024 * 1024;
constexpr size_t   MaxPrefetchRanges = 256;

// The faulting instruction's place in this program, or its address in generated or library code.
uint64_t FaultOffset() {
	const auto ip   = Common::StallReport::t_fault_ip;
	const auto base = reinterpret_cast<uint64_t>(GetModuleHandleW(nullptr));
	return ip >= base && ip - base < (uint64_t {1} << 28u) ? ip - base : ip;
}

// The last big written binds, to name the one that marked a page the GPU thread waits for.
constexpr uint64_t BigBind = 256 * 1024;
struct BigMark {
	uint64_t vaddr = 0, size = 0, hash = 0;
	bool     table = false;
};
std::array<BigMark, 4096> g_big_marks;
uint64_t                  g_big_mark_count = 0;
struct MarkerKey {
	uint64_t hash, size, vaddr;
	bool     table;
	auto     operator<=>(const MarkerKey&) const = default;
};
std::map<MarkerKey, uint64_t> g_markers;

void NoteMarker(uint64_t vaddr) {
	const auto kept = std::min<uint64_t>(g_big_mark_count, g_big_marks.size());
	for (uint64_t i = 0; i < kept; ++i) {
		const auto& mark = g_big_marks[(g_big_mark_count - 1 - i) % g_big_marks.size()];
		if (vaddr < mark.vaddr || vaddr - mark.vaddr >= mark.size) continue;
		++g_markers[{mark.hash, mark.size, mark.vaddr, mark.table}];
		return;
	}
	++g_markers[{0, 0, 0, false}];
}

// GPU writes that are not finished, oldest first (GPU thread). Those from g_written_open on
// belong to a call that can still be recorded later.
struct WrittenBind {
	uint64_t                   vaddr = 0, size = 0, tick = 0;
	BufferCache::WrittenRanges ranges; // A big table's binds.
};
std::deque<WrittenBind> g_written;
size_t                  g_written_open = 0;
struct CopyQueueStats {
	uint64_t finished = 0, submitted = 0, recording = 0, table = 0, narrowed = 0, bytes = 0, ns = 0, main_ns = 0, longest = 0;
};
CopyQueueStats g_copy_stats;

bool PrefetchReadbacks() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_READBACK_PREFETCH");
		const bool  result = value != nullptr && *value != '0';
		Log::WriteToConsoleAndLog(fmt::format("Readback prefetch: {} (KYTY_READBACK_PREFETCH)\n", result ? "on" : "off"));
		return result;
	}();
	return on;
}

// Downloaded bytes against the bytes the CPU has, by who marked them (KYTY_READBACK_CHECK=1).
struct CheckStats {
	uint64_t bytes = 0, changed = 0; // Changed in pieces of 256 bytes.
};
struct ReadbackCheck {
	CheckStats table, other;
	uint64_t   readbacks = 0, same = 0, same_table = 0, clean = 0, unread = 0;
	std::unordered_map<uint64_t, uint32_t> changed_tables; // 64 KB pages.
};
ReadbackCheck g_check;
bool          g_last_same = false, g_last_table = false, g_last_clean = false;

bool CheckReadbacks() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_READBACK_CHECK");
		return value != nullptr && *value == '1';
	}();
	return on;
}

bool TableTrust() {
	static const bool on = [] {
		const char* value  = std::getenv("KYTY_TABLE_TRUST");
		const bool  result = value == nullptr || *value != '0';
		Log::WriteToConsoleAndLog(fmt::format("Table trust: {} (KYTY_TABLE_TRUST)\n", result ? "on" : "off"));
		return result;
	}();
	return on;
}

struct TrustStats {
	uint64_t skipped_bytes = 0, learned_bytes = 0, audited_bytes = 0, changed_pages = 0, unmapped_bytes = 0;
	uint64_t total_changed_pages = 0;
};
TrustStats g_trust;
uint64_t   g_write_through = 0;

constexpr uint64_t TrustPage    = 4096;
constexpr int64_t  TrustSeconds = 60; // Then the pages are checked again.

int64_t TrustNow() {
	return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// KYTY_SRT_SPECULATE=1: 256-byte blocks of GPU-written memory that shader resource
// reads touch. A block whose downloads equal the CPU's bytes some times in a row is served from the
// CPU's bytes for a lease; then one real readback checks it again. A difference ends it.
struct SpeculateBlock {
	uint32_t streak = 0, wrong = 0;
	int64_t  until = 0; // ms
};
constexpr uint64_t SpeculateBlockBits = 8;
constexpr size_t   MaxSpeculateBlocks = 1u << 20u;
std::unordered_map<uint64_t, SpeculateBlock> g_speculate;
struct SpeculateStats {
	uint64_t served = 0, unknown = 0, expired = 0, streak = 0, same = 0, changed = 0, wrong = 0;
};
SpeculateStats g_speculate_stats;

bool Speculate() {
	static const bool on = [] {
		const char* value  = std::getenv("KYTY_SRT_SPECULATE");
		const bool  result = value != nullptr && *value == '1';
		Log::WriteToConsoleAndLog(fmt::format("SRT speculation: {} (KYTY_SRT_SPECULATE)\n", result ? "on" : "off"));
		return result;
	}();
	return on;
}

int64_t NowMs() {
	return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// The bytes [vaddr, vaddr + size) came back from the GPU; `old` is what the CPU had.
void LearnSpeculate(uint64_t vaddr, uint64_t size, const uint8_t* now, const uint8_t* old) {
	const auto time = NowMs();
	const auto end  = vaddr + size;
	for (auto block = vaddr >> SpeculateBlockBits; (block << SpeculateBlockBits) < end; ++block) {
		const auto from = std::max(block << SpeculateBlockBits, vaddr);
		const auto to   = std::min((block + 1) << SpeculateBlockBits, end);
		const bool same = std::memcmp(now + (from - vaddr), old + (from - vaddr), to - from) == 0;
		++(same ? g_speculate_stats.same : g_speculate_stats.changed);
		const auto found = g_speculate.find(block);
		if (found == g_speculate.end()) {
			// A block that changes each time needs no entry.
			if (same && g_speculate.size() < MaxSpeculateBlocks) g_speculate.emplace(block, SpeculateBlock {1, 0, 0});
			continue;
		}
		auto& entry = found->second;
		if (!same) {
			if (entry.until != 0) {
				++entry.wrong;
				++g_speculate_stats.wrong;
			}
			entry.streak = 0;
			entry.until  = 0;
			continue;
		}
		++entry.streak;
		// One wrong lease ends it for good.
		if (entry.wrong == 0 && entry.streak >= 8u) {
			entry.until = time + 1000;
		}
	}
}

void NoteReadback(const std::string& site, uint64_t vaddr, int64_t ns) {
	static auto start = std::chrono::steady_clock::now();
	auto&       note  = g_readbacks[site];
	++note.count;
	note.ns += static_cast<uint64_t>(ns);
	note.bytes += g_readback_bytes;
	note.first = std::min(note.first, vaddr);
	note.last  = std::max(note.last, vaddr);
	++note.pages[vaddr >> 16u];
	if (CheckReadbacks() || TableTrust()) {
		note.same += g_last_same ? 1u : 0u;
		note.clean += g_last_clean ? 1u : 0u;
		++g_check.readbacks;
		g_check.same += g_last_same ? 1u : 0u;
		g_check.same_table += g_last_same && g_last_table ? 1u : 0u;
		g_check.clean += g_last_clean ? 1u : 0u;
	}
	const auto now = std::chrono::steady_clock::now();
	const auto seconds = std::chrono::duration<double>(now - start).count();
	if (seconds < 5.0) return;
	start = now;
	std::vector<std::pair<std::string, ReadbackSite>> sites(g_readbacks.begin(), g_readbacks.end());
	g_readbacks.clear();
	const auto prefetch = std::exchange(g_prefetch_stats, {});
	std::ranges::sort(sites, [](const auto& a, const auto& b) { return a.second.ns > b.second.ns; });
	auto text = fmt::format("READBACKCOST {:.1f} s: prefetch {} batches, {} ranges, {} KB, {} hot windows;", seconds,
	                        prefetch.batches, prefetch.windows, prefetch.bytes >> 10u, g_hot_windows.size());
	for (size_t i = 0; i < sites.size() && i < 12; ++i) {
		const auto& [name, value] = sites[i];
		std::pair<uint64_t, uint32_t> top {};
		for (const auto& page: value.pages) {
			if (page.second > top.second) top = page;
		}
		text += fmt::format(" | {}: {} (same {}, clean {}) in {:.0f} ms, {} KB, {} pages (top 0x{:x} x{})", name,
		                    value.count, value.same, value.clean, value.ns / 1e6,
		                    value.bytes >> 10u, value.pages.size(), top.first << 16u, top.second);
	}
	Log::WriteToConsoleAndLog(text + "\n");
	if (Speculate()) {
		const auto stats = std::exchange(g_speculate_stats, {});
		Log::WriteToConsoleAndLog(fmt::format(
		    "SPECULATE reads served {}, not served: unknown block {}, lease ended {}, streak too short {} | learned blocks same {}, "
		    "changed {}, wrong leases {} | {} blocks\n",
		    stats.served, stats.unknown, stats.expired, stats.streak, stats.same, stats.changed, stats.wrong,
		    g_speculate.size()));
	}
	if (const auto c = std::exchange(g_copy_stats, {}); c.finished + c.submitted + c.recording != 0) {
		Log::WriteToConsoleAndLog(fmt::format(
		    "COPYQUEUE readbacks: {} finished and {} submitted writes by the copy queue ({} KB, {:.0f} ms, {} with a smaller window), {} "
		    "by the main queue ({} of them for a table bind; {:.0f} ms) | not finished writes at most {}\n",
		    c.finished, c.submitted, c.bytes >> 10u, c.ns / 1e6, c.narrowed, c.recording, c.table, c.main_ns / 1e6, c.longest));
	}
	if (!g_markers.empty()) {
		std::vector<std::pair<MarkerKey, uint64_t>> markers(g_markers.begin(), g_markers.end());
		g_markers.clear();
		std::ranges::sort(markers, [](const auto& a, const auto& b) { return a.second > b.second; });
		std::string line = "READBACKMARKER (GPU thread waits, by the last big written bind)";
		for (size_t i = 0; i < markers.size() && i < 10; ++i) {
			const auto& [key, count] = markers[i];
			line += fmt::format(" | {:016x} 0x{:x}+{} KB{}: {}", key.hash, key.vaddr, key.size >> 10u,
			                    key.table ? " table" : "", count);
		}
		Log::WriteToConsoleAndLog(line + "\n");
	}
	if (TableTrust()) {
		Log::WriteToConsoleAndLog(fmt::format(
		    "TABLETRUST write-through {}, marks skipped {} KB, learned {} KB, checked again {} KB, pages that changed {} (all {}), unmapped "
		    "{} KB\n",
		    std::exchange(g_write_through, 0), g_trust.skipped_bytes >> 10u, g_trust.learned_bytes >> 10u, g_trust.audited_bytes >> 10u,
		    g_trust.changed_pages, g_trust.total_changed_pages, g_trust.unmapped_bytes >> 10u));
		const auto total = g_trust.total_changed_pages;
		g_trust          = {};
		g_trust.total_changed_pages = total;
	}
	if (CheckReadbacks()) {
		const auto check = std::exchange(g_check, {});
		std::pair<uint64_t, uint32_t> top {};
		for (const auto& page: check.changed_tables) {
			if (page.second > top.second) top = page;
		}
		Log::WriteToConsoleAndLog(fmt::format(
		    "READBACKCHECK {} readbacks: {} same bytes ({} only table marks), {} where the bytes asked for were not "
		    "GPU-written | table marks {} KB, changed {} KB in {} pages (top 0x{:x} x{}) | other marks {} KB, changed "
		    "{} KB | unread {}\n",
		    check.readbacks, check.same, check.same_table, check.clean, check.table.bytes >> 10u,
		    check.table.changed >> 10u, check.changed_tables.size(), top.first << 16u, top.second,
		    check.other.bytes >> 10u, check.other.changed >> 10u, check.unread));
	}
}

constexpr uint64_t MiB           = 1024 * 1024;
constexpr uint64_t GdsBufferSize = 64 * 1024;
// GPU-modified ranges come as many small scattered islands, so a readback widens to a window.
constexpr uint64_t DownloadWindowSize = 512 * 1024;

std::pair<Buffer*, uint64_t> UploadMemory(GraphicContext& graphics, CommandScheduler& scheduler,
                                        StreamBuffer& staging, uint64_t size, uint64_t alignment,
                                        vk::BufferUsageFlags usage, const auto& write) {
	const auto [mapped, offset] = staging.Map(size, alignment);
	if (mapped != nullptr) {
		write(mapped, offset);
		staging.Commit();
		return {&staging, offset};
	}

	// Large transfers use the same one-time host allocation as ordinary buffer uploads.
	auto temporary = std::make_unique<Buffer>(graphics, scheduler, MemoryUsage::Upload, 0,
	                                         usage, size);
	write(temporary->Mapped().data(), 0);
	temporary->Flush(0, size);
	auto* buffer = temporary.get();
	scheduler.DeferOperation([owner = std::move(temporary)]() mutable { owner.reset(); });
	return {buffer, 0};
}

} // namespace

// The BDA page table covers 1.5 TB of guest addresses (768 MB). Only the parts with
// registered buffers get memory; the other parts read zero.
class BufferCache::TableMemory {
public:
	static constexpr uint64_t ChunkSize = 256 * 1024; // 512 MB of guest addresses.
	static constexpr uint64_t PoolSize  = 64 * MiB;

	TableMemory(GraphicContext& graphics, CommandScheduler& scheduler, vk::Buffer table, uint64_t size)
	    : m_graphics(graphics), m_scheduler(scheduler), m_table(table), m_bound((size + ChunkSize - 1) / ChunkSize, false),
	      m_size(size) {
		vk::MemoryRequirements needs {};
		graphics.device.getBufferMemoryRequirements(table, &needs);
		EXIT_IF(needs.alignment > ChunkSize);
		vk::BufferCreateInfo info {};
		info.size  = PoolSize;
		info.usage = vk::BufferUsageFlagBits::eTransferDst;
		EXIT_IF(graphics.device.createBuffer(&info, nullptr, &m_pool) != vk::Result::eSuccess);
		vk::MemoryRequirements own {};
		graphics.device.getBufferMemoryRequirements(m_pool, &own);
		VkMemoryRequirements both {};
		both.size           = std::max<uint64_t>(own.size, PoolSize);
		both.alignment      = std::max<uint64_t>({needs.alignment, own.alignment, ChunkSize});
		both.memoryTypeBits = needs.memoryTypeBits & own.memoryTypeBits;
		VmaAllocationCreateInfo create {};
		create.flags         = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
		create.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
		EXIT_IF(vmaAllocateMemory(graphics.allocator, &both, &create, &m_allocation, &m_info) != VK_SUCCESS);
		EXIT_IF(vmaBindBufferMemory(graphics.allocator, m_allocation, m_pool) != VK_SUCCESS);
	}
	~TableMemory() {
		m_graphics.device.destroyBuffer(m_pool, nullptr);
		vmaFreeMemory(m_graphics.allocator, m_allocation);
	}
	KYTY_CLASS_NO_COPY(TableMemory);

	// Into the first command buffer, before all uses.
	void Zero() {
		const auto native = m_scheduler.Current().Handle();
		native.fillBuffer(m_pool, 0, PoolSize, 0);
		vk::MemoryBarrier after {};
		after.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
		after.dstAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;
		native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eAllCommands, {}, 1, &after, 0,
		                       nullptr, 0, nullptr);
	}

	void Bind(uint64_t offset, uint64_t size) {
		if (size == 0) return;
		for (auto chunk = offset / ChunkSize; chunk <= (offset + size - 1) / ChunkSize; ++chunk) {
			if (!m_bound[chunk]) BindChunk(chunk);
		}
	}

private:
	void BindChunk(uint64_t chunk) {
		if (m_used + ChunkSize > PoolSize) EXIT("BDA page table: no memory for more guest address ranges\n");
		const auto           start = chunk * ChunkSize;
		vk::SparseMemoryBind bind {};
		bind.resourceOffset = start;
		bind.size           = std::min(ChunkSize, m_size - start);
		bind.memory         = m_info.deviceMemory;
		bind.memoryOffset   = m_info.offset + m_used;
		vk::SparseBufferMemoryBindInfo buffer {};
		buffer.buffer    = m_table;
		buffer.bindCount = 1;
		buffer.pBinds    = &bind;
		// After the submits that read these pages as zero.
		const uint64_t                  tick = m_scheduler.CurrentTick() - 1;
		const auto                      wait = m_scheduler.GetMasterSemaphore().Handle();
		vk::TimelineSemaphoreSubmitInfo timeline {};
		timeline.waitSemaphoreValueCount = 1;
		timeline.pWaitSemaphoreValues    = &tick;
		vk::BindSparseInfo info {};
		info.pNext              = &timeline;
		info.waitSemaphoreCount = 1;
		info.pWaitSemaphores    = &wait;
		info.bufferBindCount    = 1;
		info.pBufferBinds       = &buffer;
		const vk::FenceCreateInfo fence_info {};
		vk::Fence                 fence;
		EXIT_IF(m_graphics.device.createFence(&fence_info, nullptr, &fence) != vk::Result::eSuccess);
		{
			Common::LockGuard lock(m_graphics.queue_mutex);
			const auto        recorder_lock = CommandRecorder::LockQueue();
			const auto        result        = m_graphics.queue.bindSparse(1, &info, fence);
			if (result != vk::Result::eSuccess) EXIT("vkQueueBindSparse failed: %s\n", vk::to_string(result).c_str());
		}
		EXIT_IF(m_graphics.device.waitForFences(1, &fence, VK_TRUE, UINT64_MAX) != vk::Result::eSuccess);
		m_graphics.device.destroyFence(fence, nullptr);
		m_bound[chunk] = true;
		m_used += ChunkSize;
		Log::WriteToConsoleAndLog(fmt::format("Sparse page table: part {} bound, {} KB in use\n", chunk, m_used >> 10u));
	}

	GraphicContext&   m_graphics;
	CommandScheduler& m_scheduler;
	vk::Buffer        m_table;
	std::vector<bool> m_bound;
	uint64_t          m_size;
	vk::Buffer        m_pool       = nullptr;
	VmaAllocation     m_allocation = nullptr;
	VmaAllocationInfo m_info {};
	uint64_t          m_used = 0;
};

void BufferCache::WriteDataBuffer(Buffer& buffer, uint64_t address, const void* source,
                                  uint64_t size) {
	NoteWritten(address, size);
	auto* bytes = static_cast<const uint8_t*>(source);
	while (size != 0) {
		const auto chunk  = std::min(size, m_staging_buffer.Size());
		// Copy waits for ring reuse and flushes the fresh host data before submission.
		const auto offset = m_staging_buffer.Copy(bytes, chunk, 4);
		const auto destination_offset = buffer.Offset(address);
		EXIT_IF(destination_offset > buffer.Size() || chunk > buffer.Size() - destination_offset);
		m_scheduler.EndRendering();
		const auto command = m_scheduler.Current().Handle();
		vk::BufferMemoryBarrier2 before {};
		before.srcStageMask  = vk::PipelineStageFlagBits2::eAllCommands;
		before.srcAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite;
		before.dstStageMask  = vk::PipelineStageFlagBits2::eTransfer;
		before.dstAccessMask = vk::AccessFlagBits2::eTransferWrite;
		before.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		before.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		before.buffer        = buffer.Handle();
		before.offset        = destination_offset;
		before.size          = chunk;
		vk::DependencyInfo dependency {};
		dependency.dependencyFlags          = vk::DependencyFlagBits::eByRegion;
		dependency.bufferMemoryBarrierCount = 1;
		dependency.pBufferMemoryBarriers    = &before;
		command.pipelineBarrier2(dependency);
		const vk::BufferCopy copy {offset, destination_offset, chunk};
		command.copyBuffer(m_staging_buffer.Handle(), buffer.Handle(), 1, &copy);
		auto after          = before;
		after.srcStageMask  = vk::PipelineStageFlagBits2::eTransfer;
		after.srcAccessMask = vk::AccessFlagBits2::eTransferWrite;
		after.dstStageMask  = vk::PipelineStageFlagBits2::eAllCommands;
		after.dstAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite;
		dependency.pBufferMemoryBarriers = &after;
		command.pipelineBarrier2(dependency);
		bytes += chunk;
		address += chunk;
		size -= chunk;
	}
}

void BufferCache::Register(BufferId id) {
	ChangeRegister<true>(id);
}

void BufferCache::Unregister(BufferId id) {
	ChangeRegister<false>(id);
}

template <bool insert>
void BufferCache::ChangeRegister(BufferId id) {
	auto& buffer = m_slot_buffers[id];
	PageTable::PageRange pages {};
	EXIT_IF(!(GuestRange {buffer.CpuAddress(), buffer.Size()}.Valid()) ||
	        !PageTable::TryGetPageRange(buffer.CpuAddress(), buffer.Size(), pages));
	for (size_t page = pages.first; page < pages.last_exclusive; ++page) {
		if constexpr (insert) {
			m_page_table[page] = id;
		} else {
			m_page_table[page] = {};
		}
	}
	m_memory_tracker.BumpEpochs(buffer.CpuAddress(), buffer.Size());
	const auto size_pages = pages.last_exclusive - pages.first;
	const auto table_offset = PageIndex(buffer.CpuAddress()) * sizeof(vk::DeviceAddress);
	if constexpr (insert) {
		m_buffers.emplace(buffer.CpuAddress(), id);
		m_total_used_memory += buffer.Size();
		buffer.lru_id = m_lru_cache.Insert(id, m_gc_tick);
		std::vector<vk::DeviceAddress> addresses;
		addresses.reserve(size_pages);
		for (uint64_t i = 0; i < size_pages; ++i) {
			addresses.push_back(buffer.BufferDeviceAddress() + (i << CACHING_PAGEBITS));
		}
		if (m_table_memory != nullptr) m_table_memory->Bind(table_offset, size_pages * sizeof(vk::DeviceAddress));
		WriteDataBuffer(m_bda_pagetable_buffer, table_offset,
		                addresses.data(), addresses.size() * sizeof(vk::DeviceAddress));
		QueueBdaSync(buffer.CpuAddress(), buffer.Size());
	} else {
		m_buffers.erase(m_buffers.find(buffer.CpuAddress()));
		m_total_used_memory -= buffer.Size();
		m_lru_cache.Free(buffer.lru_id);
		m_bda_pagetable_buffer.Fill(table_offset,
		                            size_pages * sizeof(vk::DeviceAddress), 0);
		buffer.is_deleted = true;
	}
}

void BufferCache::TouchBuffer(const Buffer& buffer) {
	m_lru_cache.Touch(buffer.lru_id, m_gc_tick);
}

void BufferCache::DeleteBuffer(BufferId id) {
	Unregister(id);
	if (m_scheduler.Active()) {
		m_scheduler.DeferOperation([this, id] { m_slot_buffers.erase(id); });
	} else {
		m_slot_buffers.erase(id);
	}
}

// Copies buffers to the host on the device's transfer queue and waits for it (GPU thread).
class CopyQueue {
public:
	explicit CopyQueue(GraphicContext& graphics): m_graphics(graphics) {
		vk::CommandPoolCreateInfo pool {};
		pool.flags            = vk::CommandPoolCreateFlagBits::eTransient;
		pool.queueFamilyIndex = graphics.copy_family;
		EXIT_IF(graphics.device.createCommandPool(&pool, nullptr, &m_pool) != vk::Result::eSuccess);
		vk::CommandBufferAllocateInfo allocate {};
		allocate.commandPool        = m_pool;
		allocate.level              = vk::CommandBufferLevel::ePrimary;
		allocate.commandBufferCount = 1;
		EXIT_IF(graphics.device.allocateCommandBuffers(&allocate, &m_command) != vk::Result::eSuccess);
		vk::SemaphoreTypeCreateInfo type {};
		type.semaphoreType = vk::SemaphoreType::eTimeline;
		vk::SemaphoreCreateInfo create {};
		create.pNext = &type;
		EXIT_IF(graphics.device.createSemaphore(&create, nullptr, &m_semaphore) != vk::Result::eSuccess);
	}
	~CopyQueue() {
		m_graphics.device.destroySemaphore(m_semaphore, nullptr);
		m_graphics.device.destroyCommandPool(m_pool, nullptr);
	}
	KYTY_CLASS_NO_COPY(CopyQueue);

	void Copy(vk::Semaphore master, uint64_t tick, vk::Buffer source, vk::Buffer target,
	          std::span<const vk::BufferCopy> copies, uint64_t offset, uint64_t size) {
		EXIT_IF(m_graphics.device.resetCommandPool(m_pool, {}) != vk::Result::eSuccess);
		vk::CommandBufferBeginInfo begin {};
		begin.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit;
		EXIT_IF(m_command.begin(&begin) != vk::Result::eSuccess);
		m_command.copyBuffer(source, target, static_cast<uint32_t>(copies.size()), copies.data());
		vk::BufferMemoryBarrier after {};
		after.srcAccessMask       = vk::AccessFlagBits::eTransferWrite;
		after.dstAccessMask       = vk::AccessFlagBits::eHostRead;
		after.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		after.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		after.buffer              = target;
		after.offset              = offset;
		after.size                = size;
		m_command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eHost, {}, 0, nullptr, 1,
		                          &after, 0, nullptr);
		EXIT_IF(m_command.end() != vk::Result::eSuccess);

		// The wait also makes the writes before the tick visible here. Finished writes wait for the
		// newest finished tick, which costs nothing.
		const uint64_t                      signal = ++m_tick;
		const vk::PipelineStageFlags        stage  = vk::PipelineStageFlagBits::eTransfer;
		vk::TimelineSemaphoreSubmitInfo     timeline {};
		timeline.waitSemaphoreValueCount   = 1;
		timeline.pWaitSemaphoreValues      = &tick;
		timeline.signalSemaphoreValueCount = 1;
		timeline.pSignalSemaphoreValues    = &signal;
		vk::SubmitInfo submit {};
		submit.pNext                = &timeline;
		submit.waitSemaphoreCount   = 1;
		submit.pWaitSemaphores      = &master;
		submit.pWaitDstStageMask    = &stage;
		submit.commandBufferCount   = 1;
		submit.pCommandBuffers      = &m_command;
		submit.signalSemaphoreCount = 1;
		submit.pSignalSemaphores    = &m_semaphore;
		auto result = m_graphics.copy_queue.submit(1, &submit, nullptr);
		if (result == vk::Result::eSuccess) {
			Common::DebugCounters::ScopedTimer timer(Common::DebugCounters::Counter::GpuWaits,
			                                         Common::DebugCounters::Counter::GpuWaitNs);
			Common::StallReport::GpuScope stall(Common::StallReport::Activity::WaitHostFence, nullptr, 0, tick, 0);
			const auto start = Common::StallReport::SteadyNowNs();
			// Small copies are done in less time than a wait in the kernel needs.
			uint64_t done = 0;
			do {
				result = m_graphics.device.getSemaphoreCounterValue(m_semaphore, &done);
			} while (result == vk::Result::eSuccess && done < signal && Common::StallReport::SteadyNowNs() - start < 100'000);
			if (result == vk::Result::eSuccess && done < signal) {
				vk::SemaphoreWaitInfo wait {};
				wait.semaphoreCount = 1;
				wait.pSemaphores    = &m_semaphore;
				wait.pValues        = &signal;
				result              = m_graphics.device.waitSemaphores(&wait, UINT64_MAX);
			}
			Common::StallReport::NoteWait(Common::StallReport::SteadyNowNs() - start);
		}
		if (result != vk::Result::eSuccess) EXIT("copy queue readback failed: %s\n", vk::to_string(result).c_str());
	}

private:
	GraphicContext&   m_graphics;
	vk::CommandPool   m_pool      = nullptr;
	vk::CommandBuffer m_command   = nullptr;
	vk::Semaphore     m_semaphore = nullptr;
	uint64_t          m_tick      = 0;
};

bool BufferCache::UsesCopyQueue() const {
	return m_graphics.copy_queue != nullptr;
}

void BufferCache::NoteWritten(uint64_t vaddr, uint64_t size) {
	if (m_graphics.copy_queue != nullptr) g_written.push_back({vaddr, size, UINT64_MAX, nullptr});
}

void BufferCache::NoteTableWrites(const WrittenRanges& ranges) {
	if (m_graphics.copy_queue == nullptr || ranges == nullptr || ranges->empty()) return;
	const auto& first = ranges->front();
	g_written.push_back({first.first, ranges->back().second - first.first, UINT64_MAX, ranges});
}

void BufferCache::NoteCallBoundary() {
	if (m_graphics.copy_queue == nullptr) return;
	const auto tick = m_scheduler.CurrentTick();
	for (; g_written_open < g_written.size(); ++g_written_open) g_written[g_written_open].tick = tick;
	g_copy_stats.longest = std::max<uint64_t>(g_copy_stats.longest, g_written.size());
	const auto known = m_scheduler.GetMasterSemaphore().KnownGpuTick();
	while (g_written_open != 0 && g_written.front().tick <= known) {
		g_written.pop_front();
		--g_written_open;
	}
}

uint64_t BufferCache::PendingWriteTick(uint64_t vaddr, uint64_t size, bool& table) {
	auto& master = m_scheduler.GetMasterSemaphore();
	// Ask the driver only when a write is not known to be finished.
	const auto tick = PendingWriteTickKnown(vaddr, size, table);
	if (tick == 0) return 0;
	const auto known = master.KnownGpuTick();
	master.Refresh();
	return master.KnownGpuTick() == known ? tick : PendingWriteTickKnown(vaddr, size, table);
}

uint64_t BufferCache::PendingWriteTickKnown(uint64_t vaddr, uint64_t size, bool& table) {
	const auto known   = m_scheduler.GetMasterSemaphore().KnownGpuTick();
	const auto current = m_scheduler.CurrentTick();
	const auto end     = vaddr + size;
	for (size_t i = g_written.size(); i-- != 0;) {
		const auto& write = g_written[i];
		if (write.tick <= known) break; // All older ones are finished too.
		if (write.vaddr >= end || vaddr >= write.vaddr + write.size) continue;
		if (write.ranges != nullptr) {
			const auto at = std::ranges::upper_bound(*write.ranges, vaddr, {}, &std::pair<uint64_t, uint64_t>::second);
			if (at == write.ranges->end() || at->first >= end) continue;
			// Table binds do not change trusted pages.
			if (TableTrust() && m_table_trusted.Contains(vaddr, size)) continue;
			table = true;
		} else {
			table = false;
		}
		return write.tick >= current ? UINT64_MAX : write.tick;
	}
	// Finished: the caller's semaphore wait for this tick is already done.
	return 0;
}

namespace {
struct DirectStats {
	uint64_t args = 0, others = 0, bytes = 0, ns = 0, timed = 0;
	uint64_t repeats = 0; // The 64 bytes were read before in this frame.
	uint64_t not_whole = 0, not_mapped = 0, not_aligned = 0, not_done = 0, busy = 0, checks = 0, different = 0;
};
DirectStats g_direct;
uint64_t    g_direct_mapped = 0, g_direct_plain = 0, g_direct_host = 0; // Game buffers made, by kind of memory.

struct DirectWindow {
	uint64_t tick  = 0; // Frame of the counters.
	uint64_t until = 0; // Full readbacks until this frame.
	uint32_t reads = 0;
};
std::unordered_map<uint64_t, DirectWindow> g_direct_windows;

bool CheckDirect() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_DIRECT_READ_CHECK");
		return value != nullptr && *value == '1';
	}();
	return on;
}

void ReportDirect() {
	static auto shown = Common::StallReport::FastTime();
	const auto  now   = Common::StallReport::FastTime();
	if (!DirectReadEnabled() || now - shown < std::chrono::seconds(5)) return;
	shown        = now;
	const auto s = std::exchange(g_direct, {});
	Log::WriteToConsoleAndLog(fmt::format(
	    "DIRECTREAD 5.0 s: args {}, others {} (same line in the frame {}), {} bytes, {:.2f} us a read | refused: not all GPU-written {}, not mapped {}, not "
	    "aligned {}, not done {}, window busy {} | game buffers made: mapped {}, not mapped {}, not video memory {} | checks {}, "
	    "differences {}\n",
	    s.args, s.others, s.repeats, s.bytes, s.timed == 0 ? 0.0 : static_cast<double>(s.ns) / 1e3 / static_cast<double>(s.timed), s.not_whole,
	    s.not_mapped, s.not_aligned, s.not_done, s.busy, g_direct_mapped, g_direct_plain, g_direct_host, s.checks, s.different));
	if (g_direct_windows.size() > 65536u) g_direct_windows.clear();
}
} // namespace

bool BufferCache::TryReadDirect(uint64_t vaddr, void* data, uint64_t size, bool args) {
	if (!DirectReadEnabled() || size == 0 || size > 256 || !UsesCopyQueue()) return false;
	auto& stats = g_direct;
	if (!m_gpu_modified_ranges.Contains(vaddr, size)) {
		++stats.not_whole;
		return false;
	}
	const auto id = OwnerOf(vaddr);
	if (!id) return false;
	auto&      buffer = m_slot_buffers[id];
	const auto mapped = buffer.Mapped();
	if (buffer.is_deleted || mapped.empty() || !buffer.IsInBounds(vaddr, size)) {
		++stats.not_mapped;
		return false;
	}
	// Streaming loads need whole aligned blocks of the mapping.
	const auto source = reinterpret_cast<uintptr_t>(mapped.data()) + buffer.Offset(vaddr);
	const auto first  = source & ~uintptr_t {15};
	const auto last   = (source + size + 15u) & ~uintptr_t {15};
	if (first < reinterpret_cast<uintptr_t>(mapped.data()) || last > reinterpret_cast<uintptr_t>(mapped.data() + mapped.size())) {
		++stats.not_aligned;
		return false;
	}
	// Many reads of one window: one copy of the whole window is cheaper.
	auto& window = g_direct_windows[vaddr / DownloadWindowSize];
	if (window.tick != m_gc_tick) {
		window.tick  = m_gc_tick;
		window.reads = 0;
	}
	if (m_gc_tick < window.until) {
		++stats.busy;
		return false;
	}
	if (++window.reads > (args ? 2048u : 256u)) {
		window.until = m_gc_tick + 60;
		++stats.busy;
		return false;
	}
	const bool timed = ((stats.args + stats.others) & 63u) == 0;
	const auto start = timed ? Common::StallReport::SteadyNowNs() : 0;
	bool       table = false;
	if (PendingWriteTick(vaddr, size, table) != 0) {
		++stats.not_done;
		return false;
	}
	{
		static std::array<std::pair<uint64_t, uint64_t>, 1024> lines {};
		auto& line = lines[(vaddr >> 6u) & 1023u];
		stats.repeats += line.first == (vaddr >> 6u) && line.second == m_gc_tick;
		line = {vaddr >> 6u, m_gc_tick};
	}
	alignas(16) uint8_t bytes[256 + 32];
	_mm_mfence();
	for (auto at = first; at < last; at += 16) {
		_mm_store_si128(reinterpret_cast<__m128i*>(bytes + (at - first)),
		                _mm_stream_load_si128(reinterpret_cast<__m128i*>(at)));
	}
	std::memcpy(data, bytes + (source - first), size);
	++(args ? stats.args : stats.others);
	stats.bytes += size;
	if (timed) {
		stats.ns += static_cast<uint64_t>(Common::StallReport::SteadyNowNs() - start);
		++stats.timed;
	}
	if (CheckDirect()) {
		// The old copy, without a change of the state.
		auto  download = m_download_buffer.MapDownload(size, 64);
		auto& master   = m_scheduler.GetMasterSemaphore();
		if (m_copy_queue == nullptr) m_copy_queue = std::make_unique<CopyQueue>(m_graphics);
		const vk::BufferCopy copy {buffer.Offset(vaddr), download.offset, size};
		m_copy_queue->Copy(master.Handle(), master.KnownGpuTick(), buffer.Handle(), download.buffer->Handle(), {&copy, 1},
		                   download.offset, size);
		download.buffer->Invalidate(download.offset, size);
		++stats.checks;
		if (std::memcmp(download.mapped, data, size) != 0) {
			static uint64_t total = 0;
			++stats.different;
			if (++total <= 32u) {
				Log::WriteToConsoleAndLog(fmt::format("DIRECTREAD difference: {:x}+{:x} args {} reader {:016x} want {:08x} got {:08x}\n",
				                                      vaddr, size, args, Common::StallReport::t_materialize_hash,
				                                      *reinterpret_cast<const uint32_t*>(download.mapped),
				                                      *static_cast<const uint32_t*>(data)));
			}
		}
	}
	return true;
}

template <bool async>
bool BufferCache::DownloadBufferMemory(Buffer& buffer, uint64_t vaddr, uint64_t size, uint64_t ready_tick) {
	std::vector<vk::BufferCopy> copies;
	uint64_t                    total_size     = 0;
	const auto                  buffer_address = buffer.CpuAddress();
	// Materialize reads only; the other readers' windows are not compared.
	const bool speculate = !async && Common::StallReport::t_materialize_hash != 0 && GuestGpu::IsGpuThread() && Speculate();
	struct Check {
		uint64_t address, at, size;
		bool     table;
	};
	std::vector<Check> checks;
	m_memory_tracker.ForEachDownloadRange<false>(
	    vaddr, size, [&](uint64_t address, uint64_t bytes) noexcept {
		    m_memory_tracker.ValidateGpuDirtyPages(m_gpu_modified_ranges, address, bytes,
		                                           "buffer download");
		    m_gpu_modified_ranges.ForEachInRange(address, bytes, [&](uint64_t start, uint64_t end) {
			    copies.emplace_back(start - buffer_address, total_size, end - start);
			    if (!async && (CheckReadbacks() || TableTrust() || speculate)) {
				    auto next = start;
				    m_table_ranges.ForEachInRange(start, end - start, [&](uint64_t from, uint64_t to) {
					    if (from > next) checks.push_back({next, total_size + (next - start), from - next, false});
					    checks.push_back({from, total_size + (from - start), to - from, true});
					    next = to;
				    });
				    if (end > next) checks.push_back({next, total_size + (next - start), end - next, false});
			    }
			    // Start each packed range on its own 64-byte cache line.
			    total_size += Common::AlignUp(end - start, 64);
		    });
		    m_gpu_modified_ranges.Subtract(address, bytes);
		    if (CheckReadbacks() || TableTrust()) m_table_ranges.Subtract(address, bytes);
		    m_memory_tracker.BumpEpochs(address, bytes);
		    ForgetColorMetadataChecks(address, bytes);
	    });
	if (copies.empty()) {
		return false;
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferDownloadBytes, total_size);

	auto download = m_download_buffer.MapDownload(total_size, 64);
	for (auto& copy: copies) {
		copy.dstOffset += download.offset;
	}

	// The writes are in submits before the current one: the copy queue does not wait for more.
	const bool by_copy_queue = !async && ready_tick != UINT64_MAX;
	if (by_copy_queue) {
		const Common::StallReport::WaitSiteScope wait_site(Common::StallReport::WaitSite::BufferReadback);
		auto& master = m_scheduler.GetMasterSemaphore();
		if (m_copy_queue == nullptr) m_copy_queue = std::make_unique<CopyQueue>(m_graphics);
		m_copy_queue->Copy(master.Handle(), std::max(ready_tick, master.KnownGpuTick()), buffer.Handle(), download.buffer->Handle(), copies,
		                   download.offset, total_size);
		// Older downloads of other data in the same pages publish first.
		m_scheduler.WaitPriorityOperations(std::max(ready_tick, master.KnownGpuTick()));
	} else {
	auto& command = m_scheduler.Current();
	command.EndRendering();
	const auto              native = command.Handle();
	vk::BufferMemoryBarrier before {};
	before.srcAccessMask       = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;
	before.dstAccessMask       = vk::AccessFlagBits::eTransferRead;
	before.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	before.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	before.buffer              = buffer.Handle();
	before.offset              = 0;
	before.size                = buffer.Size();
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                       vk::PipelineStageFlagBits::eTransfer, {}, 0, nullptr, 1, &before, 0,
	                       nullptr);
	native.copyBuffer(buffer.Handle(), download.buffer->Handle(),
	                  static_cast<uint32_t>(copies.size()), copies.data());

	auto after          = before;
	after.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
	after.dstAccessMask = vk::AccessFlagBits::eHostRead;
	after.buffer        = download.buffer->Handle();
	after.offset        = download.offset;
	after.size          = total_size;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eAllCommands |
	                           vk::PipelineStageFlagBits::eHost,
	                       {}, 0, nullptr, 1, &after, 0, nullptr);
	}
	auto publish = [this, speculate, total_size, buffer_address, copies = std::move(copies), checks = std::move(checks),
	                download = std::move(download)] {
		download.buffer->Invalidate(download.offset, total_size);
		if (!checks.empty()) {
			thread_local std::vector<uint8_t> old;
			g_last_same  = true;
			g_last_table = true;
			for (const auto& check: checks) {
				const bool commands = !check.table && TableTrust() && m_command_ranges.Intersects(check.address, check.size);
				if (!check.table && !CheckReadbacks() && !commands && !speculate) {
					g_last_table = false;
					g_last_same  = false;
					continue;
				}
				auto& stats = check.table ? g_check.table : g_check.other;
				stats.bytes += check.size;
				g_last_table &= check.table;
				old.resize(check.size);
				if (!Libs::LibKernel::Memory::TryReadBacking(check.address, old.data(), check.size)) {
					++g_check.unread;
					continue;
				}
				const auto* now = static_cast<const uint8_t*>(download.mapped) + check.at;
				if (speculate) LearnSpeculate(check.address, check.size, now, old.data());
				if ((check.table || commands) && TableTrust()) LearnTablePages(check.address, check.size, now, old.data(), commands);
				for (uint64_t at = 0; at < check.size; at += 256u) {
					const auto bytes = std::min<uint64_t>(256u, check.size - at);
					if (std::memcmp(old.data() + at, now + at, bytes) == 0) continue;
					stats.changed += bytes;
					g_last_same = false;
					if (check.table) ++g_check.changed_tables[(check.address + at) >> 16u];
				}
			}
		}
		for (const auto& copy: copies) {
			Libs::LibKernel::Memory::WriteBacking(
			    buffer_address + copy.srcOffset,
			    download.mapped + (copy.dstOffset - download.offset), copy.size);
		}
	};
	g_readback_bytes = total_size;
	if constexpr (async) {
		m_scheduler.DeferPriorityOperation(std::move(publish));
	} else if (by_copy_queue) {
		publish();
	} else {
		const Common::StallReport::WaitSiteScope wait_site(Common::StallReport::WaitSite::BufferReadback);
		const auto tick = m_scheduler.CurrentTick();
		m_scheduler.Wait(tick);
		m_scheduler.WaitPriorityOperations(tick);
		publish();
	}
	return true;
}

BufferCache::BufferCache(GraphicContext& graphics, CommandScheduler& scheduler,
                         PageManager& page_manager, TextureCache& texture_cache)
    : m_graphics(graphics), m_scheduler(scheduler), m_fault_manager(graphics, scheduler, *this),
      m_gds_buffer(graphics, scheduler, MemoryUsage::Stream, 0, AllFlags, GdsBufferSize),
      m_bda_pagetable_buffer(graphics, scheduler, MemoryUsage::DeviceLocal, 0, AllFlags,
                             BDA_PAGETABLE_SIZE, graphics.sparse_buffers),
      m_memory_tracker(page_manager),
      m_staging_buffer(graphics, scheduler, MemoryUsage::Upload, 512 * MiB),
      m_stream_buffer(graphics, scheduler, MemoryUsage::Stream, 64 * MiB),
      m_download_buffer(graphics, scheduler, MemoryUsage::Download, 64 * MiB),
      m_device_buffer(graphics, scheduler, MemoryUsage::DeviceLocal, 128 * MiB),
      m_texture_cache(texture_cache) {
	std::memset(m_gds_buffer.Mapped().data(), 0, static_cast<size_t>(m_gds_buffer.Size()));
	m_gds_buffer.Flush(0, m_gds_buffer.Size());
	SetVulkanObjectNameF(m_graphics.device, m_bda_pagetable_buffer.Handle(),
	                     "BDA Page Table Buffer");
	m_scheduler.BeginCommand();
	if (graphics.sparse_buffers) {
		m_table_memory = std::make_unique<TableMemory>(graphics, scheduler, m_bda_pagetable_buffer.Handle(), m_bda_pagetable_buffer.Size());
		m_table_memory->Zero();
	} else {
		m_bda_pagetable_buffer.Fill(0, m_bda_pagetable_buffer.Size(), 0);
	}
	m_fault_manager.GetFaultBuffer()->Fill(0, m_fault_manager.GetFaultBuffer()->Size(), 0);
	const auto null_id =
	    m_slot_buffers.insert(m_graphics, m_scheduler, MemoryUsage::DeviceLocal, 0, AllFlags, 16);
	EXIT_IF(null_id != NULL_BUFFER_ID);
	SetVulkanObjectNameF(m_graphics.device, GetBuffer(null_id).Handle(), "Kyty.NullBuffer");
	if (!m_graphics.CanReportMemoryUsage()) {
		return;
	}
	constexpr int64_t GiB              = 1024ll * 1024 * 1024;
	constexpr int64_t target_threshold = 8 * GiB;
	const auto        budget =
	    static_cast<int64_t>(std::min<uint64_t>(m_graphics.GetTotalMemoryBudget(), INT64_MAX));
	const auto threshold = std::min(budget, target_threshold);
	const auto expected  = std::min(budget - 6 * threshold / 10, budget - GiB);
	const auto critical  = std::min(budget - 2 * threshold / 10, budget - GiB / 2);
	m_trigger_gc_memory  = static_cast<uint64_t>(std::max<int64_t>(expected, GiB));
	m_critical_gc_memory = static_cast<uint64_t>(std::max<int64_t>(critical, 2 * GiB));
}

BufferCache::~BufferCache() {
	if (!m_gpu_modified_ranges.Empty()) {
		EXIT("BufferCache: destroyed with pending GPU-modified ranges\n");
	}
	for (const auto& [vaddr, id]: m_buffers) {
		(void)vaddr;
		const auto& buffer = m_slot_buffers[id];
		if (m_memory_tracker.IsRegionGpuModified(buffer.CpuAddress(), buffer.Size())) {
			EXIT("BufferCache: destroyed with GPU-modified buffer\n");
		}
	}
}

void BufferCache::InvalidateMemory(uint64_t vaddr, uint64_t size) {
	m_memory_tracker.InvalidateRegion(vaddr, size,
	                                  [this, vaddr, size] { ReadMemory(vaddr, size, true); });
	QueueBdaSync(vaddr, size);
}

void BufferCache::ReadMemory(uint64_t vaddr, uint64_t size, bool is_write) {
	if (!GuestGpu::IsGpuThread() && CommandScheduler::InDeferredOperation()) {
		EXIT("unsupported buffer readback from an asynchronous GPU completion, "
		     "addr=0x%016" PRIx64 " size=0x%016" PRIx64 "\n",
		     vaddr, size);
	}
	const auto reader = !GuestGpu::IsGpuThread() ? std::string("guest cpu")
	                    : Common::StallReport::t_materialize_hash != 0
	                        ? fmt::format("materialize {:016x}", Common::StallReport::t_materialize_hash)
	                        : size != 1 ? std::string("gpu thread args")
	                                : fmt::format("gpu thread ip+{:x}", FaultOffset());
	m_scheduler.Context().GetGpu().SendCommandSync([this, vaddr, size, is_write, &reader] {
		if (is_write && !IsRegionRegistered(vaddr, size)) {
			return;
		}
		auto& buffer = m_slot_buffers[FindBuffer(vaddr, size)];
		if (IsRegionGpuModified(vaddr, size)) {
			g_last_clean = CheckReadbacks() && !HasGpuDirtyBytes(vaddr, std::max<uint64_t>(size, 4));
			const auto start =
			    std::max(Common::AlignDown(vaddr, DownloadWindowSize), buffer.CpuAddress());
			const auto end = std::min(std::max(start + DownloadWindowSize, vaddr + size),
			                          buffer.CpuAddress() + buffer.Size());
			const auto wait_start = Common::StallReport::FastTime();
			std::vector<std::pair<uint64_t, uint64_t>> prefetched;
			if (PrefetchReadbacks()) {
				const auto own = start / DownloadWindowSize;
				uint64_t   bytes = 0;
				for (auto it = g_hot_windows.begin(); it != g_hot_windows.end();) {
					if (bytes >= MaxPrefetchBytes || prefetched.size() >= MaxPrefetchRanges) break;
					if (it->first == own) {
						++it;
						continue;
					}
					const auto first  = it->first * DownloadWindowSize;
					const auto last   = first + DownloadWindowSize;
					const auto before = prefetched.size();
					auto       next   = m_buffers.lower_bound(first);
					if (next != m_buffers.begin()) --next;
					for (; next != m_buffers.end() && next->first < last; ++next) {
						auto&      other = m_slot_buffers[next->second];
						const auto from  = std::max(first, other.CpuAddress());
						const auto to    = std::min(last, other.CpuAddress() + other.Size());
						if (from >= to || (from < end && start < to) || !IsRegionGpuModified(from, to - from)) continue;
						if (!DownloadBufferMemory<true>(other, from, to - from)) continue;
						prefetched.emplace_back(from, to - from);
						bytes += g_readback_bytes;
					}
					if (prefetched.size() != before && --it->second <= 0) {
						it = g_hot_windows.erase(it);
					} else {
						++it;
					}
				}
				if (!prefetched.empty()) {
					++g_prefetch_stats.batches;
					g_prefetch_stats.windows += prefetched.size();
					g_prefetch_stats.bytes += bytes;
				}
				auto& score = g_hot_windows[own];
				score       = std::min(score + HotScore, MaxHotScore);
			}
			auto     from = start, to = end;
			uint64_t ready = UINT64_MAX;
			bool     table = false;
			if (prefetched.empty() && UsesCopyQueue()) {
				ready = PendingWriteTick(from, to - from, table);
				if (ready == UINT64_MAX) {
					// Other data in the window is not submitted yet: only the pages asked for.
					const auto first = std::max(Common::AlignDown(vaddr, TRACKER_PAGE_SIZE), start);
					const auto last  = std::min(Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE), end);
					ready            = PendingWriteTick(first, last - first, table);
					if (ready != UINT64_MAX) {
						from = first;
						to   = last;
						++g_copy_stats.narrowed;
					}
				}
			}
			const bool downloaded = DownloadBufferMemory<false>(buffer, from, to - from, ready);
			if (downloaded) {
				const auto ns = static_cast<uint64_t>((Common::StallReport::FastTime() - wait_start).count());
				if (ready == UINT64_MAX) {
					++g_copy_stats.recording;
					if (table) ++g_copy_stats.table;
					g_copy_stats.main_ns += ns;
				} else {
					++(ready == 0 ? g_copy_stats.finished : g_copy_stats.submitted);
					g_copy_stats.bytes += g_readback_bytes;
					g_copy_stats.ns += ns;
				}
			}
			if (!prefetched.empty()) {
				if (!downloaded) {
					const auto tick = m_scheduler.CurrentTick();
					m_scheduler.Wait(tick);
					m_scheduler.WaitPriorityOperations(tick);
				}
				// Published: the CPU can read them.
				for (const auto& [address, bytes]: prefetched) {
					m_memory_tracker.UnmarkRegionAsGpuModified(address, bytes);
				}
			}
			if (downloaded) {
				NoteMarker(vaddr);
				NoteReadback(reader + (is_write ? " write" : ""), vaddr,
				             (Common::StallReport::FastTime() - wait_start).count());
				m_memory_tracker.UnmarkRegionAsGpuModified(from, to - from);
			}
		}
		if (is_write) {
			m_memory_tracker.MarkRegionAsCpuModified(vaddr, size);
			QueueBdaSync(vaddr, size);
		}
	});
}

// Compares the bytes a table bind marked with the CPU's, page by page.
void BufferCache::LearnTablePages(uint64_t vaddr, uint64_t size, const uint8_t* now, const uint8_t* old, bool commands) {
	uint64_t run_first = 0, run_last = 0; // Pages that became trusted.
	const auto flush = [&] {
		if (run_last == run_first) return;
		m_table_trusted.Add(run_first, run_last - run_first);
		m_table_audits.emplace_back(TrustNow() + TrustSeconds, std::pair {run_first, run_last - run_first});
		g_trust.learned_bytes += run_last - run_first;
		run_first = run_last = 0;
	};
	const auto end = vaddr + size;
	for (auto page = Common::AlignDown(vaddr, TrustPage); page < end; page += TrustPage) {
		const auto from = std::max(page, vaddr);
		const auto to   = std::min(page + TrustPage, end);
		if (commands && !m_command_ranges.Intersects(page, TrustPage)) {
			flush();
			continue;
		}
		if (std::memcmp(now + (from - vaddr), old + (from - vaddr), to - from) != 0) {
			flush();
			if (!m_table_changed.Contains(page, TrustPage)) {
				++g_trust.changed_pages;
				if (++g_trust.total_changed_pages <= 64u) {
					Log::WriteToConsoleAndLog(fmt::format("Table trust: the GPU changed page 0x{:x} (was trusted: {})\n",
					                                      page, m_table_trusted.Intersects(page, TrustPage)));
				}
				m_table_changed.Add(page, TrustPage);
			}
			m_table_trusted.Subtract(page, TrustPage);
			continue;
		}
		if (m_table_changed.Intersects(page, TrustPage) || m_table_trusted.Contains(page, TrustPage)) {
			flush();
			continue;
		}
		if (!m_table_same.Contains(page, TrustPage)) {
			flush();
			m_table_same.Add(page, TrustPage);
			continue;
		}
		if (run_last != page) {
			flush();
			run_first = page;
		}
		run_last = page + TrustPage;
	}
	flush();
}

bool BufferCache::TryWriteGpuModified(uint64_t vaddr, const void* data, uint64_t size) {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_WRITE_THROUGH");
		return value != nullptr && *value == '1';
	}();
	if (!on || !GuestRange {vaddr, size}.Valid() || !m_memory_tracker.IsRegionGpuModified(vaddr, size)) return false;
	const auto id = OwnerOf(vaddr);
	if (!id) return false;
	auto& buffer = m_slot_buffers[id];
	if (buffer.is_deleted || !buffer.IsInBounds(vaddr, size) || (vaddr & 3u) != 0u || (size & 3u) != 0u) return false;
	// An image over these bytes takes the mapping's way, so its state follows the write.
	if (m_texture_cache.IsRegionRegistered(vaddr, size)) return false;
	if (!LibKernel::Memory::TryWriteBacking(vaddr, data, size)) return false;
	WriteDataBuffer(buffer, vaddr, data, size);
	ForgetColorMetadataChecks(vaddr, size);
	++g_write_through;
	return true;
}

void BufferCache::AuditTableTrust() {
	if (m_table_audits.empty()) return;
	const auto now = TrustNow();
	// A few ranges a call, so the checks do not come all at once.
	for (int i = 0; i < 32 && !m_table_audits.empty() && m_table_audits.front().first <= now; ++i) {
		const auto [address, size] = m_table_audits.front().second;
		m_table_audits.pop_front();
		m_table_trusted.Subtract(address, size);
		m_memory_tracker.BumpEpochs(address, size); // The bind memo marks them again.
		g_trust.audited_bytes += size;
	}
}

void BufferCache::ForgetTableTrust(uint64_t vaddr, uint64_t size) {
	if (!TableTrust() || size == 0) return;
	if (m_table_trusted.Intersects(vaddr, size)) g_trust.unmapped_bytes += size;
	m_table_same.Subtract(vaddr, size);
	m_table_trusted.Subtract(vaddr, size);
	m_table_changed.Subtract(vaddr, size);
	m_command_ranges.Subtract(vaddr, size);
	// Few blocks are known, and unmaps are large: forget block by block or scan the known ones.
	if ((size >> SpeculateBlockBits) < g_speculate.size()) {
		for (auto block = vaddr >> SpeculateBlockBits; (block << SpeculateBlockBits) < vaddr + size; ++block) g_speculate.erase(block);
	} else {
		std::erase_if(g_speculate, [&](const auto& entry) {
			const auto at = entry.first << SpeculateBlockBits;
			return at < vaddr + size && at + (1u << SpeculateBlockBits) > vaddr;
		});
	}
}

BufferId BufferCache::FindBuffer(uint64_t vaddr, uint64_t size) {
	if (vaddr == 0) {
		return NULL_BUFFER_ID;
	}
	if (!GuestRange {vaddr, size}.Valid()) {
		EXIT("BufferCache: invalid buffer discovery request, addr=0x%016" PRIx64 " size=0x%016" PRIx64
		     " gpu thread=%d materialize=%016" PRIx64 "\n",
		     vaddr, size, GuestGpu::IsGpuThread() ? 1 : 0, Common::StallReport::t_materialize_hash);
	}
	const auto* owner = m_page_table.Find(vaddr >> PageTable::kPageBits);
	if (owner != nullptr && *owner) {
		auto& buffer = m_slot_buffers[*owner];
		if (buffer.IsInBounds(vaddr, size)) {
			return *owner;
		}
	}
	return CreateBuffer(vaddr, size);
}

BufferCache::OverlapResult BufferCache::ResolveOverlaps(uint64_t vaddr, uint64_t size) {
	static constexpr int      StreamLeapThreshold = 16;
	static constexpr uint64_t StreamLeapSize      = CACHING_PAGESIZE * 128;

	auto       begin      = vaddr;
	auto       end        = vaddr + size;
	const auto find_first = [&](uint64_t address) {
		auto first = m_buffers.lower_bound(address);
		if (first != m_buffers.begin()) {
			const auto  previous = std::prev(first);
			const auto& buffer   = m_slot_buffers[previous->second];
			if (buffer.CpuAddress() + buffer.Size() > address) {
				first = previous;
			}
		}
		return first;
	};
	auto first           = find_first(begin);
	auto last            = first;
	int  stream_score    = 0;
	bool has_stream_leap = false;
	for (; last != m_buffers.end() && last->first < end; ++last) {
		const auto& buffer        = m_slot_buffers[last->second];
		const auto  buffer_begin  = buffer.CpuAddress();
		const auto  buffer_end    = buffer_begin + buffer.Size();
		const bool  expands_left  = buffer_begin < begin;
		const bool  expands_right = buffer_end > end;
		begin                     = std::min(begin, buffer_begin);
		end                       = std::max(end, buffer_end);
		if (!has_stream_leap && (stream_score += buffer.StreamScore()) > StreamLeapThreshold) {
			has_stream_leap = true;
			// Reserve space in the incoming stream's direction of growth.
			// The old buffer extending left of the request predicts growth to the right, and vice versa.
			if (expands_left) {
				end += std::min(StreamLeapSize, (vaddr < LOWER_ADDRESS_SIZE ? LOWER_ADDRESS_SIZE
				                                       : LibKernel::Memory::kExtendedMemoryBase +
				                                             LibKernel::Memory::kExtendedMemorySize) - end);
			}
			if (expands_right) {
				const auto minimum = vaddr < LOWER_ADDRESS_SIZE
				                         ? CACHING_PAGESIZE * 2
				                         : LibKernel::Memory::kExtendedMemoryBase;
				if (begin > minimum) {
					begin -= std::min(StreamLeapSize, begin - minimum);
				}
				first = find_first(begin);
				begin = std::min(begin, first->first);
			}
		}
	}
	return {first, last, begin, end, has_stream_leap};
}

void BufferCache::JoinOverlap(BufferId new_id, BufferId overlap_id, bool accumulate_stream_score) {
	auto& new_buffer = m_slot_buffers[new_id];
	auto& overlap    = m_slot_buffers[overlap_id];
	if (accumulate_stream_score) {
		new_buffer.IncreaseStreamScore(overlap.StreamScore() + 1);
	}
	new_buffer.bda_read |= overlap.bda_read;
	NoteWritten(overlap.CpuAddress(), overlap.Size());
	new_buffer.CopyFrom(m_scheduler.Current(), overlap, 0,
	                    overlap.CpuAddress() - new_buffer.CpuAddress(), overlap.Size());
	DeleteBuffer(overlap_id);
}

BufferId BufferCache::CreateBuffer(uint64_t vaddr, uint64_t size) {
	const auto end = Common::AlignUp(vaddr + size, CACHING_PAGESIZE);
	vaddr = Common::AlignDown(vaddr, CACHING_PAGESIZE);
	size               = end - vaddr;
	const auto overlap = ResolveOverlaps(vaddr, size);

	const auto id = m_slot_buffers.insert(
	    m_graphics, m_scheduler, MemoryUsage::DeviceLocal, overlap.begin,
	    AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress, overlap.end - overlap.begin);
	const auto& buffer = m_slot_buffers[id];
	++(!buffer.IsDeviceLocal() ? g_direct_host : buffer.Mapped().empty() ? g_direct_plain : g_direct_mapped);
	SetVulkanObjectNameF(m_graphics.device, buffer.Handle(),
	                     "Kyty.GameBuffer[guest=0x{:016x} size=0x{:x}]", overlap.begin,
	                     overlap.end - overlap.begin);
	for (auto it = overlap.first; it != overlap.last;) {
		const auto old_id = (it++)->second;
		JoinOverlap(id, old_id, !overlap.has_stream_leap);
	}
	Register(id);
	return id;
}

bool BufferCache::SynchronizeBuffer(Buffer& buffer, uint64_t vaddr, uint64_t size, bool is_written,
                                    bool is_texel_buffer) {
	std::vector<vk::BufferCopy> copies;
	uint64_t                    total_size = 0;
	m_memory_tracker.ForEachUploadRange(
	    vaddr, size, is_written,
	    [&](uint64_t address, uint64_t bytes) noexcept {
		    copies.emplace_back(total_size, buffer.Offset(address), bytes);
		    total_size += bytes;
	    },
	    [&]() noexcept {
		    const BufferUpload upload {&buffer, copies.size()};
		    UploadCopies({&upload, 1}, copies, total_size);
	    });
	if (is_texel_buffer && !is_written) {
		return SynchronizeBufferFromImage(buffer, vaddr, size);
	}
	return false;
}

void BufferCache::UploadCopies(std::span<const BufferUpload> uploads,
                               std::span<vk::BufferCopy> copies, uint64_t total_size) {
	if (copies.empty()) {
		return;
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferUploadBytes, total_size);

	const auto source = UploadMemory(
	    m_graphics, m_scheduler, m_staging_buffer, total_size, 4,
	    vk::BufferUsageFlagBits::eTransferSrc, [&](uint8_t* mapped, uint64_t base_offset) {
		    size_t first = 0;
		    for (const auto& upload: uploads) {
			    for (auto& copy: copies.subspan(first, upload.end - first)) {
				    const auto address = upload.buffer->CpuAddress() + copy.dstOffset;
				    if (!LibKernel::Memory::CopySparseMemory(address, mapped + copy.srcOffset,
					                                         copy.size)) {
					    EXIT("BufferCache: failed to read sparse guest buffer memory\n");
				    }
				    copy.srcOffset += base_offset;
			    }
			    first = upload.end;
		    }
	    });
	auto& command = m_scheduler.Current();
	command.EndRendering();
	const auto              native = command.Handle();
	const vk::MemoryBarrier before {
	    .srcAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite |
		                 vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eTransferWrite,
	    .dstAccessMask = vk::AccessFlagBits::eTransferWrite};
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                       vk::PipelineStageFlagBits::eTransfer, vk::DependencyFlagBits::eByRegion,
	                       1, &before, 0, nullptr, 0, nullptr);
	size_t first = 0;
	for (const auto& upload: uploads) {
		native.copyBuffer(source.first->Handle(), upload.buffer->Handle(),
		                  static_cast<uint32_t>(upload.end - first), copies.data() + first);
		first = upload.end;
	}
	const vk::MemoryBarrier after {.srcAccessMask = vk::AccessFlagBits::eTransferWrite,
	                               .dstAccessMask = vk::AccessFlagBits::eMemoryRead |
	                                                vk::AccessFlagBits::eMemoryWrite};
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eAllCommands,
	                       vk::DependencyFlagBits::eByRegion, 1, &after, 0, nullptr, 0, nullptr);
}

std::pair<Buffer*, uint64_t> BufferCache::ObtainBuffer(uint64_t vaddr, uint64_t size,
                                                       bool is_written, bool is_texel_buffer,
                                                       BufferId id) {
	EXIT_IF(!(GuestRange {vaddr, size}.Valid()));

	if (!is_written && size <= CACHING_PAGESIZE &&
	    !m_memory_tracker.IsRegionGpuModified(vaddr, size) &&
	    m_memory_tracker.IsRegionCpuModified(vaddr, size)) {
		// Within one draw window the guest has no signal to rewrite the range. A copy made in this
		// tick at most an eighth of a lap ago is nearly a lap ahead of the ring's writes, like a
		// fresh copy, even if the draw's preparation submits the tick.
		auto& copy = m_stream_copies[(vaddr * 0x9e3779b97f4a7c15ull) >> (64u - STREAM_COPY_BITS)];
		const auto tick = m_scheduler.CurrentTick();
		if (copy.vaddr == vaddr && copy.size == size && copy.window == m_draw_window &&
		    copy.tick == tick &&
		    m_stream_buffer.Position() - copy.position <= m_stream_buffer.Size() / 8) {
			return {&m_stream_buffer, copy.offset};
		}
		const auto alignment = std::max<uint64_t>(
		    m_graphics.physical_device_properties.limits.minUniformBufferOffsetAlignment, 1);
		auto [mapped, offset] = m_stream_buffer.Map(size, alignment, false);
		if (mapped != nullptr) {
			if (!LibKernel::Memory::CopySparseMemory(vaddr, mapped, size)) {
				EXIT("BufferCache: failed to read sparse guest buffer memory\n");
			}
			m_stream_buffer.Commit();
			copy = {vaddr, size, m_draw_window, tick, offset, m_stream_buffer.Position()};
			return {&m_stream_buffer, offset};
		}
	}

	if (IsBufferInvalid(id) || !m_slot_buffers[id].IsInBounds(vaddr, size)) {
		id = FindBuffer(vaddr, size);
	}
	auto& buffer = m_slot_buffers[id];
	TouchBuffer(buffer);
	if (is_written && !m_table_bind) NoteWritten(vaddr, size);
	if (is_written && size >= BigBind) {
		g_big_marks[g_big_mark_count++ % g_big_marks.size()] = {vaddr, size, Common::StallReport::t_bind_hash, m_table_bind};
	}
	if (is_written && (m_table_bind || size >= BigBind) && TableTrust()) {
		// Trusted pages get the CPU's bytes but no GPU-modified mark.
		thread_local std::vector<std::pair<uint64_t, uint64_t>> trusted;
		trusted.clear();
		m_table_trusted.ForEachInRange(vaddr, size, [&](uint64_t from, uint64_t to) {
			// Pages partly in the range keep their trust only as far as the range goes.
			trusted.emplace_back(from, to);
		});
		if (!trusted.empty()) {
			const auto mark = [&](uint64_t from, uint64_t to) {
				(void)SynchronizeBuffer(buffer, from, to - from, true, false);
				m_fetch_order.NoteMarking(m_gpu_modified_ranges, from, to - from);
				if (!m_table_bind) {
					m_table_ranges.Subtract(from, to - from);
					m_gpu_modified_ranges.Add(from, to - from);
					return;
				}
				auto next = from;
				thread_local std::vector<std::pair<uint64_t, uint64_t>> gaps;
				gaps.clear();
				m_gpu_modified_ranges.ForEachInRange(from, to - from, [&](uint64_t begin, uint64_t end) {
					if (begin > next) gaps.emplace_back(next, begin - next);
					next = end;
				});
				if (next < to) gaps.emplace_back(next, to - next);
				for (const auto& [begin, bytes]: gaps) m_table_ranges.Add(begin, bytes);
				m_gpu_modified_ranges.Add(from, to - from);
			};
			auto next = vaddr;
			for (const auto& [from, to]: trusted) {
				if (from > next) mark(next, from);
				(void)SynchronizeBuffer(buffer, from, to - from, false, false);
				g_trust.skipped_bytes += to - from;
				next = to;
			}
			if (next < vaddr + size) mark(next, vaddr + size);
			ForgetColorMetadataChecks(vaddr, size);
			return {&buffer, buffer.Offset(vaddr)};
		}
	}
	(void)SynchronizeBuffer(buffer, vaddr, size, is_written, is_texel_buffer);
	if (is_written) {
		m_fetch_order.NoteMarking(m_gpu_modified_ranges, vaddr, size);
		if (CheckReadbacks() || TableTrust()) {
			if (m_table_bind) {
				thread_local std::vector<std::pair<uint64_t, uint64_t>> gaps;
				gaps.clear();
				auto next = vaddr;
				m_gpu_modified_ranges.ForEachInRange(vaddr, size, [&](uint64_t from, uint64_t to) {
					if (from > next) gaps.emplace_back(next, from - next);
					next = to;
				});
				if (next < vaddr + size) gaps.emplace_back(next, vaddr + size - next);
				for (const auto& [from, bytes]: gaps) m_table_ranges.Add(from, bytes);
			} else {
				m_table_ranges.Subtract(vaddr, size);
			}
		}
		m_gpu_modified_ranges.Add(vaddr, size);
		ForgetColorMetadataChecks(vaddr, size);
	}
	return {&buffer, buffer.Offset(vaddr)};
}

std::pair<Buffer*, uint64_t> BufferCache::ObtainBufferForImage(uint64_t vaddr, uint64_t size) {
	const auto* owner = m_page_table.Find(vaddr >> PageTable::kPageBits);
	if (owner != nullptr && *owner) {
		auto& buffer = m_slot_buffers[*owner];
		if (buffer.IsInBounds(vaddr, size)) {
			TouchBuffer(buffer);
			(void)SynchronizeBuffer(buffer, vaddr, size, false, false);
			return {&buffer, buffer.Offset(vaddr)};
		}
	}
	if (IsRegionGpuModified(vaddr, size)) {
		return ObtainBuffer(vaddr, size, false, false);
	}

	return UploadMemory(m_graphics, m_scheduler, m_staging_buffer, size, 16,
	    vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eStorageBuffer,
	    [&](uint8_t* mapped, uint64_t) {
		if (!Libs::LibKernel::Memory::TryReadSparseBacking(vaddr, mapped, size)) {
			EXIT("BufferCache: failed to read mapped guest image backing\n");
		}
	});
}

void BufferCache::FillBuffer(uint64_t vaddr, uint64_t size, uint32_t value, bool is_gds) {
	if ((vaddr & 3u) != 0 || size == 0 || (size & 3u) != 0 || size > UINT64_MAX - vaddr) {
		EXIT("BufferCache: fill range must be dword aligned\n");
	}
	if (is_gds) {
		if (vaddr > m_gds_buffer.Size() || size > m_gds_buffer.Size() - vaddr) {
			EXIT("BufferCache: GDS fill range is out of bounds\n");
		}
		m_gds_buffer.Fill(vaddr, size, value);
		return;
	}
	if (vaddr == 0) {
		EXIT("BufferCache: invalid fill memory address\n");
	}
	(void)m_texture_cache.ClearMeta(vaddr);
	if (!IsRegionGpuModified(vaddr, size)) {
		(void)m_scheduler.Context().InvalidateMemory(vaddr, size);
		auto* destination = reinterpret_cast<uint32_t*>(vaddr);
		std::fill(destination, destination + size / sizeof(uint32_t), value);
		return;
	}

	m_texture_cache.InvalidateMemoryFromGPU(vaddr, size);
	auto [dst, dst_offset] = ObtainBuffer(vaddr, size, true, true);
	dst->Fill(dst_offset, size, value);
}

void BufferCache::CopyBuffer(uint64_t dst_vaddr, uint64_t src_vaddr, uint64_t size, bool dst_gds,
                             bool src_gds) {
	const bool dst_memory = !dst_gds;
	const bool src_memory = !src_gds;
	if ((dst_memory && dst_vaddr == 0) || (src_memory && src_vaddr == 0) || size == 0 ||
	    ((dst_gds || src_gds) && ((dst_vaddr | src_vaddr | size) & 3u) != 0) ||
	    size > UINT64_MAX - dst_vaddr || size > UINT64_MAX - src_vaddr || (dst_gds && src_gds) ||
	    (dst_gds && (dst_vaddr > m_gds_buffer.Size() || size > m_gds_buffer.Size() - dst_vaddr)) ||
	    (src_gds && (src_vaddr > m_gds_buffer.Size() || size > m_gds_buffer.Size() - src_vaddr))) {
		EXIT("BufferCache: invalid copy range, src=0x%016" PRIx64 " dst=0x%016" PRIx64
		     " size=0x%016" PRIx64 " src_gds=%d dst_gds=%d\n",
		     src_vaddr, dst_vaddr, size, static_cast<int>(src_gds), static_cast<int>(dst_gds));
	}
	// A copy into whole levels of a GPU-written image lands on its GPU contents, not stale guest
	// bytes, while no buffer holds the range.
	if (src_memory && dst_memory && !IsRegionRegistered(dst_vaddr, size) &&
	    m_texture_cache.CopyToImage(dst_vaddr, src_vaddr, size)) {
		return;
	}
	if (src_memory && dst_memory && !IsRegionGpuModified(dst_vaddr, size) &&
	    !IsRegionGpuModified(src_vaddr, size) && !m_texture_cache.FindImageFromRange(src_vaddr, size)) {
		std::memcpy(reinterpret_cast<void*>(dst_vaddr), reinterpret_cast<const void*>(src_vaddr),
		            size);
		return;
	}

	auto& command = m_scheduler.Current();
	if (dst_memory) {
		m_texture_cache.InvalidateMemoryFromGPU(dst_vaddr, size);
	}
	const auto src_id      = src_memory ? FindBuffer(src_vaddr, size) : BufferId {};
	const auto dst_id      = dst_memory ? FindBuffer(dst_vaddr, size) : BufferId {};
	auto [src, src_offset] = src_memory ? ObtainBuffer(src_vaddr, size, false, true, src_id)
	                                    : std::pair {&m_gds_buffer, src_vaddr};
	auto [dst, dst_offset] = dst_memory ? ObtainBuffer(dst_vaddr, size, true, true, dst_id)
	                                    : std::pair {&m_gds_buffer, dst_vaddr};
	dst->CopyFrom(command, *src, src_offset, dst_offset, size);
}

bool BufferCache::IsRegionRegistered(uint64_t vaddr, uint64_t size) {
	if (!GuestRange {vaddr, size}.Valid()) {
		EXIT("BufferCache: invalid registered-region query\n");
	}
	// Cached buffers are ordered and non-overlapping. The last buffer beginning before the query
	// end is therefore the only possible intersection.
	const auto candidate = m_buffers.lower_bound(vaddr + size);
	if (candidate == m_buffers.begin()) {
		return false;
	}
	const auto& [address, id] = *std::prev(candidate);
	return address + m_slot_buffers[id].Size() > vaddr;
}

void BufferCache::MarkColorMetadataChecked(uint64_t vaddr, uint64_t size, uint32_t keys) {
	for (uint32_t slot = 0; slot < m_checked_color_metadata.size(); slot++) {
		if ((keys & (1u << slot)) != 0) {
			m_checked_color_metadata[slot].Add(vaddr, size);
		}
	}
	if (keys != 0 && size != 0) m_memory_tracker.BumpEpochs(vaddr, size);
}

bool BufferCache::IsColorMetadataChecked(uint64_t vaddr, uint64_t size, uint32_t keys) const {
	for (uint32_t slot = 0; slot < m_checked_color_metadata.size(); slot++) {
		if ((keys & (1u << slot)) != 0 && !m_checked_color_metadata[slot].Contains(vaddr, size)) {
			return false;
		}
	}
	return true;
}

void BufferCache::ForgetColorMetadataChecks(uint64_t vaddr, uint64_t size) {
	bool forgot = m_watched_color_metadata.Intersects(vaddr, size);
	if (forgot) m_watched_color_metadata.Subtract(vaddr, size);
	for (auto& checked: m_checked_color_metadata) {
		if (!checked.Intersects(vaddr, size)) continue;
		checked.Subtract(vaddr, size);
		forgot = true;
	}
	// The image heap looks at the metadata again.
	if (forgot) m_memory_tracker.BumpEpochs(vaddr, size);
}

bool BufferCache::IsRegionGpuModified(uint64_t vaddr, uint64_t size) {
	return m_memory_tracker.IsRegionGpuModified(vaddr, size);
}

bool BufferCache::ReadUnorderedCommands(uint64_t vaddr, uint64_t size, void* data) {
	// Commands outside the tracked guest range (host memory, as in the PM4 unit tests) are never
	// GPU-modified, and the tracker rejects such a range, so they are read in place.
	if (!GuestRange {vaddr, size}.Valid() || !m_memory_tracker.IsRegionGpuModified(vaddr, size) ||
	    !m_fetch_order.IsUnordered(m_gpu_modified_ranges, vaddr, size)) {
		return false;
	}
	// The backing alias stays readable while the guest pages are protected. Memory without one is
	// read in place.
	return LibKernel::Memory::TryReadBacking(vaddr, data, size);
}

bool BufferCache::CanSpeculate(uint64_t vaddr, uint64_t size) {
	if (Common::StallReport::t_materialize_hash == 0 || size == 0 || size > 4096 || !Speculate()) return false;
	const auto now  = NowMs();
	const auto last = (vaddr + size - 1) >> SpeculateBlockBits;
	for (auto block = vaddr >> SpeculateBlockBits; block <= last; ++block) {
		const auto found = g_speculate.find(block);
		if (found == g_speculate.end()) {
			++g_speculate_stats.unknown;
			return false;
		}
		if (found->second.until <= now) {
			++(found->second.until == 0 ? g_speculate_stats.streak : g_speculate_stats.expired);
			return false;
		}
	}
	++g_speculate_stats.served;
	return true;
}

bool BufferCache::HasGpuDirtyBytes(uint64_t vaddr, uint64_t size) {
	return m_gpu_modified_ranges.Intersects(vaddr, size);
}

bool BufferCache::HasOnlyGpuDirtyBytes(uint64_t vaddr, uint64_t size) {
	return m_gpu_modified_ranges.Contains(vaddr, size);
}

bool BufferCache::IsRegionCpuModified(uint64_t vaddr, uint64_t size) {
	return m_memory_tracker.IsRegionCpuModified(vaddr, size);
}

void BufferCache::RunGarbageCollector() {
	AuditTableTrust();
	ReportDirect();
	const auto tick = m_gc_tick++;
	if (m_graphics.CanReportMemoryUsage()) {
		m_total_used_memory = m_graphics.GetDeviceMemoryUsage();
	}
	// What the buffers hold, in video memory and in system memory.
	static auto report = std::chrono::steady_clock::now();
	if (const auto now = std::chrono::steady_clock::now(); now - report >= std::chrono::seconds(5)) {
		report = now;
		uint64_t count = 0, local = 0, remote = 0, idle = 0, idle_bytes = 0, big = 0, largest = 0;
		for (const auto& [address, id]: m_buffers) {
			const auto& buffer = m_slot_buffers[id];
			++count;
			(buffer.IsDeviceLocal() ? local : remote) += buffer.Size();
			if (buffer.Size() >= 16 * MiB) big += buffer.Size();
			largest = std::max(largest, buffer.Size());
		}
		m_lru_cache.ForEachItemBelow(tick > 4 ? tick - 4 : 0, [&](BufferId id) {
			++idle;
			idle_bytes += m_slot_buffers[id].Size();
		});
		GraphicContext::HeapUsage heaps[VK_MAX_MEMORY_HEAPS];
		std::string               text;
		for (uint32_t i = 0, n = m_graphics.GetHeapUsage(heaps); i < n; ++i) {
			text += fmt::format(" | heap {}{}: {} of {} MB, {} allocations with {} MB in blocks of {} MB", i,
			                    heaps[i].device_local ? " (video)" : "", heaps[i].usage >> 20u, heaps[i].budget >> 20u,
			                    heaps[i].allocations, heaps[i].used_bytes >> 20u, heaps[i].block_bytes >> 20u);
		}
		Log::WriteToConsoleAndLog(fmt::format(
		    "VRAMCOST buffers {}: {} MB in video memory, {} MB in system memory ({} MB in buffers of 16 MB or more, largest {} MB), "
		    "not used for 4 frames: {} with {} MB{}\n",
		    count, local >> 20u, remote >> 20u, big >> 20u, largest >> 20u, idle, idle_bytes >> 20u, text));
	}
	if (m_total_used_memory < m_trigger_gc_memory) {
		return;
	}

	static const auto gc_frames = [] {
		const char* value = std::getenv("KYTY_GC_FRAMES");
		return value != nullptr ? std::max<uint64_t>(std::strtoull(value, nullptr, 10), 4) : 160;
	}();
	const bool     aggressive = m_total_used_memory >= m_critical_gc_memory;
	const uint64_t age        = std::min<uint64_t>({uint64_t {aggressive ? 80u : 160u}, gc_frames, tick});
	const size_t   limit      = aggressive ? 64 : 32;

	std::vector<BufferId> dirty_buffers;
	size_t                retire_count = 0;
	static const bool keep_bda = [] {
		const char* value = std::getenv("KYTY_KEEP_BDA");
		return value == nullptr || value[0] != '0';
	}();
	m_lru_cache.ForEachItemBelow(tick - age, [&](BufferId id) {
		auto& buffer = m_slot_buffers[id];
		// A buffer that shaders read by address is never touched. Evicting it only makes their next
		// reads return zero until the page fault brings it back.
		if (keep_bda && buffer.bda_read) {
			return false;
		}
		m_memory_tracker.ValidateGpuDirtyOwnership(m_gpu_modified_ranges, buffer.CpuAddress(),
		                                           buffer.Size(), "garbage collection");
		const bool dirty = m_memory_tracker.IsRegionGpuModified(buffer.CpuAddress(), buffer.Size());
		if (dirty && !aggressive) {
			return false;
		}
		if (dirty) {
			EXIT_NOT_IMPLEMENTED(!DownloadBufferMemory<true>(buffer, buffer.CpuAddress(), buffer.Size()));
			dirty_buffers.push_back(id);
		} else {
			m_memory_tracker.MarkRegionAsCpuModified(buffer.CpuAddress(), buffer.Size());
			DeleteBuffer(id);
			Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferEvictions);
		}
		return ++retire_count == limit;
	});
	if (dirty_buffers.empty()) {
		return;
	}

	// Publish all queued downloads before releasing their tracked pages and owners.
	const Common::StallReport::WaitSiteScope wait_site(Common::StallReport::WaitSite::BufferCleanup);
	const auto completion_tick = m_scheduler.CurrentTick();
	m_scheduler.Wait(completion_tick);
	m_scheduler.WaitPriorityOperations(completion_tick);
	for (const auto id: dirty_buffers) {
		auto& buffer = m_slot_buffers[id];
		m_memory_tracker.UnmarkRegionAsGpuModified(buffer.CpuAddress(), buffer.Size());
		m_memory_tracker.MarkRegionAsCpuModified(buffer.CpuAddress(), buffer.Size());
		Unregister(id);
		m_slot_buffers.erase(id);
	}
}

void BufferCache::ProcessFaultBuffer() {
	m_fault_manager.ProcessFaultBuffer();
}

void BufferCache::QueueBdaSync(uint64_t vaddr, uint64_t size) {
	const auto begin = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const auto end   = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
	std::lock_guard lock(m_bda_sync_mutex);
	m_bda_sync.Add(begin, end - begin);
}

void BufferCache::SynchronizeBda(const RangeSet& mapped) {
	const auto queued = [this] {
		std::lock_guard lock(m_bda_sync_mutex);
		return std::exchange(m_bda_sync, {});
	}();
	std::vector<vk::BufferCopy> copies;
	std::vector<BufferUpload>   uploads;
	uint64_t                    total_size = 0;
	queued.ForEach([&](uint64_t begin, uint64_t end) {
		mapped.ForEachInRange(begin, end - begin, [&](uint64_t start, uint64_t finish) {
			auto it = m_buffers.upper_bound(start);
			if (it != m_buffers.begin()) {
				--it;
			}
			for (; it != m_buffers.end() && it->first < finish; ++it) {
				auto&      buffer = m_slot_buffers[it->second];
				const auto first  = std::max(buffer.CpuAddress(), start);
				const auto last   = std::min(buffer.CpuAddress() + buffer.Size(), finish);
				if (first < last) {
					// Reads follow every range's protection; a write in between re-queues its page.
					m_memory_tracker.ForEachUploadRange(
					    first, last - first, false,
					    [&](uint64_t address, uint64_t bytes) noexcept {
						    if (uploads.empty() || uploads.back().buffer != &buffer) {
							    uploads.push_back({&buffer, 0});
						    }
						    copies.emplace_back(total_size, buffer.Offset(address), bytes);
						    uploads.back().end = copies.size();
						    total_size += bytes;
					    },
					    []() noexcept {});
				}
			}
		});
	});
	UploadCopies(uploads, copies, total_size);
}

} // namespace Libs::Graphics
