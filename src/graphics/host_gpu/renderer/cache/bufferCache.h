#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BUFFERCACHE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BUFFERCACHE_H_

#include "common/abi.h"
#include "common/common.h"
#include "common/lruCache.h"
#include "common/slotVector.h"
#include "graphics/host_gpu/fetchOrder.h"
#include "graphics/host_gpu/memoryTracker.h"
#include "graphics/host_gpu/rangeSet.h"
#include "graphics/host_gpu/renderer/cache/faultManager.h"
#include "graphics/host_gpu/renderer/cache/multiLevelPageTable.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"

#include <array>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <utility>
#include <vector>

namespace Libs::Graphics {

struct GraphicContext;
class CommandScheduler;
class TextureCache;

using BufferId = Common::SlotId;
inline constexpr BufferId NULL_BUFFER_ID {0};

class CopyQueue;

class BufferCache {
public:
	// The ranges of a big table's written binds. Each call with the memo counts as a write.
	using WrittenRanges = std::shared_ptr<const std::vector<std::pair<uint64_t, uint64_t>>>;
	void NoteTableWrites(const WrittenRanges& ranges);
	// A guest draw or dispatch starts (GPU thread): the GPU writes noted before are recorded.
	void NoteCallBoundary();
	static constexpr uint32_t CACHING_PAGEBITS  = 14;
	static constexpr uint64_t CACHING_PAGESIZE  = uint64_t {1} << CACHING_PAGEBITS;
	static constexpr uint64_t CACHING_NUMPAGES  = (LOWER_ADDRESS_SIZE + LibKernel::Memory::kExtendedMemorySize) >> CACHING_PAGEBITS;
	static constexpr uint64_t BDA_PAGETABLE_SIZE =
	    CACHING_NUMPAGES * sizeof(vk::DeviceAddress);

	static constexpr uint64_t PageIndex(uint64_t address) {
		return (address < LOWER_ADDRESS_SIZE
		            ? address
		            : address - LibKernel::Memory::kExtendedMemoryBase + LOWER_ADDRESS_SIZE) >>
		       CACHING_PAGEBITS;
	}
	static constexpr uint64_t GuestAddress(uint64_t offset) {
		return offset < LOWER_ADDRESS_SIZE
		           ? offset
		           : offset - LOWER_ADDRESS_SIZE + LibKernel::Memory::kExtendedMemoryBase;
	}

	BufferCache(GraphicContext& graphics, CommandScheduler& scheduler, PageManager& page_manager,
	            TextureCache& texture_cache);
	~BufferCache();
	KYTY_CLASS_NO_COPY(BufferCache);

	void                   InvalidateMemory(uint64_t vaddr, uint64_t size);
	void                   ReadMemory(uint64_t vaddr, uint64_t size, bool is_write = false);
	// Ends the draw window, whose draws share the stream copies of CPU-written ranges.
	void                   EndDrawWindow() noexcept { m_draw_window++; }
	[[nodiscard]] uint64_t DrawWindow() const noexcept { return m_draw_window; }
	[[nodiscard]] Buffer&  GetBuffer(BufferId id) { return m_slot_buffers[id]; }
	[[nodiscard]] BufferId FindBuffer(uint64_t vaddr, uint64_t size);
	void                   MarkBdaRead(BufferId id) { m_slot_buffers[id].bda_read = true; }
	// GPU-modified marks made while this is set come from a big table bind.
	bool                   m_table_bind = false;
	// The range was unmapped; what the table checks learned about it no longer holds.
	void ForgetTableTrust(uint64_t vaddr, uint64_t size);
	// These GPU-written bytes came back the same each time (GPU thread, materialize reads): the
	// CPU's bytes serve the read without a GPU wait, until the lease of their block ends.
	[[nodiscard]] bool CanSpeculate(uint64_t vaddr, uint64_t size);
	// The command processor runs commands here (GPU thread). Big written binds that cover such
	// pages go through the table trust checks too.
	void NoteCommands(uint64_t vaddr, uint64_t size) {
		if (size != 0 && !m_command_ranges.Contains(vaddr, size)) m_command_ranges.Add(vaddr, size);
	}
	// A command processor write (WRITE_DATA) to a GPU-modified page goes to the cached buffer
	// and the backing, so the CPU does not wait for the page. False: the caller writes the mapping.
	[[nodiscard]] bool TryWriteGpuModified(uint64_t vaddr, const void* data, uint64_t size);
	[[nodiscard]] std::pair<Buffer*, uint64_t> ObtainBuffer(uint64_t vaddr, uint64_t size,
	                                                        bool     is_written,
	                                                        bool     is_texel_buffer = false,
	                                                        BufferId id              = {});
	[[nodiscard]] StreamBuffer&                GetUtilityBuffer(MemoryUsage usage) noexcept {
		switch (usage) {
			case MemoryUsage::Upload: return m_staging_buffer;
			case MemoryUsage::Stream: return m_stream_buffer;
			case MemoryUsage::Download: return m_download_buffer;
			case MemoryUsage::DeviceLocal: return m_device_buffer;
		}
		EXIT("BufferCache: invalid utility-buffer usage\n");
	}
	[[nodiscard]] const Buffer* GetGdsBuffer() const noexcept { return &m_gds_buffer; }
	[[nodiscard]] Buffer* GetBdaPageTableBuffer() noexcept { return &m_bda_pagetable_buffer; }
	[[nodiscard]] Buffer* GetFaultBuffer() noexcept { return m_fault_manager.GetFaultBuffer(); }
	[[nodiscard]] std::pair<Buffer*, uint64_t> ObtainBufferForImage(uint64_t vaddr, uint64_t size);
	void FillBuffer(uint64_t vaddr, uint64_t size, uint32_t value, bool is_gds);
	void CopyBuffer(uint64_t dst_vaddr, uint64_t src_vaddr, uint64_t size, bool dst_gds,
	                bool src_gds);
	// Cache-index and exact dirty-range queries require GPU-thread serialization.
	[[nodiscard]] bool IsRegionRegistered(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool HasGpuDirtyBytes(uint64_t vaddr, uint64_t size);
	// GPU thread: reads a few bytes that the GPU wrote (and has finished) straight from video memory: no copy, no change
	// of the pages' state. False: not possible, read them back.
	[[nodiscard]] bool TryReadDirect(uint64_t vaddr, void* data, uint64_t size, bool args);
	[[nodiscard]] bool HasOnlyGpuDirtyBytes(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool IsRegionCpuModified(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool IsRegionGpuModified(uint64_t vaddr, uint64_t size);
	// Command fetch ordering (see FetchOrderTracker). A packet that holds back command fetch
	// starts a new epoch.
	void AdvanceFetchEpoch() { m_fetch_order.Advance(); }
	// Copies guest memory the command processor may fetch without waiting for the GPU: the range
	// has GPU-modified pages, but every GPU-modified byte in it was marked in the current fetch
	// epoch. Returns false when the range must be read in place (no GPU-modified page, or GPU
	// writes the guest has synchronized with); the pages keep their state either way.
	[[nodiscard]] bool ReadUnorderedCommands(uint64_t vaddr, uint64_t size, void* data);
	// Color metadata the GPU found free of the clear keys in `keys` (bits of code >> 5) stays so
	// until a GPU write or download.
	void               MarkColorMetadataChecked(uint64_t vaddr, uint64_t size, uint32_t keys);
	void               WatchColorMetadata(uint64_t vaddr, uint64_t size) {
		if (!m_watched_color_metadata.Contains(vaddr, size)) m_watched_color_metadata.Add(vaddr, size);
	}
	[[nodiscard]] bool IsColorMetadataChecked(uint64_t vaddr, uint64_t size, uint32_t keys) const;
	void               ProcessFaultBuffer();
	// Uploads the CPU-dirty bytes of the queued ranges `mapped` covers behind one barrier pair.
	void SynchronizeBda(const RangeSet& mapped);
	// Queue after the range's state change becomes visible, or a drain could consume it first.
	void               QueueBdaSync(uint64_t vaddr, uint64_t size);
	void               RunGarbageCollector();

	// for the big-table bind memo (GPU thread): the change counter of the address's 64 KB, the
	// registered buffer that owns the address, and a use mark for the garbage collector.
	[[nodiscard]] const std::atomic_uint32_t* EpochAt(uint64_t vaddr) {
		return m_memory_tracker.EpochAt(vaddr);
	}
	void BumpEpochs(uint64_t vaddr, uint64_t size) noexcept { m_memory_tracker.BumpEpochs(vaddr, size); }
	[[nodiscard]] BufferId OwnerOf(uint64_t vaddr) {
		const auto* owner = m_page_table.Find(vaddr >> PageTable::kPageBits);
		return owner != nullptr ? *owner : BufferId {};
	}
	void Touch(BufferId id) { TouchBuffer(m_slot_buffers[id]); }
	[[nodiscard]] uint64_t TouchTick() const noexcept { return m_gc_tick; }
	// Debug check of the memo: the range still is as a written ObtainBuffer leaves it.
	[[nodiscard]] bool IsWrittenRangeCurrent(uint64_t vaddr, uint64_t size) {
		if (m_memory_tracker.IsRegionCpuModified(vaddr, size)) return false;
		// Table binds do not mark trusted pages.
		bool       current = true;
		auto       next    = vaddr;
		const auto gap     = [&](uint64_t end) {
			if (end > next) current = current && m_table_trusted.Contains(next, end - next);
		};
		m_gpu_modified_ranges.ForEachInRange(vaddr, size, [&](uint64_t from, uint64_t to) {
			gap(from);
			next = to;
		});
		gap(vaddr + size);
		if (!current) return false;
		for (const auto& checked: m_checked_color_metadata) {
			if (checked.Intersects(vaddr, size)) return false;
		}
		return true;
	}

private:
	friend struct BufferCacheTestAccess;

	bool IsBufferInvalid(BufferId id) const { return !id || m_slot_buffers[id].is_deleted; }

	using BufferMap = std::map<uint64_t, BufferId>;
	struct OverlapResult {
		BufferMap::iterator first;
		BufferMap::iterator last;
		uint64_t            begin;
		uint64_t            end;
		bool                has_stream_leap;
	};

	// Copies [previous upload's end, end) go to `buffer`.
	struct BufferUpload {
		Buffer* buffer;
		size_t  end;
	};

	// The stream copy of a CPU-written range, in a slot picked by its address.
	struct StreamCopy {
		uint64_t vaddr    = 0;
		uint64_t size     = 0;
		uint64_t window   = 0;
		uint64_t tick     = 0;
		uint64_t offset   = 0;
		uint64_t position = 0;
	};
	static constexpr uint32_t STREAM_COPY_BITS = 10;

	using PageTable = MultiLevelPageTable<BufferId, CACHING_PAGEBITS, 44, 20>;
	static_assert(CACHING_PAGESIZE == (uint64_t {1} << PageTable::kPageBits));
	void WriteDataBuffer(Buffer& buffer, uint64_t address, const void* source, uint64_t size);
	void TouchBuffer(const Buffer& buffer);
	[[nodiscard]] OverlapResult ResolveOverlaps(uint64_t vaddr, uint64_t size);
	void JoinOverlap(BufferId new_id, BufferId overlap_id, bool accumulate_stream_score);
	[[nodiscard]] BufferId CreateBuffer(uint64_t vaddr, uint64_t size);
	void                   Register(BufferId id);
	void Unregister(BufferId id);
	template <bool insert>
	void ChangeRegister(BufferId id);
	void DeleteBuffer(BufferId id);
	[[nodiscard]] bool SynchronizeBuffer(Buffer& buffer, uint64_t vaddr, uint64_t size,
	                                     bool is_written, bool is_texel_buffer);
	void UploadCopies(std::span<const BufferUpload> uploads, std::span<vk::BufferCopy> copies,
	                  uint64_t total_size);
	[[nodiscard]] bool SynchronizeBufferFromImage(Buffer& buffer, uint64_t vaddr, uint64_t size);
	// Synchronous downloads publish before returning; asynchronous callers wait before reuse.
	template <bool async>
	[[nodiscard]] bool DownloadBufferMemory(Buffer& buffer, uint64_t vaddr, uint64_t size,
	                                        uint64_t ready_tick = UINT64_MAX);
	void               NoteWritten(uint64_t vaddr, uint64_t size);
	// The submit that the newest GPU write to the range is in. 0: it is finished; UINT64_MAX: not
	// submitted.
	[[nodiscard]] uint64_t PendingWriteTick(uint64_t vaddr, uint64_t size, bool& table);
	[[nodiscard]] uint64_t PendingWriteTickKnown(uint64_t vaddr, uint64_t size, bool& table);
	[[nodiscard]] bool     UsesCopyQueue() const;
	void               ForgetColorMetadataChecks(uint64_t vaddr, uint64_t size);

	GraphicContext&                                   m_graphics;
	CommandScheduler&                                 m_scheduler;
	std::unique_ptr<CopyQueue>                        m_copy_queue;
	FaultManager                                      m_fault_manager;
	Buffer                                            m_gds_buffer;
	Buffer                                            m_bda_pagetable_buffer;
	// The memory of the sparse page table, zeroed, in chunks; null when it is not sparse.
	class TableMemory;
	std::unique_ptr<TableMemory>                      m_table_memory;
	Common::SlotVector<Buffer>                        m_slot_buffers;
	Common::LeastRecentlyUsedCache<BufferId, uint64_t> m_lru_cache;
	BufferMap                                         m_buffers;
	PageTable                                         m_page_table;
	RangeSet                                          m_gpu_modified_ranges;
	FetchOrderTracker                                 m_fetch_order;
	RangeSet                                          m_table_ranges; // Of them, marked only by a table bind.
	// KYTY_TABLE_TRUST: 4 KB pages that table binds marked and whose downloaded bytes never
	// differed from the CPU's. Table binds do not mark trusted pages. A trusted page is marked and
	// checked again after a time; one difference ends the trust for good. GPU thread only.
	RangeSet                                          m_table_same;    // The same once.
	RangeSet                                          m_table_trusted; // The same twice.
	RangeSet                                          m_table_changed;
	RangeSet                                          m_command_ranges;
	std::deque<std::pair<int64_t, std::pair<uint64_t, uint64_t>>> m_table_audits; // Time, range.
	void LearnTablePages(uint64_t vaddr, uint64_t size, const uint8_t* now, const uint8_t* old, bool commands);
	void AuditTableTrust();
	// One per TileManager::ColorClearSlots key slot.
	std::array<RangeSet, 9>                           m_checked_color_metadata;
	// Metadata read from guest memory; a GPU write to it bumps its change counters.
	RangeSet                                          m_watched_color_metadata;
	MemoryTracker                                     m_memory_tracker;
	std::mutex                                        m_bda_sync_mutex;
	RangeSet                                          m_bda_sync;
	StreamBuffer                                      m_staging_buffer;
	StreamBuffer                                      m_stream_buffer;
	StreamBuffer                                      m_download_buffer;
	StreamBuffer                                      m_device_buffer;
	std::array<StreamCopy, 1u << STREAM_COPY_BITS>    m_stream_copies {};
	uint64_t                                          m_draw_window = 0;
	TextureCache&                                     m_texture_cache;
	uint64_t                                          m_total_used_memory  = 0;
	uint64_t m_trigger_gc_memory  = 1ull * 1024 * 1024 * 1024;
	uint64_t m_critical_gc_memory = 2ull * 1024 * 1024 * 1024;
	uint64_t m_gc_tick            = 0;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BUFFERCACHE_H_
