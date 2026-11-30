#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_IMAGEHEAP_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_IMAGEHEAP_H_

#include "common/common.h"
#include "common/serialIndex.h"
#include "graphics/host_gpu/renderer/cache/resolveStamp.h"
#include "graphics/host_gpu/renderer/image/image.h"
#include "graphics/shader/recompiler/ir/passes/SrtWalker.h"

#include <array>
#include <atomic>
#include <deque>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace Libs::Graphics {

class Buffer;
class CommandBuffer;
class PageManager;
class RenderContext;
class RenderExecutor;
struct ImageHeapTestAccess;

// Guest image tables that shaders index by GPU-computed offsets, kept resident in one bindless
// sampled-image array. A table is keyed by its base and follows its descriptor's size. Each view
// of a table owns device slot words, one per table dword, that select an array element; one
// element serves a descriptor and profile in every view. CPU writes to a table fault in its
// snapshot, which each draw refreshes once; a view takes the changes when a draw first acquires
// it. Images behind elements report their changes through Image::heap_changes. A smaller table
// leaves at a suspend point if the frame did not acquire it, a larger one after
// LargeTableIdleFrames such frames.
class ImageHeap final: public ShaderRecompiler::IR::ImageHeapSource {
public:
	ImageHeap(RenderContext& context, PageManager& page_manager);
	~ImageHeap();
	KYTY_CLASS_NO_COPY(ImageHeap);

	// Starts a draw or dispatch, before its programs acquire views.
	void BeginDraw() { ++m_draw; }
	bool Acquire(const ShaderRecompiler::IR::ImageHeapRequest& request,
	             ShaderRecompiler::IR::ImageHeapView&          result) override;
	// Image discovery: resolves new elements and rediscovers changed images.
	void Rebind(RenderExecutor& executor);
	// Recording: uploads slots, moves resident images to their read layout and binds the array.
	void Commit(CommandBuffer& buffer, vk::PipelineBindPoint bind_point, vk::PipelineLayout layout);
	// CPU write fault, on any thread.
	void InvalidateMemory(uint64_t address, uint64_t size);
	void UnmapMemory(uint64_t address, uint64_t size);
	// At a suspend point.
	void RunGarbageCollector();

private:
	using DescriptorValue = ShaderRecompiler::IR::DescriptorValue;

	struct Key {
		DescriptorValue value;
		uint32_t        profile = 0; // Index into m_profiles.

		bool operator==(const Key&) const = default;
	};

	struct KeyHash {
		size_t operator()(const Key& key) const noexcept;
	};

	// A stale element's slots move to a new element of its descriptor, a buried one's to null.
	enum class State : uint8_t { Live, Stale, Buried };

	struct Element {
		Key      key;
		ImageId  image;
		uint64_t serial = 0; // Image::serial of image.
		uint32_t kind   = 0;
		uint32_t refs   = 0; // Slots of all views that select it.
		State    state  = State::Live;
	};

	struct Memory;

	struct View {
		Memory&                      memory;
		uint64_t                     step    = 0;
		uint64_t                     first   = 0;
		uint64_t                     count   = 0;
		uint64_t                     limit   = 0; // Probes a key domain allows, if fewer.
		uint32_t                     profile = 0;
		std::vector<uint32_t>        slots; // Plus a trailing null slot.
		std::vector<uint32_t>        kind_keys;
		std::vector<DescriptorValue> kinds; // One representative per kind_keys entry.
		std::unique_ptr<Buffer>      buffer;
		size_t                       dirty_begin   = 0; // Slots to upload.
		size_t                       dirty_end     = 0;
		size_t                       changed_begin = 0; // Table bytes changed since it was probed.
		size_t                       changed_end   = 0;
	};

	struct Memory {
		uint64_t                           base = 0;
		uint64_t                           size = 0;
		std::vector<uint32_t>              words;
		std::vector<uint8_t>               dirty_pages; // Unwatched, so unread since a write.
		std::unordered_map<uint32_t, uint64_t> dead;   // Buried words: their descriptor hashes.
		uint64_t                           draw = 0;    // Last draw that refreshed it.
		uint32_t                           idle = 0;    // Suspend points since a frame acquired it.
		std::vector<std::unique_ptr<View>> views;
	};

	[[nodiscard]] bool Refresh(Memory& memory);
	void               MarkDirty(Memory& memory, size_t begin, size_t end);
	template <bool track>
	void     Watch(const Memory& memory, size_t begin, size_t end);
	void     Unwatch(const Memory& memory);
	void     Drop(Memory& memory);
	void     UpdateProbes(View& view, uint64_t begin, uint64_t end);
	void     UpdateProbe(View& view, uint64_t probe);
	void     Assign(View& view, size_t slot, uint32_t entry);
	uint32_t Intern(View& view, uint32_t kind, const Key& key);
	void     Release(uint32_t entry);
	void     Retire();
	void     Mark(uint32_t index, State state);
	template <typename Fn>
	bool     ForEachChanged(Fn&& fn);
	void     CheckChanged();
	void     SetImage(uint32_t index, ImageId image, uint64_t serial);
	void     Repoint();
	void     RepointAll();
	void     CheckRepoint();
	void     NoteSlot(View& view, size_t slot, uint32_t index);
	void     ReportHeapCost();
	void     TakeChanges();
	ImageId  CurrentImage(const Image::HeapChange& change);
	uint32_t Allocate();
	void     Resize(Memory& memory, uint64_t base, uint64_t size);
	void     WriteDescriptors();
	void     WriteFullReport();

	RenderContext&                       m_context;
	PageManager&                         m_page_manager;
	std::mutex                           m_mutex; // Fault-visible Memory state and m_memories.
	std::vector<std::unique_ptr<Memory>> m_memories;
	std::vector<View*>                   m_active; // Acquired since the last commit.
	uint64_t                             m_draw         = 1;
	uint64_t                             m_suspend_draw = 0; // m_draw at the last suspend point.
	std::vector<ShaderRecompiler::IR::ImageResource>  m_profiles;
	std::vector<Element>                              m_elements;
	std::unordered_map<Key, uint32_t, KeyHash>        m_index;
	std::vector<uint32_t>                             m_free;
	std::vector<uint32_t>                             m_pending;  // Not yet resolved.
	std::vector<uint32_t>                             m_released; // Unselected after the upload.
	// Another extent holds the address. An element retries once a change since `epoch` (a
	// ResolveCache epoch) overlaps its data, and once in each frame (KYTY_HEAP_PRECISE).
	struct HeldElement {
		uint32_t   index = 0;
		GuestRange data;
		uint64_t   epoch = 0;
	};
	std::vector<HeldElement>                          m_held;
	// Metadata clears apply per draw. An element's resolve is skipped while the image set
	// and the change counters of its metadata are as they were (KYTY_HEAP_DCC_MEMO).
	struct DccElement {
		static constexpr uint32_t MaxPages = 8;
		uint32_t     index   = 0;
		bool         settled = false;
		uint32_t     pages   = 0;
		ResolveStamp stamp;
		std::array<const std::atomic_uint32_t*, MaxPages> epochs {};
		std::array<uint32_t, MaxPages>                    seen {};
		// Clear codes in guest memory (no clear, at the last resolve).
		uint32_t                       code_count = 0;
		std::array<uint64_t, MaxPages> code_addresses {};
		std::array<uint8_t, MaxPages>  codes {};
		uint64_t                       first_page = 0; // Address / 64 KB, of epochs[0].
		GuestRange                     data;
		GuestRange                     metadata;
	};
	void KeepDcc();
	bool     m_precise       = true; // KYTY_HEAP_PRECISE
	bool     m_precise_check = false; // KYTY_HEAP_PRECISE_CHECK
	uint32_t m_precise_errors = 0;
	uint64_t m_dcc_epoch     = 0; // KeepDcc's last.
	uint64_t m_held_epoch    = 0;
	uint64_t m_held_tick     = UINT64_MAX;
	// After a pass over m_dcc, the settled elements stay so until one of these changes; then
	// the next passes look only at the others (m_dcc_open). Off: m_dcc_quick is false.
	bool                  m_dcc_quick   = false;
	uint64_t              m_dcc_journal = 0;
	uint64_t              m_dcc_tick    = 0;
	ResolveStamp          m_dcc_stamp;
	std::vector<uint32_t> m_dcc_open; // Positions in m_dcc.
	std::vector<uint64_t> m_dcc_pages;
	std::vector<std::pair<uint64_t, uint8_t>> m_dcc_codes;
	std::vector<DccElement>                           m_dcc;
	bool                                              m_dcc_memo  = true;
	bool                                              m_dcc_check = false; // KYTY_HEAP_DCC_CHECK
	uint32_t                                          m_dcc_errors = 0;
	std::vector<std::pair<uint64_t, ImageId>>         m_away; // Serial, image: not read layout.
	uint64_t                                          m_held_serial = 0; // Image::serials.
	std::deque<std::pair<uint64_t, uint32_t>>         m_retired; // Tick, element.
	std::vector<std::pair<size_t, size_t>>            m_runs;
	std::vector<uint32_t>                             m_scratch;
	std::vector<Image::HeapChange>                    m_changes;
	Common::SerialIndex                               m_serials; // Image serial -> elements.
	std::vector<uint32_t>                             m_changed; // ForEachChanged's elements.
	// Slots that selected each element, so Repoint visits only the slots of marked elements. An
	// entry can be out of date (the slot changed, its view left); Repoint and NoteSlot check it.
	struct SlotRef {
		View*    view;
		uint32_t slot;
	};
	std::vector<std::vector<SlotRef>>                 m_where;   // By element index.
	std::vector<uint32_t>                             m_marked;  // Marked since the last Repoint.
	std::vector<uint32_t>                             m_marking; // Repoint's copy of m_marked.
	std::vector<SlotRef>                              m_refs;    // Repoint's copy of one list.
	std::unordered_set<const View*>                   m_views;   // Views that exist.
	bool                                              m_full_repoint  = false; // KYTY_HEAP_REPOINT_FULL
	bool                                              m_check_repoint = false; // KYTY_HEAP_REPOINT_CHECK
	uint32_t                                          m_repoint_errors = 0;
	struct HeapCost {
		uint64_t rebinds = 0, rebind_ns = 0, repoints = 0, repoint_ns = 0, slots = 0;
		uint64_t retries = 0, retry_ns = 0, resolves = 0, resolve_ns = 0, changed = 0; // dcc
		uint64_t held_passes = 0, held_retries = 0, held_ns = 0, dcc_quick = 0, dcc_skips = 0,
		         dcc_shared = 0, dcc_clear = 0, dcc_changed = 0, dcc_passes = 0, dcc_kept = 0, dcc_touched = 0,
		         held_full = 0, held_skips = 0;
	};
	HeapCost                                          m_cost;
	int64_t                                           m_cost_start = 0; // steady_clock ns.
	bool                                              m_check_index = false; // KYTY_HEAP_INDEX_CHECK
	uint32_t                                          m_index_errors = 0;
	std::vector<std::pair<uint32_t, vk::DescriptorImageInfo>> m_writes;
	vk::DescriptorSetLayout                           m_layout = nullptr;
	vk::DescriptorPool                                m_pool   = nullptr;
	vk::DescriptorSet                                 m_set    = nullptr;

	friend struct ImageHeapTestAccess;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_IMAGEHEAP_H_
