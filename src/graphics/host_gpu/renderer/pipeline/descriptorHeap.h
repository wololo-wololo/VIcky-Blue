#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DESCRIPTORHEAP_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DESCRIPTORHEAP_H_

#include "common/common.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <array>
#include <deque>
#include <span>
#include <unordered_map>

namespace Libs::Graphics {

struct GraphicContext;
class MasterSemaphore;

class DescriptorHeap {
public:
	DescriptorHeap(GraphicContext& graphics, MasterSemaphore& master_semaphore);
	~DescriptorHeap();
	KYTY_CLASS_NO_COPY(DescriptorHeap);

	// Returns a set that the GPU does not use, for use in the current scheduler tick only: once that
	// tick is finished, the set can be given out again. writes: one for each binding of the layout,
	// with all of its descriptors. Only their types and counts are read. The caller must fill the
	// whole set, because it can still hold the descriptors of an earlier use.
	[[nodiscard]] vk::DescriptorSet Commit(vk::DescriptorSetLayout                  layout,
	                                       std::span<const vk::WriteDescriptorSet> writes);
	[[nodiscard]] size_t PoolCount() const noexcept {
		return m_pending_pools.size() + 1u + m_large_set_count;
	}

private:
	static constexpr uint32_t DescriptorSetBatch = 32;
	// A batch holds at most this many descriptors, so that few sets of larger layouts are allocated
	// ahead.
	static constexpr uint32_t MaxBatchDescriptors = 4096;
	// Sets with at least this many descriptors can take megabytes (2 MiB for 131,080 storage buffers
	// on the tested driver), and there a reset pool appears to keep the most memory it ever needed.
	// Each of these sets has its own pool, so that the shared pools stay small.
	static constexpr uint32_t LargeSetDescriptors = 4096;

	struct Batch {
		std::array<vk::DescriptorSet, DescriptorSetBatch> sets {};
		uint32_t                                          size = 0;
	};

	struct LargeSet {
		vk::DescriptorPool pool;
		vk::DescriptorSet  set;
		uint64_t           tick = 0; // Of its last use.
	};

	void                            CreateDescriptorPool();
	[[nodiscard]] vk::DescriptorSet CommitLarge(vk::DescriptorSetLayout                  layout,
	                                            std::span<const vk::WriteDescriptorSet> writes);

	GraphicContext&                                     m_graphics;
	MasterSemaphore&                                    m_master_semaphore;
	vk::DescriptorPool                                  m_current_pool = nullptr;
	std::deque<std::pair<vk::DescriptorPool, uint64_t>> m_pending_pools;
	std::unordered_map<vk::DescriptorSetLayout, Batch>  m_sets;
	// Oldest use first, kept until the end. A layout given to Commit must not be destroyed while
	// Commit is still used: a new layout could get its handle, and then its sets.
	std::unordered_map<vk::DescriptorSetLayout, std::deque<LargeSet>> m_large_sets;
	size_t                                                            m_large_set_count = 0;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DESCRIPTORHEAP_H_
