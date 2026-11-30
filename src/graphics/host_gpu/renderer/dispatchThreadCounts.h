#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DISPATCHTHREADCOUNTS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DISPATCHTHREADCOUNTS_H_

#include "common/abi.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <cstdint>

namespace Libs::Graphics {

struct GraphicContext;

// A run of dwords seen through a storage buffer binding whose offset must be a multiple of the
// device's minStorageBufferOffsetAlignment: the binding's offset and range, and the index of the
// first dword in it.
struct DispatchWordsBinding {
	uint64_t offset = 0;
	uint64_t range  = 0;
	uint32_t index  = 0;
};

// `byte_offset` must be a multiple of 4 and `alignment` a power of two.
[[nodiscard]] constexpr DispatchWordsBinding PlaceDispatchWords(uint64_t byte_offset,
                                                                uint32_t words,
                                                                uint64_t alignment) {
	const auto offset = byte_offset & ~(alignment - 1);
	return {.offset = offset,
	        .range  = byte_offset - offset + uint64_t {words} * sizeof(uint32_t),
	        .index  = static_cast<uint32_t>((byte_offset - offset) / sizeof(uint32_t))};
}

// Indirect dispatches with DISPATCH_INITIATOR.USE_THREAD_DIMENSIONS give thread counts, while
// vkCmdDispatchIndirect takes workgroup counts and the dispatched shader masks the threads past
// the counts. This pass converts the counts on the GPU, so the command processor does not wait
// for the GPU to read them on the host.
class DispatchThreadCounts final {
public:
	explicit DispatchThreadCounts(GraphicContext& graphics);
	~DispatchThreadCounts();
	KYTY_CLASS_NO_COPY(DispatchThreadCounts);

	// Records the conversion of the 3 thread counts at `arguments` into workgroup counts at
	// `groups` and, when `extent.buffer` is set, a copy of the thread counts at `extent`. Each
	// `offset` is the byte offset of the first of 3 dwords; `range` is not used. Orders earlier
	// shader, transfer and host writes before the reads, and the writes before later indirect and
	// shader reads. Leaves its own compute pipeline and descriptors bound.
	void Record(vk::CommandBuffer command, const vk::DescriptorBufferInfo& arguments,
	            const vk::DescriptorBufferInfo& groups, const vk::DescriptorBufferInfo& extent,
	            const uint32_t group_size[3]);

private:
	GraphicContext&         m_graphics;
	vk::DescriptorSetLayout m_descriptor_layout = nullptr;
	vk::PipelineLayout      m_pipeline_layout   = nullptr;
	vk::Pipeline            m_pipeline          = nullptr;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DISPATCHTHREADCOUNTS_H_
