#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SHADERRESOURCEBARRIER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SHADERRESOURCEBARRIER_H_

#include "graphics/host_gpu/graphicContext.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"

#include <cstdint>

namespace Libs::Graphics {

struct ShaderStageRuntime;

vk::ShaderStageFlagBits NativeShaderStage(ShaderType stage);
vk::PipelineStageFlags  ShaderPipelineStages(vk::ShaderStageFlags stages);
vk::MemoryBarrier       MakeShaderWriteDependency();
vk::BufferMemoryBarrier MakeGdsDependency(vk::Buffer buffer);
bool HasShaderBufferWrites(const ShaderStageRuntime& runtime);

// Why a dispatch may not be skipped while its pipeline builds, as bits; 0 when its shader allows
// it.
//
// TEMPORARY WORKAROUND: async compute skips a dispatch while its pipeline builds. Later GPU work
// may take addresses, counts or indirect arguments from buffers and GDS, and stale ones can hang
// the GPU, so only a dispatch that writes nothing but non-integer images is skipped. This lowers
// the risk but proves nothing: an image can steer later work too. Reads through DMA or the image
// heap write no guest memory, but a skipped DMA read also leaves pages it would have faulted in
// uncached, so a later shader can be the first to read them, as zero. KYTY_SKIP_DMA_HEAP=0 keeps
// dispatches that use either from being skipped. O(bound resources).
namespace SkipBlocker {
inline constexpr uint32_t BufferWrites       = 1u << 0u;
inline constexpr uint32_t Gds                = 1u << 1u;
inline constexpr uint32_t ImageAtomics       = 1u << 2u;
inline constexpr uint32_t IntegerImageWrites = 1u << 3u;
inline constexpr uint32_t Dma                = 1u << 4u;
inline constexpr uint32_t ImageHeap          = 1u << 5u;
} // namespace SkipBlocker
uint32_t GetSkipBlockers(const ShaderStageRuntime& runtime);
void ShaderAccessBarrier(vk::CommandBuffer vk_buffer, vk::PipelineStageFlags source_stages);
void ShaderWriteHazardBarrier(vk::CommandBuffer      vk_buffer,
                              vk::PipelineStageFlags destination_stages);
void ShaderWriteBarrier(vk::CommandBuffer vk_buffer, vk::PipelineStageFlags source_stages);

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SHADERRESOURCEBARRIER_H_
