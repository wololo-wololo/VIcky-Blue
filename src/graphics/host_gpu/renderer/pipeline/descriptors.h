#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DESCRIPTORS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DESCRIPTORS_H_

#include "common/assert.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/image/image.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/shaderBindings.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics {

struct ShaderStageRuntime;

struct TextureBinding {
	ImageId                    image_id;
	vk::ImageView              image_view = nullptr;
	TextureCache::ImageDesc    desc;
	vk::ImageLayout            layout = vk::ImageLayout::eUndefined;
	std::vector<vk::ImageView> mip_views;
};

// A large written table at the end of a compute program's buffers. Its rows have consecutive
// descriptors and the same size rules.
struct TableLayout {
	uint32_t first_resource   = 0;
	uint32_t first_descriptor = 0;
	uint32_t count            = 0; // 0 without a table.
	uint32_t max_byte_extent  = 0;
	bool     scalar           = false;
};

// The bindings of a table, kept for later dispatches with the same descriptors.
struct KeptTable {
	// A row whose size also depends on the memory map or on the call's table reads.
	struct VaryingRow {
		uint32_t index   = 0;
		uint64_t address = 0;
		uint64_t size    = 0;
	};

	TableLayout                                        layout; // Of its last user.
	std::vector<ShaderRecompiler::IR::DescriptorValue> values;
	std::vector<VaryingRow>                            varying;
	TableRanges                                        ranges;
	std::vector<vk::DescriptorBufferInfo>              buffers;
	std::vector<uint8_t>                               offsets;
	std::vector<uint32_t>                              sizes;
	uint64_t                                           last_use = 0;
};

struct KeptTables {
	std::unordered_map<uint64_t, TableLayout> layouts; // By module id.
	std::array<KeptTable, 4>                  tables;
	uint64_t                                  uses = 0;
};

struct PreparedBindings {
	struct BufferSource {
		uint64_t address = 0;
		uint64_t size    = 0;
		BufferId id;
	};
	// What an image was resolved from; the module id fixes its resource.
	struct ImageSource {
		ShaderRecompiler::IR::DescriptorValue value;
		uint64_t                              module = 0;
	};

	// The draw owns the immutable compiled-program/runtime-snapshot association through commit.
	const ShaderStageRuntime* runtime = nullptr;
	// Keep the resolved guest range through cache preparation; only the host buffer ID may
	// become stale and need resolving again when bindings are rebound.
	std::vector<BufferSource>             buffer_sources;
	// Binds the rows at the end of the buffers, which have no sources then.
	KeptTable*                            table = nullptr;
	std::vector<vk::DescriptorBufferInfo> buffers;
	std::vector<TextureBinding>           images;
	std::vector<ImageSource>              image_sources;
	std::vector<vk::Sampler>              samplers;
	vk::DescriptorBufferInfo              gds {nullptr, 0, VK_WHOLE_SIZE};
	vk::DescriptorBufferInfo              flattened_srt;
	vk::DescriptorBufferInfo              shader_data_buffer;
	vk::DescriptorBufferInfo              shared_memory;
	std::vector<uint32_t>                 shader_data;
};

[[nodiscard]] vk::DescriptorType
NativeDescriptorType(ShaderRecompiler::IR::DescriptorBindingKind kind);
[[nodiscard]] vk::DescriptorImageInfo MakeImageInfo(const TextureBinding& texture,
                                                    uint32_t              element = 0);

template <typename T>
[[nodiscard]] T DecodeNativeDescriptor(const ShaderRecompiler::IR::DescriptorValue& value) {
	static_assert(std::is_trivially_copyable_v<T>);
	static_assert(sizeof(T) % sizeof(uint32_t) == 0);
	T result {};
	EXIT_IF(value.dword_count < sizeof(result) / sizeof(uint32_t));
	std::memcpy(&result, value.dwords.data(), sizeof(result));
	return result;
}

[[nodiscard]] bool IsSupportedDepthTextureEncoding(const ShaderTextureResource& descriptor,
                                                   bool r128 = false);
void ValidateStorageTexture(const ShaderRecompiler::IR::ImageResource& resource,
                            const ShaderTextureResource& descriptor, uint64_t size);
// The view format of a storage image binding. A narrow (8/16-bit) atomic image keeps its native
// view; only its R32Uint shadow is viewed as R32Uint.
[[nodiscard]] vk::Format StorageViewFormat(const ShaderRecompiler::IR::ImageResource& resource,
                                           Prospero::BufferFormat format, vk::Format pixel_format);

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DESCRIPTORS_H_
