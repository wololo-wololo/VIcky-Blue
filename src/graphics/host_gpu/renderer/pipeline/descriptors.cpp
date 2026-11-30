#include "graphics/host_gpu/renderer/pipeline/descriptors.h"

#include "common/alignment.h"
#include "common/assert.h"
#include "common/common.h"
#include "common/emulatorConfig.h"
#include "common/file.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/stallReport.h"
#include "common/stringUtils.h"
#include "common/threads.h"
#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/guest_gpu/gpu_format.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/guest_gpu/tile.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/colorRenderTarget.h"
#include "graphics/host_gpu/renderer/debug.h"
#include "graphics/host_gpu/renderer/depthRenderTarget.h"
#include "graphics/host_gpu/renderer/image/imageView.h"
#include "graphics/host_gpu/renderer/image/textureCommon.h"
#include "graphics/host_gpu/renderer/masterSemaphore.h"
#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/shader.h"
#include "kernel/memory.h"

#include <algorithm>
#include <deque>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdlib>
#include <functional>
#include <fmt/format.h>
#include <limits>
#include <mutex>
#include <numeric>
#include <span>
#include <string_view>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Libs::Graphics {

void NoteProgramBindCost(uint64_t hash, int64_t ns); // pipelineCache.cpp (PROGRAMCOST)
void NoteProgramBindShape(uint64_t hash, uint64_t candidates, uint64_t groups); // pipelineCache.cpp

namespace {

using BindingKind = ShaderRecompiler::IR::DescriptorBindingKind;

} // namespace

vk::DescriptorType NativeDescriptorType(BindingKind kind) {
	const auto image_class = ShaderRecompiler::IR::ImageBindingResourceClass(kind);
	if (image_class == ShaderRecompiler::IR::ImageResourceClass::Sampled) {
		return vk::DescriptorType::eSampledImage;
	}
	if (image_class == ShaderRecompiler::IR::ImageResourceClass::Storage) {
		return vk::DescriptorType::eStorageImage;
	}
	switch (kind) {
		case BindingKind::Samplers: return vk::DescriptorType::eSampler;
		case BindingKind::Buffers:
		case BindingKind::Gds:
		case BindingKind::BdaPagetable:
		case BindingKind::FaultBuffer:
		case BindingKind::FlattenedSrt:
		case BindingKind::ShaderData:
		case BindingKind::SharedMemory: return vk::DescriptorType::eStorageBuffer;
		case BindingKind::Count: EXIT("invalid native descriptor binding kind");
	}
	EXIT("invalid native descriptor binding kind");
}

vk::DescriptorImageInfo MakeImageInfo(const TextureBinding& texture, uint32_t element) {
	if (!texture.image_id) {
		EXIT_IF(texture.image_view != nullptr || !texture.mip_views.empty());
		return {nullptr, nullptr, vk::ImageLayout::eGeneral};
	}
	vk::ImageView view = nullptr;
	if (texture.mip_views.empty()) {
		if (element == 0u) {
			view = texture.image_view;
		}
	} else if (element < texture.mip_views.size()) {
		view = texture.mip_views[element];
	}
	EXIT_IF(view == nullptr || texture.layout == vk::ImageLayout::eUndefined);
	return {nullptr, view, texture.layout};
}

static Prospero::ImageType TextureType(const ShaderTextureResource& descriptor) {
	const auto type = descriptor.Type();
	return type == Prospero::ImageType::kCube ? Prospero::ImageType::kColor2DArray : type;
}

// 1D textures are 2D images one texel high, so they share 2D surfaces at their address.
static Prospero::ImageType TextureBaseType(Prospero::ImageType type) {
	switch (type) {
		case Prospero::ImageType::kColor1D:
		case Prospero::ImageType::kColor1DArray:
		case Prospero::ImageType::kColor2DArray:
		case Prospero::ImageType::kColor2DMsaa:
		case Prospero::ImageType::kColor2DMsaaArray: return Prospero::ImageType::kColor2D;
		default: return type;
	}
}

static bool IsMultisampledTexture(Prospero::ImageType type) {
	return type == Prospero::ImageType::kColor2DMsaa ||
	       type == Prospero::ImageType::kColor2DMsaaArray;
}

static vk::DescriptorBufferInfo
NativeStorageBuffer(RenderContext& context, const PreparedBindings::BufferSource& source,
                    const ShaderRecompiler::IR::BufferResource& resource, uint32_t& buffer_offset) {
	buffer_offset = 0;

	const auto& [address, size, id] = source;
	if (address == 0 || size == 0) {
		// Null descriptors read zero and drop writes, with or without shader bounds checks.
		return {nullptr, 0, vk::WholeSize};
	}
	const auto& graphics  = context.GetGraphics();
	const auto  alignment = graphics.StorageMinAlignment();
	if (size > graphics.GetPhysicalDeviceProperties().limits.maxStorageBufferRange) {
		EXIT("storage buffer range is unsupported\n");
	}
	auto [buffer, offset] = context.GetBufferCache().ObtainBuffer(
	    address, size, resource.written,
	    resource.formatted || (resource.read && Config::SyncRawImageBuffersEnabled()), id);
	const auto aligned_offset = Common::AlignDown(offset, alignment);
	const auto adjustment     = offset - aligned_offset;
	const auto max_range      = graphics.GetPhysicalDeviceProperties().limits.maxStorageBufferRange;
	if (adjustment >= 256 || size > max_range - adjustment) {
		EXIT("storage buffer offset adjustment is unsupported\n");
	}
	buffer_offset = static_cast<uint32_t>(adjustment);
	const vk::DescriptorBufferInfo result {buffer->Handle(), aligned_offset, size + adjustment};
	if (resource.written) {
		context.GetTextureCache().InvalidateMemoryFromGPU(address, size);
	}
	return result;
}

// Reserved and unsupported T# fields must be zero; perf_mod only scales sampler state and the
// mip-stats counter only counts sampling.
static bool IsCanonicalTextureEncoding(const ShaderTextureResource& descriptor, bool r128) {
	constexpr uint32_t field1_reserved_mask = 1u << 29u;
	constexpr uint32_t field2_reserved_mask = 0xf0003000u;
	const uint32_t     field3_expected = descriptor.DstSelXYZW() |
	                                     (static_cast<uint32_t>(descriptor.BaseLevel()) << 12u) |
	                                     (static_cast<uint32_t>(descriptor.LastLevel()) << 16u) |
	                                     (static_cast<uint32_t>(descriptor.TileMode()) << 20u) |
	                                     (static_cast<uint32_t>(descriptor.Type()) << 28u);
	const uint32_t     field4_expected = descriptor.Depth() | (descriptor.BaseArray5() << 16u);
	const uint32_t     field5_expected = (static_cast<uint32_t>(descriptor.PerfMod5()) << 20u) |
	                                     (uint32_t {descriptor.MipStatsCntEn()} << 25u) |
	                                     (static_cast<uint32_t>(descriptor.MaxMip()) << 4u);
	if ((descriptor.fields[1] & field1_reserved_mask) != 0 ||
	    (descriptor.fields[2] & field2_reserved_mask) != 0 || descriptor.fields[3] != field3_expected) {
		return false;
	}
	if (r128) {
		return descriptor.fields[4] == 0 && descriptor.fields[5] == 0 && descriptor.fields[6] == 0 &&
		       descriptor.fields[7] == 0;
	}
	return descriptor.fields[4] == field4_expected && descriptor.fields[5] == field5_expected;
}

bool IsSupportedDepthTextureEncoding(const ShaderTextureResource& descriptor, bool r128) {
	if (!IsCanonicalTextureEncoding(descriptor, r128)) {
		return false;
	}
	if (r128) {
		return true;
	}
	if (descriptor.MsaaDepth() && !IsMultisampledTexture(descriptor.Type())) {
		return false;
	}
	// Bits 0-7 name the mip-stats counter. A clear COMPRESSION_EN disables the metadata and its
	// settings.
	const auto         metadata_control = descriptor.fields[6] & 0x00ffff00u;
	constexpr uint32_t pipe_aligned     = 1u << 19u;
	if (!descriptor.MetaCompress()) {
		return true;
	}
	constexpr uint32_t htile_control = pipe_aligned | 1u << 21u;
	const uint32_t expected_control  = htile_control | (descriptor.MsaaDepth() ? (1u << 10u) : 0u);
	const auto     metadata_addr     = descriptor.MetaAddr() << 8u;
	return metadata_control == expected_control && GuestRange {metadata_addr, 1}.Valid() &&
	       (metadata_addr & 0x7fffu) == 0 &&
	       descriptor.TileMode() == Prospero::TileMode::kDepth;
}

static void ValidateSampledDepthBinding(const ShaderRecompiler::IR::ImageResource& resource,
                                        const ShaderTextureResource& descriptor, const Image& image,
                                        vk::Format view_format, uint64_t size) {
	const bool resource_ok = IsSupportedSampledDepthResource(resource);
	// Comparison sampling changes the host format, not the guest metadata encoding.
	const bool encoding_ok = descriptor.TileMode() != Prospero::TileMode::kDepth ||
	                         IsSupportedDepthTextureEncoding(descriptor, resource.r128);
	const bool view_ok =
	    IsSupportedSampledDepthView(image.info.pixel_format, view_format, descriptor.DstSelXYZW());
	if (resource_ok && encoding_ok && view_ok) {
		return;
	}
	const auto descriptor_pitch =
	    TileGetTexturePitch(descriptor.Format(), static_cast<uint32_t>(descriptor.Width5()) + 1u,
	                        descriptor.TileMode());
	EXIT("unsupported sampled depth image: resource=%d encoding=%d view=%d "
	     "class=%u numeric=%u dimension=%u mip_mode=%u read=%d written=%d atomic=%d compare=%d "
	     "guest_format=%u swizzle=0x%03x image_format=%d view_format=%d image_layers=%u "
	     "descriptor_type=%u base_array=%u depth=%u descriptor_pitch=%u target_pitch=%u "
	     "addr=0x%016" PRIx64 " size=0x%016" PRIx64
	     " dwords=%08x,%08x,%08x,%08x,%08x,%08x,%08x,%08x\n",
	     resource_ok, encoding_ok, view_ok,
	     static_cast<uint32_t>(resource.resource_class),
	     static_cast<uint32_t>(resource.numeric_class), static_cast<uint32_t>(resource.dimension),
	     static_cast<uint32_t>(resource.mip_mode), resource.read, resource.written, resource.atomic,
	     resource.depth_compare, static_cast<uint32_t>(descriptor.Format()),
	     descriptor.DstSelXYZW(), static_cast<int>(image.info.pixel_format),
	     static_cast<int>(view_format), image.info.resources.layers,
	     static_cast<uint32_t>(descriptor.Type()), descriptor.BaseArray5(), descriptor.Depth(),
	     descriptor_pitch, image.info.pitch, descriptor.Base40(), size, descriptor.fields[0],
	     descriptor.fields[1], descriptor.fields[2], descriptor.fields[3], descriptor.fields[4],
	     descriptor.fields[5], descriptor.fields[6], descriptor.fields[7]);
}

static bool IsSupportedStorageTextureDescriptor(const ShaderRecompiler::IR::ImageResource& resource,
                                                const ShaderTextureResource& descriptor) {
	const auto tile              = descriptor.TileMode();
	const bool is_color_1d       = descriptor.Type() == Prospero::ImageType::kColor1D;
	const bool is_color_1d_array = descriptor.Type() == Prospero::ImageType::kColor1DArray;
	const bool valid_1d_slice =
	    (is_color_1d && descriptor.Depth() == 0 && descriptor.BaseArray5() == 0) ||
	    (is_color_1d_array && descriptor.BaseArray5() <= descriptor.Depth());
	const bool is_1d = resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim1D &&
	                   descriptor.Height5() == 0 && valid_1d_slice;
	const bool is_1d_array =
	    resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim1DArray &&
	    is_color_1d_array && descriptor.Height5() == 0 &&
	    descriptor.BaseArray5() <= descriptor.Depth();
	const bool is_color_2d       = descriptor.Type() == Prospero::ImageType::kColor2D;
	const bool is_color_2d_array = descriptor.Type() == Prospero::ImageType::kColor2DArray;
	const bool valid_2d_slice =
	    (is_color_2d && descriptor.Depth() == 0 && descriptor.BaseArray5() == 0) ||
	    (is_color_2d_array && descriptor.BaseArray5() <= descriptor.Depth());
	const bool is_2d =
	    resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim2D && valid_2d_slice;
	// Storage cube coordinates address individual faces, including partial cube views.
	const bool is_cube = resource.cube && descriptor.Type() == Prospero::ImageType::kCube &&
	                     descriptor.Width5() == descriptor.Height5() &&
	                     descriptor.BaseArray5() <= descriptor.Depth();
	const bool is_2d_array =
	    resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim2DArray &&
	    ((!resource.cube && is_color_2d_array && descriptor.BaseArray5() <= descriptor.Depth()) ||
	     is_cube);
	const bool is_3d = resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim3D &&
	                   descriptor.Type() == Prospero::ImageType::kColor3D &&
	                   descriptor.BaseArray5() == 0;
	const bool is_2d_msaa =
	    resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim2DMsaa &&
	    descriptor.Type() == Prospero::ImageType::kColor2DMsaa && descriptor.Depth() == 0 &&
	    descriptor.BaseArray5() == 0;
	TileTextureBlockLayout tile_layout {};
	bool                   supported_tile = false;
	switch (tile) {
		case Prospero::TileMode::kLinear: supported_tile = true; break;
		case Prospero::TileMode::kDepth:
			supported_tile =
			    !resource.read && !Prospero::IsFmaskTextureFormat(descriptor.Format()) &&
			    (is_2d || is_2d_array) &&
			    TileGetTextureBlockLayout(descriptor.Format(), tile, false, tile_layout);
			break;
		case Prospero::TileMode::kStandard256B:
			supported_tile =
			    (is_2d || is_2d_array) &&
			    TileGetTextureBlockLayout(descriptor.Format(), tile, false, tile_layout);
			break;
		case Prospero::TileMode::kStandard4KB:
		case Prospero::TileMode::kStandard64KB:
			supported_tile =
			    TileGetTextureBlockLayout(descriptor.Format(), tile, is_3d, tile_layout);
			break;
		case Prospero::TileMode::kRenderTarget:
			supported_tile =
			    TileGetTextureBlockLayout(descriptor.Format(), tile, false, tile_layout);
			break;
		default: break;
	}
	const auto swizzle = descriptor.DstSelXYZW();
	const bool supported_swizzle =
	    IsValidImageSwizzle(swizzle) &&
	    (swizzle == DstSel(4, 5, 6, 7) || !resource.read || resource.atomic);
	// A 4.8 fixed-point MIN_LOD at or below BASE_LEVEL clamps no level of the view.
	return (is_1d || is_1d_array || is_2d || is_2d_array || is_3d || is_2d_msaa) &&
	       supported_tile && descriptor.BaseLevel() <= descriptor.LastLevel() &&
	       descriptor.MinLod() <= descriptor.BaseLevel() * 256u && supported_swizzle &&
	       descriptor.BCSwizzle() == 0 && !descriptor.MsaaDepth();
}

void ValidateStorageTexture(const ShaderRecompiler::IR::ImageResource& resource,
                            const ShaderTextureResource& descriptor, uint64_t size) {
	const auto format        = descriptor.Format();
	const bool resource_ok   = IsSupportedStorageImageResource(resource);
	const bool descriptor_ok = IsSupportedStorageTextureDescriptor(resource, descriptor);
	const bool encoding_ok   = IsCanonicalTextureEncoding(descriptor, resource.r128);
	const bool uint_resource    = resource.numeric_class == Prospero::TextureNumericClass::Uint;
	const bool raw_sint_storage = uint_resource &&
	    ShaderRecompiler::IR::RawSignedStorageFormat(resource, format) != Prospero::BufferFormat::kInvalid;
	const auto numeric_class =
	    Prospero::SampledTextureNumericClass(Prospero::RemapTextureFormat(format));
	// Atomics act on texel bits through an R32_UINT or R64_UINT view of a float image.
	const bool raw_float_atomic = uint_resource && resource.atomic &&
	    format == (resource.atomic64 ? Prospero::BufferFormat::k32_32Float
	                                 : Prospero::BufferFormat::k32Float);
	const bool narrow_atomic = ShaderRecompiler::IR::AtomicImageBits(format) != 0u &&
	                           uint_resource && resource.atomic && !resource.atomic64;
	const bool format_ok =
	    raw_sint_storage || raw_float_atomic || narrow_atomic ||
	    (numeric_class != Prospero::TextureNumericClass::Unsupported &&
	     numeric_class != Prospero::TextureNumericClass::Sint &&
	     uint_resource == (numeric_class == Prospero::TextureNumericClass::Uint) &&
	     (!resource.atomic || format == (resource.atomic64 ? Prospero::BufferFormat::k32_32UInt
	                                                       : Prospero::BufferFormat::k32UInt)));
	if (resource_ok && descriptor_ok && encoding_ok && format_ok && size != 0) {
		return;
	}
	EXIT("unsupported storage texture: resource=%d descriptor=%d encoding=%d format=%d "
	     "class=%u numeric=%u dimension=%u mip_mode=%u atomic=%d compare=%d "
	     "base_level=%u last_level=%u max_mip=%u min_lod=%u base_array=%u bc=%u msaa=%d "
	     "depth_tile_bpe=%u swizzle_ok=%d "
	     "addr=0x%016" PRIx64 " size=0x%016" PRIx64
	     " extent=%ux%ux%u type=%u format=%u tile=%u swizzle=0x%03x read=%d written=%d "
	     "dwords=%08x,%08x,%08x,%08x,%08x,%08x,%08x,%08x\n",
	     resource_ok, descriptor_ok, encoding_ok, format_ok,
	     static_cast<uint32_t>(resource.resource_class),
	     static_cast<uint32_t>(resource.numeric_class), static_cast<uint32_t>(resource.dimension),
	     static_cast<uint32_t>(resource.mip_mode), resource.atomic, resource.depth_compare,
	     descriptor.BaseLevel(), descriptor.LastLevel(), descriptor.MaxMip(), descriptor.MinLod(),
	     descriptor.BaseArray5(), descriptor.BCSwizzle(), descriptor.MsaaDepth(),
	     Prospero::RenderTargetBytesPerElement(format),
	     IsValidImageSwizzle(descriptor.DstSelXYZW()), descriptor.Base40(), size,
	     static_cast<uint32_t>(descriptor.Width5()) + 1u,
	     static_cast<uint32_t>(descriptor.Height5()) + 1u,
	     static_cast<uint32_t>(descriptor.Depth()) + 1u, static_cast<uint32_t>(descriptor.Type()),
	     static_cast<uint32_t>(format), static_cast<uint32_t>(descriptor.TileMode()),
	     descriptor.DstSelXYZW(), resource.read, resource.written, descriptor.fields[0],
	     descriptor.fields[1], descriptor.fields[2], descriptor.fields[3], descriptor.fields[4],
	     descriptor.fields[5], descriptor.fields[6], descriptor.fields[7]);
}

// sRGB views decode before filtering; a sampler that skips degamma reads through a UNorm view.
static vk::Format SampledViewFormat(const GraphicContext& graphics, Prospero::BufferFormat format,
                                    vk::Format pixel_format, bool skip_degamma) {
	if (skip_degamma) return SrgbUnormViewFormat(pixel_format);
	switch (format) {
		case Prospero::BufferFormat::k8Srgb:
			return graphics.r8_srgb_views ? vk::Format::eR8Srgb : pixel_format;
		case Prospero::BufferFormat::k8_8Srgb:
			return graphics.r8g8_srgb_views ? vk::Format::eR8G8Srgb : pixel_format;
		default: return pixel_format;
	}
}

// Atomics and raw signed stores use unsigned integer views; sRGB images store through UNorm.
vk::Format StorageViewFormat(const ShaderRecompiler::IR::ImageResource& resource,
                             Prospero::BufferFormat format, vk::Format pixel_format) {
	if (resource.atomic64) return vk::Format::eR64Uint;
	// A narrow atomic image keeps its own view: the shader runs on its R32Uint shadow.
	if (resource.atomic && resource.atomic_bits == 0u) return vk::Format::eR32Uint;
	const auto raw_sint_format = ShaderRecompiler::IR::RawSignedStorageFormat(resource, format);
	if (raw_sint_format != Prospero::BufferFormat::kInvalid) return VulkanFormat(raw_sint_format);
	return SrgbUnormViewFormat(pixel_format);
}

static ImageViewInfo TextureViewInfo(const ShaderRecompiler::IR::ImageResource& resource,
                                     const ShaderTextureResource& descriptor, vk::Format format,
                                     const SurfaceFormatInfo& surface_format, bool storage,
                                     uint32_t view_levels, uint32_t image_layers) {
	ImageViewInfo view {};
	view.format      = format;
	view.aspect      = vk::ImageAspectFlagBits::eColor;
	view.base_level  = descriptor.BaseLevel();
	view.level_count = view_levels;
	if (descriptor.MinLod() > descriptor.LastLevel() * 256u) {
		EXIT("texture minimum LOD exceeds last mip level: min_lod=%u last_level=%u\n",
		     descriptor.MinLod(), descriptor.LastLevel());
	}
	const auto base_lod = view.base_level * 256u;
	if (descriptor.MinLod() > base_lod) {
		view.min_lod = descriptor.MinLod() - base_lod;
	}
	view.usage = storage ? vk::ImageUsageFlagBits::eStorage : vk::ImageUsageFlagBits::eSampled;
	view.mapping =
	    storage || resource.conversion_format != Prospero::BufferFormat::kInvalid
	        ? vk::ComponentMapping {}
	        : TextureGetComponentMapping(descriptor.DstSelXYZW(), surface_format.host_to_storage);
	switch (resource.dimension) {
		case ShaderRecompiler::Decoder::ImageDimension::Dim3D:
			view.type        = vk::ImageViewType::e3D;
			view.base_layer  = 0;
			view.layer_count = 1;
			break;
		case ShaderRecompiler::Decoder::ImageDimension::Dim1DArray:
		case ShaderRecompiler::Decoder::ImageDimension::Dim2DArray:
		case ShaderRecompiler::Decoder::ImageDimension::Dim2DMsaaArray:
			view.type       = vk::ImageViewType::e2DArray;
			view.base_layer = descriptor.BaseArray5();
			if (view.base_layer >= image_layers) {
				EXIT("texture array base layer is out of bounds\n");
			}
			view.layer_count = image_layers - view.base_layer;
			break;
		case ShaderRecompiler::Decoder::ImageDimension::Dim1D:
		case ShaderRecompiler::Decoder::ImageDimension::Dim2D:
		case ShaderRecompiler::Decoder::ImageDimension::Dim2DMsaa:
			view.type       = vk::ImageViewType::e2D;
			view.base_layer = descriptor.BaseArray5();
			if (view.base_layer >= image_layers) {
				EXIT("texture base layer is out of bounds\n");
			}
			view.layer_count = 1;
			break;
		default: EXIT("unsupported texture view dimension\n");
	}
	return view;
}

static bool ResolveTextureMipView(ImageInfo& info, uint32_t physical_levels, bool metadata,
                                  uint32_t view_levels, uint32_t& base_level) {
	if (!info.IsTiled()) {
		return false;
	}
	ImageInfo physical = info;
	// A view entirely past MAX_MIP addresses its own chain starting at its base mip (PPSA02110
	// compresses mip 1 through a T# that declares one level).
	if (base_level >= physical_levels) {
		const auto mip  = info.MipExtent(base_level);
		physical.extent = {mip.width, mip.height, info.IsVolume() ? mip.depth : 1u};
		physical_levels = view_levels;
	}
	physical.resources.levels = physical_levels;
	physical.UpdateSize();
	info.UpdateSize();
	const auto same_mip = [&](uint32_t target, uint32_t source) {
		return physical.mip_layout[target] == info.mip_layout[source] &&
		       physical.MipExtent(target) == info.MipExtent(source);
	};
	if (physical.first_tail_level == info.first_tail_level &&
	    physical.tiled_slice_stride == info.tiled_slice_stride &&
	    physical.data.size == info.data.size) {
		bool matches = true;
		for (uint32_t level = 0; level < physical_levels; ++level) {
			matches &= same_mip(level, level);
		}
		if (matches) {
			return true;
		}
	}
	if (metadata ||
	    (info.TransferLayers() > 1 && physical.tiled_slice_stride != info.tiled_slice_stride)) {
		return false;
	}
	// T# addresses the last mip. A view can select the same stored subresources
	// with different mip indices; inaccessible mips need no host representation.
	for (uint32_t base = 0; base + view_levels <= physical_levels; ++base) {
		bool matches = true;
		for (uint32_t i = 0; i < view_levels; ++i) {
			const auto source = base_level + i;
			const auto target = base + i;
			if (!same_mip(target, source) ||
			    (target >= physical.first_tail_level) != (source >= info.first_tail_level)) {
				matches = false;
				break;
			}
		}
		if (matches) {
			info       = std::move(physical);
			base_level = base;
			return true;
		}
	}
	return false;
}

TextureBinding RenderExecutor::ResolveTexture(const ShaderRecompiler::IR::ImageResource&   resource,
                                              const ShaderRecompiler::IR::DescriptorValue& value) {
	if (resource.atomic64 && !m_context.GetGraphics().shader_image_int64_atomics_enabled) {
		EXIT("64-bit image atomics require shaderImageInt64Atomics\n");
	}
	auto descriptor = DecodeNativeDescriptor<ShaderTextureResource>(value);
	const bool storage = resource.written;
	if (storage) {
		ValidateStorageImageResource(resource);
	}

	auto& texture_cache = m_context.GetTextureCache();
	if (descriptor.IsNull()) {
		return {.layout = vk::ImageLayout::eGeneral};
	}
	// Image heap resolves do not follow the draws that sample them and storage access is not
	// sampling: neither reports samples.
	if (m_lod_stats && descriptor.MipStatsCntEn() && !resource.heap && !storage) {
		auto&         counter = m_mip_stats[descriptor.MipStatsCntId()];
		const uint8_t base    = descriptor.BaseLevel();
		counter.finest_level  = std::min(counter.finest_level, base);
		if (descriptor.MinLod() > base << 8u) {
			counter.clamped = true;
		} else {
			counter.unclamped = true;
		}
	}

	const auto address         = descriptor.Base40();
	const auto width           = static_cast<uint32_t>(descriptor.Width5()) + 1u;
	const auto height          = static_cast<uint32_t>(descriptor.Height5()) + 1u;
	const auto base_level      = descriptor.BaseLevel();
	const auto last_level      = descriptor.LastLevel();
	const auto type            = TextureType(descriptor);
	const bool multisampled    = IsMultisampledTexture(type);
	const auto max_mip         = resource.r128 ? last_level : descriptor.MaxMip();
	const auto physical_levels = multisampled ? 1u : static_cast<uint32_t>(max_mip) + 1u;
	// IMAGE_STORE addresses BASE_LEVEL; only IMAGE_STORE_MIP selects other view mips.
	const bool single_storage_mip =
	    storage && resource.mip_mode != ShaderRecompiler::IR::ImageMipMode::Dynamic;
	auto view_levels = multisampled || single_storage_mip
	                       ? 1u
	                       : static_cast<uint32_t>(last_level - base_level) + 1u;
	auto levels =
	    multisampled ? 1u : std::max(physical_levels, base_level + view_levels);
	const auto tile       = descriptor.TileMode();
	const bool depth_tile = tile == Prospero::TileMode::kDepth;
	const bool msaa_tile  = depth_tile || tile == Prospero::TileMode::kRenderTarget;
	const bool msaa_array = type == Prospero::ImageType::kColor2DMsaaArray;
	if ((!multisampled && base_level > last_level) ||
	    (multisampled &&
	     (base_level != 0 || last_level == 0 || last_level > 3 || max_mip != last_level ||
	      !msaa_tile || (descriptor.MsaaDepth() && !depth_tile) ||
	      (!msaa_array && (descriptor.Depth() != 0 || descriptor.BaseArray5() != 0))))) {
		EXIT("unsupported texture mip view: base=%u last=%u levels=%u max=%u type=%u tile=%u "
		     "class=%u numeric=%u dimension=%u mip_mode=%u read=%d written=%d "
		     "dwords=%08x,%08x,%08x,%08x,%08x,%08x,%08x,%08x\n",
		     base_level, last_level, levels, descriptor.MaxMip(),
		     static_cast<uint32_t>(descriptor.Type()), static_cast<uint32_t>(tile),
		     static_cast<uint32_t>(resource.resource_class),
		     static_cast<uint32_t>(resource.numeric_class),
		     static_cast<uint32_t>(resource.dimension), static_cast<uint32_t>(resource.mip_mode),
		     resource.read, resource.written, descriptor.fields[0], descriptor.fields[1],
		     descriptor.fields[2], descriptor.fields[3], descriptor.fields[4], descriptor.fields[5],
		     descriptor.fields[6], descriptor.fields[7]);
	}
	const auto samples = multisampled ? 1u << last_level : 1u;
	const auto depth          = static_cast<uint32_t>(descriptor.Depth()) + 1u;
	const auto format         = ShaderRecompiler::IR::ReadsDepthBits(resource)
	                                ? Prospero::BufferFormat::k16UNorm
	                                : descriptor.Format();
	const auto surface_format = TextureGetSurfaceFormatInfo(format);
	const bool sampled_numeric_class =
	    storage || resource.numeric_class ==
	                   Prospero::SampledTextureNumericClass(Prospero::RemapTextureFormat(format));
	if (!storage && resource.resource_class == ShaderRecompiler::IR::ImageResourceClass::Sampled &&
	    !sampled_numeric_class) {
		EXIT("sampled image numeric class mismatch: numeric=%u format=%u addr=0x%016" PRIx64 "\n",
		     static_cast<uint32_t>(resource.numeric_class), static_cast<uint32_t>(format), address);
	}

	const bool    volume       = type == Prospero::ImageType::kColor3D;
	const bool    layered      = type == Prospero::ImageType::kColor1DArray ||
	                             type == Prospero::ImageType::kColor2DArray ||
	                             type == Prospero::ImageType::kColor2DMsaaArray;
	auto          image_layers = layered ? depth : 1u;
	// A cube holds six faces even when DEPTH, its last face slice, ends before them (Teardown's
	// sky cube has DEPTH 0).
	if (descriptor.Type() == Prospero::ImageType::kCube) {
		image_layers = std::max(image_layers, 6u);
	}
	auto          view_base    = static_cast<uint32_t>(base_level);
	auto pixel_format = surface_format.vk_format;
	if (resource.depth_compare) {
		if (const auto* depth_format = FindGuestDepthFormatPolicy(format);
		    depth_format && depth_format->depth_attachment_format != vk::Format::eUndefined) {
			pixel_format = depth_format->depth_attachment_format;
		}
	}
	const auto view_format =
	    storage ? StorageViewFormat(resource, format, pixel_format) : pixel_format;
	const auto              block_bytes = Prospero::BlockCompressedBytesPerBlock(format);
	TextureCache::ImageDesc desc {};
	desc.info.data         = {address, 0};
	desc.info.pixel_format = pixel_format;
	desc.info.guest_format = format;
	desc.info.type         = TextureBaseType(type);
	desc.info.extent       = {width, height, volume ? depth : 1u};
	desc.info.resources    = {levels, image_layers};
	desc.info.bytes_per_block =
	    block_bytes != 0 ? block_bytes : Prospero::NumBytesPerElement(format);
	desc.info.samples   = samples;
	desc.info.tile_mode = tile;
	if (!resource.r128 && descriptor.MetaCompress() && tile != Prospero::TileMode::kDepth) {
		desc.info.metadata.kind = ImageMetadataKind::Dcc;
	}
	if (levels > physical_levels) {
		if (!ResolveTextureMipView(desc.info, physical_levels,
		                           !resource.r128 && descriptor.MetaCompress(), view_levels,
		                           view_base)) {
			// The layout stores no mip past MAX_MIP here, so a view starting in the chain ends at
			// MAX_MIP; dynamic-mip shaders still count mips up to LAST_LEVEL.
			if (base_level >= physical_levels ||
			    resource.mip_mode == ShaderRecompiler::IR::ImageMipMode::Dynamic) {
				EXIT("unsupported texture mip view changes physical layout: base=%u last=%u "
				     "max=%u extent=%ux%ux%u tile=%u\n",
				     base_level, last_level, max_mip, width, height, depth,
				     static_cast<uint32_t>(tile));
			}
			view_levels                = physical_levels - base_level;
			desc.info.resources.levels = physical_levels;
			desc.info.data.size        = 0;
			desc.info.UpdateSize();
		}
	} else {
		desc.info.UpdateSize();
	}
	// Image heaps keep the descriptors of unmapped textures, which PS5 never samples, whatever
	// their layout.
	if (resource.heap && !m_context.IsMapped(address, desc.info.data.size)) {
		return {.layout = vk::ImageLayout::eGeneral};
	}
	const auto alignment = desc.info.DataAlignment();
	EXIT_NOT_IMPLEMENTED(desc.info.data.size == 0 || alignment == 0 ||
	                     (address & (static_cast<uint64_t>(alignment) - 1u)) != 0);
	if (storage) {
		ValidateStorageTexture(resource, descriptor, desc.info.data.size);
	}
	if (!resource.r128 && descriptor.MetaCompress() && tile != Prospero::TileMode::kDepth) {
		TileSizeAlign metadata_size {};
		(void)TileGetDccSize(width, height, volume ? depth : image_layers,
		                     desc.info.bytes_per_block, physical_levels, tile, metadata_size,
		                     std::countr_zero(samples));
		desc.info.metadata.range         = {descriptor.MetaAddr() << 8u, metadata_size.size};
		desc.info.metadata.dcc_alpha_msb = descriptor.DccAlphaPos();
	}
	desc.view_info = TextureViewInfo(resource, descriptor, view_format, surface_format, storage,
	                                 view_levels, desc.info.resources.layers);
	desc.view_info.base_level = view_base;
	desc.type = storage ? TextureCache::BindingType::Storage : TextureCache::BindingType::Texture;
	desc.heap = resource.heap;

	auto id = texture_cache.FindImage(desc);
	if (!id) {
		// Another extent at the address holds it; the heap retries once an image is created.
		return {.desc = std::move(desc), .layout = vk::ImageLayout::eGeneral};
	}
	auto*      image               = &texture_cache.GetImage(id);
	const bool stencil_association = static_cast<bool>(image->depth_id);
	if (stencil_association) {
		id    = image->depth_id;
		image = &texture_cache.GetImage(id);
	} else if (image->info.IsDepth()) {
		if (storage) {
			EXIT("depth target cannot be bound as a storage image\n");
		}
		ValidateSampledDepthBinding(resource, descriptor, *image, pixel_format,
		                            desc.info.data.size);
	} else if (storage) {
		ValidateStorageColorView(image->info.pixel_format, view_format, descriptor.DstSelXYZW());
	} else {
		// Set after FindImage, whose metadata clears need the attachment-capable format.
		desc.view_info.format = SampledViewFormat(m_context.GetGraphics(), format, pixel_format,
		                                          resource.skip_degamma);
		(void)SelectSampledColorView(image->info.pixel_format, desc.view_info.format,
		                             descriptor.DstSelXYZW());
	}
	return {id, nullptr, std::move(desc)};
}

static vk::Sampler NativeSampler(RenderContext&                       context,
                                 const ShaderRecompiler::IR::CompiledShaderInfo& program,
                                 uint32_t index,
                                 const ShaderRecompiler::IR::DescriptorValue& value) {
	auto        descriptor = DecodeNativeDescriptor<ShaderSamplerResource>(value);
	const auto& sampler = program.info.samplers[index];
	if (!sampler.depth_compare) {
		descriptor.fields[0] &= ~(0x7u << 12u);
	}
	if (sampler.force_point_filtering) {
		descriptor.SetPointFiltering();
	}
	return context.GetSamplerCache().GetSampler(descriptor, sampler.integer_border);
}

static vk::DescriptorBufferInfo NativeUpload(RenderContext&            context,
                                             std::span<const uint32_t> data) {
	EXIT_IF(data.empty());
	auto&      buffer = context.GetBufferCache().GetUtilityBuffer(MemoryUsage::Stream);
	const auto offset = buffer.Copy(data.data(), data.size_bytes(), 256);
	return {buffer.Handle(), offset, data.size_bytes()};
}

void RenderExecutor::BindImage(ImageId id, bool storage) {
	if (!id) {
		return;
	}
	auto& image = m_context.GetTextureCache().GetImage(id);
	if (image.binding.is_bound) {
		image.binding.force_general |= image.binding.shader_write != storage;
	}
	image.binding.is_bound = true;
	image.binding.shader_write |= storage;
	m_bound_images.push_back(id);
}

void RenderExecutor::BindRenderTarget(ImageId id) {
	auto& image             = m_context.GetTextureCache().GetImage(id);
	image.binding.is_target = true;
	m_bound_images.push_back(id);
}

void RenderExecutor::ResetBindings() {
	m_context.GetTextureCache().CommitAtomicShadows();
	for (const auto id: m_bound_images) {
		m_context.GetTextureCache().m_slot_images[id].binding = {};
	}
	m_bound_images.clear();
}

void RenderExecutor::PrepareBindings(const ShaderStageRuntime& runtime,
                                     PreparedBindings& prepared) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(!runtime);
	const auto& program  = runtime.module->info;
	const auto& snapshot = *runtime.resources;
	prepared.runtime = &runtime;
	prepared.gds = {nullptr, 0, VK_WHOLE_SIZE};
	prepared.kept_memo = nullptr;
	prepared.kept      = nullptr;
	prepared.flattened_srt = {};
	prepared.shader_data_buffer = {};
	prepared.shared_memory = {};
	prepared.images.resize(program.info.images.size());
	prepared.image_sources.resize(program.info.images.size());
	prepared.samplers.clear();
	prepared.shader_data.clear();
	auto& resolve_cache = m_context.GetResolveCache();
	for (uint32_t i = 0; i < program.info.images.size(); i++) {
		auto& image = prepared.images[i];
		if (program.info.images[i].heap) {
			image = {};
			continue;
		}
		auto& source = prepared.image_sources[i];
		// ResolveTexture counts mip stats.
		if (m_lod_stats || source.module != runtime.module->id ||
		    source.value != snapshot.images[i] ||
		    !resolve_cache.Reuse(image.image_id, image.desc.stamp)) {
			source       = {snapshot.images[i], runtime.module->id};
			auto binding = ResolveTexture(program.info.images[i], snapshot.images[i]);
			binding.mip_views.swap(image.mip_views);
			binding.mip_views.clear();
			image = std::move(binding);
		}
		BindImage(image.image_id, image.desc.type == TextureCache::BindingType::Storage);
	}
	prepared.samplers.reserve(program.info.samplers.size());
	for (uint32_t i = 0; i < program.info.samplers.size(); i++) {
		prepared.samplers.push_back(NativeSampler(
		    m_context, program, i, snapshot.samplers[program.info.samplers[i].snapshot_index]));
	}
	prepared.shader_data.reserve(program.bindings.ShaderDataDwords());
	for (const auto reg: program.info.user_data_registers) {
		prepared.shader_data.push_back(snapshot.user_data[reg - program.user_data_base]);
	}
	prepared.shader_data.resize(program.bindings.ShaderDataDwords());
	if (program.bindings.descriptor_counts[static_cast<size_t>(BindingKind::Gds)] != 0) {
		prepared.gds.buffer = m_context.GetBufferCache().GetGdsBuffer()->Handle();
	}
}

// Once per guest address (at most MaxLogged of them), so the null fallback below stays visible
// without flooding the log on every draw.
static void LogUnmappedBufferDescriptor(uint64_t shader_hash, uint32_t resource, uint64_t address,
                                        uint64_t size, bool written) {
	constexpr size_t                    MaxLogged = 64;
	static std::mutex                   mutex;
	static std::unordered_set<uint64_t> logged;
	{
		std::scoped_lock lock {mutex};
		if (logged.size() >= MaxLogged || !logged.insert(address).second) return;
	}
	Log::WriteToConsoleAndLog(fmt::format(
	    "GPU: buffer descriptor {} of shader 0x{:016x} points at unmapped memory 0x{:x} (size 0x{:x}, "
	    "{}); bound as a null buffer\n",
	    resource, shader_hash, address, size, written ? "written" : "read-only"));
}

// The guest range of a buffer resource; address 0 when it binds as a null buffer.
static PreparedBindings::BufferSource ResolveBufferSource(RenderContext&                     context,
                                                          std::span<PreparedBindings* const> stages,
                                                          const ShaderRecompiler::IR::CompiledShaderInfo& program,
                                                          const ShaderRecompiler::IR::ResourceSnapshot& snapshot,
                                                          uint32_t resource) {
	const auto& metadata = program.info.buffers[resource];
	const auto descriptor = DecodeNativeDescriptor<ShaderBufferResource>(snapshot.buffers[resource]);
	const auto address = descriptor.Base48();
	auto size = descriptor.GetSize();
	if (size != 0 && descriptor.Stride() == 0 && descriptor.OutOfBounds() == 2 &&
	    !metadata.scalar) {
		// OOB_SELECT=2 only tests NumRecords != 0; a zero-stride fetch
		// still needs its full payload when NumRecords is smaller than it.
		size = std::max(size, uint64_t {metadata.max_byte_extent});
	}
	if (address == 0 || size == 0) {
		return {};
	}
	if (descriptor.NumRecords() == UINT32_MAX) {
		if (program.info.buffers[resource].written) {
			// Sentinel write ranges end before tables captured by any bound stage.
			for (const auto* reader: stages) {
				for (const auto [read_address, read_size]: reader->runtime->resources->specialization_reads) {
					if (read_size == 0) continue;
					if (read_address > address) {
						size = std::min(size, read_address - address);
					} else if (address - read_address < read_size) {
						EXIT("scalar resource reads overlap a shader buffer write\n");
					}
				}
			}
		}
		//  PPSA15246
		const auto& graphics = context.GetGraphics();
		const auto  limit =
		    uint64_t {graphics.GetPhysicalDeviceProperties().limits.maxStorageBufferRange} -
		    (graphics.StorageMinAlignment() - 1);
		size = Libs::LibKernel::Memory::TryClampRangeSize(
		    address, std::min({size, uint64_t {256} * 1024 * 1024, limit}));
	} else if (size >= (uint64_t {1} << 30u)) {
		//  PPSA18026
		// Finite descriptors can span sparse PRT holes; oversized pool windows are mapped
		// in pieces, so they end at their last committed range.
		size = Libs::LibKernel::Memory::TryClampRangeSize(address, size, true);
	}
	// A run ended on a range that no guest mapping can hold; it binds null like an unmapped one.
	if (size == 0 || !GuestRange {address, size}.Valid()) {
		// The guest can leave a descriptor it does not use pointing at unmapped memory;
		// hardware faults only on access, so it binds as a null descriptor. Logged once per
		// address, so a real address bug still leaves a trace.
		LogUnmappedBufferDescriptor(program.shader_hash, resource, address, descriptor.GetSize(),
		                            metadata.written);
		return {};
	}
	return {address, size, {}};
}

// What the last bind of a big table gave, per module (KYTY_BIND_MEMO, on by default). While the
// table's candidates stay the same (ResourceSnapshot::tail_generation), a call binds only the normal
// buffers and the groups of candidates whose memory changed since: a group's change counters
// (BufferCache::EpochAt) go up when the CPU writes it, its GPU data is read back, its metadata is
// checked, an image is registered in it, or a buffer over it is made or removed. ObtainBuffer is
// skipped for the others: it would find them uploaded, GPU-modified and in the same buffer.
// All candidates must be written with the same flags (one table), as the known ones are.
// KYTY_BIND_MEMO_CHECK=1: each skipped group is compared with the cache's state.
// A set and buffers that one call of a big table used. A later call takes them when the GPU is done
// and writes only what is new: the table's descriptors and words are there. KYTY_SET_RING: how many in
// all (default 320; 0: off). They live until the process ends.
struct KeptBinds {
	vk::DescriptorPool      pool   = nullptr;
	vk::DescriptorSet       set    = nullptr;
	vk::DescriptorSetLayout layout = nullptr;
	uint64_t                tick   = 0;
	uint64_t                set_version  = 0; // BigBindMemo::version whose candidates the set has.
	uint64_t                data_version = 0; // ... and the shader data buffer.
	uint64_t                srt_generation = 0;
	uint32_t                srt_offset     = 0;
	uint32_t                srt_words      = 0;
	Buffer*                 srt            = nullptr;
	Buffer*                 data           = nullptr;
	std::vector<vk::DescriptorBufferInfo> shadow; // KYTY_BIND_MEMO_CHECK.
};

struct BigBindMemo {
	struct Entry {
		uint64_t address;
		uint64_t end;
		uint32_t resource;
		uint32_t index; // In the buffer descriptor array.
		uint32_t id;
	};
	struct Group {
		uint64_t   address;
		uint64_t   end;
		uint32_t   first; // Entries.
		uint32_t   last;
		uint32_t   id;
		vk::Buffer handle;
		uint64_t   base; // The buffer's guest address.
		bool       image; // An image starts at one of the candidates.
	};
	struct Page {
		const std::atomic_uint32_t* epoch;
		uint64_t                    address;
		uint32_t                    seen;
	};
	// Candidates whose size depends on the memory map or on the call: resolved on each call.
	struct Special {
		uint32_t resource;
		uint64_t address;
		uint64_t size;
	};
	uint64_t                              generation = 0; // 0: not valid.
	uint32_t                              first      = 0; // First candidate.
	uint32_t                              size_dword = 0; // Of memory: the sizes.
	bool                                  written    = false;
	bool                                  texel      = false;
	std::vector<Entry>                    entries; // Ascending by address; groups are disjoint.
	std::vector<Group>                    groups;
	BufferCache::WrittenRanges            ranges; // The groups, joined.
	std::vector<Page>                     pages; // Ascending.
	std::vector<uint32_t>                 ids;
	uint64_t                              touched = UINT64_MAX; // Frame of the last touch of ids.
	std::vector<uint32_t>                 first_of;             // By 64 KB from pages.front(): the first of pages at or behind it.
	std::vector<uint32_t>                 image_groups;
	std::vector<Special>                  specials;
	std::vector<uint32_t>                 normals; // Resources before the candidates, written ones first.
	std::vector<vk::DescriptorBufferInfo> buffers;
	std::vector<uint32_t>                 memory; // shader_data from memory_offset_dword, normals zero.
	// From here on the journal has the changes of the counters in pages.
	uint64_t                              journal    = 0;
	uint64_t                              version    = 0; // Of buffers and memory; unique in the process.
	std::vector<KeptBinds*>               kept;
	size_t                                kept_next  = 0;
	// KYTY_TABLE_PATCH: the candidates' descriptors and the table's SRT words of `generation`.
	std::vector<ShaderRecompiler::IR::DescriptorValue> values;
	std::vector<uint32_t>                              words;
	// The candidates that differ from the call's (FindBuffers), for PatchBindMemo.
	uint64_t              pending_generation = 0;
	std::vector<uint32_t> pending;
	// What each patch since the last build changed; each starts where the one before ends.
	struct Patch {
		uint64_t              from_version    = 0;
		uint64_t              from_generation = 0;
		std::vector<uint32_t> indices; // Of buffers.
		std::vector<uint32_t> words;
	};
	static constexpr size_t MaxPatches = 16;
	std::deque<Patch>       history;
	// The first patch after that version or generation, or the end when it is not known.
	[[nodiscard]] auto SinceVersion(uint64_t from) const {
		return std::ranges::find(history, from, &Patch::from_version);
	}
	[[nodiscard]] auto SinceGeneration(uint64_t from) const {
		return std::ranges::find(history, from, &Patch::from_generation);
	}
};

namespace {

struct BindMemoStats {
	uint64_t hits = 0, builds = 0, moved = 0, specials = 0, refused = 0;
	uint64_t repairs = 0, repair_groups = 0, repair_indices = 0, repair_made = 0;
	int64_t  repair_ns = 0;
	uint64_t groups = 0, dirty_groups = 0, pages = 0, changed_pages = 0, image_groups = 0;
	uint64_t checked = 0, check_differences = 0;
	uint64_t ring_hits = 0, ring_full = 0, ring_busy = 0, ring_sets = 0, ring_data = 0, ring_srt = 0;
	uint64_t journal_reads = 0, journal_late = 0;
	int64_t  set_ns = 0, data_ns = 0, build_ns = 0;
	uint64_t patches = 0, patch_changed = 0, patch_indices = 0, patch_groups = 0, patch_failed = 0, patch_many = 0,
	         patch_other = 0, patch_sets = 0, patch_data = 0, patch_srt = 0, patch_checked = 0;
	int64_t  patch_ns = 0;
};
constexpr size_t MaxPatchEntries = 4096;

bool BindPatchEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_TABLE_PATCH");
		const bool  on    = value == nullptr || *value != '0';
		Log::WriteToConsoleAndLog(fmt::format("Bind patch: {} (KYTY_TABLE_PATCH)\n", on ? "on" : "off"));
		return on;
	}();
	return enabled;
}
uint64_t g_bind_memo_version = 0;
size_t   g_kept_count        = 0;
BindMemoStats                             g_bind_memo_stats; // GPU thread.
std::unordered_map<uint64_t, BigBindMemo> g_bind_memos;      // By module id.

bool BindMemoEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_BIND_MEMO");
		const bool  on    = value == nullptr || *value != '0';
		Log::WriteToConsoleAndLog(fmt::format("Bind memo: {} (KYTY_BIND_MEMO)\n", on ? "on" : "off"));
		return on;
	}();
	return enabled;
}

bool BindMemoCheck() {
	static const bool check = [] {
		const char* value = std::getenv("KYTY_BIND_MEMO_CHECK");
		return value != nullptr && *value == '1';
	}();
	return check;
}

void BindMemoDifference(const char* what, uint64_t address, uint64_t size) {
	if (++g_bind_memo_stats.check_differences > 16u) return;
	Log::WriteToConsoleAndLog(fmt::format("Bind memo: a kept group differs from the cache: {} (0x{:x}, size 0x{:x})\n",
	                                      what, address, size));
}

constexpr uint64_t BindEpochBytes = 64ull * 1024ull; // RegionManager::EPOCH_BYTES

} // namespace

std::string BindMemoReport() {
	const auto& s    = g_bind_memo_stats;
	auto        text = fmt::format(
        "hits {}, builds {} (buffer moved {}, special {}), refused {} | on hits: groups {}, rebound {}, pages {}, "
        "changed {}, image groups {} | checked {}, differences {}",
        s.hits, s.builds, s.moved, s.specials, s.refused, s.groups, s.dirty_groups, s.pages, s.changed_pages,
        s.image_groups, s.checked, s.check_differences);
	text += fmt::format(" | RING kept {}, used {}, busy {}, full {}; wrote whole sets {} ({:.0f} ms), data {} ({:.0f} ms), SRT {} | builds {:.0f} ms | journal entries {}, late {}",
	                    g_kept_count, s.ring_hits, s.ring_busy, s.ring_full, s.ring_sets, s.set_ns / 1e6, s.ring_data, s.data_ns / 1e6,
	                    s.ring_srt, s.build_ns / 1e6, s.journal_reads, s.journal_late);
	text += fmt::format(" | REPAIR {} ({:.0f} ms), groups {}, indices {}, found {}", s.repairs, s.repair_ns / 1e6, s.repair_groups,
	                    s.repair_indices, s.repair_made);
	text += fmt::format(" | PATCH {} ({:.0f} ms), changed {}, indices {}, groups {}; failed {}, too many {}, another shape {}; patched sets {}, data {}, SRT {}; checked {}",
	                    s.patches, s.patch_ns / 1e6, s.patch_changed, s.patch_indices, s.patch_groups, s.patch_failed, s.patch_many,
	                    s.patch_other, s.patch_sets, s.patch_data, s.patch_srt, s.patch_checked);
	const auto differences              = s.check_differences;
	g_bind_memo_stats                   = {};
	g_bind_memo_stats.check_differences = differences;
	return text;
}

// The memo of a module and its call's table, or nullptr when the call does not have the one table
// shape it serves. The memo can be of another generation (then it is built again).
static BigBindMemo* FindBindMemo(const ShaderStageRuntime& runtime) {
	const auto& program  = runtime.module->info;
	const auto& snapshot = *runtime.resources;
	if (snapshot.tail_generation == 0 || program.stage != ShaderType::Compute || !BindMemoEnabled()) {
		return nullptr;
	}
	const auto first = snapshot.tail_first;
	if (program.info.buffers.size() != snapshot.buffers.size() || first >= program.info.buffers.size()) {
		return nullptr;
	}
	return &g_bind_memos[runtime.module->id];
}

// ObtainBuffer for one group, its descriptors, and the images that start in it.
static void BindGroup(RenderContext& context, BigBindMemo& memo, BigBindMemo::Group& group) {
	const auto& graphics  = context.GetGraphics();
	const auto  alignment = graphics.StorageMinAlignment();
	context.GetBufferCache().m_table_bind = true;
	auto [buffer, offset] = context.GetBufferCache().ObtainBuffer(group.address, group.end - group.address, true,
	                                                              memo.texel, BufferId {group.id});
	context.GetBufferCache().m_table_bind = false;
	EXIT_IF(buffer->Handle() != group.handle);
	(void)offset;
	(void)alignment;
	thread_local std::vector<uint64_t> starts;
	starts.clear();
	for (uint32_t i = group.first; i < group.last; ++i) starts.push_back(memo.entries[i].address);
	group.image = context.GetTextureCache().InvalidateMemoryFromGPU(group.address, group.end - group.address, starts);
}

static void CollectImageGroups(BigBindMemo& memo) {
	memo.image_groups.clear();
	for (uint32_t i = 0; i < memo.groups.size(); ++i) {
		if (memo.groups[i].image) memo.image_groups.push_back(i);
	}
}

// Builds the memo from the call's resolved sources and binds all candidates. Returns false when
// the table does not qualify; the caller then binds the call the old way.
static bool BuildBindMemo(RenderContext& context, PreparedBindings& prepared, BigBindMemo& memo) {
	const auto& program  = prepared.runtime->module->info;
	const auto& snapshot = *prepared.runtime->resources;
	const auto& layout   = program.bindings;
	const auto& infos    = program.info.buffers;
	auto&       cache    = context.GetBufferCache();
	const auto  first    = snapshot.tail_first;
	const bool  sync_raw = Config::SyncRawImageBuffersEnabled();
	memo.generation      = 0;
	memo.first           = first;
	memo.entries.clear();
	memo.groups.clear();
	memo.pages.clear();
	memo.first_of.clear();
	memo.touched = UINT64_MAX;
	memo.ids.clear();
	memo.specials.clear();
	memo.normals.clear();
	const auto& head = infos[first];
	memo.written     = head.written;
	memo.texel       = head.formatted || (head.read && sync_raw);
	if (!memo.written) return false;
	const auto max_range = context.GetGraphics().GetPhysicalDeviceProperties().limits.maxStorageBufferRange;
	const auto alignment = context.GetGraphics().StorageMinAlignment();
	// FindBuffer can join buffers and make ids found before stale: find until all of them hold.
	for (int pass = 0;; ++pass) {
		bool stale = false;
		for (uint32_t resource = 0; resource < infos.size(); ++resource) {
			const auto index = infos[resource].descriptor_index;
			if (index == UINT32_MAX) continue;
			auto& source = prepared.buffer_sources[index];
			if (source.address == 0 || source.size == 0) continue;
			if (!static_cast<bool>(source.id) || cache.OwnerOf(source.address) != source.id ||
			    !cache.GetBuffer(source.id).IsInBounds(source.address, source.size)) {
				source.id = cache.FindBuffer(source.address, source.size);
				stale     = true;
			}
		}
		if (!stale) break;
		if (pass == 8) return false;
	}
	for (uint32_t resource = 0; resource < first; ++resource) {
		if (infos[resource].descriptor_index != UINT32_MAX) memo.normals.push_back(resource);
	}
	std::ranges::stable_partition(memo.normals, [&](uint32_t resource) { return infos[resource].written; });
	memo.buffers.assign(prepared.buffers.size(), vk::DescriptorBufferInfo {nullptr, 0, vk::WholeSize});
	memo.memory.assign(prepared.shader_data.size() - layout.memory_offset_dword, 0u);
	const auto size_dword = layout.MemorySizeDword() - layout.memory_offset_dword;
	memo.size_dword       = size_dword;
	for (uint32_t resource = first; resource < infos.size(); ++resource) {
		const auto& meta  = infos[resource];
		const auto  index = meta.descriptor_index;
		if (index == UINT32_MAX) continue;
		if (meta.written != memo.written || (meta.formatted || (meta.read && sync_raw)) != memo.texel) return false;
		const auto& source = prepared.buffer_sources[index];
		ShaderBufferResource descriptor = DecodeNativeDescriptor<ShaderBufferResource>(snapshot.buffers[resource]);
		if (descriptor.Base48() != 0 && (descriptor.NumRecords() == UINT32_MAX ||
		                                 descriptor.GetSize() >= (uint64_t {1} << 30u))) {
			memo.specials.push_back({resource, source.address, source.size});
			if (memo.specials.size() > 256u) return false;
		}
		if (source.address == 0 || source.size == 0) continue;
		if (source.size > max_range) EXIT("storage buffer range is unsupported\n");
		memo.entries.push_back({source.address, source.address + source.size, resource, index, source.id.index});
	}
	if (memo.entries.empty()) return false;
	std::ranges::sort(memo.entries, [](const auto& a, const auto& b) {
		return a.address != b.address ? a.address < b.address : a.resource < b.resource;
	});
	for (uint32_t i = 0; i < memo.entries.size();) {
		const auto& start = memo.entries[i];
		auto        end   = start.end;
		uint32_t    last  = i + 1;
		while (last < memo.entries.size() && memo.entries[last].id == start.id && memo.entries[last].address <= end) {
			end = std::max(end, memo.entries[last].end);
			++last;
		}
		const auto& buffer = cache.GetBuffer(BufferId {start.id});
		memo.groups.push_back({start.address, end, i, last, start.id, buffer.Handle(), buffer.CpuAddress(), false});
		i = last;
	}
	// The counters are read before the bind, so a change after it is seen by the next call.
	memo.journal       = g_epoch_journal.Head();
	uint64_t next_page = 0;
	for (const auto& group: memo.groups) {
		const auto begin = std::max(next_page, Common::AlignDown(group.address, BindEpochBytes));
		for (auto address = begin; address < group.end; address += BindEpochBytes) {
			const auto* epoch = cache.EpochAt(address);
			memo.pages.push_back({epoch, address, epoch->load(std::memory_order_acquire)});
			next_page = address + BindEpochBytes;
		}
		memo.ids.push_back(group.id);
	}
	memo.version = ++g_bind_memo_version;
	std::ranges::sort(memo.ids);
	memo.ids.erase(std::unique(memo.ids.begin(), memo.ids.end()), memo.ids.end());
	for (auto& group: memo.groups) {
		BindGroup(context, memo, group);
		for (uint32_t i = group.first; i < group.last; ++i) {
			const auto& entry          = memo.entries[i];
			const auto  at             = entry.address - group.base;
			const auto  aligned_offset = Common::AlignDown(at, alignment);
			const auto  adjustment     = at - aligned_offset;
			const auto  size           = entry.end - entry.address;
			if (adjustment >= 256 || size > max_range - adjustment) {
				EXIT("storage buffer offset adjustment is unsupported\n");
			}
			memo.buffers[entry.index] = {group.handle, aligned_offset, size + adjustment};
			memo.memory[entry.index / 4u] |= static_cast<uint32_t>(adjustment) << ((entry.index % 4u) * 8u);
			memo.memory[size_dword + entry.index] = static_cast<uint32_t>(size + adjustment);
		}
	}
	CollectImageGroups(memo);
	auto ranges = std::make_shared<std::vector<std::pair<uint64_t, uint64_t>>>();
	for (const auto& group: memo.groups) {
		if (!ranges->empty() && ranges->back().second >= group.address) {
			ranges->back().second = std::max(ranges->back().second, group.end);
		} else {
			ranges->emplace_back(group.address, group.end);
		}
	}
	memo.ranges     = std::move(ranges);
	memo.generation = snapshot.tail_generation;
	memo.history.clear();
	memo.values.clear();
	memo.words.clear();
	if (BindPatchEnabled() && size_t {snapshot.tail_offset} + snapshot.tail_words <= snapshot.flattened_srt.size()) {
		memo.values.assign(snapshot.buffers.begin() + first, snapshot.buffers.end());
		const auto words = snapshot.flattened_srt.begin() + snapshot.tail_offset;
		memo.words.assign(words, words + snapshot.tail_words);
	}
	return true;
}

// What the memo must hold for the call, from new: KYTY_BIND_MEMO_CHECK after a patch.
static void CheckPatchedMemo(RenderContext& context, PreparedBindings& prepared, const BigBindMemo& memo) {
	const auto& program    = prepared.runtime->module->info;
	const auto& snapshot   = *prepared.runtime->resources;
	const auto& infos      = program.info.buffers;
	auto&       cache      = context.GetBufferCache();
	const auto  alignment  = context.GetGraphics().StorageMinAlignment();
	const auto  size_dword = program.bindings.MemorySizeDword() - program.bindings.memory_offset_dword;
	auto* const stage      = &prepared;
	size_t      bound      = 0;
	++g_bind_memo_stats.patch_checked;
	for (uint32_t resource = memo.first; resource < infos.size(); ++resource) {
		const auto index = infos[resource].descriptor_index;
		if (index == UINT32_MAX) continue;
		const auto source = ResolveBufferSource(context, std::span {&stage, 1u}, program, snapshot, resource);
		vk::DescriptorBufferInfo want {nullptr, 0, vk::WholeSize};
		uint32_t                 offset = 0, size = 0;
		if (source.address != 0 && source.size != 0) {
			const auto id = cache.OwnerOf(source.address);
			if (!static_cast<bool>(id)) {
				BindMemoDifference("patched owner", source.address, source.size);
				continue;
			}
			const auto& buffer  = cache.GetBuffer(id);
			const auto  at      = source.address - buffer.CpuAddress();
			const auto  aligned = Common::AlignDown(at, alignment);
			offset              = static_cast<uint32_t>(at - aligned);
			size                = static_cast<uint32_t>(source.size + offset);
			want                = {buffer.Handle(), aligned, source.size + offset};
			++bound;
		}
		if (memo.buffers[index] != want) BindMemoDifference("patched buffer", source.address, source.size);
		if (((memo.memory[index / 4u] >> ((index % 4u) * 8u)) & 0xffu) != offset || memo.memory[size_dword + index] != size) {
			BindMemoDifference("patched memory", source.address, source.size);
		}
	}
	if (bound != memo.entries.size()) BindMemoDifference("patched entries", 0, bound);
	uint32_t next = 0;
	for (const auto& group: memo.groups) {
		bool good = group.first == next && group.last > group.first && group.address == memo.entries[group.first].address;
		for (uint32_t i = group.first; good && i < group.last; ++i) {
			const auto& entry = memo.entries[i];
			good              = entry.id == group.id && entry.address >= group.address && entry.end <= group.end;
			for (auto address = Common::AlignDown(entry.address, BindEpochBytes); good && address < entry.end; address += BindEpochBytes) {
				const auto page = std::ranges::lower_bound(memo.pages, address, {}, &BigBindMemo::Page::address);
				good            = page != memo.pages.end() && page->address == address;
			}
		}
		if (!good) BindMemoDifference("patched group", group.address, group.end - group.address);
		next = group.last;
	}
	if (next != memo.entries.size()) BindMemoDifference("patched groups", 0, next);
}

// Brings the memo to the call's candidates when few of them differ (memo.pending, resolved in
// buffer_sources). `forced` gets the groups that must bind. Nothing is bound here. Returns false when
// the memo must be built again.
static bool PatchBindMemo(RenderContext& context, PreparedBindings& prepared, BigBindMemo& memo,
                          std::vector<uint32_t>& forced) {
	const auto& program    = prepared.runtime->module->info;
	const auto& snapshot   = *prepared.runtime->resources;
	const auto& infos      = program.info.buffers;
	auto&       cache      = context.GetBufferCache();
	const auto  alignment  = context.GetGraphics().StorageMinAlignment();
	const auto  max_range  = context.GetGraphics().GetPhysicalDeviceProperties().limits.maxStorageBufferRange;
	const auto  size_dword = program.bindings.MemorySizeDword() - program.bindings.memory_offset_dword;
	BigBindMemo::Patch patch {.from_version = memo.version, .from_generation = memo.generation, .indices = {}, .words = {}};
	memo.generation = 0;
	forced.clear();
	thread_local std::vector<uint8_t> changed; // By resource.
	changed.assign(infos.size(), 0);
	for (const auto resource: memo.pending) changed[resource] = 1;
	// The addresses where entries come or go.
	thread_local std::vector<uint64_t>           touched;
	thread_local std::vector<BigBindMemo::Entry> fresh, merged;
	thread_local std::vector<BigBindMemo::Group> old_groups;
	thread_local std::vector<BigBindMemo::Page>  old_pages;
	touched.clear();
	fresh.clear();
	merged.clear();
	std::erase_if(memo.entries, [&](const auto& entry) {
		if (changed[entry.resource] == 0) return false;
		touched.push_back(entry.address);
		return true;
	});
	std::erase_if(memo.specials, [&](const auto& special) { return changed[special.resource] != 0; });
	const auto put = [&](uint32_t index, const vk::DescriptorBufferInfo& info, uint32_t offset, uint32_t size) {
		const auto shift = (index % 4u) * 8u;
		const auto word  = (memo.memory[index / 4u] & ~(0xffu << shift)) | (offset << shift);
		if (memo.buffers[index] == info && memo.memory[index / 4u] == word && memo.memory[size_dword + index] == size) return;
		memo.buffers[index]             = info;
		memo.memory[index / 4u]         = word;
		memo.memory[size_dword + index] = size;
		patch.indices.push_back(index);
	};
	for (const auto resource: memo.pending) {
		const auto index = infos[resource].descriptor_index;
		memo.values[resource - memo.first] = snapshot.buffers[resource];
		if (index == UINT32_MAX) continue;
		const auto& source     = prepared.buffer_sources[index];
		const auto  descriptor = DecodeNativeDescriptor<ShaderBufferResource>(snapshot.buffers[resource]);
		if (descriptor.Base48() != 0 &&
		    (descriptor.NumRecords() == UINT32_MAX || descriptor.GetSize() >= (uint64_t {1} << 30u))) {
			memo.specials.push_back({resource, source.address, source.size});
			if (memo.specials.size() > 256u) return false;
		}
		if (source.address == 0 || source.size == 0) {
			put(index, {nullptr, 0, vk::WholeSize}, 0, 0);
			continue;
		}
		if (source.size > max_range) EXIT("storage buffer range is unsupported\n");
		if (!static_cast<bool>(source.id)) return false;
		fresh.push_back({source.address, source.address + source.size, resource, index, source.id.index});
		touched.push_back(source.address);
	}
	const auto before = [](const auto& a, const auto& b) {
		return a.address != b.address ? a.address < b.address : a.resource < b.resource;
	};
	std::ranges::sort(fresh, before);
	std::ranges::sort(touched);
	merged.resize(memo.entries.size() + fresh.size());
	std::merge(memo.entries.begin(), memo.entries.end(), fresh.begin(), fresh.end(), merged.begin(), before);
	memo.entries.swap(merged);
	if (memo.entries.empty()) return false;
	old_groups.clear();
	old_groups.swap(memo.groups);
	auto old = old_groups.begin();
	for (uint32_t i = 0; i < memo.entries.size();) {
		const auto& start = memo.entries[i];
		auto        end   = start.end;
		uint32_t    last  = i + 1;
		while (last < memo.entries.size() && memo.entries[last].id == start.id && memo.entries[last].address <= end) {
			end = std::max(end, memo.entries[last].end);
			++last;
		}
		while (old != old_groups.end() && old->address < start.address) ++old;
		const auto close = std::ranges::lower_bound(touched, start.address);
		if (old != old_groups.end() && old->address == start.address && old->end == end && old->id == start.id &&
		    old->last - old->first == last - i && (close == touched.end() || *close > end)) {
			memo.groups.push_back({start.address, end, i, last, start.id, old->handle, old->base, old->image});
			i = last;
			continue;
		}
		const BufferId id {start.id};
		if (cache.OwnerOf(start.address) != id) return false;
		const auto& buffer = cache.GetBuffer(id);
		if (buffer.is_deleted || !buffer.IsInBounds(start.address, end - start.address)) return false;
		const BigBindMemo::Group group {start.address, end, i, last, start.id, buffer.Handle(), buffer.CpuAddress(), false};
		forced.push_back(static_cast<uint32_t>(memo.groups.size()));
		memo.groups.push_back(group);
		for (; i < last; ++i) {
			const auto& entry          = memo.entries[i];
			const auto  at             = entry.address - group.base;
			const auto  aligned_offset = Common::AlignDown(at, alignment);
			const auto  adjustment     = at - aligned_offset;
			const auto  size           = entry.end - entry.address;
			if (adjustment >= 256 || size > max_range - adjustment) {
				EXIT("storage buffer offset adjustment is unsupported\n");
			}
			put(entry.index, {group.handle, aligned_offset, size + adjustment}, static_cast<uint32_t>(adjustment),
			    static_cast<uint32_t>(size + adjustment));
		}
	}
	// A page that stays keeps the counter it saw. A new one is read before the bind.
	old_pages.clear();
	old_pages.swap(memo.pages);
	memo.first_of.clear();
	memo.touched = UINT64_MAX;
	memo.ids.clear();
	auto     page      = old_pages.begin();
	uint64_t next_page = 0;
	auto     ranges    = std::make_shared<std::vector<std::pair<uint64_t, uint64_t>>>();
	for (const auto& group: memo.groups) {
		const auto begin = std::max(next_page, Common::AlignDown(group.address, BindEpochBytes));
		for (auto address = begin; address < group.end; address += BindEpochBytes) {
			while (page != old_pages.end() && page->address < address) ++page;
			if (page != old_pages.end() && page->address == address) {
				memo.pages.push_back(*page);
			} else {
				const auto* epoch = cache.EpochAt(address);
				memo.pages.push_back({epoch, address, epoch->load(std::memory_order_acquire)});
			}
			next_page = address + BindEpochBytes;
		}
		memo.ids.push_back(group.id);
		if (!ranges->empty() && ranges->back().second >= group.address) {
			ranges->back().second = std::max(ranges->back().second, group.end);
		} else {
			ranges->emplace_back(group.address, group.end);
		}
	}
	std::ranges::sort(memo.ids);
	memo.ids.erase(std::unique(memo.ids.begin(), memo.ids.end()), memo.ids.end());
	memo.ranges = std::move(ranges);
	CollectImageGroups(memo);
	const auto words = snapshot.flattened_srt.begin() + snapshot.tail_offset;
	for (uint32_t word = 0; word < memo.words.size(); ++word) {
		if (memo.words[word] == words[word]) continue;
		memo.words[word] = words[word];
		patch.words.push_back(word);
	}
	std::ranges::sort(patch.indices);
	patch.indices.erase(std::unique(patch.indices.begin(), patch.indices.end()), patch.indices.end());
	auto& stats = g_bind_memo_stats;
	stats.patch_changed += memo.pending.size();
	stats.patch_indices += patch.indices.size();
	stats.patch_groups += forced.size();
	if (memo.history.size() >= BigBindMemo::MaxPatches) memo.history.pop_front();
	memo.history.push_back(std::move(patch));
	memo.version    = ++g_bind_memo_version;
	memo.generation = snapshot.tail_generation;
	return true;
}

// KYTY_BIND_REPAIR, default on: buffers were made, joined or removed over some groups. Gives these groups their new
// buffer, adds them to `forced` and keeps the change in the history, so that kept sets write only that. Nothing is bound here.
// Returns false when the memo must be built again.
static bool RepairBindMemo(RenderContext& context, BigBindMemo& memo, std::vector<uint32_t>& forced) {
	static const bool on = [] {
		const char* value  = std::getenv("KYTY_BIND_REPAIR");
		const bool  result = value == nullptr || *value != '0';
		Log::WriteToConsoleAndLog(fmt::format("Bind repair: {} (KYTY_BIND_REPAIR)\n", result));
		return result;
	}();
	if (!on) return false;
	const auto start = Common::StallReport::FastTime();
	auto&      cache = context.GetBufferCache();
	auto&      stats = g_bind_memo_stats;
	// FindBuffer can join buffers and move groups that were good: look until all of them hold.
	for (int pass = 0;; ++pass) {
		bool made = false;
		for (const auto& group: memo.groups) {
			const auto id = cache.OwnerOf(group.address);
			if (static_cast<bool>(id)) {
				const auto& buffer = cache.GetBuffer(id);
				if (!buffer.is_deleted && buffer.IsInBounds(group.address, group.end - group.address)) continue;
			}
			(void)cache.FindBuffer(group.address, group.end - group.address);
			made = true;
			++stats.repair_made;
		}
		if (!made) break;
		if (pass == 4) return false;
	}
	const auto alignment = context.GetGraphics().StorageMinAlignment();
	const auto max_range = context.GetGraphics().GetPhysicalDeviceProperties().limits.maxStorageBufferRange;
	const auto size_dword = memo.size_dword;
	BigBindMemo::Patch patch {.from_version = memo.version, .from_generation = memo.generation, .indices = {}, .words = {}};
	uint64_t           moved = 0;
	for (uint32_t i = 0; i < memo.groups.size(); ++i) {
		auto&       group  = memo.groups[i];
		const auto  id     = cache.OwnerOf(group.address);
		const auto& buffer = cache.GetBuffer(id);
		if (id == BufferId {group.id} && buffer.Handle() == group.handle && buffer.CpuAddress() == group.base) continue;
		++moved;
		group.id     = id.index;
		group.handle = buffer.Handle();
		group.base   = buffer.CpuAddress();
		forced.push_back(i);
		for (uint32_t e = group.first; e < group.last; ++e) {
			auto& entry = memo.entries[e];
			entry.id    = id.index;
			const auto at             = entry.address - group.base;
			const auto aligned_offset = Common::AlignDown(at, alignment);
			const auto adjustment     = at - aligned_offset;
			const auto size           = entry.end - entry.address;
			if (adjustment >= 256 || size > max_range - adjustment) {
				EXIT("storage buffer offset adjustment is unsupported\n");
			}
			const auto index = entry.index;
			const auto shift = (index % 4u) * 8u;
			memo.buffers[index] = {group.handle, aligned_offset, size + adjustment};
			memo.memory[index / 4u] = (memo.memory[index / 4u] & ~(0xffu << shift)) | (static_cast<uint32_t>(adjustment) << shift);
			memo.memory[size_dword + index] = static_cast<uint32_t>(size + adjustment);
			patch.indices.push_back(index);
		}
	}
	if (moved != 0) {
		memo.ids.clear();
		memo.touched = UINT64_MAX;
		for (const auto& group: memo.groups) memo.ids.push_back(group.id);
		std::ranges::sort(memo.ids);
		memo.ids.erase(std::unique(memo.ids.begin(), memo.ids.end()), memo.ids.end());
		std::ranges::sort(patch.indices);
		patch.indices.erase(std::unique(patch.indices.begin(), patch.indices.end()), patch.indices.end());
		++stats.repairs;
		stats.repair_groups += moved;
		stats.repair_indices += patch.indices.size();
		if (memo.history.size() >= BigBindMemo::MaxPatches) memo.history.pop_front();
		memo.history.push_back(std::move(patch));
		memo.version = ++g_bind_memo_version;
	}
	stats.repair_ns += (Common::StallReport::FastTime() - start).count();
	return true;
}

// Binds the candidates from the memo. Returns false when a buffer was made, joined or removed over
// them; nothing is bound then.
static bool RefreshBindMemo(RenderContext& context, BigBindMemo& memo, std::span<const uint32_t> forced = {}) {
	auto& cache = context.GetBufferCache();
	thread_local std::vector<uint32_t> dirty;
	dirty.clear();
	uint32_t at      = 0;
	uint64_t changed = 0;
	// The pages to look at, ascending. All of them when the journal does not reach back.
	thread_local std::vector<uint32_t> changes;
	changes.clear();
	const auto head = g_epoch_journal.Head();
	bool       all  = head - memo.journal > EpochJournal::SIZE / 2u;
	// An index by page instead of a search for each change.
	uint64_t base = 0, span = 0;
	if (!memo.pages.empty()) {
		base = memo.pages.front().address / BindEpochBytes;
		span = memo.pages.back().address / BindEpochBytes - base + 1u;
		if (span <= (1u << 20u) && memo.first_of.empty()) {
			memo.first_of.resize(span);
			uint64_t next = 0;
			for (uint32_t i = 0; i < memo.pages.size(); ++i) {
				const auto place = memo.pages[i].address / BindEpochBytes - base;
				for (; next <= place; ++next) memo.first_of[next] = i;
			}
		}
	}
	for (auto index = memo.journal; !all && index < head; ++index) {
		EpochJournal::Change change {};
		if (!g_epoch_journal.Read(index, change)) {
			all = true;
			break;
		}
		++g_bind_memo_stats.journal_reads;
		if (memo.pages.empty() || change.first >= base + span || change.first + change.count <= base) continue;
		auto page = memo.first_of.empty()
		                ? std::ranges::lower_bound(memo.pages, change.first * BindEpochBytes, {}, &BigBindMemo::Page::address)
		                : memo.pages.begin() + static_cast<ptrdiff_t>(memo.first_of[change.first <= base ? 0u : change.first - base]);
		for (; page != memo.pages.end() && page->address < (change.first + change.count) * BindEpochBytes; ++page) {
			changes.push_back(static_cast<uint32_t>(page - memo.pages.begin()));
		}
	}
	if (all) {
		++g_bind_memo_stats.journal_late;
		changes.resize(memo.pages.size());
		std::iota(changes.begin(), changes.end(), 0u);
	} else {
		std::ranges::sort(changes);
		changes.erase(std::unique(changes.begin(), changes.end()), changes.end());
		if (BindMemoCheck()) {
			// A counter that differs must be in the journal, if not now then a moment later.
			for (uint32_t i = 0; i < memo.pages.size(); ++i) {
				if (memo.pages[i].epoch->load(std::memory_order_acquire) == memo.pages[i].seen ||
				    std::ranges::binary_search(changes, i) || g_epoch_journal.Head() != head) {
					continue;
				}
				BindMemoDifference("journal", memo.pages[i].address, BindEpochBytes);
			}
		}
	}
	memo.journal = head;
	for (const auto change: changes) {
		auto&      page = memo.pages[change];
		const auto now  = page.epoch->load(std::memory_order_acquire);
		if (now == page.seen) continue;
		page.seen = now;
		++changed;
		// Pages and groups ascend; a group can span pages, a page can hold many groups.
		const auto from = std::partition_point(memo.groups.begin() + at, memo.groups.end(),
		                                       [&](const auto& group) { return group.end <= page.address; });
		at = static_cast<uint32_t>(from - memo.groups.begin());
		for (auto i = at; i < memo.groups.size() && memo.groups[i].address < page.address + BindEpochBytes; ++i) {
			if (dirty.empty() || dirty.back() < i) dirty.push_back(i);
		}
	}
	if (!forced.empty()) {
		dirty.insert(dirty.end(), forced.begin(), forced.end());
		std::ranges::sort(dirty);
		dirty.erase(std::unique(dirty.begin(), dirty.end()), dirty.end());
	}
	const auto stale = [&](uint32_t i) {
		const auto& group = memo.groups[i];
		if (cache.OwnerOf(group.address) != BufferId {group.id}) return true;
		const auto& buffer = cache.GetBuffer(BufferId {group.id});
		return buffer.is_deleted || buffer.Handle() != group.handle || buffer.CpuAddress() != group.base ||
		       !buffer.IsInBounds(group.address, group.end - group.address);
	};
	if (std::ranges::any_of(dirty, stale)) {
		if (!RepairBindMemo(context, memo, dirty)) return false;
		std::ranges::sort(dirty);
		dirty.erase(std::unique(dirty.begin(), dirty.end()), dirty.end());
		if (std::ranges::any_of(dirty, stale)) return false;
	}
	if (memo.touched != cache.TouchTick()) {
		for (const auto id: memo.ids) cache.Touch(BufferId {id});
		memo.touched = cache.TouchTick();
	}
	bool images = false;
	for (const auto i: dirty) {
		auto&      group = memo.groups[i];
		const bool was   = group.image;
		BindGroup(context, memo, group);
		images |= was != group.image;
	}
	if (images) CollectImageGroups(memo);
	for (const auto i: memo.image_groups) {
		if (!std::ranges::binary_search(dirty, i)) {
			auto& group = memo.groups[i];
			thread_local std::vector<uint64_t> starts;
			starts.clear();
			for (uint32_t e = group.first; e < group.last; ++e) starts.push_back(memo.entries[e].address);
			(void)context.GetTextureCache().InvalidateMemoryFromGPU(group.address, group.end - group.address, starts);
		}
	}
	auto& stats = g_bind_memo_stats;
	stats.groups += memo.groups.size();
	stats.dirty_groups += dirty.size();
	stats.pages += memo.pages.size();
	stats.changed_pages += changed;
	stats.image_groups += memo.image_groups.size();
	if (BindMemoCheck()) {
		for (uint32_t i = 0; i < memo.groups.size(); ++i) {
			const auto& group = memo.groups[i];
			++stats.checked;
			const auto size  = group.end - group.address;
			const char* what = nullptr;
			if (cache.OwnerOf(group.address) != BufferId {group.id}) what = "owner";
			else if (cache.GetBuffer(BufferId {group.id}).Handle() != group.handle) what = "handle";
			else if (!cache.IsWrittenRangeCurrent(group.address, size)) what = "state";
			if (what == nullptr) continue;
			// A CPU write between the counters and this check is not a difference.
			bool raced = false;
			for (auto address = Common::AlignDown(group.address, BindEpochBytes); address < group.end;
			     address += BindEpochBytes) {
				const auto page = std::ranges::lower_bound(memo.pages, address, {}, &BigBindMemo::Page::address);
				raced |= page != memo.pages.end() && page->address == address &&
				         page->epoch->load(std::memory_order_acquire) != page->seen;
			}
			if (!raced) BindMemoDifference(what, group.address, size);
		}
	}
	return true;
}

// A kept set and buffers that the GPU does not use, or nullptr.
static KeptBinds* TakeKept(RenderContext& context, BigBindMemo& memo, size_t data_words) {
	static const size_t limit = [] {
		const char* value = std::getenv("KYTY_SET_RING");
		const auto  count = value != nullptr ? std::strtoul(value, nullptr, 10) : 320ul;
		Log::WriteToConsoleAndLog(fmt::format("Set ring: {} (KYTY_SET_RING)\n", count));
		return static_cast<size_t>(count);
	}();
	if (limit == 0) return nullptr;
	auto& scheduler = context.GetCommandScheduler();
	auto& semaphore = scheduler.GetMasterSemaphore();
	auto& stats     = g_bind_memo_stats;
	const auto take = [&]() -> KeptBinds* {
		if (memo.kept.empty()) return nullptr;
		if (memo.kept_next >= memo.kept.size()) memo.kept_next = 0;
		auto* const kept = memo.kept[memo.kept_next];
		if (!semaphore.IsFree(kept->tick)) return nullptr;
		++memo.kept_next;
		return kept;
	};
	auto* kept = take();
	if (kept == nullptr && !memo.kept.empty()) {
		semaphore.Refresh();
		kept = take();
	}
	if (kept == nullptr) {
		++stats.ring_busy;
		if (g_kept_count >= limit) {
			++stats.ring_full;
			return nullptr;
		}
		++g_kept_count;
		kept = new KeptBinds;
		// Behind the oldest one that is still in use.
		memo.kept.insert(memo.kept.begin() + static_cast<ptrdiff_t>(memo.kept_next), kept);
		++memo.kept_next;
	}
	++stats.ring_hits;
	kept->tick = semaphore.CurrentTick();
	if (kept->data == nullptr || kept->data->Size() != data_words * 4u) {
		delete kept->data;
		kept->data         = new Buffer(context.GetGraphics(), scheduler, MemoryUsage::Stream, 0, AllFlags, data_words * 4u);
		kept->data_version = 0;
		EXIT_IF(kept->data->Mapped().empty());
	}
	return kept;
}

// The flattened SRT in the kept buffer: all of it, or what stands around the table's words.
static vk::DescriptorBufferInfo KeptSrt(RenderContext& context, KeptBinds& kept, const BigBindMemo& memo,
                                        const ShaderRecompiler::IR::ResourceSnapshot& snapshot) {
	const auto& flat = snapshot.flattened_srt;
	if (kept.srt == nullptr || kept.srt->Size() < flat.size() * 4u) {
		delete kept.srt;
		kept.srt = new Buffer(context.GetGraphics(), context.GetCommandScheduler(), MemoryUsage::Stream, 0, AllFlags,
		                      Common::AlignUp(flat.size() * 4u + 4096u, uint64_t {65536}));
		kept.srt_generation = 0;
		EXIT_IF(kept.srt->Mapped().empty());
	}
	const auto write = [&](size_t first, size_t last) {
		if (first >= last) return;
		std::memcpy(kept.srt->Mapped().data() + first * 4u, flat.data() + first, (last - first) * 4u);
		kept.srt->Flush(first * 4u, (last - first) * 4u);
	};
	const size_t begin = snapshot.tail_offset, end = begin + snapshot.tail_words;
	const bool same_place = kept.srt_generation != 0 && kept.srt_offset == snapshot.tail_offset && kept.srt_words == snapshot.tail_words;
	const auto since      = same_place ? memo.SinceGeneration(kept.srt_generation) : memo.history.end();
	if (same_place && kept.srt_generation == snapshot.tail_generation) {
		write(0, begin);
		write(end, flat.size());
	} else if (since != memo.history.end()) {
		// The words that the patches since then changed.
		write(0, begin);
		write(end, flat.size());
		for (auto patch = since; patch != memo.history.end(); ++patch) {
			for (const auto word: patch->words) write(begin + word, begin + word + 1u);
		}
		++g_bind_memo_stats.patch_srt;
		kept.srt_generation = snapshot.tail_generation;
	} else {
		write(0, flat.size());
		++g_bind_memo_stats.ring_srt;
		kept.srt_generation = snapshot.tail_generation;
		kept.srt_offset     = snapshot.tail_offset;
		kept.srt_words      = snapshot.tail_words;
	}
	if (BindMemoCheck() && std::memcmp(kept.srt->Mapped().data(), flat.data(), flat.size() * 4u) != 0) {
		BindMemoDifference("kept SRT", 0, flat.size() * 4u);
	}
	return {kept.srt->Handle(), 0, flat.size() * 4u};
}

void RenderExecutor::FindBuffers(std::span<PreparedBindings* const> stages) {
	KYTY_PROFILER_FUNCTION();
	Common::StallReport::CostScope cost(Common::StallReport::Cost::FindBuffers);
	auto& cache = m_context.GetBufferCache();
	for (auto* stage: stages) {
		auto&       prepared = *stage;
		const auto& program  = prepared.runtime->module->info;
		const auto& snapshot = *prepared.runtime->resources;
		const auto& layout   = program.bindings;
		prepared.bind_memo   = nullptr;
		prepared.buffer_sources.resize(layout.descriptor_counts[static_cast<size_t>(BindingKind::Buffers)]);
		if (layout.descriptor_counts[static_cast<size_t>(BindingKind::Buffers)] == 0) {
			continue;
		}
		const auto find = [&](uint32_t resource) {
			const auto index = program.info.buffers[resource].descriptor_index;
			if (index == UINT32_MAX) return;
			auto source = ResolveBufferSource(m_context, stages, program, snapshot, resource);
			if (source.address != 0) source.id = cache.FindBuffer(source.address, source.size);
			prepared.buffer_sources[index] = source;
		};
		auto* memo  = FindBindMemo(*prepared.runtime);
		bool  known = memo != nullptr && memo->generation == snapshot.tail_generation;
		if (memo != nullptr) memo->pending.clear();
		if (memo != nullptr && !known && memo->generation != 0 && BindPatchEnabled()) {
			// The same table with few other candidates.
			const auto count = program.info.buffers.size() - snapshot.tail_first;
			if (memo->first == snapshot.tail_first && memo->values.size() == count && memo->words.size() == snapshot.tail_words &&
			    size_t {snapshot.tail_offset} + snapshot.tail_words <= snapshot.flattened_srt.size()) {
				known = true;
				for (size_t i = 0; i < count; ++i) {
					if (memo->values[i] == snapshot.buffers[memo->first + i]) continue;
					if (memo->pending.size() == MaxPatchEntries) {
						known = false;
						++g_bind_memo_stats.patch_many;
						break;
					}
					memo->pending.push_back(static_cast<uint32_t>(memo->first + i));
				}
				memo->pending_generation = snapshot.tail_generation;
			} else {
				++g_bind_memo_stats.patch_other;
			}
		}
		if (known) {
			bool same = memo->first == snapshot.tail_first;
			for (const auto& special: memo->specials) {
				if (std::ranges::binary_search(memo->pending, special.resource)) continue;
				const auto source = ResolveBufferSource(m_context, stages, program, snapshot, special.resource);
				if (source.address == special.address && source.size == special.size) continue;
				same = false;
				++g_bind_memo_stats.specials;
				break;
			}
			if (same) {
				for (uint32_t resource = 0; resource < memo->first; ++resource) find(resource);
				for (const auto resource: memo->pending) find(resource);
				prepared.bind_memo = memo;
				continue;
			}
			memo->generation = 0;
		}
		for (uint32_t resource = 0; resource < program.info.buffers.size(); ++resource) find(resource);
	}
}

// A compute program with a big buffer table (KYTY_BIND_COALESCE, on by default). Its
// candidates that lie in one cache buffer, with the same flags, and whose ranges overlap or touch
// take one ObtainBuffer for their union, not one each. Written groups of a buffer go first, so a
// later read of the same bytes sees them GPU-modified and binds the buffer, not a stream copy
// (the order NativeStorageBuffer gives when a written candidate comes first). The union stays inside
// the buffer that FindBuffers found, so no buffer is created or joined here. Returns false when
// the program does not qualify; the caller then binds each candidate.
static bool BindCoalesceEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_BIND_COALESCE");
		const bool  on    = value == nullptr || *value != '0';
		Log::WriteToConsoleAndLog(fmt::format(
		    "Bind coalesce: {} (KYTY_BIND_COALESCE), compute programs with 1024 or more buffers\n",
		    on ? "on" : "off"));
		return on;
	}();
	return enabled;
}

static bool BindCoalesced(RenderContext& context, PreparedBindings& prepared,
                          const ShaderRecompiler::IR::CompiledShaderInfo& program,
                          const std::function<void(uint32_t, uint32_t)>&  pack_memory_offset) {
	if (program.stage != ShaderType::Compute || program.info.buffers.size() < 1024u ||
	    !BindCoalesceEnabled()) {
		return false;
	}
	struct Entry {
		uint64_t address;
		uint64_t end;
		uint32_t resource;
		uint32_t id;
		uint8_t  flags; // 1 written, 2 texel.
	};
	thread_local std::vector<Entry> entries;
	entries.clear();
	auto&       cache     = context.GetBufferCache();
	const auto& graphics  = context.GetGraphics();
	const auto  alignment = graphics.StorageMinAlignment();
	const auto  max_range = graphics.GetPhysicalDeviceProperties().limits.maxStorageBufferRange;
	const bool  sync_raw  = Config::SyncRawImageBuffersEnabled();
	for (uint32_t resource = 0; resource < program.info.buffers.size(); ++resource) {
		const auto& meta  = program.info.buffers[resource];
		const auto  index = meta.descriptor_index;
		if (index == UINT32_MAX) continue;
		const auto& source = prepared.buffer_sources[index];
		prepared.shader_data[program.bindings.MemorySizeDword() + index] =
		    static_cast<uint32_t>(source.size);
		if (source.address == 0 || source.size == 0) {
			prepared.buffers[index] = {nullptr, 0, vk::WholeSize};
			continue;
		}
		if (source.size > max_range) EXIT("storage buffer range is unsupported\n");
		const bool texel = meta.formatted || (meta.read && sync_raw);
		const auto flags = static_cast<uint8_t>((meta.written ? 1u : 0u) | (texel ? 2u : 0u));
		// A stale or out-of-bounds id needs FindBuffer, which can join buffers: bind it alone.
		const bool usable = static_cast<bool>(source.id) && !cache.GetBuffer(source.id).is_deleted &&
		                    cache.GetBuffer(source.id).IsInBounds(source.address, source.size);
		entries.push_back({source.address, source.address + source.size, resource,
		                   usable ? source.id.index : UINT32_MAX, flags});
	}
	std::ranges::sort(entries, [](const Entry& a, const Entry& b) {
		if (a.id != b.id) return a.id < b.id;
		if (a.flags != b.flags) return a.flags > b.flags; // Written (bit 0) first, by flags.
		return a.address < b.address;
	});
	uint64_t groups = 0;
	for (size_t first = 0; first < entries.size();) {
		const auto& head = entries[first];
		auto        end  = head.end;
		size_t      last = first + 1;
		if (head.id != UINT32_MAX) {
			while (last < entries.size() && entries[last].id == head.id &&
			       entries[last].flags == head.flags && entries[last].address <= end) {
				end = std::max(end, entries[last].end);
				++last;
			}
		}
		++groups;
		const bool written = (head.flags & 1u) != 0u;
		const auto id      = head.id != UINT32_MAX ? BufferId {head.id} : BufferId {};
		cache.m_table_bind = false; // The group can hold the program's own buffers too.
		auto [buffer, offset] =
		    cache.ObtainBuffer(head.address, end - head.address, written, (head.flags & 2u) != 0u, id);
		cache.m_table_bind = false;
		for (size_t i = first; i < last; ++i) {
			const auto& entry          = entries[i];
			const auto  index          = program.info.buffers[entry.resource].descriptor_index;
			const auto  at             = offset + (entry.address - head.address);
			const auto  aligned_offset = Common::AlignDown(at, alignment);
			const auto  adjustment     = at - aligned_offset;
			const auto  size           = entry.end - entry.address;
			if (adjustment >= 256 || size > max_range - adjustment) {
				EXIT("storage buffer offset adjustment is unsupported\n");
			}
			prepared.buffers[index] = {buffer->Handle(), aligned_offset, size + adjustment};
			pack_memory_offset(index, static_cast<uint32_t>(adjustment));
			prepared.shader_data[program.bindings.MemorySizeDword() + index] =
			    static_cast<uint32_t>(size + adjustment);
		}
		if (written) {
			thread_local std::vector<uint64_t> starts;
			starts.clear();
			for (size_t i = first; i < last; ++i) starts.push_back(entries[i].address);
			(void)context.GetTextureCache().InvalidateMemoryFromGPU(head.address, end - head.address, starts);
		}
		first = last;
	}
	NoteProgramBindShape(program.shader_hash, entries.size(), groups);
	return true;
}

void RenderExecutor::RebindBuffers(PreparedBindings& prepared) {
	KYTY_PROFILER_FUNCTION();
	Common::StallReport::CostScope cost(Common::StallReport::Cost::BindBuffers);
	const auto& program  = prepared.runtime->module->info;
	const auto& snapshot = *prepared.runtime->resources;
	const auto& layout   = program.bindings;
	struct BindTimer {
		uint64_t                              hash;
		std::chrono::steady_clock::time_point start = Common::StallReport::FastTime();
		~BindTimer() { NoteProgramBindCost(hash, (Common::StallReport::FastTime() - start).count()); }
	} bind_timer {program.shader_hash};
	Common::StallReport::t_bind_hash = program.shader_hash;

	prepared.buffers.resize(layout.descriptor_counts[static_cast<size_t>(BindingKind::Buffers)]);
	// Zero from PrepareBindings, but a call can bind its buffers again.
	const auto clear_memory = [&] {
		std::fill(prepared.shader_data.begin() + layout.memory_offset_dword,
		          prepared.shader_data.end(), 0);
	};
	prepared.kept_memo = nullptr;
	prepared.kept      = nullptr;
	auto pack_memory_offset = [&](uint32_t index, uint32_t offset) {
		const auto dword = layout.memory_offset_dword + index / 4u;
		const auto shift = (index % 4u) * 8u;
		prepared.shader_data[dword] |= offset << shift;
	};
	prepared.buffer_infos = prepared.buffers.data();
	bool bound = false;
	if (auto* memo = prepared.bind_memo != nullptr ? prepared.bind_memo : FindBindMemo(*prepared.runtime);
	    memo != nullptr) {
		auto&      cache    = m_context.GetBufferCache();
		const auto refind   = [&](uint32_t resource) {
			const auto index = program.info.buffers[resource].descriptor_index;
			if (index == UINT32_MAX) return;
			auto& source = prepared.buffer_sources[index];
			if (source.address != 0) source.id = cache.FindBuffer(source.address, source.size);
		};
		bool ready = false;
		if (prepared.bind_memo != nullptr) {
			// Ids found before can be stale; a join here makes the memo's counters go up.
			for (const auto resource: memo->normals) refind(resource);
			const auto made_before = g_bind_memo_stats.repair_made;
			if (memo->generation == snapshot.tail_generation) {
				ready = memo->generation != 0 && RefreshBindMemo(m_context, *memo);
			} else if (memo->generation != 0 && memo->pending_generation == snapshot.tail_generation) {
				const auto patch_start = Common::StallReport::FastTime();
				for (const auto resource: memo->pending) refind(resource);
				thread_local std::vector<uint32_t> forced, repaired;
				// Groups by address, because the patch makes the groups new.
				thread_local std::vector<uint64_t> repaired_at;
				repaired.clear();
				repaired_at.clear();
				(void)RepairBindMemo(m_context, *memo, repaired);
				for (const auto i: repaired) repaired_at.push_back(memo->groups[i].address);
				for (const auto resource: memo->pending) refind(resource);
				ready = PatchBindMemo(m_context, prepared, *memo, forced);
				for (const auto address: repaired_at) {
					const auto group = std::ranges::upper_bound(memo->groups, address, {}, &BigBindMemo::Group::end);
					if (group != memo->groups.end() && group->address <= address) {
						forced.push_back(static_cast<uint32_t>(group - memo->groups.begin()));
					}
				}
				ready = ready && RefreshBindMemo(m_context, *memo, forced);
				++(ready ? g_bind_memo_stats.patches : g_bind_memo_stats.patch_failed);
				g_bind_memo_stats.patch_ns += (Common::StallReport::FastTime() - patch_start).count();
				if (ready && BindMemoCheck()) CheckPatchedMemo(m_context, prepared, *memo);
			}
			// The repair can join the buffers of the normal ones.
			if (ready && g_bind_memo_stats.repair_made != made_before) {
				for (const auto resource: memo->normals) refind(resource);
			}
			if (ready) {
				++g_bind_memo_stats.hits;
			} else {
				++g_bind_memo_stats.moved;
				// FindBuffers left the candidates out.
				auto* const stage = &prepared;
				for (auto resource = memo->first; resource < program.info.buffers.size(); ++resource) {
					const auto index = program.info.buffers[resource].descriptor_index;
					if (index == UINT32_MAX) continue;
					auto source = ResolveBufferSource(m_context, std::span {&stage, 1u}, program, snapshot, resource);
					if (source.address != 0) source.id = cache.FindBuffer(source.address, source.size);
					prepared.buffer_sources[index] = source;
				}
			}
		}
		if (!ready) {
			const auto build_start = Common::StallReport::FastTime();
			ready = BuildBindMemo(m_context, prepared, *memo);
			g_bind_memo_stats.build_ns += (Common::StallReport::FastTime() - build_start).count();
			++(ready ? g_bind_memo_stats.builds : g_bind_memo_stats.refused);
		}
		if (ready) {
			cache.NoteTableWrites(memo->ranges);
			NoteProgramBindShape(program.shader_hash, memo->entries.size(), memo->groups.size());
			const bool can_keep = snapshot.tail_generation == memo->generation && snapshot.tail_words != 0 &&
			                      size_t {snapshot.tail_offset} + snapshot.tail_words <= snapshot.flattened_srt.size() &&
			                      layout.descriptor_counts[static_cast<size_t>(BindingKind::FlattenedSrt)] != 0 &&
			                      layout.descriptor_counts[static_cast<size_t>(BindingKind::ShaderData)] != 0 &&
			                      !layout.UsesPushData();
			auto* const kept = can_keep ? TakeKept(m_context, *memo, prepared.shader_data.size()) : nullptr;
			if (kept == nullptr) {
				std::ranges::copy(memo->memory, prepared.shader_data.begin() + layout.memory_offset_dword);
			} else {
				// Only the words that the normal buffers change.
				for (const auto resource: memo->normals) {
					const auto word = program.info.buffers[resource].descriptor_index / 4u;
					prepared.shader_data[layout.memory_offset_dword + word] = memo->memory[word];
				}
				prepared.kept_memo = memo;
				prepared.kept      = kept;
			}
			for (const auto resource: memo->normals) {
				const auto& meta          = program.info.buffers[resource];
				const auto  index         = meta.descriptor_index;
				uint32_t    buffer_offset = 0;
				memo->buffers[index] = NativeStorageBuffer(m_context, prepared.buffer_sources[index], meta,
				                                           buffer_offset);
				pack_memory_offset(index, buffer_offset);
				prepared.shader_data[layout.MemorySizeDword() + index] =
				    static_cast<uint32_t>(prepared.buffer_sources[index].size + buffer_offset);
			}
			prepared.buffer_infos = memo->buffers.data();
			bound                 = true;
			if (kept != nullptr) {
				const auto mapped = kept->data->Mapped();
				const auto put    = [&](size_t dword, const uint32_t* from, size_t count) {
					std::memcpy(mapped.data() + dword * 4u, from, count * 4u);
					kept->data->Flush(dword * 4u, count * 4u);
				};
				if (const auto since = memo->SinceVersion(kept->data_version);
				    kept->data_version != memo->version && since != memo->history.end()) {
					// What the patches since then changed.
					for (auto patch = since; patch != memo->history.end(); ++patch) {
						for (const auto index: patch->indices) {
							put(layout.memory_offset_dword + index / 4u, &memo->memory[index / 4u], 1);
							put(layout.MemorySizeDword() + index,
							    &memo->memory[layout.MemorySizeDword() - layout.memory_offset_dword + index], 1);
						}
					}
					kept->data_version = memo->version;
					++g_bind_memo_stats.patch_data;
				}
				if (kept->data_version != memo->version) {
					const auto data_start = Common::StallReport::FastTime();
					put(layout.memory_offset_dword, memo->memory.data(), memo->memory.size());
					g_bind_memo_stats.data_ns += (Common::StallReport::FastTime() - data_start).count();
					kept->data_version = memo->version;
					++g_bind_memo_stats.ring_data;
				}
				put(0, prepared.shader_data.data(), layout.memory_offset_dword);
				for (const auto resource: memo->normals) {
					const auto index = program.info.buffers[resource].descriptor_index;
					for (const size_t dword: {size_t {layout.memory_offset_dword + index / 4u},
					                          size_t {layout.MemorySizeDword() + index}}) {
						put(dword, &prepared.shader_data[dword], 1);
					}
				}
				prepared.shader_data_buffer = {kept->data->Handle(), 0, prepared.shader_data.size() * 4u};
				prepared.flattened_srt      = KeptSrt(m_context, *kept, *memo, snapshot);
				if (BindMemoCheck()) {
					auto want = memo->memory;
					for (const auto resource: memo->normals) {
						const auto index = program.info.buffers[resource].descriptor_index;
						for (const size_t dword: {size_t {index / 4u}, size_t {layout.MemorySizeDword() + index - layout.memory_offset_dword}}) {
							want[dword] = prepared.shader_data[layout.memory_offset_dword + dword];
						}
					}
					if (std::memcmp(mapped.data() + layout.memory_offset_dword * size_t {4}, want.data(), want.size() * 4u) != 0) {
						BindMemoDifference("kept shader data", 0, want.size() * 4u);
					}
				}
			}
		}
	}
	if (!bound) clear_memory();
	if (!bound) bound = BindCoalesced(m_context, prepared, program, pack_memory_offset);
	for (const auto& resource: program.info.buffers) {
		if (bound) break;
		const auto index = resource.descriptor_index;
		if (index == UINT32_MAX) continue;
		uint32_t buffer_offset = 0;
		prepared.buffers[index] = NativeStorageBuffer(m_context, prepared.buffer_sources[index],
		                                              resource, buffer_offset);
		pack_memory_offset(index, buffer_offset);
		// Null bindings allow 0 bytes, not the shared null buffer's 16, so no store reaches it.
		prepared.shader_data[layout.MemorySizeDword() + index] =
		    static_cast<uint32_t>(prepared.buffer_sources[index].size + buffer_offset);
	}
	if (prepared.kept != nullptr) return;
	if (layout.descriptor_counts[static_cast<size_t>(BindingKind::FlattenedSrt)] != 0) {
		prepared.flattened_srt = NativeUpload(m_context, snapshot.flattened_srt);
	}
	if (layout.descriptor_counts[static_cast<size_t>(BindingKind::ShaderData)] != 0) {
		prepared.shader_data_buffer = NativeUpload(m_context, prepared.shader_data);
	}
}

void RenderExecutor::RebindImages(PreparedBindings& prepared) {
	KYTY_PROFILER_FUNCTION();
	Common::StallReport::CostScope cost(Common::StallReport::Cost::BindImages);
	const auto& program       = prepared.runtime->module->info;
	const auto& snapshot      = *prepared.runtime->resources;
	auto&       images        = prepared.images;
	auto&       texture_cache = m_context.GetTextureCache();
	// Acquire each view before a later overlapping descriptor can replace its image.
	for (uint32_t i = 0; i < program.info.images.size(); i++) {
		if (!images[i].image_id) continue;
		auto& old_image = texture_cache.m_slot_images[images[i].image_id];
		if (!old_image.registered || old_image.binding.needs_rebind) {
			old_image.binding = {};
			images[i] = ResolveTexture(program.info.images[i], snapshot.images[i]);
			BindImage(images[i].image_id,
			          images[i].desc.type == TextureCache::BindingType::Storage);
		}
		auto& binding = images[i];
		binding.mip_views.clear();
		const auto& resource = program.info.images[i];
		const auto acquire_view = [&](const TextureCache::ImageDesc& desc) {
			return resource.atomic_bits != 0u
			           ? texture_cache.AcquireAtomicShadow(binding.image_id, desc,
			                                               resource.atomic_bits)
			           : texture_cache.FindTexture(binding.image_id, desc);
		};
		if (resource.mip_mode == ShaderRecompiler::IR::ImageMipMode::Dynamic) {
			EXIT_IF(resource.mip_count == 0u ||
			        resource.mip_count != binding.desc.view_info.level_count);
			binding.mip_views.reserve(resource.mip_count);
			for (uint32_t mip = 0; mip < resource.mip_count; mip++) {
				auto desc = binding.desc;
				desc.view_info.base_level += mip;
				desc.view_info.level_count = 1;
				// The shader selects the mip after applying the guest minimum LOD.
				desc.view_info.min_lod = 0;
				binding.mip_views.push_back(acquire_view(desc));
			}
			binding.image_view = binding.mip_views.front();
		} else {
			binding.image_view = acquire_view(binding.desc);
		}
	}
}

void RenderExecutor::PrepareGraphicsBindings(std::span<PreparedBindings* const> stages,
                                             DrawTargets&                       targets) {
	bool uses_dma        = false;
	bool uses_image_heap = false;
	FindBuffers(stages);
	for (auto* stage: stages) {
		uses_dma |= stage->runtime->module->info.info.uses_dma;
		uses_image_heap |= stage->runtime->module->info.info.uses_image_heap;
	}
	if (uses_dma) {
		m_context.PrepareBda();
	}
	if (uses_image_heap) {
		m_context.GetImageHeap().Rebind(*this);
	}
	for (auto* stage: stages) {
		RebindImages(*stage);
	}
	auto& cache = m_context.GetTextureCache();
	for (auto& target: std::span {targets.colors, targets.color_count}) {
		EXIT_IF(!target.image_id);
		auto& old_image = cache.m_slot_images[target.image_id];
		if (!old_image.registered || old_image.binding.needs_rebind) {
			old_image.binding = {};
			target.desc.view_info.base_level = target.guest_mip_level;
			target.desc.view_info.base_layer = target.guest_array_layer;
			target.image_id = cache.FindImage(target.desc);
			BindRenderTarget(target.image_id);
		}
	}
	// A sampled view can grow the depth image into a larger one at the same address.
	if (auto& depth = targets.depth; depth.image_id) {
		auto& old_image = cache.m_slot_images[depth.image_id];
		if (!old_image.registered || old_image.binding.needs_rebind) {
			old_image.binding = {};
			depth.image_id    = cache.FindImage(depth.desc);
			BindRenderTarget(depth.image_id);
			// Depth found again from a color copy frees the image a binding of this draw holds.
			for (auto* stage: stages) {
				for (const auto& binding: stage->images) {
					const auto* bound = cache.m_slot_images.try_get(binding.image_id);
					if (binding.image_id &&
					    (bound == nullptr || !bound->registered || bound->binding.needs_rebind)) {
						EXIT("TextureCache: depth target rediscovery replaced a bound image\n");
					}
				}
			}
		}
	}
	// Discovery can read back PS5 metadata and submit the scheduler. Reserve draw buffers only
	// after image identities are final; attachment layout transitions follow buffer alias copies.
	for (auto* stage: stages) {
		RebindBuffers(*stage);
	}
}

void RenderExecutor::CommitBindings(CommandBuffer&                     buffer,
                                    vk::PipelineBindPoint              pipeline_bind_point,
                                    const PipelineCache::Pipeline&     pipeline,
                                    std::span<PreparedBindings* const> prepared_bindings) {
	KYTY_PROFILER_FUNCTION();
	auto                           vk_buffer              = buffer.Handle();
	size_t                         image_descriptor_count = 0;
	ShaderRecompiler::IR::PushData push_data;
	bool                           has_push_data = false;
	for (const auto* prepared: prepared_bindings) {
		const auto& program = prepared->runtime->module->info;
		for (auto mask = program.bindings.descriptor_mask; mask != 0; mask &= mask - 1) {
			const auto index = std::countr_zero(mask);
			const auto count = program.bindings.descriptor_counts[index];
			if (index >= ShaderRecompiler::IR::FirstImageBinding &&
			    index <= static_cast<size_t>(BindingKind::Samplers)) {
				image_descriptor_count += count;
			}
		}
		EXIT_IF(!(pipeline.push_stages & NativeShaderStage(program.stage)));
	}
	if (pipeline.uses_image_heap) {
		m_context.GetImageHeap().Commit(buffer, pipeline_bind_point, pipeline.pipeline_layout);
	}
	m_descriptor_images.resize(image_descriptor_count);
	m_descriptor_writes.clear();
	size_t image_cursor = 0;
	std::array<vk::DescriptorBufferInfo, 2> address_buffers;

	for (auto* prepared: prepared_bindings) {
		const auto& program     = prepared->runtime->module->info;
		auto&       descriptors = *prepared;
		if (descriptors.gds.buffer != nullptr) {
			buffer.EndRendering();
			const auto barrier       = MakeGdsDependency(descriptors.gds.buffer);
			const auto shader_stages = ShaderPipelineStages(NativeShaderStage(program.stage));
			vk_buffer.pipelineBarrier(
			    vk::PipelineStageFlagBits::eHost | vk::PipelineStageFlagBits::eTransfer |
			        vk::PipelineStageFlagBits::eAllGraphics |
			        vk::PipelineStageFlagBits::eComputeShader,
			    shader_stages, vk::DependencyFlags {}, 0, nullptr, 1, &barrier, 0, nullptr);
		}

		for (uint32_t i = 0; i < program.info.images.size(); i++) {
			auto& binding = descriptors.images[i];
			if (!binding.image_id) continue;
			auto& image = m_context.GetTextureCache().GetImage(binding.image_id);
			const auto&                 view = binding.desc.view_info;
			const ImageSubresourceRange range {view.base_level, view.level_count, view.base_layer,
			                                   view.layer_count};
			const bool storage = binding.desc.type == TextureCache::BindingType::Storage;
			if (image.binding.is_target) {
				const auto layout = image.binding.attachment_layout;
				EXIT_IF(layout == vk::ImageLayout::eUndefined);
				if (image.info.IsDepth()) {
					const auto host_view =
					    std::ranges::find(image.views, binding.image_view, &CachedImageView::view);
					EXIT_IF(storage || host_view == image.views.end());
					const auto aspect = host_view->info.aspect;
					if (aspect & ~DepthReadableAspects(layout)) {
						EXIT("sampling a writable depth/stencil attachment aspect\n");
					}
				}
				image.Transit(layout,
				              image.binding.attachment_access | vk::AccessFlagBits2::eShaderRead |
				                  (image.binding.shader_write ? vk::AccessFlagBits2::eShaderWrite
				                                              : vk::AccessFlags2 {}),
				              {}, vk_buffer);
			} else if (image.binding.force_general && !image.info.IsDepth()) {
				const vk::AccessFlags2 storage_access = image.binding.shader_write
				                                            ? vk::AccessFlagBits2::eShaderWrite
				                                            : vk::AccessFlags2 {};
				image.Transit(vk::ImageLayout::eGeneral,
				              vk::AccessFlagBits2::eShaderRead | storage_access, {}, vk_buffer);
			} else if (storage) {
				image.Transit(vk::ImageLayout::eGeneral,
				              vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite,
				              range, vk_buffer);
			} else {
				image.Transit(image.ReadLayout(), vk::AccessFlagBits2::eShaderRead, range, vk_buffer);
			}
			binding.layout = image.backing.state.layout;
		}

		std::array<size_t, ShaderRecompiler::IR::ImageBindingCount> image_starts {};
		for (auto mask = program.bindings.descriptor_mask; mask != 0; mask &= mask - 1) {
			const auto index = std::countr_zero(mask);
			const auto kind = static_cast<BindingKind>(index);
			vk::WriteDescriptorSet write {};
			write.dstBinding = ShaderRecompiler::IR::NativeBinding(program.stage, kind);
			write.descriptorType = NativeDescriptorType(kind);
			write.descriptorCount = program.bindings.descriptor_counts[index];
			const auto image_start = image_cursor;
			if (ShaderRecompiler::IR::ImageBindingResourceClass(kind) !=
			    ShaderRecompiler::IR::ImageResourceClass::None) {
				image_starts[ShaderRecompiler::IR::ImageBindingIndex(kind)] = image_start;
				image_cursor += write.descriptorCount;
			} else {
				switch (kind) {
					case BindingKind::Buffers:
						write.pBufferInfo = descriptors.buffer_infos;
						break;
					case BindingKind::BdaPagetable:
					case BindingKind::FaultBuffer: {
						auto& cache = m_context.GetBufferCache();
						const auto* bda_buffer = kind == BindingKind::BdaPagetable
						                             ? cache.GetBdaPageTableBuffer()
						                             : cache.GetFaultBuffer();
						auto& view = address_buffers[kind == BindingKind::FaultBuffer];
						view = {bda_buffer->Handle(), 0, bda_buffer->Size()};
						write.pBufferInfo = &view;
						break;
					}
					case BindingKind::FlattenedSrt:
					case BindingKind::ShaderData:
					case BindingKind::SharedMemory:
					case BindingKind::Gds: {
						const vk::DescriptorBufferInfo* view = &descriptors.gds;
						if (kind == BindingKind::FlattenedSrt) {
							view = &descriptors.flattened_srt;
						} else if (kind == BindingKind::ShaderData) {
							view = &descriptors.shader_data_buffer;
						} else if (kind == BindingKind::SharedMemory) {
							view = &descriptors.shared_memory;
						}
						EXIT_IF(view->buffer == nullptr);
						write.pBufferInfo = view;
						break;
					}
					case BindingKind::Samplers:
						for (const auto sampler: descriptors.samplers) {
							m_descriptor_images[image_cursor++] = {sampler, nullptr, vk::ImageLayout::eUndefined};
						}
						break;
					case BindingKind::Count: EXIT("invalid descriptor binding kind");
				}
			}
			if (image_cursor != image_start) {
				write.pImageInfo = m_descriptor_images.data() + image_start;
			}
			m_descriptor_writes.push_back(write);
		}
		for (uint32_t i = 0; i < program.info.images.size(); ++i) {
			const auto& resource = program.info.images[i];
			const auto& texture = descriptors.images[i];
			if (resource.heap) continue;
			const auto kind = *ShaderRecompiler::IR::DescriptorBindingForImage(resource);
			const auto start = image_starts[ShaderRecompiler::IR::ImageBindingIndex(kind)] +
			                   resource.descriptor_index;
			for (uint32_t mip = 0; mip < resource.mip_count; ++mip) {
				m_descriptor_images[start + mip] = MakeImageInfo(texture, mip);
			}
		}

		if (program.bindings.UsesPushData()) {
			std::ranges::copy(prepared->shader_data,
			                  push_data.dwords.begin() + program.bindings.push_data_start_dword);
			has_push_data = true;
		}
	}

	if (has_push_data) {
		vk_buffer.pushConstants(pipeline.pipeline_layout, pipeline.push_stages, 0,
		                        sizeof(push_data), push_data.dwords.data());
	}

	if (!m_descriptor_writes.empty()) {
		if (pipeline.uses_push_descriptors) {
			vk_buffer.pushDescriptorSetKHR(pipeline_bind_point, pipeline.pipeline_layout, 0,
			                               static_cast<uint32_t>(m_descriptor_writes.size()),
			                               m_descriptor_writes.data());
		} else if (auto* const kept = prepared_bindings.size() == 1 ? prepared_bindings[0]->kept : nullptr;
		           kept != nullptr && (kept->layout == nullptr || kept->layout == pipeline.descriptor_set_layout)) {
			auto& device = m_context.GetGraphics().device;
			auto& memo   = *prepared_bindings[0]->kept_memo;
			const auto& program = prepared_bindings[0]->runtime->module->info;
			if (kept->set == nullptr) {
				std::vector<vk::DescriptorPoolSize> sizes;
				for (const auto& write: m_descriptor_writes) sizes.push_back({write.descriptorType, write.descriptorCount});
				vk::DescriptorPoolCreateInfo create {};
				create.maxSets       = 1;
				create.poolSizeCount = static_cast<uint32_t>(sizes.size());
				create.pPoolSizes    = sizes.data();
				EXIT_IF(device.createDescriptorPool(&create, nullptr, &kept->pool) != vk::Result::eSuccess);
				vk::DescriptorSetAllocateInfo allocate {};
				allocate.descriptorPool     = kept->pool;
				allocate.descriptorSetCount = 1;
				allocate.pSetLayouts        = &pipeline.descriptor_set_layout;
				EXIT_IF(device.allocateDescriptorSets(&allocate, &kept->set) != vk::Result::eSuccess);
				kept->layout      = pipeline.descriptor_set_layout;
				kept->set_version = 0;
			}
			const auto binding = ShaderRecompiler::IR::NativeBinding(program.stage, BindingKind::Buffers);
			const auto count   = m_descriptor_writes.size();
			const auto set_since = kept->set_version != memo.version ? memo.SinceVersion(kept->set_version) : memo.history.end();
			const bool whole_set = kept->set_version != memo.version && set_since == memo.history.end();
			for (size_t i = 0; i < count; ++i) {
				m_descriptor_writes[i].dstSet = kept->set;
				if (m_descriptor_writes[i].dstBinding != binding) continue;
				if (whole_set) {
					kept->set_version = memo.version;
					++g_bind_memo_stats.ring_sets;
					if (BindMemoCheck()) kept->shadow = memo.buffers;
					continue;
				}
				// The candidates are in the set. Only the normal buffers are new.
				auto write = m_descriptor_writes[i];
				write.descriptorCount = 1;
				m_descriptor_writes[i].descriptorCount = 0;
				// And what the patches since the set's version changed.
				if (set_since != memo.history.end()) ++g_bind_memo_stats.patch_sets;
				for (auto patch = set_since; patch != memo.history.end(); ++patch) {
					for (const auto index: patch->indices) {
						write.dstArrayElement = index;
						write.pBufferInfo     = &memo.buffers[index];
						m_descriptor_writes.push_back(write);
						if (BindMemoCheck()) kept->shadow[index] = memo.buffers[index];
					}
				}
				kept->set_version = memo.version;
				for (const auto resource: memo.normals) {
					const auto index      = program.info.buffers[resource].descriptor_index;
					write.dstArrayElement = index;
					write.pBufferInfo     = &memo.buffers[index];
					m_descriptor_writes.push_back(write);
					if (BindMemoCheck()) kept->shadow[index] = memo.buffers[index];
				}
				if (BindMemoCheck() && !std::ranges::equal(kept->shadow, memo.buffers)) {
					BindMemoDifference("kept set", 0, 0);
				}
			}
			std::erase_if(m_descriptor_writes, [](const auto& write) { return write.descriptorCount == 0; });
			const auto set_start = Common::StallReport::FastTime();
			device.updateDescriptorSets(static_cast<uint32_t>(m_descriptor_writes.size()), m_descriptor_writes.data(), 0,
			                            nullptr);
			if (whole_set) g_bind_memo_stats.set_ns += (Common::StallReport::FastTime() - set_start).count();
			vk_buffer.bindDescriptorSets(pipeline_bind_point, pipeline.pipeline_layout, 0, 1, &kept->set, 0, nullptr);
			kept->tick = m_context.GetCommandScheduler().CurrentTick();
		} else {
			const auto set = m_context.GetDescriptorHeap().Commit(pipeline.descriptor_set_layout);
			for (auto& write: m_descriptor_writes) {
				write.dstSet = set;
			}
			m_context.GetGraphics().device.updateDescriptorSets(
			    static_cast<uint32_t>(m_descriptor_writes.size()), m_descriptor_writes.data(), 0,
			    nullptr);
			vk_buffer.bindDescriptorSets(pipeline_bind_point, pipeline.pipeline_layout, 0, 1, &set,
			                             0, nullptr);
		}
	}
}

} // namespace Libs::Graphics
