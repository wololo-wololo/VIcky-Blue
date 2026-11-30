#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BLITHELPER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BLITHELPER_H_

#include "common/common.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <array>
#include <compare>
#include <memory>
#include <vector>

namespace Libs::Graphics {

class CommandScheduler;
class Image;
struct GraphicContext;

class BlitHelper final {
public:
	inline static constexpr auto ColorToMsDepthLayout =
	    vk::ImageLayout::eDepthStencilAttachmentOptimal;

	BlitHelper(GraphicContext& graphics, CommandScheduler& scheduler);
	~BlitHelper();
	KYTY_CLASS_NO_COPY(BlitHelper);

	void ReinterpretColorAsMsDepth(Image& source, Image& destination);
	// Copies image's texel (0, 0) for FillTarget, which records a draw that fills the bound
	// single-sample color target with it.
	void CopyFillTexel(Image& image, vk::Format format, uint32_t level, uint32_t layer);
	void FillTarget(vk::Format format, vk::Rect2D area);
	void CopyAtomicShadow(vk::ImageView source, vk::ImageView destination, vk::Extent3D extent,
	                      uint32_t bits, bool to_shadow, bool is_3d);

private:
	struct Fill;
	struct PipelineKey {
		uint32_t   samples = 1;
		vk::Format format  = vk::Format::eUndefined;

		auto operator<=>(const PipelineKey&) const = default;
	};

	struct Pipeline {
		PipelineKey  key;
		vk::Pipeline handle = nullptr;
	};

	[[nodiscard]] vk::Pipeline GetPipeline(PipelineKey key);
	[[nodiscard]] Fill&        GetFill(vk::Format format);
	[[nodiscard]] vk::Pipeline GetAtomicShadowPipeline(uint32_t bits, bool to_shadow, bool is_3d);

	GraphicContext&         m_graphics;
	CommandScheduler&       m_scheduler;
	vk::DescriptorSetLayout m_descriptor_layout = nullptr;
	vk::PipelineLayout      m_pipeline_layout   = nullptr;
	vk::ShaderModule        m_vertex_shader     = nullptr;
	vk::ShaderModule        m_fragment_shader   = nullptr;
	std::vector<Pipeline>   m_pipelines;
	std::vector<std::unique_ptr<Fill>> m_fills;
	vk::DescriptorSetLayout          m_atomic_shadow_descriptor_layout = nullptr;
	vk::PipelineLayout               m_atomic_shadow_pipeline_layout   = nullptr;
	std::array<vk::Pipeline, 8>      m_atomic_shadow_pipelines {};
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BLITHELPER_H_
