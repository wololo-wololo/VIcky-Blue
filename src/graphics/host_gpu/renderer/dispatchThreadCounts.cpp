#include "graphics/host_gpu/renderer/dispatchThreadCounts.h"

#include "common/assert.h"
#include "gpu_blit_shaders/gpu_dispatch_thread_counts_spv.h"
#include "graphics/host_gpu/graphicContext.h"

#include <array>

namespace Libs::Graphics {

namespace {

struct Parameters {
	uint32_t group_size[3];
	uint32_t arguments_index;
	uint32_t groups_index;
	uint32_t extent_index;
};

constexpr uint32_t NoExtent = UINT32_MAX;

} // namespace

DispatchThreadCounts::DispatchThreadCounts(GraphicContext& graphics): m_graphics(graphics) {
	const vk::DescriptorSetLayoutBinding bindings[] {
	    {0, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute, nullptr},
	    {1, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute, nullptr},
	    {2, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute, nullptr},
	};
	vk::DescriptorSetLayoutCreateInfo layout_info {};
	layout_info.flags        = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR;
	layout_info.bindingCount = std::size(bindings);
	layout_info.pBindings    = bindings;
	RequireVulkanSuccess(
	    graphics.device.createDescriptorSetLayout(&layout_info, nullptr, &m_descriptor_layout),
	    "create dispatch thread count descriptor layout");

	const vk::PushConstantRange push_range {vk::ShaderStageFlagBits::eCompute, 0,
	                                        sizeof(Parameters)};
	vk::PipelineLayoutCreateInfo pipeline_layout_info {};
	pipeline_layout_info.setLayoutCount         = 1;
	pipeline_layout_info.pSetLayouts            = &m_descriptor_layout;
	pipeline_layout_info.pushConstantRangeCount = 1;
	pipeline_layout_info.pPushConstantRanges    = &push_range;
	RequireVulkanSuccess(
	    graphics.device.createPipelineLayout(&pipeline_layout_info, nullptr, &m_pipeline_layout),
	    "create dispatch thread count pipeline layout");

	m_pipeline = CreateComputePipeline(graphics.device, GPU_DISPATCH_THREAD_COUNTS_SPV,
	                                   m_pipeline_layout, "create dispatch thread count pipeline");
	SetVulkanObjectNameF(graphics.device, m_pipeline, "Dispatch Thread Counts");
}

DispatchThreadCounts::~DispatchThreadCounts() {
	m_graphics.device.destroyPipeline(m_pipeline, nullptr);
	m_graphics.device.destroyPipelineLayout(m_pipeline_layout, nullptr);
	m_graphics.device.destroyDescriptorSetLayout(m_descriptor_layout, nullptr);
}

void DispatchThreadCounts::Record(vk::CommandBuffer command, const vk::DescriptorBufferInfo& arguments,
                                  const vk::DescriptorBufferInfo& groups,
                                  const vk::DescriptorBufferInfo& extent,
                                  const uint32_t group_size[3]) {
	const auto alignment = m_graphics.StorageMinAlignment();
	EXIT_IF((alignment & (alignment - 1)) != 0 ||
	        ((arguments.offset | groups.offset | extent.offset) & 3u) != 0);
	const auto arguments_words = PlaceDispatchWords(arguments.offset, 3, alignment);
	const auto groups_words    = PlaceDispatchWords(groups.offset, 3, alignment);
	const bool has_extent      = extent.buffer != nullptr;
	const auto extent_words    = has_extent ? PlaceDispatchWords(extent.offset, 3, alignment)
	                                        : groups_words;

	const vk::DescriptorBufferInfo infos[] {
	    {arguments.buffer, arguments_words.offset, arguments_words.range},
	    {groups.buffer, groups_words.offset, groups_words.range},
	    {has_extent ? extent.buffer : groups.buffer, extent_words.offset, extent_words.range},
	};
	std::array<vk::WriteDescriptorSet, 3> writes {};
	for (uint32_t index = 0; index < writes.size(); ++index) {
		writes[index].dstBinding      = index;
		writes[index].descriptorCount = 1;
		writes[index].descriptorType  = vk::DescriptorType::eStorageBuffer;
		writes[index].pBufferInfo     = &infos[index];
	}
	const Parameters parameters {
	    .group_size      = {group_size[0], group_size[1], group_size[2]},
	    .arguments_index = arguments_words.index,
	    .groups_index    = groups_words.index,
	    .extent_index    = has_extent ? extent_words.index : NoExtent,
	};

	// The arguments may come from a shader, a transfer or a host upload just before.
	vk::MemoryBarrier before {};
	before.srcAccessMask = vk::AccessFlagBits::eShaderWrite | vk::AccessFlagBits::eTransferWrite |
	                       vk::AccessFlagBits::eHostWrite;
	before.dstAccessMask = vk::AccessFlagBits::eShaderRead;
	command.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader |
	                            vk::PipelineStageFlagBits::eTransfer |
	                            vk::PipelineStageFlagBits::eHost,
	                        vk::PipelineStageFlagBits::eComputeShader, {}, 1, &before, 0, nullptr,
	                        0, nullptr);
	command.bindPipeline(vk::PipelineBindPoint::eCompute, m_pipeline);
	command.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, m_pipeline_layout, 0, writes);
	command.pushConstants(m_pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0,
	                      sizeof(parameters), &parameters);
	command.dispatch(1, 1, 1);
	vk::MemoryBarrier after {};
	after.srcAccessMask = vk::AccessFlagBits::eShaderWrite;
	after.dstAccessMask = vk::AccessFlagBits::eIndirectCommandRead |
	                      vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eUniformRead;
	command.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
	                        vk::PipelineStageFlagBits::eDrawIndirect |
	                            vk::PipelineStageFlagBits::eComputeShader,
	                        {}, 1, &after, 0, nullptr, 0, nullptr);
}

} // namespace Libs::Graphics
