#include "graphics/host_gpu/renderer/pipeline/descriptorHeap.h"

#include "common/assert.h"
#include "common/profiler.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/masterSemaphore.h"

#include <algorithm>
#include <vector>

namespace Libs::Graphics {
namespace {

constexpr uint32_t   DescriptorHeapCount = 1024;
constexpr std::array DescriptorPoolSizes = {
    vk::DescriptorPoolSize {vk::DescriptorType::eStorageBuffer, 8192},
    vk::DescriptorPoolSize {vk::DescriptorType::eSampledImage, 8192},
    vk::DescriptorPoolSize {vk::DescriptorType::eStorageImage, 1024},
    vk::DescriptorPoolSize {vk::DescriptorType::eSampler, 1024},
};

} // namespace

DescriptorHeap::DescriptorHeap(GraphicContext& graphics, MasterSemaphore& master_semaphore)
    : m_graphics(graphics), m_master_semaphore(master_semaphore) {
	CreateDescriptorPool();
}

DescriptorHeap::~DescriptorHeap() {
	m_graphics.device.destroyDescriptorPool(m_current_pool, nullptr);
	for (const auto& [pool, tick]: m_pending_pools) {
		m_master_semaphore.Wait(tick);
		m_graphics.device.destroyDescriptorPool(pool, nullptr);
	}
	for (const auto& [layout, sets]: m_large_sets) {
		for (const auto& large: sets) {
			m_master_semaphore.Wait(large.tick);
			m_graphics.device.destroyDescriptorPool(large.pool, nullptr);
		}
	}
}

vk::DescriptorSet DescriptorHeap::CommitLarge(vk::DescriptorSetLayout                  layout,
                                              std::span<const vk::WriteDescriptorSet> writes) {
	auto& sets = m_large_sets[layout];
	if (!sets.empty()) {
		auto large = sets.front();
		if (!m_master_semaphore.IsFree(large.tick)) {
			m_master_semaphore.Refresh();
		}
		if (m_master_semaphore.IsFree(large.tick)) {
			large.tick = m_master_semaphore.CurrentTick();
			sets.pop_front();
			sets.push_back(large);
			return large.set;
		}
	}

	std::vector<vk::DescriptorPoolSize> sizes;
	sizes.reserve(writes.size());
	for (const auto& write: writes) {
		if (write.descriptorCount != 0) {
			sizes.emplace_back(write.descriptorType, write.descriptorCount);
		}
	}
	LargeSet                     large;
	vk::DescriptorPoolCreateInfo create {};
	create.maxSets       = 1;
	create.poolSizeCount = static_cast<uint32_t>(sizes.size());
	create.pPoolSizes    = sizes.data();
	EXIT_IF(m_graphics.device.createDescriptorPool(&create, nullptr, &large.pool) !=
	        vk::Result::eSuccess);
	vk::DescriptorSetAllocateInfo allocate {};
	allocate.descriptorPool     = large.pool;
	allocate.descriptorSetCount = 1;
	allocate.pSetLayouts        = &layout;
	EXIT_IF(m_graphics.device.allocateDescriptorSets(&allocate, &large.set) !=
	        vk::Result::eSuccess);
	large.tick = m_master_semaphore.CurrentTick();
	sets.push_back(large);
	m_large_set_count++;
	return large.set;
}

vk::DescriptorSet DescriptorHeap::Commit(vk::DescriptorSetLayout                  layout,
                                         std::span<const vk::WriteDescriptorSet> writes) {
	KYTY_PROFILER_FUNCTION();
	uint32_t descriptor_count = 0;
	for (const auto& write: writes) {
		descriptor_count += write.descriptorCount;
	}
	if (descriptor_count >= LargeSetDescriptors) {
		return CommitLarge(layout, writes);
	}
	auto& batch = m_sets[layout];
	if (batch.size != 0) {
		return batch.sets[--batch.size];
	}

	const auto batch_size = std::clamp(MaxBatchDescriptors / std::max(descriptor_count, 1u), 1u,
	                                   DescriptorSetBatch);
	std::array<vk::DescriptorSetLayout, DescriptorSetBatch> layouts;
	layouts.fill(layout);
	vk::DescriptorSetAllocateInfo allocate {};
	allocate.descriptorPool     = m_current_pool;
	allocate.descriptorSetCount = batch_size;
	allocate.pSetLayouts        = layouts.data();
	const auto result = m_graphics.device.allocateDescriptorSets(&allocate, batch.sets.data());
	if (result == vk::Result::eSuccess) {
		batch.size = batch_size;
		return batch.sets[--batch.size];
	}
	EXIT_IF(result != vk::Result::eErrorOutOfPoolMemory &&
	        result != vk::Result::eErrorFragmentedPool);

	// A failed multi-set allocation can leave a pool unable to allocate even one set until it is
	// reset, so the rest of this pool and a fresh one are filled one set per call.
	const auto fill = [&](Batch& target) {
		while (target.size < batch_size &&
		       m_graphics.device.allocateDescriptorSets(&allocate, &target.sets[target.size]) ==
		           vk::Result::eSuccess) {
			target.size++;
		}
		return target.size != 0;
	};
	allocate.descriptorSetCount = 1;
	if (fill(batch)) {
		return batch.sets[--batch.size];
	}

	m_pending_pools.emplace_back(m_current_pool, m_master_semaphore.CurrentTick());
	m_master_semaphore.Refresh();
	if (const auto& [pool, tick] = m_pending_pools.front(); m_master_semaphore.IsFree(tick)) {
		m_current_pool = pool;
		m_pending_pools.pop_front();
		EXIT_IF(m_graphics.device.resetDescriptorPool(m_current_pool, {}) != vk::Result::eSuccess);
	} else {
		CreateDescriptorPool();
	}

	m_sets.clear();
	auto& fresh_batch       = m_sets[layout];
	allocate.descriptorPool = m_current_pool;
	EXIT_IF(!fill(fresh_batch));
	return fresh_batch.sets[--fresh_batch.size];
}

void DescriptorHeap::CreateDescriptorPool() {
	vk::DescriptorPoolCreateInfo create {};
	create.maxSets       = DescriptorHeapCount;
	create.poolSizeCount = static_cast<uint32_t>(DescriptorPoolSizes.size());
	create.pPoolSizes    = DescriptorPoolSizes.data();
	EXIT_IF(m_graphics.device.createDescriptorPool(&create, nullptr, &m_current_pool) !=
	        vk::Result::eSuccess);
}

} // namespace Libs::Graphics
