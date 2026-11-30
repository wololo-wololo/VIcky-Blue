#include "graphics/host_gpu/renderer/pipeline/descriptorHeap.h"

#include "common/assert.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/masterSemaphore.h"

#include <algorithm>
#include <fmt/format.h>

namespace Libs::Graphics {
namespace {

constexpr uint32_t   DescriptorHeapCount = 4096;
constexpr std::array DescriptorPoolSizes = {
    vk::DescriptorPoolSize {vk::DescriptorType::eStorageBuffer, 16384},
    vk::DescriptorPoolSize {vk::DescriptorType::eSampledImage, 16384},
    vk::DescriptorPoolSize {vk::DescriptorType::eStorageImage, 4096},
    vk::DescriptorPoolSize {vk::DescriptorType::eSampler, 4096},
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
}

vk::DescriptorSet DescriptorHeap::Commit(vk::DescriptorSetLayout layout) {
	KYTY_PROFILER_FUNCTION();
	++m_commits;
	if ((m_commits & 1023u) == 0) Report();
	auto& batch = m_sets[layout];
	if (batch.size != 0) {
		return batch.sets[--batch.size];
	}

	std::array<vk::DescriptorSetLayout, DescriptorSetBatch> layouts;
	layouts.fill(layout);
	vk::DescriptorSetAllocateInfo allocate {};
	allocate.descriptorPool     = m_current_pool;
	// A layout's batches grow while one pool lasts: a fixed 32 sets for each of about 1000 layouts
	// fills a pool with sets that nobody takes.
	const auto wanted           = std::min(batch.next, DescriptorSetBatch);
	allocate.descriptorSetCount = wanted;
	allocate.pSetLayouts        = layouts.data();
	const auto result = m_graphics.device.allocateDescriptorSets(&allocate, batch.sets.data());
	if (result == vk::Result::eSuccess) {
		batch.size = wanted;
		batch.next = wanted * 2;
		m_allocated += wanted;
		return batch.sets[--batch.size];
	}
	EXIT_IF(result != vk::Result::eErrorOutOfPoolMemory &&
	        result != vk::Result::eErrorFragmentedPool);

	// A failed multi-set allocation can leave a pool unable to allocate even one set until it is
	// reset, so the rest of this pool and a fresh one are filled one set per call.
	const auto fill = [&](Batch& target) {
		const auto limit = std::clamp(target.next, 1u, DescriptorSetBatch);
		while (target.size < limit &&
		       m_graphics.device.allocateDescriptorSets(&allocate, &target.sets[target.size]) ==
		           vk::Result::eSuccess) {
			target.size++;
			++m_allocated;
		}
		return target.size != 0;
	};
	allocate.descriptorSetCount = 1;
	if (fill(batch)) {
		return batch.sets[--batch.size];
	}

	++m_switches;
	m_pending_pools.emplace_back(m_current_pool, m_master_semaphore.CurrentTick());
	m_master_semaphore.Refresh();
	if (const auto& [pool, tick] = m_pending_pools.front(); m_master_semaphore.IsFree(tick)) {
		m_current_pool = pool;
		m_pending_pools.pop_front();
		EXIT_IF(m_graphics.device.resetDescriptorPool(m_current_pool, {}) != vk::Result::eSuccess);
	} else {
		CreateDescriptorPool();
	}

	for (auto& [other_layout, other]: m_sets) {
		other.size = 0;
		other.next = std::max(std::min(other.next, DescriptorSetBatch) / 4, 1u);
	}
	auto& fresh_batch       = m_sets[layout];
	allocate.descriptorPool = m_current_pool;
	EXIT_IF(!fill(fresh_batch));
	return fresh_batch.sets[--fresh_batch.size];
}

void DescriptorHeap::Report() {
	const auto now     = std::chrono::steady_clock::now();
	const auto seconds = std::chrono::duration<double>(now - m_report).count();
	if (seconds < 5.0) return;
	m_report = now;
	Log::WriteToConsoleAndLog(fmt::format("DESCPOOL {:.1f} s: {} sets used, {} allocated, {} pool changes, {} pools made | {} pools, {} layouts\n",
	                                      seconds, m_commits, m_allocated, m_switches, m_created, m_pools, m_sets.size()));
	m_commits = m_allocated = m_switches = m_created = 0;
}

void DescriptorHeap::CreateDescriptorPool() {
	++m_created;
	++m_pools;
	vk::DescriptorPoolCreateInfo create {};
	create.maxSets       = DescriptorHeapCount;
	create.poolSizeCount = static_cast<uint32_t>(DescriptorPoolSizes.size());
	create.pPoolSizes    = DescriptorPoolSizes.data();
	EXIT_IF(m_graphics.device.createDescriptorPool(&create, nullptr, &m_current_pool) !=
	        vk::Result::eSuccess);
}

} // namespace Libs::Graphics
