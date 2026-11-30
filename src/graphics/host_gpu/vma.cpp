#include "graphics/host_gpu/vulkanCommon.h"

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wnullability-completeness"
#pragma clang diagnostic ignored "-Wunused-private-field"
#pragma clang diagnostic ignored "-Wunused-variable"
#endif

#define VMA_IMPLEMENTATION
#include <vk_mem_alloc.h>

#if defined(__clang__)
#pragma clang diagnostic pop
#endif

#include "common/assert.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "graphics/host_gpu/graphicContext.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdlib>
#include <deque>
#include <map>
#include <mutex>
#include <tuple>
#include <utility>

#include <fmt/format.h>

namespace Libs::Graphics {

namespace {

// Deleted images, for the next image with the same create info (KYTY_IMAGE_POOL MB, default 0 = off).
// A reused image keeps its old contents where nothing is uploaded, so the pool is an opt-in.
// Their owners delete them after the GPU has finished with them.
class ImagePool {
public:
	using Key = std::tuple<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>;

	static Key MakeKey(vk::ImageCreateFlags flags, vk::ImageType type, vk::Format format, const vk::Extent3D& extent,
	                   uint32_t levels, uint32_t layers, uint32_t samples, vk::ImageUsageFlags usage) {
		return {static_cast<uint32_t>(static_cast<vk::ImageCreateFlags::MaskType>(flags)), static_cast<uint32_t>(type),
		        static_cast<uint32_t>(format), extent.width, extent.height, extent.depth, levels, layers, samples,
		        static_cast<uint32_t>(static_cast<vk::ImageUsageFlags::MaskType>(usage))};
	}

	static ImagePool& Get() {
		static ImagePool pool;
		return pool;
	}

	bool Enabled() const { return m_limit != 0; }

	bool Take(const Key& key, VkImage& image, VmaAllocation& allocation) {
		std::lock_guard lock(m_mutex);
		Report();
		const auto found = m_images.find(key);
		if (found == m_images.end()) {
			++m_misses;
			return false;
		}
		++m_hits;
		image      = found->second.image;
		allocation = found->second.allocation;
		m_bytes -= found->second.size;
		m_order.erase(found->second.order);
		m_images.erase(found);
		return true;
	}

	void Keep(VmaAllocator allocator, const Key& key, VkImage image, VmaAllocation allocation) {
		VmaAllocationInfo info {};
		vmaGetAllocationInfo(allocator, allocation, &info);
		std::lock_guard lock(m_mutex);
		const auto order = m_next++;
		const auto entry = m_images.emplace(key, Entry {image, allocation, info.size, order});
		m_order.emplace(order, entry);
		m_bytes += info.size;
		while (m_bytes > m_limit) DropOldest(allocator);
	}

	void Clear(VmaAllocator allocator) {
		std::lock_guard lock(m_mutex);
		while (!m_order.empty()) DropOldest(allocator);
	}

private:
	struct Entry {
		VkImage       image;
		VmaAllocation allocation;
		uint64_t      size, order;
	};

	ImagePool() {
		const char* value = std::getenv("KYTY_IMAGE_POOL");
		m_limit           = (value != nullptr ? std::strtoull(value, nullptr, 10) : 0ull) << 20u;
		Log::WriteToConsoleAndLog(fmt::format("Image pool: {} MB (KYTY_IMAGE_POOL)\n", m_limit >> 20u));
	}

	void DropOldest(VmaAllocator allocator) {
		const auto oldest = m_order.begin();
		const auto entry  = oldest->second;
		vmaDestroyImage(allocator, entry->second.image, entry->second.allocation);
		m_bytes -= entry->second.size;
		++m_dropped;
		m_images.erase(entry);
		m_order.erase(oldest);
	}

	void Report() {
		const auto now     = std::chrono::steady_clock::now();
		const auto seconds = std::chrono::duration<double>(now - m_report).count();
		if (seconds < 5.0) return;
		m_report = now;
		Log::WriteToConsoleAndLog(fmt::format("IMAGEPOOL {:.1f} s: {} reused, {} new, {} dropped | {} images, {} MB\n", seconds,
		                                      m_hits, m_misses, m_dropped, m_images.size(), m_bytes >> 20u));
		m_hits = m_misses = m_dropped = 0;
	}

	std::mutex                                              m_mutex;
	std::multimap<Key, Entry>                               m_images;
	std::map<uint64_t, std::multimap<Key, Entry>::iterator> m_order;
	uint64_t                                                m_bytes = 0, m_limit = 0, m_next = 0;
	uint64_t                                                m_hits = 0, m_misses = 0, m_dropped = 0;
	std::chrono::steady_clock::time_point                   m_report = std::chrono::steady_clock::now();
};

} // namespace

// Block-compressed images, which only textures use: the first to leave the video memory.
static VmaPool    g_cold_pool = nullptr;
static uint32_t   g_cold_type = UINT32_MAX;
static std::mutex g_cold_mutex;

static VmaPool ColdPool(VmaAllocator allocator, const vk::ImageCreateInfo& image_info) {
	std::lock_guard lock(g_cold_mutex);
	if (g_cold_type == UINT32_MAX) {
		VmaAllocationCreateInfo info {};
		info.usage         = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
		info.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
		if (vmaFindMemoryTypeIndexForImageInfo(allocator, static_cast<const VkImageCreateInfo*>(image_info), &info, &g_cold_type) !=
		    VK_SUCCESS) {
			g_cold_type = UINT32_MAX - 1;
			return nullptr;
		}
		VmaPoolCreateInfo pool {};
		pool.memoryTypeIndex = g_cold_type;
		pool.priority        = 0.1f;
		if (vmaCreatePool(allocator, &pool, &g_cold_pool) != VK_SUCCESS) g_cold_pool = nullptr;
	}
	return g_cold_pool;
}

bool GraphicContext::CreateAllocator() {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(instance == nullptr || physical_device == nullptr || device == nullptr ||
	        allocator != nullptr);

	VmaVulkanFunctions functions {};
	functions.vkGetInstanceProcAddr = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetInstanceProcAddr;
	functions.vkGetDeviceProcAddr   = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr;

	VmaAllocatorCreateInfo info {};
	info.instance         = instance;
	info.physicalDevice   = physical_device;
	info.device           = device;
	info.pVulkanFunctions = &functions;
	info.vulkanApiVersion = VULKAN_TARGET_API_VERSION;
	info.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
	if (memory_priority) info.flags |= VMA_ALLOCATOR_CREATE_EXT_MEMORY_PRIORITY_BIT;
	if (memory_budget_ext_enabled) {
		info.flags |= VMA_ALLOCATOR_CREATE_EXT_MEMORY_BUDGET_BIT;
	}

	// The default 256 MB blocks kept 2.5 GB of free space between the live allocations.
	const char*    block_text = std::getenv("KYTY_VMA_BLOCK_MB");
	const uint64_t block_mb   = block_text != nullptr ? std::strtoull(block_text, nullptr, 10) : 64;
	info.preferredLargeHeapBlockSize = block_mb << 20u;

	const auto result = static_cast<vk::Result>(vmaCreateAllocator(&info, &allocator));
	if (result != vk::Result::eSuccess) {
		LOGF("vmaCreateAllocator failed: %s\n", vk::to_string(result).c_str());
		return false;
	}
	return true;
}

void GraphicContext::DestroyAllocator() {
	if (allocator == nullptr) {
		return;
	}
	ImagePool::Get().Clear(allocator);
	if (g_cold_pool != nullptr) vmaDestroyPool(allocator, g_cold_pool);
	g_cold_pool = nullptr;
	vmaDestroyAllocator(allocator);
	allocator = nullptr;
}

void GraphicContext::LogMemoryBudget() const {
	if (allocator == nullptr || physical_device == nullptr) {
		return;
	}

	const auto& properties = physical_device_memory_properties;
	VmaBudget   budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	for (uint32_t i = 0; i < properties.memoryHeapCount; i++) {
		LOGF("VMA heap %u: usage=%" PRIu64 ", budget=%" PRIu64 ", allocation=%" PRIu64
		     ", blocks=%" PRIu64 "\n",
		     i, static_cast<uint64_t>(budgets[i].usage), static_cast<uint64_t>(budgets[i].budget),
		     static_cast<uint64_t>(budgets[i].statistics.allocationBytes),
		     static_cast<uint64_t>(budgets[i].statistics.blockBytes));
	}
}

uint64_t GraphicContext::GetDeviceMemoryUsage() const {
	if (!CanReportMemoryUsage() || allocator == nullptr) {
		return 0;
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	const bool discrete =
	    physical_device_properties.deviceType == vk::PhysicalDeviceType::eDiscreteGpu;
	uint64_t usage = 0;
	for (uint32_t heap = 0; heap < physical_device_memory_properties.memoryHeapCount; heap++) {
		const bool device_local =
		    static_cast<bool>(physical_device_memory_properties.memoryHeaps[heap].flags &
		                      vk::MemoryHeapFlagBits::eDeviceLocal);
		if (!discrete || device_local) {
			usage += budgets[heap].usage;
		}
	}
	return usage;
}

uint32_t GraphicContext::GetHeapUsage(std::span<HeapUsage, VK_MAX_MEMORY_HEAPS> heaps) const {
	if (allocator == nullptr) {
		return 0;
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	const auto count = physical_device_memory_properties.memoryHeapCount;
	for (uint32_t heap = 0; heap < count; heap++) {
		const auto& properties = physical_device_memory_properties.memoryHeaps[heap];
		heaps[heap] = {.usage        = budgets[heap].usage,
		               .budget       = budgets[heap].budget,
		               .allocations  = budgets[heap].statistics.allocationCount,
		               .block_bytes  = budgets[heap].statistics.blockBytes,
		               .used_bytes   = budgets[heap].statistics.allocationBytes,
		               .device_local = static_cast<bool>(properties.flags &
		                                                 vk::MemoryHeapFlagBits::eDeviceLocal)};
	}
	return count;
}

uint64_t GraphicContext::GetTotalMemoryBudget() const {
	if (allocator == nullptr) {
		return 0;
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	const bool discrete =
	    physical_device_properties.deviceType == vk::PhysicalDeviceType::eDiscreteGpu;
	uint64_t budget = 0;
	uint64_t local  = 0;
	uint64_t usage  = 0;
	for (uint32_t heap = 0; heap < physical_device_memory_properties.memoryHeapCount; heap++) {
		const auto& properties = physical_device_memory_properties.memoryHeaps[heap];
		const bool  device_local =
		    static_cast<bool>(properties.flags & vk::MemoryHeapFlagBits::eDeviceLocal);
		if (device_local) {
			local += properties.size;
		}
		if (!discrete || device_local) {
			budget += CanReportMemoryUsage() ? budgets[heap].budget : properties.size;
			usage += CanReportMemoryUsage() ? budgets[heap].usage : 0;
		}
	}
	if (discrete) {
		return budget - std::min<uint64_t>(budget / 8, 1024ull * 1024 * 1024);
	}
	constexpr uint64_t system_reserve = 8ull * 1024 * 1024 * 1024;
	const auto         available      = budget > usage ? budget - usage : uint64_t {0};
	return std::max(local, available > system_reserve ? available - system_reserve : uint64_t {0});
}

bool GraphicContext::CreateImage(const vk::ImageCreateInfo& image_info, VulkanImage& image) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(allocator == nullptr || image.image != nullptr || image.allocation != nullptr);

	VmaAllocationCreateInfo alloc_info {};
	alloc_info.flags = VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT;
	alloc_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
	if (memory_priority) {
		// Over the budget, but in the video memory.
		alloc_info.flags         = 0;
		alloc_info.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
		alloc_info.priority      = 1.0f;
		const bool cold          = image_info.format >= vk::Format::eBc1RgbUnormBlock && image_info.format <= vk::Format::eBc7SrgbBlock;
		if (cold) {
			alloc_info.pool     = ColdPool(allocator, image_info);
			alloc_info.priority = 0.1f;
		}
	}

	vk::Image::CType native_image = VK_NULL_HANDLE;
	auto&            pool         = ImagePool::Get();
	const auto       key          = ImagePool::MakeKey(image_info.flags, image_info.imageType, image_info.format, image_info.extent,
	                                                   image_info.mipLevels, image_info.arrayLayers,
	                                                   static_cast<uint32_t>(image_info.samples), image_info.usage);
	image.recyclable = pool.Enabled() && image_info.pNext == nullptr && image_info.tiling == vk::ImageTiling::eOptimal &&
	                   image_info.sharingMode == vk::SharingMode::eExclusive &&
	                   image_info.initialLayout == vk::ImageLayout::eUndefined;
	auto result = vk::Result::eSuccess;
	if (!image.recyclable || !pool.Take(key, native_image, image.allocation)) {
		const auto create = [&] {
			return static_cast<vk::Result>(
			    vmaCreateImage(allocator, static_cast<const vk::ImageCreateInfo::NativeType*>(image_info),
			                   &alloc_info, &native_image, &image.allocation, nullptr));
		};
		result = create();
		if (result != vk::Result::eSuccess && memory_priority) {
			alloc_info       = {};
			alloc_info.flags = VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT;
			alloc_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
			result           = create();
		}
		if (result != vk::Result::eSuccess && pool.Enabled()) {
			pool.Clear(allocator);
			result = create();
		}
	}
	image.image = native_image;
	if (result != vk::Result::eSuccess) {
		LogMemoryBudget();
		return false;
	}

	image.format     = image_info.format;
	image.image_type = image_info.imageType;
	image.extent     = image_info.extent;
	image.layers     = image_info.arrayLayers;
	image.mip_levels = image_info.mipLevels;
	image.samples    = static_cast<uint32_t>(image_info.samples);
	image.usage      = image_info.usage;
	image.flags      = image_info.flags;
	image.state      = {.layout = image_info.initialLayout};
	image.subresource_states.clear();

	return true;
}

void GraphicContext::DeleteImage(VulkanImage& image) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(allocator == nullptr || image.image == nullptr || image.allocation == nullptr);

	if (image.recyclable) {
		ImagePool::Get().Keep(allocator,
		                      ImagePool::MakeKey(image.flags, image.image_type, image.format, image.extent, image.mip_levels,
		                                         image.layers, image.samples, image.usage),
		                      image.image, image.allocation);
	} else {
		vmaDestroyImage(allocator, image.image, image.allocation);
	}
	image.image      = nullptr;
	image.allocation = nullptr;
}

} // namespace Libs::Graphics
