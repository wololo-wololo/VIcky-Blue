#include "graphics/host_gpu/commandRecorder.h"

#include "common/assert.h"
#include "common/logging/log.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <type_traits>

#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#endif

namespace Libs::Graphics::CommandRecorder {

namespace {

void Pause() {
#if defined(_M_X64) || defined(__x86_64__)
	_mm_pause();
#endif
}

using Clock = std::chrono::steady_clock;

struct Record {
	void (*run)(Record* record) = nullptr;
	std::atomic<Record*> next   = nullptr;
	uint64_t             chunk  = 0;
};

struct Chunk {
	std::unique_ptr<uint8_t[]> data;
	size_t                     size = 0;
	uint64_t                   id   = 0;
};

constexpr size_t ChunkSize   = 1u << 20u;
constexpr size_t MaxChunks   = 64;
constexpr size_t PublishStep = 24;

thread_local bool t_deferred = false;

// One producer (the GPU thread), one consumer.
class Recorder {
public:
	Recorder(): m_tail(&m_first), m_worker_at(&m_first) {}

	void Start() {
		std::thread([this] { Run(); }).detach();
	}

	// Memory that lives until the next Push'ed record ran.
	void* Alloc(size_t size) {
		size = (size + 15u) & ~size_t {15u};
		if (m_chunks.empty() || m_used + size > m_chunks.back().size) NextChunk(size);
		auto* p = m_chunks.back().data.get() + m_used;
		m_used += size;
		return p;
	}

	template <class T>
	T* Copy(const T* from, size_t count) {
		static_assert(std::is_trivially_copyable_v<T>);
		if (from == nullptr || count == 0) return nullptr;
		auto* to = static_cast<T*>(Alloc(sizeof(T) * count));
		std::memcpy(to, from, sizeof(T) * count);
		return to;
	}

	template <class F>
	void Push(F&& function) {
		using Function = std::decay_t<F>;
		static_assert(std::is_trivially_destructible_v<Function>);
		struct Call: Record {
			explicit Call(const Function& f): function(f) {}
			Function function;
		};
		static_assert(alignof(Call) <= 16u);
		auto* call  = new (Alloc(sizeof(Call))) Call(function);
		call->run   = [](Record* record) { static_cast<Call*>(record)->function(); };
		call->chunk = m_chunks.back().id;
		if (m_last == nullptr) {
			m_pending = call;
		} else {
			m_last->next.store(call, std::memory_order_relaxed);
		}
		m_last = call;
		++m_pushed;
		if (++m_unpublished >= PublishStep) Publish();
	}

	void Publish() {
		if (m_last == nullptr) return;
		m_published.store(m_pushed, std::memory_order_relaxed);
		m_tail->next.store(m_pending, std::memory_order_seq_cst);
		m_tail        = m_last;
		m_last        = nullptr;
		m_pending     = nullptr;
		m_unpublished = 0;
		if (m_asleep.load(std::memory_order_seq_cst) != 0) {
			m_asleep.store(0, std::memory_order_seq_cst);
			m_asleep.notify_one();
		}
		Report();
	}

	// Any thread.
	void WaitDone(uint64_t target) {
		if (m_done.load(std::memory_order_acquire) >= target) return;
		const auto start = Clock::now();
		for (uint32_t spin = 0; m_done.load(std::memory_order_acquire) < target; ++spin) {
			if (spin < 2000u) {
				Pause();
			} else {
				std::this_thread::yield();
			}
		}
		m_drain_ns.fetch_add((Clock::now() - start).count(), std::memory_order_relaxed);
		m_drains.fetch_add(1, std::memory_order_relaxed);
	}
	uint64_t Published() const { return m_published.load(std::memory_order_acquire); }

	void NoteDirect(const char* name) {
		m_direct.fetch_add(1, std::memory_order_relaxed);
		m_direct_name.store(name, std::memory_order_relaxed);
	}

private:
	void NextChunk(size_t size) {
		size = std::max(size, ChunkSize);
		for (;;) {
			const auto free_below = m_free_below.load(std::memory_order_acquire);
			while (m_chunks.size() > 1 && m_chunks.front().id < free_below && m_chunks.front().size != ChunkSize) {
				m_chunks.pop_front(); // A large one.
			}
			if (size == ChunkSize && m_chunks.size() > 1 && m_chunks.front().id < free_below) {
				auto chunk = std::move(m_chunks.front());
				m_chunks.pop_front();
				chunk.id = ++m_chunk_id;
				m_chunks.push_back(std::move(chunk));
				m_used = 0;
				return;
			}
			if (m_chunks.size() < MaxChunks) break;
			// Too far behind: the recorder thread frees chunks when it has run what is published.
			Publish();
			WaitDone(Published());
			if (m_free_below.load(std::memory_order_acquire) <= m_chunks.front().id) break;
			if (size != ChunkSize) m_chunks.pop_front();
		}
		Chunk chunk;
		chunk.data = std::make_unique_for_overwrite<uint8_t[]>(size);
		chunk.size = size;
		chunk.id   = ++m_chunk_id;
		m_chunks.push_back(std::move(chunk));
		m_used = 0;
	}

	void Run() {
		auto*    at    = m_worker_at;
		uint64_t done  = 0;
		uint64_t chunk = 0;
		for (;;) {
			auto* next = at->next.load(std::memory_order_acquire);
			// Spin for a moment: the GPU thread makes a command each few microseconds.
			for (uint32_t spin = 0; spin < 4000u && next == nullptr; ++spin) {
				Pause();
				next = at->next.load(std::memory_order_acquire);
			}
			while (next == nullptr) {
				m_asleep.store(1, std::memory_order_seq_cst);
				next = at->next.load(std::memory_order_seq_cst);
				if (next != nullptr) {
					m_asleep.store(0, std::memory_order_seq_cst);
					break;
				}
				m_asleep.wait(1, std::memory_order_seq_cst);
				next = at->next.load(std::memory_order_acquire);
			}
			const auto start = Clock::now();
			do {
				next->run(next);
				at = next;
				if (at->chunk != chunk) {
					chunk = at->chunk;
					m_free_below.store(chunk, std::memory_order_release);
				}
				m_done.store(++done, std::memory_order_release);
				next = at->next.load(std::memory_order_acquire);
			} while (next != nullptr);
			m_busy_ns.fetch_add((Clock::now() - start).count(), std::memory_order_relaxed);
		}
	}

	void Report() {
		if ((++m_reports & 255u) != 0) return;
		const auto now = Clock::now();
		if (now - m_report < std::chrono::seconds(5)) return;
		const auto seconds = std::chrono::duration<double>(now - m_report).count();
		m_report           = now;
		Log::WriteToConsoleAndLog(fmt::format(
		    "RECORDER {:.1f} s: {} calls, thread busy {:.0f} ms, waits for it {} in {:.0f} ms, direct {} ({}), {} chunks\n",
		    seconds, m_pushed - m_reported, static_cast<double>(m_busy_ns.exchange(0)) / 1e6, m_drains.exchange(0),
		    static_cast<double>(m_drain_ns.exchange(0)) / 1e6, m_direct.exchange(0), m_direct_name.load(), m_chunks.size()));
		m_reported = m_pushed;
	}

	// Producer.
	Record            m_first;
	Record*           m_tail        = nullptr;
	Record*           m_pending     = nullptr;
	Record*           m_last        = nullptr;
	size_t            m_unpublished = 0;
	uint64_t          m_pushed      = 0;
	std::deque<Chunk> m_chunks;
	size_t            m_used     = 0;
	uint64_t          m_chunk_id = 0;
	uint64_t          m_reports  = 0;
	uint64_t          m_reported = 0;
	Clock::time_point m_report   = Clock::now();

	Record* m_worker_at = nullptr;

	alignas(64) std::atomic<uint64_t> m_published {0};
	alignas(64) std::atomic<uint64_t> m_done {0};
	std::atomic<uint64_t> m_free_below {0};
	alignas(64) std::atomic<uint32_t> m_asleep {0};
	std::atomic<int64_t>     m_busy_ns {0};
	std::atomic<int64_t>     m_drain_ns {0};
	std::atomic<uint64_t>    m_drains {0};
	std::atomic<uint64_t>    m_direct {0};
	std::atomic<const char*> m_direct_name {"none"};
};

Recorder* g_recorder = nullptr; // Never deleted: its thread has no end.
// The queues are used by the recorder thread and by the threads that call directly.
std::mutex g_queue_mutex;

// A call that cannot be copied: run it here, after all the others.
void Direct(const char* name) {
	Drain();
	g_recorder->NoteDirect(name);
}

#define RECORD_ORIGINAL(NAME) PFN_vk##NAME o_##NAME = nullptr;

// Plain values only.
#define RECORD_PLAIN(NAME, PARAMS, ARGS)                                                           \
	RECORD_ORIGINAL(NAME)                                                                          \
	VKAPI_ATTR void VKAPI_CALL NAME PARAMS {                                                       \
		if (!t_deferred) {                                                                         \
			o_##NAME ARGS;                                                                         \
			return;                                                                                \
		}                                                                                          \
		g_recorder->Push([=] { o_##NAME ARGS; });                                                  \
	}

// One array.
#define RECORD_ARRAY(NAME, PARAMS, ARGS, POINTER, COUNT)                                           \
	RECORD_ORIGINAL(NAME)                                                                          \
	VKAPI_ATTR void VKAPI_CALL NAME PARAMS {                                                       \
		if (!t_deferred) {                                                                         \
			o_##NAME ARGS;                                                                         \
			return;                                                                                \
		}                                                                                          \
		POINTER = g_recorder->Copy(POINTER, COUNT);                                                \
		g_recorder->Push([=] { o_##NAME ARGS; });                                                  \
	}

// clang-format off
RECORD_PLAIN(CmdBeginQuery, (VkCommandBuffer c, VkQueryPool p, uint32_t q, VkQueryControlFlags f), (c, p, q, f))
RECORD_PLAIN(CmdEndQuery, (VkCommandBuffer c, VkQueryPool p, uint32_t q), (c, p, q))
RECORD_PLAIN(CmdResetQueryPool, (VkCommandBuffer c, VkQueryPool p, uint32_t f, uint32_t n), (c, p, f, n))
RECORD_PLAIN(CmdWriteTimestamp, (VkCommandBuffer c, VkPipelineStageFlagBits s, VkQueryPool p, uint32_t q), (c, s, p, q))
RECORD_PLAIN(CmdEndRendering, (VkCommandBuffer c), (c))
RECORD_PLAIN(CmdEndConditionalRenderingEXT, (VkCommandBuffer c), (c))
RECORD_PLAIN(CmdBindIndexBuffer, (VkCommandBuffer c, VkBuffer b, VkDeviceSize o, VkIndexType t), (c, b, o, t))
RECORD_PLAIN(CmdBindPipeline, (VkCommandBuffer c, VkPipelineBindPoint p, VkPipeline v), (c, p, v))
RECORD_PLAIN(CmdDispatch, (VkCommandBuffer c, uint32_t x, uint32_t y, uint32_t z), (c, x, y, z))
RECORD_PLAIN(CmdDispatchBase, (VkCommandBuffer c, uint32_t a, uint32_t b, uint32_t d, uint32_t x, uint32_t y, uint32_t z), (c, a, b, d, x, y, z))
RECORD_PLAIN(CmdDispatchIndirect, (VkCommandBuffer c, VkBuffer b, VkDeviceSize o), (c, b, o))
RECORD_PLAIN(CmdDraw, (VkCommandBuffer c, uint32_t v, uint32_t i, uint32_t fv, uint32_t fi), (c, v, i, fv, fi))
RECORD_PLAIN(CmdDrawIndexed, (VkCommandBuffer c, uint32_t n, uint32_t i, uint32_t f, int32_t v, uint32_t fi), (c, n, i, f, v, fi))
RECORD_PLAIN(CmdDrawIndirect, (VkCommandBuffer c, VkBuffer b, VkDeviceSize o, uint32_t n, uint32_t s), (c, b, o, n, s))
RECORD_PLAIN(CmdDrawIndexedIndirect, (VkCommandBuffer c, VkBuffer b, VkDeviceSize o, uint32_t n, uint32_t s), (c, b, o, n, s))
RECORD_PLAIN(CmdDrawMeshTasksEXT, (VkCommandBuffer c, uint32_t x, uint32_t y, uint32_t z), (c, x, y, z))
RECORD_PLAIN(CmdFillBuffer, (VkCommandBuffer c, VkBuffer b, VkDeviceSize o, VkDeviceSize s, uint32_t d), (c, b, o, s, d))
RECORD_PLAIN(CmdSetAttachmentFeedbackLoopEnableEXT, (VkCommandBuffer c, VkImageAspectFlags a), (c, a))
RECORD_PLAIN(CmdSetCullMode, (VkCommandBuffer c, VkCullModeFlags m), (c, m))
RECORD_PLAIN(CmdSetDepthBias, (VkCommandBuffer c, float a, float b, float s), (c, a, b, s))
RECORD_PLAIN(CmdSetDepthBiasEnable, (VkCommandBuffer c, VkBool32 v), (c, v))
RECORD_PLAIN(CmdSetDepthBounds, (VkCommandBuffer c, float a, float b), (c, a, b))
RECORD_PLAIN(CmdSetDepthBoundsTestEnable, (VkCommandBuffer c, VkBool32 v), (c, v))
RECORD_PLAIN(CmdSetDepthCompareOp, (VkCommandBuffer c, VkCompareOp v), (c, v))
RECORD_PLAIN(CmdSetDepthTestEnable, (VkCommandBuffer c, VkBool32 v), (c, v))
RECORD_PLAIN(CmdSetDepthWriteEnable, (VkCommandBuffer c, VkBool32 v), (c, v))
RECORD_PLAIN(CmdSetFrontFace, (VkCommandBuffer c, VkFrontFace v), (c, v))
RECORD_PLAIN(CmdSetLineWidth, (VkCommandBuffer c, float v), (c, v))
RECORD_PLAIN(CmdSetStencilCompareMask, (VkCommandBuffer c, VkStencilFaceFlags f, uint32_t v), (c, f, v))
RECORD_PLAIN(CmdSetStencilOp, (VkCommandBuffer c, VkStencilFaceFlags f, VkStencilOp a, VkStencilOp b, VkStencilOp d, VkCompareOp e), (c, f, a, b, d, e))
RECORD_PLAIN(CmdSetStencilReference, (VkCommandBuffer c, VkStencilFaceFlags f, uint32_t v), (c, f, v))
RECORD_PLAIN(CmdSetStencilTestEnable, (VkCommandBuffer c, VkBool32 v), (c, v))
RECORD_PLAIN(CmdSetStencilWriteMask, (VkCommandBuffer c, VkStencilFaceFlags f, uint32_t v), (c, f, v))

RECORD_ARRAY(CmdSetScissor, (VkCommandBuffer c, uint32_t f, uint32_t n, const VkRect2D* p), (c, f, n, p), p, n)
RECORD_ARRAY(CmdSetScissorWithCount, (VkCommandBuffer c, uint32_t n, const VkRect2D* p), (c, n, p), p, n)
RECORD_ARRAY(CmdSetViewport, (VkCommandBuffer c, uint32_t f, uint32_t n, const VkViewport* p), (c, f, n, p), p, n)
RECORD_ARRAY(CmdSetViewportWithCount, (VkCommandBuffer c, uint32_t n, const VkViewport* p), (c, n, p), p, n)
RECORD_ARRAY(CmdBlitImage, (VkCommandBuffer c, VkImage s, VkImageLayout sl, VkImage d, VkImageLayout dl, uint32_t n, const VkImageBlit* p, VkFilter f), (c, s, sl, d, dl, n, p, f), p, n)
RECORD_ARRAY(CmdResolveImage, (VkCommandBuffer c, VkImage s, VkImageLayout sl, VkImage d, VkImageLayout dl, uint32_t n, const VkImageResolve* p), (c, s, sl, d, dl, n, p), p, n)
RECORD_ARRAY(CmdCopyImage, (VkCommandBuffer c, VkImage s, VkImageLayout sl, VkImage d, VkImageLayout dl, uint32_t n, const VkImageCopy* p), (c, s, sl, d, dl, n, p), p, n)
RECORD_ARRAY(CmdCopyBuffer, (VkCommandBuffer c, VkBuffer s, VkBuffer d, uint32_t n, const VkBufferCopy* p), (c, s, d, n, p), p, n)
RECORD_ARRAY(CmdCopyBufferToImage, (VkCommandBuffer c, VkBuffer s, VkImage d, VkImageLayout l, uint32_t n, const VkBufferImageCopy* p), (c, s, d, l, n, p), p, n)
RECORD_ARRAY(CmdCopyImageToBuffer, (VkCommandBuffer c, VkImage s, VkImageLayout l, VkBuffer d, uint32_t n, const VkBufferImageCopy* p), (c, s, l, d, n, p), p, n)
// clang-format on

RECORD_ORIGINAL(CmdSetBlendConstants)
VKAPI_ATTR void VKAPI_CALL CmdSetBlendConstants(VkCommandBuffer c, const float values[4]) {
	if (!t_deferred) return o_CmdSetBlendConstants(c, values);
	const std::array<float, 4> v {values[0], values[1], values[2], values[3]};
	g_recorder->Push([=] { o_CmdSetBlendConstants(c, v.data()); });
}

RECORD_ORIGINAL(CmdBeginConditionalRenderingEXT)
VKAPI_ATTR void VKAPI_CALL CmdBeginConditionalRenderingEXT(VkCommandBuffer c, const VkConditionalRenderingBeginInfoEXT* info) {
	if (!t_deferred) return o_CmdBeginConditionalRenderingEXT(c, info);
	if (info->pNext != nullptr) {
		Direct("CmdBeginConditionalRenderingEXT");
		return o_CmdBeginConditionalRenderingEXT(c, info);
	}
	g_recorder->Push([c, v = *info] { o_CmdBeginConditionalRenderingEXT(c, &v); });
}

RECORD_ORIGINAL(CmdBeginRendering)
VKAPI_ATTR void VKAPI_CALL CmdBeginRendering(VkCommandBuffer c, const VkRenderingInfo* info) {
	if (!t_deferred) return o_CmdBeginRendering(c, info);
	bool plain = info->pNext == nullptr;
	for (uint32_t i = 0; plain && i < info->colorAttachmentCount; ++i) plain = info->pColorAttachments[i].pNext == nullptr;
	if (info->pDepthAttachment != nullptr && info->pDepthAttachment->pNext != nullptr) plain = false;
	if (info->pStencilAttachment != nullptr && info->pStencilAttachment->pNext != nullptr) plain = false;
	if (!plain) {
		Direct("CmdBeginRendering");
		return o_CmdBeginRendering(c, info);
	}
	auto v               = *info;
	v.pColorAttachments  = g_recorder->Copy(info->pColorAttachments, info->colorAttachmentCount);
	v.pDepthAttachment   = g_recorder->Copy(info->pDepthAttachment, 1);
	v.pStencilAttachment = g_recorder->Copy(info->pStencilAttachment, 1);
	g_recorder->Push([c, v] { o_CmdBeginRendering(c, &v); });
}

RECORD_ORIGINAL(CmdBindDescriptorSets)
VKAPI_ATTR void VKAPI_CALL CmdBindDescriptorSets(VkCommandBuffer c, VkPipelineBindPoint p, VkPipelineLayout l, uint32_t first,
                                                 uint32_t count, const VkDescriptorSet* sets, uint32_t dynamic,
                                                 const uint32_t* offsets) {
	if (!t_deferred) return o_CmdBindDescriptorSets(c, p, l, first, count, sets, dynamic, offsets);
	sets    = g_recorder->Copy(sets, count);
	offsets = g_recorder->Copy(offsets, dynamic);
	g_recorder->Push([=] { o_CmdBindDescriptorSets(c, p, l, first, count, sets, dynamic, offsets); });
}

RECORD_ORIGINAL(CmdBindVertexBuffers2)
VKAPI_ATTR void VKAPI_CALL CmdBindVertexBuffers2(VkCommandBuffer c, uint32_t first, uint32_t count, const VkBuffer* buffers,
                                                 const VkDeviceSize* offsets, const VkDeviceSize* sizes,
                                                 const VkDeviceSize* strides) {
	if (!t_deferred) return o_CmdBindVertexBuffers2(c, first, count, buffers, offsets, sizes, strides);
	buffers = g_recorder->Copy(buffers, count);
	offsets = g_recorder->Copy(offsets, count);
	sizes   = g_recorder->Copy(sizes, count);
	strides = g_recorder->Copy(strides, count);
	g_recorder->Push([=] { o_CmdBindVertexBuffers2(c, first, count, buffers, offsets, sizes, strides); });
}

RECORD_ORIGINAL(CmdClearAttachments)
VKAPI_ATTR void VKAPI_CALL CmdClearAttachments(VkCommandBuffer c, uint32_t n, const VkClearAttachment* a, uint32_t m,
                                               const VkClearRect* r) {
	if (!t_deferred) return o_CmdClearAttachments(c, n, a, m, r);
	a = g_recorder->Copy(a, n);
	r = g_recorder->Copy(r, m);
	g_recorder->Push([=] { o_CmdClearAttachments(c, n, a, m, r); });
}

RECORD_ORIGINAL(CmdClearColorImage)
VKAPI_ATTR void VKAPI_CALL CmdClearColorImage(VkCommandBuffer c, VkImage i, VkImageLayout l, const VkClearColorValue* v,
                                              uint32_t n, const VkImageSubresourceRange* r) {
	if (!t_deferred) return o_CmdClearColorImage(c, i, l, v, n, r);
	r = g_recorder->Copy(r, n);
	g_recorder->Push([c, i, l, n, r, value = *v] { o_CmdClearColorImage(c, i, l, &value, n, r); });
}

RECORD_ORIGINAL(CmdClearDepthStencilImage)
VKAPI_ATTR void VKAPI_CALL CmdClearDepthStencilImage(VkCommandBuffer c, VkImage i, VkImageLayout l,
                                                     const VkClearDepthStencilValue* v, uint32_t n,
                                                     const VkImageSubresourceRange* r) {
	if (!t_deferred) return o_CmdClearDepthStencilImage(c, i, l, v, n, r);
	r = g_recorder->Copy(r, n);
	g_recorder->Push([c, i, l, n, r, value = *v] { o_CmdClearDepthStencilImage(c, i, l, &value, n, r); });
}

RECORD_ORIGINAL(CmdUpdateBuffer)
VKAPI_ATTR void VKAPI_CALL CmdUpdateBuffer(VkCommandBuffer c, VkBuffer b, VkDeviceSize o, VkDeviceSize s, const void* data) {
	if (!t_deferred) return o_CmdUpdateBuffer(c, b, o, s, data);
	const auto* copy = g_recorder->Copy(static_cast<const uint8_t*>(data), s);
	g_recorder->Push([c, b, o, s, copy] { o_CmdUpdateBuffer(c, b, o, s, copy); });
}

RECORD_ORIGINAL(CmdPushConstants)
VKAPI_ATTR void VKAPI_CALL CmdPushConstants(VkCommandBuffer c, VkPipelineLayout l, VkShaderStageFlags f, uint32_t o, uint32_t s,
                                            const void* data) {
	if (!t_deferred) return o_CmdPushConstants(c, l, f, o, s, data);
	const auto* copy = g_recorder->Copy(static_cast<const uint8_t*>(data), s);
	g_recorder->Push([c, l, f, o, s, copy] { o_CmdPushConstants(c, l, f, o, s, copy); });
}

template <class T>
bool Plain(const T* items, uint32_t count) {
	for (uint32_t i = 0; i < count; ++i) {
		if (items[i].pNext != nullptr) return false;
	}
	return true;
}

RECORD_ORIGINAL(CmdPipelineBarrier)
VKAPI_ATTR void VKAPI_CALL CmdPipelineBarrier(VkCommandBuffer c, VkPipelineStageFlags s, VkPipelineStageFlags d,
                                              VkDependencyFlags f, uint32_t nm, const VkMemoryBarrier* m, uint32_t nb,
                                              const VkBufferMemoryBarrier* b, uint32_t ni, const VkImageMemoryBarrier* i) {
	if (!t_deferred) return o_CmdPipelineBarrier(c, s, d, f, nm, m, nb, b, ni, i);
	if (!Plain(m, nm) || !Plain(b, nb) || !Plain(i, ni)) {
		Direct("CmdPipelineBarrier");
		return o_CmdPipelineBarrier(c, s, d, f, nm, m, nb, b, ni, i);
	}
	m = g_recorder->Copy(m, nm);
	b = g_recorder->Copy(b, nb);
	i = g_recorder->Copy(i, ni);
	g_recorder->Push([=] { o_CmdPipelineBarrier(c, s, d, f, nm, m, nb, b, ni, i); });
}

RECORD_ORIGINAL(CmdPipelineBarrier2)
VKAPI_ATTR void VKAPI_CALL CmdPipelineBarrier2(VkCommandBuffer c, const VkDependencyInfo* info) {
	if (!t_deferred) return o_CmdPipelineBarrier2(c, info);
	if (info->pNext != nullptr || !Plain(info->pMemoryBarriers, info->memoryBarrierCount) ||
	    !Plain(info->pBufferMemoryBarriers, info->bufferMemoryBarrierCount) ||
	    !Plain(info->pImageMemoryBarriers, info->imageMemoryBarrierCount)) {
		Direct("CmdPipelineBarrier2");
		return o_CmdPipelineBarrier2(c, info);
	}
	auto v                  = *info;
	v.pMemoryBarriers       = g_recorder->Copy(info->pMemoryBarriers, info->memoryBarrierCount);
	v.pBufferMemoryBarriers = g_recorder->Copy(info->pBufferMemoryBarriers, info->bufferMemoryBarrierCount);
	v.pImageMemoryBarriers  = g_recorder->Copy(info->pImageMemoryBarriers, info->imageMemoryBarrierCount);
	g_recorder->Push([c, v] { o_CmdPipelineBarrier2(c, &v); });
}

// Null: a write that cannot be copied.
const VkWriteDescriptorSet* CopyWrites(const VkWriteDescriptorSet* writes, uint32_t count) {
	for (uint32_t i = 0; i < count; ++i) {
		if (writes[i].pNext != nullptr || writes[i].descriptorType > VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT) return nullptr;
	}
	auto* to = g_recorder->Copy(writes, count);
	for (uint32_t i = 0; i < count; ++i) {
		auto& w = to[i];
		switch (w.descriptorType) {
			case VK_DESCRIPTOR_TYPE_SAMPLER:
			case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
			case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
			case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
			case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
				w.pImageInfo       = g_recorder->Copy(w.pImageInfo, w.descriptorCount);
				w.pBufferInfo      = nullptr;
				w.pTexelBufferView = nullptr;
				break;
			case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
			case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
				w.pTexelBufferView = g_recorder->Copy(w.pTexelBufferView, w.descriptorCount);
				w.pImageInfo       = nullptr;
				w.pBufferInfo      = nullptr;
				break;
			default:
				w.pBufferInfo      = g_recorder->Copy(w.pBufferInfo, w.descriptorCount);
				w.pImageInfo       = nullptr;
				w.pTexelBufferView = nullptr;
				break;
		}
	}
	return to;
}

RECORD_ORIGINAL(CmdPushDescriptorSetKHR)
VKAPI_ATTR void VKAPI_CALL CmdPushDescriptorSetKHR(VkCommandBuffer c, VkPipelineBindPoint p, VkPipelineLayout l, uint32_t set,
                                                   uint32_t count, const VkWriteDescriptorSet* writes) {
	if (!t_deferred) return o_CmdPushDescriptorSetKHR(c, p, l, set, count, writes);
	const auto* copy = CopyWrites(writes, count);
	if (copy == nullptr && count != 0) {
		Direct("CmdPushDescriptorSetKHR");
		return o_CmdPushDescriptorSetKHR(c, p, l, set, count, writes);
	}
	g_recorder->Push([c, p, l, set, count, copy] { o_CmdPushDescriptorSetKHR(c, p, l, set, count, copy); });
}

RECORD_ORIGINAL(UpdateDescriptorSets)
VKAPI_ATTR void VKAPI_CALL UpdateDescriptorSets(VkDevice device, uint32_t count, const VkWriteDescriptorSet* writes,
                                                uint32_t copies, const VkCopyDescriptorSet* copy_sets) {
	if (!t_deferred) return o_UpdateDescriptorSets(device, count, writes, copies, copy_sets);
	if (count == 0 && copies == 0) return;
	const auto* copy = copies == 0 ? CopyWrites(writes, count) : nullptr;
	if (copy == nullptr) {
		Direct("UpdateDescriptorSets");
		return o_UpdateDescriptorSets(device, count, writes, copies, copy_sets);
	}
	g_recorder->Push([device, count, copy] { o_UpdateDescriptorSets(device, count, copy, 0, nullptr); });
}

RECORD_ORIGINAL(CmdBuildAccelerationStructuresKHR)
VKAPI_ATTR void VKAPI_CALL CmdBuildAccelerationStructuresKHR(VkCommandBuffer c, uint32_t n,
                                                             const VkAccelerationStructureBuildGeometryInfoKHR*     infos,
                                                             const VkAccelerationStructureBuildRangeInfoKHR* const* ranges) {
	if (t_deferred) Direct("CmdBuildAccelerationStructuresKHR");
	o_CmdBuildAccelerationStructuresKHR(c, n, infos, ranges);
}

void Check(VkResult result, const char* name) {
	if (result != VK_SUCCESS) EXIT("%s on the recorder thread failed: %d\n", name, static_cast<int>(result));
}

RECORD_ORIGINAL(BeginCommandBuffer)
VKAPI_ATTR VkResult VKAPI_CALL BeginCommandBuffer(VkCommandBuffer c, const VkCommandBufferBeginInfo* info) {
	if (!t_deferred || info->pNext != nullptr || info->pInheritanceInfo != nullptr) {
		// The recorder thread can have commands of buffers of the same pool.
		Drain();
		return o_BeginCommandBuffer(c, info);
	}
	g_recorder->Push([c, v = *info] { Check(o_BeginCommandBuffer(c, &v), "vkBeginCommandBuffer"); });
	return VK_SUCCESS;
}

RECORD_ORIGINAL(EndCommandBuffer)
VKAPI_ATTR VkResult VKAPI_CALL EndCommandBuffer(VkCommandBuffer c) {
	if (!t_deferred) return o_EndCommandBuffer(c);
	g_recorder->Push([c] { Check(o_EndCommandBuffer(c), "vkEndCommandBuffer"); });
	return VK_SUCCESS;
}

RECORD_ORIGINAL(ResetCommandPool)
VKAPI_ATTR VkResult VKAPI_CALL ResetCommandPool(VkDevice device, VkCommandPool pool, VkCommandPoolResetFlags flags) {
	if (!t_deferred) {
		Drain();
		return o_ResetCommandPool(device, pool, flags);
	}
	g_recorder->Push([device, pool, flags] { Check(o_ResetCommandPool(device, pool, flags), "vkResetCommandPool"); });
	return VK_SUCCESS;
}

RECORD_ORIGINAL(AllocateCommandBuffers)
VKAPI_ATTR VkResult VKAPI_CALL AllocateCommandBuffers(VkDevice device, const VkCommandBufferAllocateInfo* info,
                                                      VkCommandBuffer* out) {
	Drain();
	return o_AllocateCommandBuffers(device, info, out);
}

RECORD_ORIGINAL(FreeCommandBuffers)
VKAPI_ATTR void VKAPI_CALL FreeCommandBuffers(VkDevice device, VkCommandPool pool, uint32_t n, const VkCommandBuffer* buffers) {
	Drain();
	o_FreeCommandBuffers(device, pool, n, buffers);
}

RECORD_ORIGINAL(DestroyCommandPool)
VKAPI_ATTR void VKAPI_CALL DestroyCommandPool(VkDevice device, VkCommandPool pool, const VkAllocationCallbacks* callbacks) {
	Drain();
	o_DestroyCommandPool(device, pool, callbacks);
}

RECORD_ORIGINAL(QueueSubmit)
VKAPI_ATTR VkResult VKAPI_CALL QueueSubmit(VkQueue queue, uint32_t count, const VkSubmitInfo* submits, VkFence fence) {
	const auto* timeline = count == 1u ? static_cast<const VkTimelineSemaphoreSubmitInfo*>(submits->pNext) : nullptr;
	const bool  plain =
	    count == 1u && (timeline == nullptr || (timeline->sType == VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO &&
	                                            timeline->pNext == nullptr));
	if (!t_deferred || !plain) {
		Drain();
		std::lock_guard lock(g_queue_mutex);
		return o_QueueSubmit(queue, count, submits, fence);
	}
	VkSubmitInfo                  v = *submits;
	VkTimelineSemaphoreSubmitInfo t {};
	v.pWaitSemaphores   = g_recorder->Copy(v.pWaitSemaphores, v.waitSemaphoreCount);
	v.pWaitDstStageMask = g_recorder->Copy(v.pWaitDstStageMask, v.waitSemaphoreCount);
	v.pCommandBuffers   = g_recorder->Copy(v.pCommandBuffers, v.commandBufferCount);
	v.pSignalSemaphores = g_recorder->Copy(v.pSignalSemaphores, v.signalSemaphoreCount);
	const bool has      = timeline != nullptr;
	if (has) {
		t                        = *timeline;
		t.pWaitSemaphoreValues   = g_recorder->Copy(t.pWaitSemaphoreValues, t.waitSemaphoreValueCount);
		t.pSignalSemaphoreValues = g_recorder->Copy(t.pSignalSemaphoreValues, t.signalSemaphoreValueCount);
	}
	g_recorder->Push([queue, v, t, fence, has] {
		auto submit  = v;
		submit.pNext = has ? &t : nullptr;
		std::lock_guard lock(g_queue_mutex);
		Check(o_QueueSubmit(queue, 1, &submit, fence), "vkQueueSubmit");
	});
	g_recorder->Publish();
	return VK_SUCCESS;
}

RECORD_ORIGINAL(QueuePresentKHR)
VKAPI_ATTR VkResult VKAPI_CALL QueuePresentKHR(VkQueue queue, const VkPresentInfoKHR* info) {
	Drain();
	std::lock_guard lock(g_queue_mutex);
	return o_QueuePresentKHR(queue, info);
}

RECORD_ORIGINAL(QueueWaitIdle)
VKAPI_ATTR VkResult VKAPI_CALL QueueWaitIdle(VkQueue queue) {
	Drain();
	std::lock_guard lock(g_queue_mutex);
	return o_QueueWaitIdle(queue);
}

RECORD_ORIGINAL(DeviceWaitIdle)
VKAPI_ATTR VkResult VKAPI_CALL DeviceWaitIdle(VkDevice device) {
	Drain();
	std::lock_guard lock(g_queue_mutex);
	return o_DeviceWaitIdle(device);
}

} // namespace

void Install() {
	const char* value = std::getenv("KYTY_RECORD_THREAD");
	if (value != nullptr && *value == '0') {
		Log::WriteToConsoleAndLog("RECORDER: off.\n");
		return;
	}
	g_recorder = new Recorder;
	auto& d    = VULKAN_HPP_DEFAULT_DISPATCHER;
#define RECORD_INSTALL(NAME)                                                                       \
	if (d.vk##NAME != nullptr) {                                                                   \
		o_##NAME   = d.vk##NAME;                                                                   \
		d.vk##NAME = &NAME;                                                                        \
	}
	RECORD_INSTALL(CmdBeginQuery)
	RECORD_INSTALL(CmdEndQuery)
	RECORD_INSTALL(CmdResetQueryPool)
	RECORD_INSTALL(CmdWriteTimestamp)
	RECORD_INSTALL(CmdEndRendering)
	RECORD_INSTALL(CmdEndConditionalRenderingEXT)
	RECORD_INSTALL(CmdBindIndexBuffer)
	RECORD_INSTALL(CmdBindPipeline)
	RECORD_INSTALL(CmdDispatch)
	RECORD_INSTALL(CmdDispatchBase)
	RECORD_INSTALL(CmdDispatchIndirect)
	RECORD_INSTALL(CmdDraw)
	RECORD_INSTALL(CmdDrawIndexed)
	RECORD_INSTALL(CmdDrawIndirect)
	RECORD_INSTALL(CmdDrawIndexedIndirect)
	RECORD_INSTALL(CmdDrawMeshTasksEXT)
	RECORD_INSTALL(CmdFillBuffer)
	RECORD_INSTALL(CmdSetAttachmentFeedbackLoopEnableEXT)
	RECORD_INSTALL(CmdSetCullMode)
	RECORD_INSTALL(CmdSetDepthBias)
	RECORD_INSTALL(CmdSetDepthBiasEnable)
	RECORD_INSTALL(CmdSetDepthBounds)
	RECORD_INSTALL(CmdSetDepthBoundsTestEnable)
	RECORD_INSTALL(CmdSetDepthCompareOp)
	RECORD_INSTALL(CmdSetDepthTestEnable)
	RECORD_INSTALL(CmdSetDepthWriteEnable)
	RECORD_INSTALL(CmdSetFrontFace)
	RECORD_INSTALL(CmdSetLineWidth)
	RECORD_INSTALL(CmdSetStencilCompareMask)
	RECORD_INSTALL(CmdSetStencilOp)
	RECORD_INSTALL(CmdSetStencilReference)
	RECORD_INSTALL(CmdSetStencilTestEnable)
	RECORD_INSTALL(CmdSetStencilWriteMask)
	RECORD_INSTALL(CmdSetScissor)
	RECORD_INSTALL(CmdSetScissorWithCount)
	RECORD_INSTALL(CmdSetViewport)
	RECORD_INSTALL(CmdSetViewportWithCount)
	RECORD_INSTALL(CmdBlitImage)
	RECORD_INSTALL(CmdResolveImage)
	RECORD_INSTALL(CmdCopyImage)
	RECORD_INSTALL(CmdCopyBuffer)
	RECORD_INSTALL(CmdCopyBufferToImage)
	RECORD_INSTALL(CmdCopyImageToBuffer)
	RECORD_INSTALL(CmdSetBlendConstants)
	RECORD_INSTALL(CmdBeginConditionalRenderingEXT)
	RECORD_INSTALL(CmdBeginRendering)
	RECORD_INSTALL(CmdBindDescriptorSets)
	RECORD_INSTALL(CmdBindVertexBuffers2)
	RECORD_INSTALL(CmdClearAttachments)
	RECORD_INSTALL(CmdClearColorImage)
	RECORD_INSTALL(CmdClearDepthStencilImage)
	RECORD_INSTALL(CmdUpdateBuffer)
	RECORD_INSTALL(CmdPushConstants)
	RECORD_INSTALL(CmdPipelineBarrier)
	RECORD_INSTALL(CmdPipelineBarrier2)
	RECORD_INSTALL(CmdPushDescriptorSetKHR)
	RECORD_INSTALL(UpdateDescriptorSets)
	RECORD_INSTALL(CmdBuildAccelerationStructuresKHR)
	RECORD_INSTALL(BeginCommandBuffer)
	RECORD_INSTALL(EndCommandBuffer)
	RECORD_INSTALL(ResetCommandPool)
	RECORD_INSTALL(AllocateCommandBuffers)
	RECORD_INSTALL(FreeCommandBuffers)
	RECORD_INSTALL(DestroyCommandPool)
	RECORD_INSTALL(QueueSubmit)
	RECORD_INSTALL(QueuePresentKHR)
	RECORD_INSTALL(QueueWaitIdle)
	RECORD_INSTALL(DeviceWaitIdle)
#undef RECORD_INSTALL
	g_recorder->Start();
	Log::WriteToConsoleAndLog("RECORDER: the GPU thread's Vulkan commands run on their own thread.\n");
}

void BindThread() {
	t_deferred = g_recorder != nullptr;
}

void Drain() {
	if (g_recorder == nullptr) return;
	if (t_deferred) g_recorder->Publish();
	g_recorder->WaitDone(g_recorder->Published());
}

std::unique_lock<std::mutex> LockQueue() {
	Drain();
	return std::unique_lock(g_queue_mutex);
}

} // namespace Libs::Graphics::CommandRecorder
