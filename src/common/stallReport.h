#ifndef KYTY_COMMON_STALL_REPORT_H_
#define KYTY_COMMON_STALL_REPORT_H_

// Stall report (debug aid): when the game shows no new frame for a while, a reporter
// thread writes one "STALL" line every 5 s to the log. The line says what the GPU command thread
// does now (compiling a shader, creating a pipeline, waiting on guest memory, a flip, a host
// fence, or idle), which guest queues are blocked on what, and the flip queue state. The GPU
// thread only updates a small record when its state changes; the report runs on its own thread.
//
// This file stays outside the folders that make up the shader store version, so changes here do
// not invalidate the shader store.

#include "common/parallelFor.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

namespace Common::StallReport {

enum class Activity : uint8_t {
	Running,
	Idle,
	AllQueuesBlocked,
	Compiling,
	CreatingPipeline,
	WaitFlipDone,
	WaitFlipSlot,
	WaitHostFence,
};

// The clock from the processor's counter (a third of the cost of steady_clock). It can drift from
// steady_clock: use it only for the time between two of its own values.
[[nodiscard]] std::chrono::steady_clock::time_point FastTime();

enum class Dumper : uint8_t { GpuQueues, FlipQueue, Count };

inline constexpr uint32_t MaxQueues = 64;

struct Current {
	Activity    activity     = Activity::Idle;
	const char* label        = nullptr; // "queue", "host command", "graphics", "compute", stage
	const char* module_stage = nullptr; // pipeline: stage of its biggest module
	uint64_t    hash         = 0;       // shader hash
	uint64_t    value        = 0;       // queue, fence tick, flip label or module id
	uint64_t    value2       = 0;       // fence: the completed tick
	uint64_t    spirv_bytes  = 0;
	int64_t     since_ns     = 0;
};

struct QueueWait {
	bool        set  = false;
	const char* kind = nullptr; // nullptr: suspended, but no wait was noted
	uint64_t    addr = 0, ref = 0, mask = 0, value = 0;
	uint32_t    func     = 0;
	int64_t     since_ns = 0;
};

struct GpuState {
	Current                          current;
	std::array<QueueWait, MaxQueues> queues {};
};

// GPU command thread side. Calls from other threads do nothing.
void SetGpuThread(); // also starts the reporter thread (once)
void ClearGpuThread();
void SetActivity(Activity activity, const char* label = nullptr, uint64_t value = 0);
// Before a WAIT_REG_MEM or MEM_SEMAPHORE suspends. func: 0 always, 1 <, 2 <=, 3 ==, 4 !=, 5 >=,
// 6 >. value: the value read now.
void NoteWait(const char* kind, uint64_t addr, uint64_t ref, uint64_t mask, uint32_t func,
              uint64_t value);
void QueueBlocked(uint32_t queue); // its submission suspended; takes the noted wait
void QueueRan(uint32_t queue);     // its submission ran to the end

// A scoped activity. At its end it restores the previous one (with its start time), and it writes
// a "SLOW SHADER" line when a compile or a pipeline creation took more than 2 s (on any thread).
// For CreatingPipeline, value is a module id; the stage, hash and size come from NoteModule.
class GpuScope {
public:
	GpuScope(Activity activity, const char* label = nullptr, uint64_t hash = 0, uint64_t value = 0,
	         uint64_t value2 = 0);
	~GpuScope();
	GpuScope(const GpuScope&)            = delete;
	GpuScope& operator=(const GpuScope&) = delete;

private:
	bool    m_active = false;
	Current m_saved;
	Current m_mine;
	int64_t m_start_ns = 0;
};

// Any thread.
GpuState Snapshot();
void     NoteFlip();
uint64_t FlipCount(); // Frames shown since the start.
void     CountSkip();
void     NoteModule(uint64_t id, const char* stage, uint64_t hash, uint64_t spirv_bytes);
uint64_t PickLargestModule(const uint64_t* ids, size_t count); // 0 when none is known
uint64_t ModuleSpirvBytes(uint64_t id);                        // 0 when not known
// The callback runs on the reporter thread. It must not block: take the owner's lock with TryLock.
void SetDumper(Dumper which, const void* owner, std::function<std::string()> dump);
void ClearDumper(Dumper which, const void* owner); // only when owner still holds the slot

// Image heap: the bindless image table of ImageHeap. The emulator stops when all of its slots are
// made and none is free ("image heaps exceed N resident images"). Any thread; plain counters.
struct HeapCounts {
	uint32_t capacity = 0; // 0: no heap seen yet
	uint32_t made     = 0; // slots made so far, without the null slot 0
	uint32_t free     = 0; // ready for reuse
	uint32_t retired  = 0; // released; free once the GPU work that used them ends
	uint32_t tables   = 0; // guest image tables kept now
	uint32_t peak     = 0; // the most slots in use so far

	[[nodiscard]] uint32_t InUse() const { return made > free + retired ? made - free - retired : 0; }
	bool                   operator==(const HeapCounts&) const = default;
};
// elements: the size of the element array, with the null slot 0.
void        NoteImageHeap(uint32_t capacity, uint32_t elements, uint32_t free, uint32_t retired);
void        NoteImageHeapTables(uint32_t tables);
HeapCounts  ImageHeapCounts();
std::string FormatHeap(const HeapCounts& counts);
// One line to the console and the log, for a final report before an exit.
void WriteReportLine(const std::string& line);

// Frame cost (the FRAMECOST line, every 5 s): where the time of the GPU command thread goes. Each
// moment of that thread is in one bucket: its activity when it is not Running, else the innermost
// CostScope (Other outside every scope). So the buckets add up to wall time. While the line is on,
// Common::DebugCounters also count (draws, dispatches, uploads, ...) without the overlay.
// KYTY_FRAMECOST=0 turns it off.
enum class Cost : uint8_t {
	Other,       // running, outside every scope: command processing, register state
	ContextLock, // waiting for the render context lock
	PendingOps,  // CommandScheduler::PopPendingOperations at the start of a draw or dispatch
	DrawPrograms, // PrepareDrawRenderState: shader programs, render state (not "DrawState": a winuser.h macro)
	DrawResources,
	DrawBind, // PrepareGraphicsBindings: buffers, image heap Rebind, images
	DrawBuffers,
	DrawPipeline, // GetGraphicsPipeline (a build is CreatingPipeline, not this)
	DrawTargets,
	DrawCommit, // CommitBindings: image heap Commit, descriptor writes
	DrawRest,
	DispatchProgram, // GetComputeProgram and the image heap BeginDraw
	DispatchPipeline,
	DispatchBind,
	DispatchCommit,
	DispatchRest,
	UnmapDrain, // RenderContext::UnmapMemory finishing the GPU work first
	Finish,     // CommandScheduler::Finish outside other scopes (its fence wait is WaitHostFence)
	Cleanup,    // RenderContext::RunGarbageCollector
	Downloads,  // TextureCache::ProcessDownloadImages
	// Parts of the draw and dispatch steps above. Each is the innermost scope in its
	// helper, so its time leaves the step that called it.
	HeapRebind,  // ImageHeap::Rebind: the bindless image table for this call
	HeapCommit,  // ImageHeap::Commit: its descriptor writes
	FindBuffers, // RenderExecutor::FindBuffers: buffer cache lookups for the bindings
	BindImages,  // RenderExecutor::RebindImages
	BindBuffers, // RenderExecutor::RebindBuffers
	Materialize, // MaterializeResources: reading the shader's descriptor tables (specialization)
	Count,
};
inline constexpr size_t ActivityCount = 8;
inline constexpr size_t CostBuckets   = ActivityCount + static_cast<size_t>(Cost::Count);

// GPU command thread only (does nothing elsewhere). At its end the outer cost comes back.
// keep_outer: inside another scope, keep that scope's cost (for helpers that many paths call).
class CostScope {
public:
	explicit CostScope(Cost cost, bool keep_outer = false);
	~CostScope() { End(); }
	void End();
	CostScope(const CostScope&)            = delete;
	CostScope& operator=(const CostScope&) = delete;

private:
	bool m_active = false;
	Cost m_saved  = Cost::Other;
};

size_t BucketIndex(Activity activity, Cost cost);
// Time in each bucket since SetGpuThread, with the open part up to now_ns.
std::array<int64_t, CostBuckets> CostTotals(int64_t now_ns);
int64_t                          SteadyNowNs();

// GPU fence waits by site (the "waits" part of FRAMECOST). MasterSemaphore::Wait counts each wait
// that blocks under the outermost WaitSiteScope of its thread (Other outside every scope). Any
// thread; a site on one thread does not follow work that another thread runs for it.
enum class WaitSite : uint8_t {
	Other,
	BufferReadback, // BufferCache: a synchronous download of GPU-written buffer memory
	WriteBack,      // RenderContext::WaitWriteBacks: a guest access to memory the GPU writes back
	UnmapDrain,     // RenderContext::UnmapMemory
	GuestWaitIdle,  // the guest command buffer asked to wait for the GPU (BufferWait)
	GdsRead,        // a guest label write of GDS data
	FaultBuffer,    // FaultManager::ProcessFaultBuffer
	StreamWrap,     // StreamBuffer: the ring came round to memory the GPU still reads
	Occlusion,      // OcclusionQueries::PublishDumps
	Present,        // swapchain frames and image acquire
	BufferCleanup,  // BufferCache garbage collection
	Finish,         // CommandScheduler::Finish outside other sites
	Background,     // the priority-operation worker (not the GPU thread)
	Count,
};
inline constexpr size_t WaitSiteCount = static_cast<size_t>(WaitSite::Count);

// Sets the site of this thread's waits while it lives, unless an outer scope set one.
// The shader whose resources this thread reads (0: none), for the readback report.
inline thread_local uint64_t t_materialize_hash = 0;
// The instruction of the access violation in progress, for the readback report.
inline thread_local uint64_t t_fault_ip = 0;
// The shader whose buffers are being bound, for the same report.
inline thread_local uint64_t t_bind_hash = 0;

class WaitSiteScope {
public:
	explicit WaitSiteScope(WaitSite site);
	~WaitSiteScope();
	WaitSiteScope(const WaitSiteScope&)            = delete;
	WaitSiteScope& operator=(const WaitSiteScope&) = delete;

private:
	bool m_set = false;
};

// MasterSemaphore::Wait, after a wait that blocked for ns.
void NoteWait(int64_t ns);

struct FrameCost {
	int64_t                          span_ns = 0;
	uint64_t                         frames  = 0;
	std::array<int64_t, CostBuckets> bucket_ns {};
	uint64_t draws = 0, dispatches = 0, submits = 0, fence_waits = 0, gpu_faults = 0;
	uint64_t pipelines = 0, shaders = 0;
	uint64_t upload_bytes = 0, download_bytes = 0, metadata_readbacks = 0;
	uint64_t finishes = 0, unmap_drains = 0; // on any thread
	int64_t  finish_ns = 0, unmap_drain_ns = 0;
	// The texture part of upload_bytes, bytes put in the stream ring (per-call data), async
	// compute pipelines (pipelineCache.cpp) and GPU fence waits by site.
	uint64_t texture_upload_bytes = 0, stream_bytes = 0;
	uint64_t async_started = 0, async_ready = 0, skipped_dispatches = 0;
	int64_t  async_build_ns = 0;
	std::array<uint64_t, WaitSiteCount> wait_count {};
	std::array<int64_t, WaitSiteCount>  wait_ns {};
};

// The totals so far (counters, buckets, waits); a window is CostSince(now, before).
FrameCost ReadFrameCost(int64_t now_ns);
FrameCost CostSince(const FrameCost& now, const FrameCost& before);
// Pure parts, for tests.
std::string FormatFrameCost(long long up_s, const FrameCost& cost);
// HEAP lines: the first as soon as the heap is used, then at most one every 30 s, only when a
// count changed.
class HeapLine {
public:
	bool Due(int64_t now_ns, const HeapCounts& counts);

	static constexpr int64_t PeriodNs = 30'000'000'000;

private:
	bool       m_any     = false;
	int64_t    m_last_ns = 0;
	HeapCounts m_last;
};

class Reporter {
public:
	enum class Action { None, Start, Report, End };
	// flips: flips so far; last_flip_ns: time of the last one (not used while flips == 0).
	Action  Tick(int64_t now_ns, int64_t start_ns, uint64_t flips, int64_t last_flip_ns);
	int64_t QuietNs() const { return m_quiet_ns; } // Start/Report: time with no flip
	int64_t StallNs() const { return m_stall_ns; } // End: the length of the gap
	bool    BeforeFirstFlip() const { return m_before_first_flip; }

	static constexpr int64_t FirstFlipNs = 30'000'000'000; // no flip yet: report from 30 s
	static constexpr int64_t QuietLimitNs = 10'000'000'000;
	static constexpr int64_t PeriodNs     = 5'000'000'000;

private:
	bool     m_in_stall    = false;
	bool     m_before_first_flip = false;
	uint64_t m_stall_flips = 0;
	int64_t  m_stall_start = 0;
	int64_t  m_next_ns     = 0;
	int64_t  m_quiet_ns    = 0;
	int64_t  m_stall_ns    = 0;
};

std::string FormatGpu(const Current& current, int64_t now_ns);
std::string FormatQueueWaits(const GpuState& state, int64_t now_ns);

// A shader cache warm-up line (Common::ReportParallelProgress). prev_done, prev_ms: the values of the line before,
// for the rate since then.
std::string FormatWarmUp(ParallelPhase phase, size_t done, size_t count, size_t threads, int64_t elapsed_ms,
                         size_t prev_done, int64_t prev_ms);

} // namespace Common::StallReport

#endif /* KYTY_COMMON_STALL_REPORT_H_ */
