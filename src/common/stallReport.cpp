#include "common/stallReport.h"

#include "common/debugCounters.h"
#include "common/logging/log.h"

#include <fmt/format.h>

#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__)
#include <x86intrin.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <mutex>
#include <string_view>
#include <thread>
#include <unordered_map>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h> // IWYU pragma: keep
#else
#include <unistd.h>
#if !defined(__APPLE__)
#include <sys/syscall.h>
#endif
#endif

namespace Common::StallReport {
namespace {

// The OS id of this thread, as the system's tools show it.
uint64_t OsThreadId() {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	return static_cast<uint64_t>(GetCurrentThreadId());
#elif defined(__APPLE__)
	uint64_t tid = 0;
	pthread_threadid_np(nullptr, &tid);
	return tid;
#else
	return static_cast<uint64_t>(::syscall(SYS_gettid));
#endif
}

int64_t NowNs() {
	return std::chrono::duration_cast<std::chrono::nanoseconds>(
	           std::chrono::steady_clock::now().time_since_epoch())
	    .count();
}

// NowNs from the processor's counter (a third of the cost). Its rate is measured in the first 20 ms.
int64_t FastNowNs() {
#if defined(_M_X64) || defined(__x86_64__)
	struct Scale {
		Scale() {
			const auto start = NowNs();
			const auto first = __rdtsc();
			while (NowNs() - start < 20'000'000) {
			}
			ns    = NowNs();
			count = __rdtsc();
			rate  = static_cast<double>(ns - start) / static_cast<double>(count - first);
		}
		int64_t  ns    = 0;
		uint64_t count = 0;
		double   rate  = 0;
	};
	static const Scale scale;
	return scale.ns + static_cast<int64_t>(static_cast<double>(static_cast<int64_t>(__rdtsc() - scale.count)) * scale.rate);
#else
	return NowNs();
#endif
}

// About the process start; the "+N s" in each line counts from here.
const int64_t g_start_ns = NowNs();

constexpr int64_t SlowNs        = 2'000'000'000;
constexpr size_t  MaxModules    = 16384;
constexpr size_t  MaxWaitsShown = 6;

struct ModuleInfo {
	const char* stage       = nullptr;
	uint64_t    hash        = 0;
	uint64_t    spirv_bytes = 0;
};

struct Globals {
	std::mutex state_mutex; // a leaf lock
	GpuState   state;

	std::mutex                               module_mutex; // a leaf lock
	std::unordered_map<uint64_t, ModuleInfo> modules;

	std::mutex dump_mutex; // held while a dumper runs; dumpers only TryLock their owner's lock
	std::array<std::function<std::string()>, static_cast<size_t>(Dumper::Count)> dumpers;
	std::array<const void*, static_cast<size_t>(Dumper::Count)>                  owners {};

	std::atomic<uint64_t> flips {0};
	std::atomic<int64_t>  last_flip_ns {0};
	std::atomic<uint64_t> skips {0};
	std::atomic<uint64_t> compiled {0};
	std::atomic<int64_t>  last_compile_ns {0};

	std::atomic<uint32_t> heap_capacity {0};
	std::atomic<uint32_t> heap_made {0};
	std::atomic<uint32_t> heap_free {0};
	std::atomic<uint32_t> heap_retired {0};
	std::atomic<uint32_t> heap_tables {0};
	std::atomic<uint32_t> heap_peak {0};

	// Frame cost buckets: written by the GPU thread only, under a sequence count (odd while the
	// GPU thread writes), so the reporter reads a consistent set.
	std::atomic<bool>                             framecost {false};
	std::atomic<bool>                             accounting {false};
	std::atomic<uint32_t>                         cost_seq {0};
	std::array<std::atomic<int64_t>, CostBuckets> cost_ns {};
	std::atomic<uint32_t>                         open_bucket {0};
	std::atomic<int64_t>                          open_since {0};

	// GPU fence waits by site, any thread.
	std::array<std::atomic<uint64_t>, WaitSiteCount> wait_count {};
	std::array<std::atomic<int64_t>, WaitSiteCount>  wait_ns {};

	std::once_flag reporter_once;
};

static_assert(static_cast<size_t>(Activity::WaitHostFence) + 1 == ActivityCount);

// Never freed: the reporter thread is detached and can still run while the process exits.
Globals& G() {
	static auto* globals = new Globals;
	return *globals;
}

struct PendingWait {
	bool        set  = false;
	const char* kind = nullptr;
	uint64_t    addr = 0, ref = 0, mask = 0, value = 0;
	uint32_t    func = 0;
};

thread_local bool        t_gpu_thread = false;
thread_local PendingWait t_pending;
thread_local ModuleInfo  t_last_module;
thread_local Activity    t_activity = Activity::Idle; // GPU thread: state.current.activity
thread_local Cost        t_cost     = Cost::Other;    // GPU thread: the innermost CostScope
thread_local WaitSite    t_wait_site = WaitSite::Other; // the outermost WaitSiteScope

// GPU thread only. Closes the open bucket and opens the one of (activity, cost).
void SwitchBucket(Activity activity, Cost cost) {
	t_activity = activity;
	t_cost     = cost;
	auto& g    = G();
	if (!g.accounting.load(std::memory_order_relaxed)) {
		return;
	}
	const auto bucket = static_cast<uint32_t>(BucketIndex(activity, cost));
	const auto open   = g.open_bucket.load(std::memory_order_relaxed);
	if (bucket == open) {
		return;
	}
	const auto now = FastNowNs();
	const auto seq = g.cost_seq.load(std::memory_order_relaxed);
	g.cost_seq.store(seq + 1, std::memory_order_relaxed);
	std::atomic_thread_fence(std::memory_order_release);
	const auto since = g.open_since.load(std::memory_order_relaxed);
	g.cost_ns[open].store(g.cost_ns[open].load(std::memory_order_relaxed) + (now - since),
	                      std::memory_order_relaxed);
	g.open_since.store(now, std::memory_order_relaxed);
	g.open_bucket.store(bucket, std::memory_order_relaxed);
	g.cost_seq.store(seq + 2, std::memory_order_release);
}

// GPU thread only: start (on) or stop (off) the buckets.
void SetAccounting(bool on) {
	auto&      g   = G();
	const auto now = NowNs();
	const auto seq = g.cost_seq.load(std::memory_order_relaxed);
	g.cost_seq.store(seq + 1, std::memory_order_relaxed);
	std::atomic_thread_fence(std::memory_order_release);
	if (on) {
		t_activity = Activity::Idle;
		t_cost     = Cost::Other;
		g.open_bucket.store(static_cast<uint32_t>(BucketIndex(Activity::Idle, Cost::Other)),
		                    std::memory_order_relaxed);
	} else if (g.accounting.load(std::memory_order_relaxed)) {
		const auto open = g.open_bucket.load(std::memory_order_relaxed);
		g.cost_ns[open].store(g.cost_ns[open].load(std::memory_order_relaxed) +
		                          (now - g.open_since.load(std::memory_order_relaxed)),
		                      std::memory_order_relaxed);
	}
	g.open_since.store(now, std::memory_order_relaxed);
	g.accounting.store(on, std::memory_order_relaxed);
	g.cost_seq.store(seq + 2, std::memory_order_release);
}

} // namespace

FrameCost ReadFrameCost(int64_t now_ns) {
	using Common::DebugCounters::Counter;
	using Common::DebugCounters::Get;
	FrameCost cost;
	cost.span_ns            = now_ns;
	cost.frames             = G().flips.load(std::memory_order_acquire);
	cost.bucket_ns          = CostTotals(now_ns);
	cost.draws              = Get(Counter::Draws);
	cost.dispatches         = Get(Counter::Dispatches);
	cost.submits            = Get(Counter::QueueSubmits);
	cost.fence_waits        = Get(Counter::GpuWaits);
	cost.gpu_faults         = Get(Counter::GpuFaults);
	cost.pipelines          = Get(Counter::PipelinesCreated);
	cost.shaders            = Get(Counter::ShadersCompiled);
	cost.upload_bytes       = Get(Counter::TextureUploadBytes) + Get(Counter::BufferUploadBytes);
	cost.download_bytes     = Get(Counter::TextureDownloadBytes) + Get(Counter::BufferDownloadBytes);
	cost.metadata_readbacks = Get(Counter::ColorMetadataReadbacks);
	cost.finishes           = Get(Counter::SchedulerFinishes);
	cost.finish_ns          = static_cast<int64_t>(Get(Counter::SchedulerFinishNs));
	cost.unmap_drains       = Get(Counter::UnmapDrains);
	cost.unmap_drain_ns     = static_cast<int64_t>(Get(Counter::UnmapDrainNs));
	cost.texture_upload_bytes = Get(Counter::TextureUploadBytes);
	cost.stream_bytes         = Get(Counter::StreamBytes);
	cost.async_started        = Get(Counter::AsyncPipelinesStarted);
	cost.async_ready          = Get(Counter::AsyncPipelinesReady);
	cost.async_build_ns       = static_cast<int64_t>(Get(Counter::AsyncPipelineBuildNs));
	cost.skipped_dispatches   = Get(Counter::SkippedDispatches);
	for (size_t i = 0; i < WaitSiteCount; i++) {
		cost.wait_count[i] = G().wait_count[i].load(std::memory_order_relaxed);
		cost.wait_ns[i]    = G().wait_ns[i].load(std::memory_order_relaxed);
	}
	return cost;
}

// now - before, never below 0.
FrameCost CostSince(const FrameCost& now, const FrameCost& before) {
	const auto u = [](uint64_t a, uint64_t b) { return a > b ? a - b : 0; };
	const auto s = [](int64_t a, int64_t b) { return a > b ? a - b : 0; };
	FrameCost  out;
	out.span_ns = s(now.span_ns, before.span_ns);
	out.frames  = u(now.frames, before.frames);
	for (size_t i = 0; i < CostBuckets; i++) {
		out.bucket_ns[i] = s(now.bucket_ns[i], before.bucket_ns[i]);
	}
	out.draws              = u(now.draws, before.draws);
	out.dispatches         = u(now.dispatches, before.dispatches);
	out.submits            = u(now.submits, before.submits);
	out.fence_waits        = u(now.fence_waits, before.fence_waits);
	out.gpu_faults         = u(now.gpu_faults, before.gpu_faults);
	out.pipelines          = u(now.pipelines, before.pipelines);
	out.shaders            = u(now.shaders, before.shaders);
	out.upload_bytes       = u(now.upload_bytes, before.upload_bytes);
	out.download_bytes     = u(now.download_bytes, before.download_bytes);
	out.metadata_readbacks = u(now.metadata_readbacks, before.metadata_readbacks);
	out.finishes           = u(now.finishes, before.finishes);
	out.finish_ns          = s(now.finish_ns, before.finish_ns);
	out.unmap_drains       = u(now.unmap_drains, before.unmap_drains);
	out.unmap_drain_ns     = s(now.unmap_drain_ns, before.unmap_drain_ns);
	out.texture_upload_bytes = u(now.texture_upload_bytes, before.texture_upload_bytes);
	out.stream_bytes         = u(now.stream_bytes, before.stream_bytes);
	out.async_started        = u(now.async_started, before.async_started);
	out.async_ready          = u(now.async_ready, before.async_ready);
	out.async_build_ns       = s(now.async_build_ns, before.async_build_ns);
	out.skipped_dispatches   = u(now.skipped_dispatches, before.skipped_dispatches);
	for (size_t i = 0; i < WaitSiteCount; i++) {
		out.wait_count[i] = u(now.wait_count[i], before.wait_count[i]);
		out.wait_ns[i]    = s(now.wait_ns[i], before.wait_ns[i]);
	}
	return out;
}

namespace {

double Seconds(int64_t ns) {
	return static_cast<double>(ns) / 1e9;
}

const char* FuncText(uint32_t func) {
	switch (func) {
		case 0: return "always";
		case 1: return "<";
		case 2: return "<=";
		case 3: return "==";
		case 4: return "!=";
		case 5: return ">=";
		case 6: return ">";
		default: return "?";
	}
}

std::string KbText(uint64_t bytes) {
	return bytes != 0 ? fmt::format("{} KB SPIR-V", (bytes + 1023) / 1024)
	                  : std::string("SPIR-V size unknown");
}

void WriteLine(const std::string& line) {
	Log::WriteToConsoleAndLog(line);
}

std::string Dump(Dumper which) {
	auto&                       g = G();
	std::lock_guard<std::mutex> lock(g.dump_mutex);
	const auto&                 dump = g.dumpers[static_cast<size_t>(which)];
	return dump ? dump() : std::string("n/a");
}

void ReporterLoop() {
	Reporter  reporter;
	HeapLine  heap_line;
	uint64_t  compiled_at_start = 0;
	bool      cost_started      = false;
	FrameCost cost_before;
	for (;;) {
		std::this_thread::sleep_for(std::chrono::seconds(1));
		auto&      g         = G();
		const auto now       = NowNs();
		const auto flips     = g.flips.load(std::memory_order_acquire);
		const auto last_flip = g.last_flip_ns.load(std::memory_order_acquire);
		const auto action    = reporter.Tick(now, g_start_ns, flips, last_flip);
		const auto up_s      = static_cast<long long>((now - g_start_ns) / 1'000'000'000);
		const auto heap      = ImageHeapCounts();
		if (heap_line.Due(now, heap)) {
			WriteLine(fmt::format("HEAP +{} s: {}\n", up_s, FormatHeap(heap)));
		}
		if (g.framecost.load(std::memory_order_relaxed) &&
		    g.accounting.load(std::memory_order_relaxed)) {
			if (!cost_started) {
				cost_started = true;
				cost_before  = ReadFrameCost(now);
			} else if (now - cost_before.span_ns >= Reporter::PeriodNs) {
				const auto cost_now = ReadFrameCost(now);
				WriteLine(FormatFrameCost(up_s, CostSince(cost_now, cost_before)));
				cost_before = cost_now;
			}
		}
		if (action == Reporter::Action::None) {
			continue;
		}
		if (action == Reporter::Action::End) {
			WriteLine(reporter.BeforeFirstFlip()
			              ? fmt::format("STALL END +{} s: first frame after {:.1f} s\n", up_s,
			                            Seconds(reporter.StallNs()))
			              : fmt::format("STALL END +{} s: frames back after {:.1f} s\n", up_s,
			                            Seconds(reporter.StallNs())));
			continue;
		}
		if (action == Reporter::Action::Start) {
			compiled_at_start = g.compiled.load(std::memory_order_relaxed);
		}
		const auto state = Snapshot();
		const auto compiled     = g.compiled.load(std::memory_order_relaxed);
		const auto last_compile = g.last_compile_ns.load(std::memory_order_relaxed);
		auto       shaders      = fmt::format("{} new in this stall", compiled - compiled_at_start);
		if (last_compile != 0) {
			shaders += fmt::format(", last one {:.0f} s ago", Seconds(now - last_compile));
		}
		const auto quiet = flips == 0
		                       ? std::string("no flip yet")
		                       : fmt::format("no flip for {:.0f} s", Seconds(reporter.QuietNs()));
		WriteLine(fmt::format(
		    "STALL +{} s: {} | gpu: {} | waits: {} | shaders: {} | queues: {} | flips: {}, {} | "
		    "skips {} | heap: {}\n",
		    up_s, quiet, FormatGpu(state.current, now), FormatQueueWaits(state, now), shaders,
		    Dump(Dumper::GpuQueues), flips, Dump(Dumper::FlipQueue),
		    g.skips.load(std::memory_order_relaxed), FormatHeap(heap)));
	}
}

} // namespace

void SetGpuThread() {
	t_gpu_thread = true;
	auto& g      = G();
	std::call_once(g.reporter_once, [&g] {
		const char* env = std::getenv("KYTY_FRAMECOST");
		const bool  on  = env == nullptr || std::string_view(env) != "0";
		g.framecost.store(on, std::memory_order_relaxed);
		if (on) {
			Common::DebugCounters::SetLogging(true);
		}
		WriteLine(fmt::format("FRAMECOST: {}, gpu thread os id {}\n",
		                      on ? "on, one line every 5 s (KYTY_FRAMECOST=0 turns it off)"
		                         : "off (KYTY_FRAMECOST=0)",
		                      OsThreadId()));
		std::thread(ReporterLoop).detach();
	});
	if (g.framecost.load(std::memory_order_relaxed)) {
		SetAccounting(true);
	}
}

void ClearGpuThread() {
	if (t_gpu_thread && G().accounting.load(std::memory_order_relaxed)) {
		SetAccounting(false);
	}
	t_gpu_thread = false;
}

void SetActivity(Activity activity, const char* label, uint64_t value) {
	if (!t_gpu_thread) {
		return;
	}
	auto&                       g = G();
	std::lock_guard<std::mutex> lock(g.state_mutex);
	auto&                       current = g.state.current;
	if (current.activity == activity && current.label == label && current.value == value) {
		return; // the same state goes on: keep its start time
	}
	current = Current {.activity = activity, .label = label, .value = value, .since_ns = NowNs()};
	SwitchBucket(activity, t_cost);
}

void NoteWait(const char* kind, uint64_t addr, uint64_t ref, uint64_t mask, uint32_t func,
              uint64_t value) {
	if (!t_gpu_thread) {
		return;
	}
	t_pending = PendingWait {.set   = true,
	                         .kind  = kind,
	                         .addr  = addr,
	                         .ref   = ref,
	                         .mask  = mask,
	                         .value = value,
	                         .func  = func};
}

void QueueBlocked(uint32_t queue) {
	if (!t_gpu_thread) {
		return;
	}
	const auto pending = t_pending;
	t_pending          = {};
	if (queue >= MaxQueues) {
		return;
	}
	auto&                       g = G();
	std::lock_guard<std::mutex> lock(g.state_mutex);
	auto&                       wait = g.state.queues[queue];
	const bool same = wait.set && wait.kind == pending.kind && wait.addr == pending.addr &&
	                  wait.ref == pending.ref && wait.mask == pending.mask &&
	                  wait.func == pending.func;
	const auto since = same ? wait.since_ns : NowNs();
	wait             = QueueWait {.set      = true,
	                              .kind     = pending.kind,
	                              .addr     = pending.addr,
	                              .ref      = pending.ref,
	                              .mask     = pending.mask,
	                              .value    = pending.value,
	                              .func     = pending.func,
	                              .since_ns = since};
}

void QueueRan(uint32_t queue) {
	if (!t_gpu_thread) {
		return;
	}
	t_pending = {};
	if (queue >= MaxQueues) {
		return;
	}
	auto&                       g = G();
	std::lock_guard<std::mutex> lock(g.state_mutex);
	g.state.queues[queue] = {};
}

GpuScope::GpuScope(Activity activity, const char* label, uint64_t hash, uint64_t value,
                   uint64_t value2)
    : m_start_ns(NowNs()) {
	m_mine = Current {.activity = activity,
	                  .label    = label,
	                  .hash     = hash,
	                  .value    = value,
	                  .value2   = value2,
	                  .since_ns = m_start_ns};
	auto& g = G();
	if (activity == Activity::CreatingPipeline && value != 0) {
		std::lock_guard<std::mutex> lock(g.module_mutex);
		if (const auto it = g.modules.find(value); it != g.modules.end()) {
			m_mine.module_stage = it->second.stage;
			m_mine.hash         = it->second.hash;
			m_mine.spirv_bytes  = it->second.spirv_bytes;
		}
	}
	if (!t_gpu_thread) {
		return;
	}
	m_active = true;
	std::lock_guard<std::mutex> lock(g.state_mutex);
	m_saved           = g.state.current;
	g.state.current = m_mine;
	SwitchBucket(activity, t_cost);
}

GpuScope::~GpuScope() {
	const auto now = NowNs();
	if (m_active) {
		auto&                       g = G();
		std::lock_guard<std::mutex> lock(g.state_mutex);
		g.state.current = m_saved;
		SwitchBucket(m_saved.activity, t_cost);
	}
	const auto took = now - m_start_ns;
	if (took < SlowNs) {
		return;
	}
	if (m_mine.activity == Activity::Compiling) {
		const auto bytes = t_last_module.hash == m_mine.hash ? t_last_module.spirv_bytes : 0;
		WriteLine(fmt::format("SLOW SHADER: {} {:016x} compile {:.1f} s, {}\n",
		                      m_mine.label != nullptr ? m_mine.label : "?", m_mine.hash,
		                      Seconds(took), KbText(bytes)));
	} else if (m_mine.activity == Activity::CreatingPipeline) {
		WriteLine(fmt::format("SLOW SHADER: {} pipeline {} {:016x} driver {:.1f} s, {}\n",
		                      m_mine.label != nullptr ? m_mine.label : "?",
		                      m_mine.module_stage != nullptr ? m_mine.module_stage : "module",
		                      m_mine.module_stage != nullptr ? m_mine.hash : m_mine.value,
		                      Seconds(took), KbText(m_mine.spirv_bytes)));
	}
}

GpuState Snapshot() {
	auto&                       g = G();
	std::lock_guard<std::mutex> lock(g.state_mutex);
	return g.state;
}

uint64_t FlipCount() {
	return G().flips.load(std::memory_order_acquire);
}

void NoteFlip() {
	auto& g = G();
	g.last_flip_ns.store(NowNs(), std::memory_order_release);
	g.flips.fetch_add(1, std::memory_order_release);
}

void CountSkip() {
	G().skips.fetch_add(1, std::memory_order_relaxed);
}

void NoteModule(uint64_t id, const char* stage, uint64_t hash, uint64_t spirv_bytes) {
	auto& g = G();
	{
		std::lock_guard<std::mutex> lock(g.module_mutex);
		if (g.modules.size() >= MaxModules) {
			g.modules.clear();
		}
		g.modules[id] = ModuleInfo {.stage = stage, .hash = hash, .spirv_bytes = spirv_bytes};
	}
	t_last_module = ModuleInfo {.stage = stage, .hash = hash, .spirv_bytes = spirv_bytes};
	g.last_compile_ns.store(NowNs(), std::memory_order_relaxed);
	g.compiled.fetch_add(1, std::memory_order_relaxed);
}

uint64_t ModuleSpirvBytes(uint64_t id) {
	auto&                       g = G();
	std::lock_guard<std::mutex> lock(g.module_mutex);
	const auto                  found = g.modules.find(id);
	return found != g.modules.end() ? found->second.spirv_bytes : 0u;
}

uint64_t PickLargestModule(const uint64_t* ids, size_t count) {
	auto&                       g = G();
	std::lock_guard<std::mutex> lock(g.module_mutex);
	uint64_t                    first      = 0;
	uint64_t                    best       = 0;
	uint64_t                    best_bytes = 0;
	for (size_t i = 0; i < count; i++) {
		if (ids[i] == 0) {
			continue;
		}
		if (first == 0) {
			first = ids[i];
		}
		if (const auto it = g.modules.find(ids[i]);
		    it != g.modules.end() && (best == 0 || it->second.spirv_bytes > best_bytes)) {
			best       = ids[i];
			best_bytes = it->second.spirv_bytes;
		}
	}
	return best != 0 ? best : first;
}

void SetDumper(Dumper which, const void* owner, std::function<std::string()> dump) {
	auto&                       g = G();
	std::lock_guard<std::mutex> lock(g.dump_mutex);
	g.dumpers[static_cast<size_t>(which)] = std::move(dump);
	g.owners[static_cast<size_t>(which)]  = owner;
}

void ClearDumper(Dumper which, const void* owner) {
	auto&                       g = G();
	std::lock_guard<std::mutex> lock(g.dump_mutex);
	if (g.owners[static_cast<size_t>(which)] == owner) {
		g.dumpers[static_cast<size_t>(which)] = nullptr;
		g.owners[static_cast<size_t>(which)]  = nullptr;
	}
}

void NoteImageHeap(uint32_t capacity, uint32_t elements, uint32_t free, uint32_t retired) {
	auto&      g    = G();
	const auto made = elements > 0 ? elements - 1 : 0;
	g.heap_capacity.store(capacity, std::memory_order_relaxed);
	g.heap_made.store(made, std::memory_order_relaxed);
	g.heap_free.store(free, std::memory_order_relaxed);
	g.heap_retired.store(retired, std::memory_order_relaxed);
	const auto in_use = made > free + retired ? made - free - retired : 0;
	auto       peak   = g.heap_peak.load(std::memory_order_relaxed);
	while (in_use > peak &&
	       !g.heap_peak.compare_exchange_weak(peak, in_use, std::memory_order_relaxed)) {
	}
}

void NoteImageHeapTables(uint32_t tables) {
	G().heap_tables.store(tables, std::memory_order_relaxed);
}

HeapCounts ImageHeapCounts() {
	auto& g = G();
	return HeapCounts {.capacity = g.heap_capacity.load(std::memory_order_relaxed),
	                   .made     = g.heap_made.load(std::memory_order_relaxed),
	                   .free     = g.heap_free.load(std::memory_order_relaxed),
	                   .retired  = g.heap_retired.load(std::memory_order_relaxed),
	                   .tables   = g.heap_tables.load(std::memory_order_relaxed),
	                   .peak     = g.heap_peak.load(std::memory_order_relaxed)};
}

std::string FormatHeap(const HeapCounts& counts) {
	if (counts.capacity == 0) {
		return "not used yet";
	}
	return fmt::format(
	    "image heap {} of {} slots made, {} in use (peak {}), {} free, {} retired, {} tables",
	    counts.made, counts.capacity, counts.InUse(), counts.peak, counts.free, counts.retired,
	    counts.tables);
}

void WriteReportLine(const std::string& line) {
	WriteLine(line);
}

bool HeapLine::Due(int64_t now_ns, const HeapCounts& counts) {
	if (counts.capacity == 0) {
		return false;
	}
	if (m_any && (now_ns - m_last_ns < PeriodNs || counts == m_last)) {
		return false;
	}
	m_any     = true;
	m_last_ns = now_ns;
	m_last    = counts;
	return true;
}

Reporter::Action Reporter::Tick(int64_t now_ns, int64_t start_ns, uint64_t flips,
                                int64_t last_flip_ns) {
	if (m_in_stall) {
		if (flips != m_stall_flips) {
			m_in_stall = false;
			m_stall_ns = (flips > 0 ? last_flip_ns : now_ns) - m_stall_start;
			return Action::End;
		}
		m_quiet_ns = now_ns - m_stall_start;
		if (now_ns < m_next_ns) {
			return Action::None;
		}
		m_next_ns += PeriodNs;
		if (m_next_ns <= now_ns) {
			m_next_ns = now_ns + PeriodNs; // after a late tick, no burst of lines
		}
		return Action::Report;
	}
	const bool    first = flips == 0;
	const int64_t base  = first ? start_ns : last_flip_ns;
	const int64_t limit = first ? FirstFlipNs : QuietLimitNs;
	if (now_ns - base < limit) {
		return Action::None;
	}
	m_in_stall          = true;
	m_before_first_flip = first;
	m_stall_flips       = flips;
	m_stall_start       = base;
	m_quiet_ns          = now_ns - base;
	m_next_ns           = now_ns + PeriodNs;
	return Action::Start;
}

std::string FormatGpu(const Current& current, int64_t now_ns) {
	const double for_s = Seconds(now_ns - current.since_ns);
	const auto*  label = current.label != nullptr ? current.label : "?";
	switch (current.activity) {
		case Activity::Running:
			if (std::string_view(label) == "queue") {
				return fmt::format("running q{} for {:.1f} s", current.value, for_s);
			}
			return fmt::format("running {} for {:.1f} s", label, for_s);
		case Activity::Idle: return fmt::format("idle, nothing submitted, for {:.1f} s", for_s);
		case Activity::AllQueuesBlocked: return "all queues blocked (see waits)";
		case Activity::Compiling:
			return fmt::format("compiling {} shader {:016x} for {:.1f} s", label, current.hash,
			                   for_s);
		case Activity::CreatingPipeline:
			if (current.module_stage == nullptr) {
				return fmt::format("creating {} pipeline (module {:016x}) for {:.1f} s", label,
				                   current.value, for_s);
			}
			return fmt::format("creating {} pipeline ({} {:016x}, {}) for {:.1f} s", label,
			                   current.module_stage, current.hash, KbText(current.spirv_bytes),
			                   for_s);
		case Activity::WaitFlipDone:
			return fmt::format("WAIT_FLIP_DONE [0x{:x}] for {:.1f} s", current.value, for_s);
		case Activity::WaitFlipSlot:
			return fmt::format("waiting for a flip slot (flip queue full) for {:.1f} s", for_s);
		case Activity::WaitHostFence:
			return fmt::format("host GPU fence wait, tick {} (done {}) for {:.1f} s", current.value,
			                   current.value2, for_s);
	}
	return "?";
}

std::string FormatQueueWaits(const GpuState& state, int64_t now_ns) {
	std::string out;
	size_t      shown = 0;
	size_t      more  = 0;
	for (uint32_t queue = 0; queue < MaxQueues; queue++) {
		const auto& wait = state.queues[queue];
		if (!wait.set) {
			continue;
		}
		if (shown == MaxWaitsShown) {
			more++;
			continue;
		}
		if (!out.empty()) {
			out += "; ";
		}
		const double for_s = Seconds(now_ns - wait.since_ns);
		if (wait.kind == nullptr) {
			out += fmt::format("q{} suspended (no wait noted) for {:.0f} s", queue, for_s);
		} else if (std::string_view(wait.kind) == "MEM_SEMAPHORE") {
			out += fmt::format("q{} MEM_SEMAPHORE [0x{:x}] count {} for {:.0f} s", queue, wait.addr,
			                   wait.value, for_s);
		} else {
			out += fmt::format("q{} {} [0x{:x}] & {:x} {} {:x}, now {:x}, for {:.0f} s", queue,
			                   wait.kind, wait.addr, wait.mask, FuncText(wait.func), wait.ref,
			                   wait.value, for_s);
		}
		shown++;
	}
	if (more != 0) {
		out += fmt::format("; +{} more", more);
	}
	return out.empty() ? std::string("none") : out;
}

CostScope::CostScope(Cost cost, bool keep_outer) {
	if (!t_gpu_thread || (keep_outer && t_cost != Cost::Other)) {
		return;
	}
	m_active = true;
	m_saved  = t_cost;
	SwitchBucket(t_activity, cost);
}

void CostScope::End() {
	if (!m_active) {
		return;
	}
	m_active = false;
	SwitchBucket(t_activity, m_saved);
}

WaitSiteScope::WaitSiteScope(WaitSite site) {
	if (t_wait_site == WaitSite::Other) {
		t_wait_site = site;
		m_set       = true;
	}
}

WaitSiteScope::~WaitSiteScope() {
	if (m_set) {
		t_wait_site = WaitSite::Other;
	}
}

void NoteWait(int64_t ns) {
	auto&      g    = G();
	const auto site = static_cast<size_t>(t_wait_site);
	g.wait_count[site].fetch_add(1, std::memory_order_relaxed);
	g.wait_ns[site].fetch_add(ns > 0 ? ns : 0, std::memory_order_relaxed);
}

size_t BucketIndex(Activity activity, Cost cost) {
	return activity == Activity::Running ? ActivityCount + static_cast<size_t>(cost)
	                                     : static_cast<size_t>(activity);
}

std::array<int64_t, CostBuckets> CostTotals(int64_t now_ns) {
	auto&                            g = G();
	std::array<int64_t, CostBuckets> out {};
	for (int attempt = 0; attempt < 1000; attempt++) {
		const auto seq = g.cost_seq.load(std::memory_order_acquire);
		if ((seq & 1u) != 0) {
			std::this_thread::yield();
			continue;
		}
		for (size_t i = 0; i < CostBuckets; i++) {
			out[i] = g.cost_ns[i].load(std::memory_order_relaxed);
		}
		const auto open  = g.open_bucket.load(std::memory_order_relaxed);
		const auto since = g.open_since.load(std::memory_order_relaxed);
		const bool on    = g.accounting.load(std::memory_order_relaxed);
		std::atomic_thread_fence(std::memory_order_acquire);
		if (g.cost_seq.load(std::memory_order_relaxed) != seq) {
			continue;
		}
		if (on && open < CostBuckets && now_ns > since) {
			out[open] += now_ns - since;
		}
		return out;
	}
	return out;
}

int64_t SteadyNowNs() {
	return NowNs();
}

std::string FormatFrameCost(long long up_s, const FrameCost& cost) {
	static constexpr std::array<const char*, static_cast<size_t>(Cost::Count)> Names = {
	    "other",          "context lock",     "pending ops",       "draw programs",
	    "draw resources", "draw binds",       "draw buffers",      "draw pipeline",
	    "draw targets",   "draw commit",      "draw rest",         "dispatch program",
	    "dispatch pipeline", "dispatch binds", "dispatch commit",  "dispatch rest",
	    "unmap drains",   "finish",           "cleanup",           "downloads",
	    "heap rebind",    "heap commit",      "find buffers",      "bind images",
	    "bind buffers",   "materialize"};
	static constexpr std::array<const char*, WaitSiteCount> WaitNames = {
	    "other",   "buffer readback", "write-back",  "unmap drain", "guest wait idle",
	    "gds read", "fault buffer",   "stream wrap", "occlusion",   "present",
	    "buffer cleanup", "finish",   "background"};
	// A missing name would leave a null at the end.
	static_assert(Names.back() != nullptr && WaitNames.back() != nullptr);
	const bool   per_frame = cost.frames > 0;
	const double div       = per_frame ? static_cast<double>(cost.frames) : 1.0;
	const auto   ms        = [div](int64_t ns) {
        const double v = static_cast<double>(ns) / 1e6 / div;
        return v < 10.0 ? fmt::format("{:.1f}", v) : fmt::format("{:.0f}", v);
	};
	const auto count = [div, per_frame](uint64_t n) {
		const double v = static_cast<double>(n) / div;
		return per_frame && v < 10.0 ? fmt::format("{:.1f}", v) : fmt::format("{:.0f}", v);
	};
	const auto mb = [div](uint64_t bytes) {
		return fmt::format("{:.1f} MB", static_cast<double>(bytes) / 1e6 / div);
	};
	const auto activity = [&cost](Activity a) { return cost.bucket_ns[BucketIndex(a, Cost::Other)]; };
	int64_t    counted  = 0;
	int64_t    running  = 0;
	for (size_t i = 0; i < CostBuckets; i++) {
		counted += cost.bucket_ns[i];
		if (i >= ActivityCount) {
			running += cost.bucket_ns[i];
		}
	}
	std::string out = fmt::format(
	    "FRAMECOST +{} s: {} frame{} in {:.1f} s, {} {} (counted {}) | gpu thread: idle {}, "
	    "blocked {}, flip wait {}, flip slot {}, host fence {}, compiling {}, pipeline builds {}, "
	    "running {} =",
	    up_s, cost.frames, cost.frames == 1 ? "" : "s", Seconds(cost.span_ns),
	    per_frame ? "ms per frame" : "ms in this window (no frame)", ms(cost.span_ns), ms(counted),
	    ms(activity(Activity::Idle)), ms(activity(Activity::AllQueuesBlocked)),
	    ms(activity(Activity::WaitFlipDone)), ms(activity(Activity::WaitFlipSlot)),
	    ms(activity(Activity::WaitHostFence)), ms(activity(Activity::Compiling)),
	    ms(activity(Activity::CreatingPipeline)), ms(running));
	for (size_t i = 0; i < Names.size(); i++) {
		out += fmt::format("{} {} {}", i == 0 ? "" : ",", Names[i], ms(cost.bucket_ns[ActivityCount + i]));
	}
	out += fmt::format(
	    " | counts: draws {}, dispatches {}, submits {}, host fence waits {}, gpu faults {}, "
	    "pipelines {}, shaders {}, upload {} (textures {}), download {}, metadata readbacks {}, "
	    "stream ring {}",
	    count(cost.draws), count(cost.dispatches), count(cost.submits), count(cost.fence_waits),
	    count(cost.gpu_faults), count(cost.pipelines), count(cost.shaders), mb(cost.upload_bytes),
	    mb(cost.texture_upload_bytes), mb(cost.download_bytes), count(cost.metadata_readbacks),
	    mb(cost.stream_bytes));
	// Totals of this window, not per frame: builds are few and long.
	out += fmt::format(" | async pipelines in {:.1f} s: {} started, {} ready, {:.1f} s building, {} dispatches skipped",
	                   Seconds(cost.span_ns), cost.async_started, cost.async_ready,
	                   Seconds(cost.async_build_ns), cost.skipped_dispatches);
	// Fence waits by site, the longest first: count (ms), per frame.
	std::array<size_t, WaitSiteCount> sites {};
	for (size_t i = 0; i < sites.size(); i++) {
		sites[i] = i;
	}
	std::stable_sort(sites.begin(), sites.end(),
	                 [&cost](size_t a, size_t b) { return cost.wait_ns[a] > cost.wait_ns[b]; });
	std::string waits;
	for (const auto site: sites) {
		if (cost.wait_count[site] != 0) {
			waits += fmt::format("{}{} {} ({} ms)", waits.empty() ? "" : ", ", WaitNames[site],
			                     count(cost.wait_count[site]), ms(cost.wait_ns[site]));
		}
	}
	out += " | waits: " + (waits.empty() ? std::string("none") : waits);
	out += fmt::format(" | any thread: finishes {} ({} ms), unmap drains {} ({} ms)\n",
	                   count(cost.finishes), ms(cost.finish_ns), count(cost.unmap_drains),
	                   ms(cost.unmap_drain_ns));
	return out;
}

std::string FormatWarmUp(ParallelPhase phase, size_t done, size_t count, size_t threads, int64_t elapsed_ms,
                         size_t prev_done, int64_t prev_ms) {
	switch (phase) {
		case ParallelPhase::Start:
			return fmt::format(
			    "Shader cache: warm-up of {} pipelines started, {} threads (graphics first, then compute)\n",
			    count, threads);
		case ParallelPhase::Running: {
			const int64_t span_ms = std::max<int64_t>(elapsed_ms - prev_ms, 1);
			const double  rate =
			    static_cast<double>(done - std::min(prev_done, done)) * 1000.0 / static_cast<double>(span_ms);
			return fmt::format("Shader cache: warm-up {} of {} after {} s (last {} s: {} a second)\n", done,
			                   count, elapsed_ms / 1000, (span_ms + 500) / 1000,
			                   rate < 10.0 ? fmt::format("{:.1f}", rate) : fmt::format("{:.0f}", rate));
		}
		case ParallelPhase::Done:
			return fmt::format("Shader cache: warm-up done, {} pipelines in {:.1f} s\n", count,
			                   static_cast<double>(elapsed_ms) / 1000.0);
	}
	return {};
}

std::chrono::steady_clock::time_point FastTime() {
	return std::chrono::steady_clock::time_point(
	    std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::nanoseconds(FastNowNs())));
}

} // namespace Common::StallReport

namespace Common {

void ReportParallelProgress(ParallelPhase phase, size_t done, size_t count, size_t threads, int64_t elapsed_ms) {
	static std::mutex mutex;
	static size_t     prev_done = 0;
	static int64_t    prev_ms   = 0;
	std::lock_guard   lock(mutex);
	if (phase == ParallelPhase::Start) {
		prev_done = 0;
		prev_ms   = 0;
	}
	StallReport::WriteReportLine(
	    StallReport::FormatWarmUp(phase, done, count, threads, elapsed_ms, prev_done, prev_ms));
	prev_done = done;
	prev_ms   = elapsed_ms;
}

} // namespace Common
