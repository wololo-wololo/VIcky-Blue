#include "common/stallReport.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <gtest/gtest.h>
#include <string>
#include <thread>
#include <vector>

namespace {

using Common::StallReport::Activity;
using Common::StallReport::Current;
using Common::StallReport::GpuState;
using Common::StallReport::Reporter;
using Action = Common::StallReport::Reporter::Action;

constexpr int64_t S = 1'000'000'000;

bool Has(const std::string& text, const std::string& part) {
	return text.find(part) != std::string::npos;
}

TEST(StallReporter, NoFlipYetReportsFrom30Seconds) {
	Reporter reporter;
	EXPECT_EQ(reporter.Tick(29 * S, 0, 0, 0), Action::None);
	EXPECT_EQ(reporter.Tick(30 * S, 0, 0, 0), Action::Start);
	EXPECT_TRUE(reporter.BeforeFirstFlip());
	EXPECT_EQ(reporter.QuietNs(), 30 * S);
	EXPECT_EQ(reporter.Tick(34 * S, 0, 0, 0), Action::None);
	EXPECT_EQ(reporter.Tick(35 * S, 0, 0, 0), Action::Report);
	// The first frame ends it.
	EXPECT_EQ(reporter.Tick(37 * S, 0, 1, 36 * S), Action::End);
	EXPECT_EQ(reporter.StallNs(), 36 * S);
}

TEST(StallReporter, AfterFirstFlipTenSecondsThenEveryFive) {
	Reporter reporter;
	const int64_t last = 40 * S;
	EXPECT_EQ(reporter.Tick(45 * S, 0, 100, last), Action::None);
	EXPECT_EQ(reporter.Tick(49 * S, 0, 100, last), Action::None);
	EXPECT_EQ(reporter.Tick(50 * S, 0, 100, last), Action::Start);
	EXPECT_FALSE(reporter.BeforeFirstFlip());
	EXPECT_EQ(reporter.QuietNs(), 10 * S);
	EXPECT_EQ(reporter.Tick(51 * S, 0, 100, last), Action::None);
	EXPECT_EQ(reporter.Tick(55 * S, 0, 100, last), Action::Report);
	EXPECT_EQ(reporter.QuietNs(), 15 * S);
	EXPECT_EQ(reporter.Tick(57 * S, 0, 100, last), Action::None);
	EXPECT_EQ(reporter.Tick(60 * S, 0, 100, last), Action::Report);
	EXPECT_EQ(reporter.Tick(64 * S, 0, 101, 63 * S), Action::End);
	EXPECT_EQ(reporter.StallNs(), 23 * S);
	// Frames go on: quiet again.
	EXPECT_EQ(reporter.Tick(70 * S, 0, 300, 69 * S), Action::None);
}

TEST(StallReporter, LateTickGivesNoBurst) {
	Reporter reporter;
	EXPECT_EQ(reporter.Tick(50 * S, 0, 1, 40 * S), Action::Start);
	EXPECT_EQ(reporter.Tick(72 * S, 0, 1, 40 * S), Action::Report);
	EXPECT_EQ(reporter.Tick(73 * S, 0, 1, 40 * S), Action::None);
	EXPECT_EQ(reporter.Tick(76 * S, 0, 1, 40 * S), Action::None);
	EXPECT_EQ(reporter.Tick(77 * S, 0, 1, 40 * S), Action::Report);
}

TEST(StallFormat, EachGpuState) {
	using Common::StallReport::FormatGpu;
	const int64_t now = 100 * S;
	Current c;
	c.since_ns = 90 * S;

	c.activity = Activity::Running;
	c.label    = "queue";
	c.value    = 3;
	EXPECT_EQ(FormatGpu(c, now), "running q3 for 10.0 s");
	c.label = "host command";
	EXPECT_EQ(FormatGpu(c, now), "running host command for 10.0 s");

	c.activity = Activity::Idle;
	EXPECT_EQ(FormatGpu(c, now), "idle, nothing submitted, for 10.0 s");
	c.activity = Activity::AllQueuesBlocked;
	EXPECT_EQ(FormatGpu(c, now), "all queues blocked (see waits)");

	c.activity = Activity::Compiling;
	c.label    = "CS";
	c.hash     = 0x9d22ec1f658c72a8ull;
	EXPECT_EQ(FormatGpu(c, now), "compiling CS shader 9d22ec1f658c72a8 for 10.0 s");

	c.activity     = Activity::CreatingPipeline;
	c.label        = "compute";
	c.module_stage = "CS";
	c.spirv_bytes  = 974 * 1024;
	EXPECT_EQ(FormatGpu(c, now),
	          "creating compute pipeline (CS 9d22ec1f658c72a8, 974 KB SPIR-V) for 10.0 s");
	c.module_stage = nullptr;
	c.value        = 0x1234;
	EXPECT_EQ(FormatGpu(c, now), "creating compute pipeline (module 0000000000001234) for 10.0 s");

	c.activity = Activity::WaitFlipDone;
	c.value    = 0x10046f9fb0ull;
	EXPECT_EQ(FormatGpu(c, now), "WAIT_FLIP_DONE [0x10046f9fb0] for 10.0 s");
	c.activity = Activity::WaitFlipSlot;
	EXPECT_EQ(FormatGpu(c, now), "waiting for a flip slot (flip queue full) for 10.0 s");
	c.activity = Activity::WaitHostFence;
	c.value    = 812;
	c.value2   = 811;
	EXPECT_EQ(FormatGpu(c, now), "host GPU fence wait, tick 812 (done 811) for 10.0 s");
}

TEST(StallFormat, QueueWaits) {
	using Common::StallReport::FormatQueueWaits;
	const int64_t now = 100 * S;
	GpuState      state;
	EXPECT_EQ(FormatQueueWaits(state, now), "none");

	state.queues[0] = {.set      = true,
	                   .kind     = "WAIT_REG_MEM",
	                   .addr     = 0x10046f9fb0ull,
	                   .ref      = 1,
	                   .mask     = 0xffffffff,
	                   .value    = 0,
	                   .func     = 3,
	                   .since_ns = 59 * S};
	EXPECT_EQ(FormatQueueWaits(state, now),
	          "q0 WAIT_REG_MEM [0x10046f9fb0] & ffffffff == 1, now 0, for 41 s");

	state.queues[5] = {.set = true, .kind = "MEM_SEMAPHORE", .addr = 0x2000, .since_ns = 97 * S};
	state.queues[6] = {.set = true, .since_ns = 99 * S};
	const auto text = FormatQueueWaits(state, now);
	EXPECT_TRUE(Has(text, "; q5 MEM_SEMAPHORE [0x2000] count 0 for 3 s")) << text;
	EXPECT_TRUE(Has(text, "; q6 suspended (no wait noted) for 1 s")) << text;

	for (uint32_t q = 10; q < 20; q++) {
		state.queues[q] = {.set = true, .kind = "REWIND", .since_ns = 99 * S};
	}
	EXPECT_TRUE(Has(FormatQueueWaits(state, now), "; +7 more")) << FormatQueueWaits(state, now);
}

TEST(StallState, OnlyTheGpuThreadWrites) {
	using namespace Common::StallReport;
	std::thread other([] {
		SetActivity(Activity::WaitFlipSlot);
		NoteWait("WAIT_REG_MEM", 0x40, 1, 1, 3, 0);
		QueueBlocked(9);
	});
	other.join();
	const auto state = Snapshot();
	EXPECT_NE(state.current.activity, Activity::WaitFlipSlot);
	EXPECT_FALSE(state.queues[9].set);
}

TEST(StallState, GpuThreadStateAndQueueWaits) {
	using namespace Common::StallReport;
	std::thread gpu([] {
		SetGpuThread();

		SetActivity(Activity::Running, "queue", 3);
		const auto first = Snapshot().current;
		EXPECT_EQ(first.activity, Activity::Running);
		EXPECT_EQ(first.value, 3u);
		std::this_thread::sleep_for(std::chrono::milliseconds(2));
		SetActivity(Activity::Running, "queue", 3); // the same state keeps its start time
		EXPECT_EQ(Snapshot().current.since_ns, first.since_ns);

		// A scope shows its activity and restores the one before, with its start time.
		{
			GpuScope compile(Activity::Compiling, "CS", 0xabcull);
			EXPECT_EQ(Snapshot().current.activity, Activity::Compiling);
			{
				GpuScope fence(Activity::WaitHostFence, nullptr, 0, 7, 6);
				EXPECT_EQ(Snapshot().current.activity, Activity::WaitHostFence);
			}
			EXPECT_EQ(Snapshot().current.activity, Activity::Compiling);
		}
		EXPECT_EQ(Snapshot().current.activity, Activity::Running);
		EXPECT_EQ(Snapshot().current.since_ns, first.since_ns);

		NoteWait("WAIT_REG_MEM", 0x1000, 1, 0xffffffff, 3, 0);
		QueueBlocked(0);
		const auto blocked = Snapshot().queues[0];
		EXPECT_TRUE(blocked.set);
		EXPECT_STREQ(blocked.kind, "WAIT_REG_MEM");
		EXPECT_EQ(blocked.addr, 0x1000u);
		std::this_thread::sleep_for(std::chrono::milliseconds(2));
		NoteWait("WAIT_REG_MEM", 0x1000, 1, 0xffffffff, 3, 0); // the retry fails the same way
		QueueBlocked(0);
		EXPECT_EQ(Snapshot().queues[0].since_ns, blocked.since_ns);
		std::this_thread::sleep_for(std::chrono::milliseconds(2));
		NoteWait("WAIT_REG_MEM", 0x2000, 1, 0xffffffff, 3, 0); // a later wait in the same stream
		QueueBlocked(0);
		EXPECT_GT(Snapshot().queues[0].since_ns, blocked.since_ns);
		QueueRan(0);
		EXPECT_FALSE(Snapshot().queues[0].set);

		QueueBlocked(1); // suspended with no wait noted
		EXPECT_TRUE(Snapshot().queues[1].set);
		EXPECT_EQ(Snapshot().queues[1].kind, nullptr);
		QueueRan(1);

		ClearGpuThread();
		SetActivity(Activity::Idle);
		EXPECT_EQ(Snapshot().current.activity, Activity::Running);
	});
	gpu.join();
}

TEST(StallState, ModulesFeedPipelineScopes) {
	using namespace Common::StallReport;
	NoteModule(0x111, "VS", 0xaaa, 4096);
	NoteModule(0x222, "PS", 0xbbb, 200 * 1024);
	const uint64_t ids[4] = {0x111, 0, 0, 0x222};
	EXPECT_EQ(PickLargestModule(ids, 4), 0x222u);
	const uint64_t unknown[2] = {0, 0x999};
	EXPECT_EQ(PickLargestModule(unknown, 2), 0x999u);
	const uint64_t none[2] = {0, 0};
	EXPECT_EQ(PickLargestModule(none, 2), 0u);

	std::thread gpu([] {
		SetGpuThread();
		{
			GpuScope create(Activity::CreatingPipeline, "graphics", 0, 0x222);
			const auto current = Snapshot().current;
			EXPECT_EQ(current.activity, Activity::CreatingPipeline);
			EXPECT_STREQ(current.module_stage, "PS");
			EXPECT_EQ(current.hash, 0xbbbu);
			EXPECT_EQ(FormatGpu(current, current.since_ns),
			          "creating graphics pipeline (PS 0000000000000bbb, 200 KB SPIR-V) for 0.0 s");
		}
		ClearGpuThread();
	});
	gpu.join();
}

TEST(StallHeap, CountsAndFormat) {
	using namespace Common::StallReport;
	EXPECT_EQ(FormatHeap(HeapCounts {}), "not used yet");
	// 5 elements with the null slot: 4 made, 1 free, 1 retired, so 2 in use.
	NoteImageHeap(262144, 5, 1, 1);
	NoteImageHeapTables(3);
	auto counts = ImageHeapCounts();
	EXPECT_EQ(counts.made, 4u);
	EXPECT_EQ(counts.InUse(), 2u);
	EXPECT_EQ(counts.peak, 2u);
	EXPECT_EQ(FormatHeap(counts),
	          "image heap 4 of 262144 slots made, 2 in use (peak 2), 1 free, 1 retired, 3 tables");
	NoteImageHeap(262144, 5, 3, 0); // fewer in use: the peak stays
	counts = ImageHeapCounts();
	EXPECT_EQ(counts.InUse(), 1u);
	EXPECT_EQ(counts.peak, 2u);
}

TEST(StallHeap, HeapLineTiming) {
	using Common::StallReport::HeapCounts;
	using Common::StallReport::HeapLine;
	HeapLine   line;
	HeapCounts counts;
	EXPECT_FALSE(line.Due(1 * S, counts)); // no heap yet
	counts = {.capacity = 262144, .made = 10};
	EXPECT_TRUE(line.Due(2 * S, counts)); // the first line at once
	counts.made = 20;
	EXPECT_FALSE(line.Due(31 * S, counts)); // changed, but less than 30 s
	EXPECT_TRUE(line.Due(32 * S, counts));
	EXPECT_FALSE(line.Due(90 * S, counts)); // 30 s passed, but nothing changed
	counts.free = 1;
	EXPECT_TRUE(line.Due(91 * S, counts));
}

TEST(StallState, Dumpers) {
	using namespace Common::StallReport;
	int a = 0;
	int b = 0;
	SetDumper(Dumper::FlipQueue, &a, [] { return std::string("a"); });
	SetDumper(Dumper::FlipQueue, &b, [] { return std::string("b"); });
	ClearDumper(Dumper::FlipQueue, &a); // an old owner does not clear the new one
	// No direct read of the dumpers: this checks that the calls do not deadlock or crash.
	ClearDumper(Dumper::FlipQueue, &b);
	SUCCEED();
}

TEST(StallCost, FormatPerFrame) {
	using namespace Common::StallReport;
	FrameCost cost;
	cost.span_ns = 10 * S;
	cost.frames  = 2;
	cost.bucket_ns[BucketIndex(Activity::Idle, Cost::Other)]         = 1 * S;
	cost.bucket_ns[BucketIndex(Activity::CreatingPipeline, Cost::Other)] = 3 * S;
	cost.bucket_ns[BucketIndex(Activity::Running, Cost::Other)]      = 2 * S;
	cost.bucket_ns[BucketIndex(Activity::Running, Cost::DrawBind)]   = 4 * S;
	cost.draws                                                       = 3000;
	cost.upload_bytes                                                = 4'000'000;
	cost.finishes                                                    = 3;
	cost.finish_ns                                                   = S / 100;
	const auto text = FormatFrameCost(42, cost);
	EXPECT_TRUE(Has(text, "FRAMECOST +42 s: 2 frames in 10.0 s, ms per frame 5000 (counted 5000)"))
	    << text;
	EXPECT_TRUE(Has(text, "idle 500, blocked 0.0,")) << text;
	EXPECT_TRUE(Has(text, "pipeline builds 1500, running 3000 = other 1000, context lock 0.0,"))
	    << text;
	EXPECT_TRUE(Has(text, "draw binds 2000,")) << text;
	EXPECT_TRUE(Has(text, ", downloads 0.0, heap rebind 0.0,")) << text;
	EXPECT_TRUE(Has(text, ", materialize 0.0 | counts: draws 1500, dispatches 0.0,")) << text;
	EXPECT_TRUE(Has(text, "upload 2.0 MB (textures 0.0 MB)")) << text;
	EXPECT_TRUE(Has(text, " | waits: none | ")) << text;
	EXPECT_TRUE(Has(text, "any thread: finishes 1.5 (5.0 ms), unmap drains 0.0 (0.0 ms)\n")) << text;
}

TEST(StallCost, FormatShowsStreamAsyncAndWaitSites) {
	using namespace Common::StallReport;
	FrameCost cost;
	cost.span_ns              = 5 * S;
	cost.frames               = 2;
	cost.upload_bytes         = 6'000'000;
	cost.texture_upload_bytes = 4'000'000;
	cost.stream_bytes         = 10'000'000;
	cost.async_started        = 3;
	cost.async_ready          = 2;
	cost.async_build_ns       = 5 * S / 2;
	cost.skipped_dispatches   = 40;
	cost.bucket_ns[BucketIndex(Activity::Running, Cost::Materialize)] = S;
	const auto present = static_cast<size_t>(WaitSite::Present);
	const auto finish  = static_cast<size_t>(WaitSite::Finish);
	cost.wait_count[present] = 4;
	cost.wait_ns[present]    = S / 50; // 20 ms
	cost.wait_count[finish]  = 2;
	cost.wait_ns[finish]     = S / 10; // 100 ms
	const auto text = FormatFrameCost(5, cost);
	EXPECT_TRUE(Has(text, ", materialize 500 | counts:")) << text;
	EXPECT_TRUE(Has(text, "upload 3.0 MB (textures 2.0 MB)")) << text;
	EXPECT_TRUE(Has(text, "stream ring 5.0 MB")) << text;
	EXPECT_TRUE(Has(text, " | async pipelines in 5.0 s: 3 started, 2 ready, 2.5 s building, 40 dispatches skipped")) << text;
	// Per frame, the longest first; sites with no wait are left out.
	EXPECT_TRUE(Has(text, " | waits: finish 1.0 (50 ms), present 2.0 (10 ms) | any thread:")) << text;
}

TEST(StallCost, WaitSitesCountTheOutermostScopeOfTheirThread) {
	using namespace Common::StallReport;
	const auto read = [] { return ReadFrameCost(SteadyNowNs()); };
	std::thread waiter([&read] {
		const auto before = read();
		NoteWait(1000); // outside every scope: other
		{
			WaitSiteScope drain(WaitSite::UnmapDrain);
			WaitSiteScope inner(WaitSite::Finish); // an outer site wins
			NoteWait(2000);
		}
		{
			WaitSiteScope finish(WaitSite::Finish);
			NoteWait(3000);
		}
		NoteWait(-5); // a clock step back counts as 0 ns
		const auto delta = CostSince(read(), before);
		const auto at    = [](WaitSite s) { return static_cast<size_t>(s); };
		EXPECT_EQ(delta.wait_count[at(WaitSite::Other)], 2u);
		EXPECT_EQ(delta.wait_ns[at(WaitSite::Other)], 1000);
		EXPECT_EQ(delta.wait_count[at(WaitSite::UnmapDrain)], 1u);
		EXPECT_EQ(delta.wait_ns[at(WaitSite::UnmapDrain)], 2000);
		EXPECT_EQ(delta.wait_count[at(WaitSite::Finish)], 1u);
		EXPECT_EQ(delta.wait_ns[at(WaitSite::Finish)], 3000);
	});
	waiter.join();
}

TEST(StallCost, FormatWithNoFrame) {
	using namespace Common::StallReport;
	FrameCost cost;
	cost.span_ns                                                    = 5 * S;
	cost.bucket_ns[BucketIndex(Activity::Running, Cost::Finish)]    = 5 * S;
	cost.draws                                                      = 7;
	const auto text = FormatFrameCost(9, cost);
	EXPECT_TRUE(Has(text, "0 frames in 5.0 s, ms in this window (no frame) 5000 (counted 5000)"))
	    << text;
	EXPECT_TRUE(Has(text, ", finish 5000,")) << text;
	EXPECT_TRUE(Has(text, "counts: draws 7,")) << text;
}

TEST(StallCost, BucketsFollowActivityAndScopes) {
	using namespace Common::StallReport;
	using namespace std::chrono_literals;
	const auto index = [](Activity a, Cost c) { return BucketIndex(a, c); };
	std::thread other([] {
		CostScope ignored(Cost::DrawBind); // not the GPU thread: nothing
	});
	other.join();
	std::thread gpu([&index] {
		SetGpuThread();
		const auto start  = SteadyNowNs();
		const auto before = CostTotals(start);
		SetActivity(Activity::Running, "queue", 1);
		{
			CostScope bind(Cost::DrawBind);
			std::this_thread::sleep_for(30ms);
			{
				CostScope finish(Cost::Finish, true); // keeps DrawBind
				std::this_thread::sleep_for(10ms);
			}
			{
				GpuScope create(Activity::CreatingPipeline, "graphics");
				std::this_thread::sleep_for(30ms);
			}
		}
		{
			CostScope finish(Cost::Finish, true); // outside other scopes: Finish
			std::this_thread::sleep_for(20ms);
			finish.End();
			std::this_thread::sleep_for(20ms); // back to Other
		}
		SetActivity(Activity::Idle);
		std::this_thread::sleep_for(10ms);
		const auto now   = SteadyNowNs();
		const auto after = CostTotals(now);
		ClearGpuThread();
		const auto took = [&](Activity a, Cost c) {
			return (after[index(a, c)] - before[index(a, c)]) / 1'000'000;
		};
		EXPECT_GE(took(Activity::Running, Cost::DrawBind), 38);
		EXPECT_LT(took(Activity::Running, Cost::DrawBind), 70);
		EXPECT_GE(took(Activity::CreatingPipeline, Cost::Other), 28);
		EXPECT_LT(took(Activity::CreatingPipeline, Cost::Other), 60);
		EXPECT_GE(took(Activity::Running, Cost::Finish), 18);
		EXPECT_LT(took(Activity::Running, Cost::Finish), 45);
		EXPECT_GE(took(Activity::Running, Cost::Other), 18);
		EXPECT_GE(took(Activity::Idle, Cost::Other), 8);
		int64_t sum = 0;
		for (size_t i = 0; i < CostBuckets; i++) {
			sum += after[i] - before[i];
		}
		const auto wall = now - start;
		EXPECT_LE(std::llabs(sum - wall), 2'000'000) << sum << " vs " << wall;
	});
	gpu.join();
}

TEST(StallWarmUp, Lines) {
	using Common::ParallelPhase;
	using Common::StallReport::FormatWarmUp;
	EXPECT_EQ(FormatWarmUp(ParallelPhase::Start, 0, 3232, 8, 0, 0, 0),
	          "Shader cache: warm-up of 3232 pipelines started, 8 threads (graphics first, then compute)\n");
	EXPECT_EQ(FormatWarmUp(ParallelPhase::Running, 1200, 3232, 8, 20'000, 600, 10'000),
	          "Shader cache: warm-up 1200 of 3232 after 20 s (last 10 s: 60 a second)\n");
	EXPECT_EQ(FormatWarmUp(ParallelPhase::Running, 1203, 3232, 8, 30'010, 1200, 20'000),
	          "Shader cache: warm-up 1203 of 3232 after 30 s (last 10 s: 0.3 a second)\n");
	EXPECT_EQ(FormatWarmUp(ParallelPhase::Done, 3232, 3232, 8, 41'300, 1203, 30'010),
	          "Shader cache: warm-up done, 3232 pipelines in 41.3 s\n");
}

TEST(StallWarmUp, ParallelForRunsEachJobOnceAndItsReporterStops) {
	using namespace std::chrono_literals;
	std::vector<std::atomic_int> hits(400);
	Common::ParallelFor(
	    hits.size(),
	    [&](size_t i) {
		    hits[i]++;
		    std::this_thread::sleep_for(100us);
	    },
	    2ms);
	for (const auto& hit: hits) {
		EXPECT_EQ(hit.load(), 1);
	}
	Common::ParallelFor(0, [](size_t) { FAIL() << "no job for a count of 0"; });
}

} // namespace

int main(int argc, char** argv) {
	testing::InitGoogleTest(&argc, argv);
	return RUN_ALL_TESTS();
}
