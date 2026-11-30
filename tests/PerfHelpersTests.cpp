#include "common/asyncJobs.h"
#include "common/parallelFor.h"
#include "common/rangeJournal.h"
#include "common/serialIndex.h"
#include "common/stableOrdinals.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <gtest/gtest.h>
#include <map>
#include <mutex>
#include <random>
#include <set>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace std::chrono_literals;

std::atomic<uint32_t> g_pumps {0};
std::thread::id       g_pump_thread;

TEST(ParallelFor, AThreadWithAWaitPumpPumpsAndRunsNoJob) {
	constexpr size_t                   jobs = 64;
	std::vector<std::atomic<uint32_t>> runs(jobs);
	std::atomic<bool>                  caller_ran {false};
	const auto                         caller = std::this_thread::get_id();
	g_pumps       = 0;
	g_pump_thread = {};
	Common::SetParallelWaitPump([] {
		g_pumps.fetch_add(1);
		g_pump_thread = std::this_thread::get_id();
	});
	Common::ParallelFor(jobs, [&](size_t i) {
		runs[i].fetch_add(1);
		if (std::this_thread::get_id() == caller) caller_ran = true;
		std::this_thread::sleep_for(20ms);
	});
	Common::SetParallelWaitPump(nullptr);
	EXPECT_TRUE(std::ranges::all_of(runs, [](const auto& r) { return r.load() == 1u; }));
	EXPECT_FALSE(caller_ran.load());
	EXPECT_GE(g_pumps.load(), 1u);
	EXPECT_EQ(g_pump_thread, caller);

	// Another thread's pump does not apply here: the caller works again.
	std::jthread other([] { Common::SetParallelWaitPump([] { g_pumps.fetch_add(1000); }); });
	other.join();
	const auto before = g_pumps.load();
	caller_ran        = false;
	Common::ParallelFor(jobs, [&](size_t) {
		if (std::this_thread::get_id() == caller) caller_ran = true;
		std::this_thread::sleep_for(5ms);
	});
	Common::SetParallelWaitPump(nullptr);
	EXPECT_EQ(g_pumps.load(), before);
	EXPECT_TRUE(caller_ran.load());
}

TEST(AsyncJobs, EachJobRunsOnceOnAWorker) {
	constexpr uint32_t   jobs = 500;
	std::vector<std::atomic<uint32_t>> runs(jobs);
	std::mutex                         mutex;
	std::set<std::thread::id>          threads;
	std::vector<Common::Completion>    done(jobs);
	{
		Common::AsyncJobs pool(3);
		for (uint32_t i = 0; i < jobs; ++i) {
			pool.Post([&, i] {
				runs[i].fetch_add(1);
				{
					std::scoped_lock lock(mutex);
					threads.insert(std::this_thread::get_id());
				}
				done[i].Set();
			});
		}
		for (auto& completion: done) ASSERT_TRUE(completion.WaitFor(10s));
	}
	for (const auto& count: runs) EXPECT_EQ(count.load(), 1u);
	EXPECT_EQ(threads.count(std::this_thread::get_id()), 0u);
	EXPECT_GE(threads.size(), 1u);
	EXPECT_LE(threads.size(), 3u);
}

TEST(AsyncJobs, StopDropsQueuedJobsAndWaitsForRunningOnes) {
	Common::AsyncJobs  pool(1);
	Common::Completion started, release;
	std::atomic<bool>  finished {false};
	std::atomic<int>   later_runs {0};
	pool.Post([&] {
		started.Set();
		release.WaitFor(10s);
		finished = true;
	});
	ASSERT_TRUE(started.WaitFor(10s));
	for (int i = 0; i < 5; ++i) pool.Post([&] { later_runs.fetch_add(1); });
	EXPECT_EQ(pool.Queued(), 5u);
	std::thread releaser([&] {
		std::this_thread::sleep_for(50ms);
		release.Set();
	});
	EXPECT_EQ(pool.Stop(), 5u); // returns after the running job ends
	releaser.join();
	EXPECT_TRUE(finished.load());
	EXPECT_EQ(later_runs.load(), 0);
	// Posts after Stop() are ignored, and a second Stop() drops nothing.
	pool.Post([&] { later_runs.fetch_add(1); });
	EXPECT_EQ(pool.Stop(), 0u);
	EXPECT_EQ(later_runs.load(), 0);
}

TEST(Completion, WaitForEndsAtTheLimitOrWhenSet) {
	Common::Completion completion;
	EXPECT_FALSE(completion.IsSet());
	const auto start = std::chrono::steady_clock::now();
	EXPECT_FALSE(completion.WaitFor(30ms));
	EXPECT_GE(std::chrono::steady_clock::now() - start, 25ms);
	std::thread setter([&] {
		std::this_thread::sleep_for(20ms);
		completion.Set();
	});
	EXPECT_TRUE(completion.WaitFor(10s));
	EXPECT_TRUE(completion.IsSet());
	EXPECT_TRUE(completion.WaitFor(0ms));
	setter.join();
}

TEST(SerialIndex, AddRemoveAndCollect) {
	Common::SerialIndex index;
	index.Add(7, 3);
	index.Add(7, 3); // a second Add of the same pair does nothing
	index.Add(7, 1);
	index.Add(9, 2);
	index.Remove(5, 1); // an unknown serial
	index.Remove(9, 4); // an unknown index
	std::vector<uint32_t> out;
	const std::vector<uint64_t> serials {9, 7, 7, 11};
	index.Collect(serials, out);
	EXPECT_EQ(out, (std::vector<uint32_t> {1, 2, 3}));
	index.Remove(7, 3);
	index.Remove(7, 1);
	EXPECT_EQ(index.Serials(), 1u);
	out.clear();
	index.Collect(serials, out);
	EXPECT_EQ(out, (std::vector<uint32_t> {2}));
}

// The image heap's use: elements take a serial when bound and drop it when reused. A lookup of the
// changed serials, filtered as the heap filters, must give what a scan of every element gives.
TEST(SerialIndex, MatchesAFullScanOfElements) {
	struct Element {
		uint64_t serial = 0;
		bool     image  = false;
		uint32_t refs   = 0;
	};
	struct Change {
		uint64_t serial = 0;
	};
	std::mt19937                       random(1234);
	const auto                         pick = [&](uint32_t limit) {
        return std::uniform_int_distribution<uint32_t>(0, limit - 1u)(random);
	};
	std::vector<Element>  elements(1); // element 0 is the null element
	Common::SerialIndex   index;
	uint64_t              next_serial = 1;
	uint32_t              matched     = 0;
	const auto            set_image   = [&](uint32_t at, bool image, uint64_t serial) {
        if (elements[at].image) index.Remove(elements[at].serial, at);
        elements[at].image  = image;
        elements[at].serial = serial;
        if (image) index.Add(serial, at);
	};
	for (int step = 0; step < 20000; ++step) {
		const auto op = pick(10);
		if (op == 0 || elements.size() < 4) {
			elements.emplace_back(); // a new element, not yet bound
			elements.back().refs = 1;
		} else if (op <= 2) {
			// Reuse: Allocate resets a released element.
			const auto at = 1u + pick(static_cast<uint32_t>(elements.size() - 1u));
			if (elements[at].refs == 0u) {
				set_image(at, false, 0);
				elements[at] = {};
				elements[at].refs = 1;
			}
		} else if (op <= 4) {
			// Bind: a new image, or the image (and serial) of another element.
			const auto at = 1u + pick(static_cast<uint32_t>(elements.size() - 1u));
			const auto other = 1u + pick(static_cast<uint32_t>(elements.size() - 1u));
			const auto serial = (pick(3) == 0 && elements[other].image) ? elements[other].serial
			                                                           : next_serial++;
			if (!elements[at].image) set_image(at, true, serial);
		} else if (op == 5) {
			auto& element = elements[1u + pick(static_cast<uint32_t>(elements.size() - 1u))];
			if (element.refs != 0u) --element.refs;
		} else if (op == 6) {
			++elements[1u + pick(static_cast<uint32_t>(elements.size() - 1u))].refs;
		} else {
			// A lookup of a few changed serials, some unknown, some repeated.
			std::vector<Change> changes(1u + pick(6));
			for (auto& change: changes) {
				const auto& element = elements[1u + pick(static_cast<uint32_t>(elements.size() - 1u))];
				change.serial = pick(4) == 0 ? next_serial + 100u : element.serial;
			}
			std::ranges::sort(changes, {}, &Change::serial);
			std::vector<uint32_t> found;
			index.Collect(changes, found, &Change::serial);
			std::erase_if(found, [&](uint32_t at) { return elements[at].refs == 0u || !elements[at].image; });
			std::vector<uint32_t> scan;
			for (uint32_t at = 1; at < elements.size(); ++at) {
				if (elements[at].refs != 0u && elements[at].image &&
				    std::ranges::binary_search(changes, elements[at].serial, {}, &Change::serial)) {
					scan.push_back(at);
				}
			}
			ASSERT_EQ(found, scan) << "step " << step;
			matched += static_cast<uint32_t>(scan.size());
		}
	}
	EXPECT_GT(matched, 1000u); // the lookups found elements, so the check compared real sets
}

TEST(RangeJournal, OverlapWrapAndReach) {
	Common::RangeJournal journal;
	const auto           start = journal.Head();
	EXPECT_TRUE(journal.Reaches(start));
	EXPECT_FALSE(journal.Reaches(0));
	EXPECT_FALSE(journal.Reaches(start + 1u));
	EXPECT_FALSE(journal.Touches(start, 0, UINT64_MAX / 2u));
	journal.Push(0x1000, 0x100);
	EXPECT_TRUE(journal.Touches(start, 0x10ff, 1));
	EXPECT_TRUE(journal.Touches(start, 0x0, 0x1001));
	EXPECT_FALSE(journal.Touches(start, 0x1100, 0x100));
	EXPECT_FALSE(journal.Touches(start, 0x0, 0x1000));
	EXPECT_FALSE(journal.Touches(journal.Head(), 0x1000, 0x100));
	for (uint64_t i = 1; i < Common::RangeJournal::SIZE; ++i) journal.Push(0x100000, 0x10);
	EXPECT_TRUE(journal.Reaches(start));
	EXPECT_TRUE(journal.Touches(start, 0x1000, 1));
	journal.Push(0x200000, 0x10);
	EXPECT_FALSE(journal.Reaches(start));
	EXPECT_TRUE(journal.Reaches(start + 1u));
	EXPECT_FALSE(journal.Touches(start + 1u, 0x1000, 1));
	EXPECT_TRUE(journal.Touches(start + 1u, 0x20000f, 1));
}

TEST(StableOrdinals, RowsAgreeWithAFullRebuild) {
	using Ordinals = Common::StableOrdinals<uint32_t, std::hash<uint32_t>>;
	std::mt19937 random(7);
	const auto   pick = [&](uint32_t n) { return static_cast<uint32_t>(random() % n); };
	for (const uint32_t capacity: {16u, 64u}) {
		// Rows with values (0: null), numbered in row order, as a full call does.
		std::vector<uint32_t> values(80), numbers(80, 0);
		for (auto& value: values) value = pick(4) == 0 ? 0u : 1u + pick(12);
		Ordinals                     ordinals;
		std::map<uint32_t, uint32_t> given;
		ordinals.Begin(capacity);
		for (size_t row = 0; row < values.size(); ++row) {
			if (values[row] == 0) continue;
			numbers[row] = given.try_emplace(values[row], static_cast<uint32_t>(given.size() + 1u)).first->second;
			ASSERT_TRUE(ordinals.Seed(values[row], numbers[row]));
		}
		ordinals.Ready();
		uint32_t full = 0;
		for (uint32_t step = 0; step < 5000; ++step) {
			std::set<size_t> rows;
			for (uint32_t i = 0; i < 1u + pick(6); ++i) rows.insert(pick(static_cast<uint32_t>(values.size())));
			std::set<uint32_t> distinct;
			auto               next = values;
			for (const auto row: rows) next[row] = pick(4) == 0 ? 0u : 1u + pick(capacity == 16u ? 24u : 60u);
			for (const auto value: next) {
				if (value != 0) distinct.insert(value);
			}
			if (distinct.size() > capacity) {
				++full;
				continue;
			}
			for (const auto row: rows) {
				if (numbers[row] != 0) ASSERT_TRUE(ordinals.Release(numbers[row]));
			}
			for (const auto row: rows) {
				numbers[row] = next[row] == 0 ? 0u : ordinals.Acquire(next[row]);
				ASSERT_EQ(numbers[row] == 0, next[row] == 0) << "step " << step;
			}
			const auto before = std::exchange(values, next);
			std::set<uint32_t> used;
			for (size_t row = 0; row < values.size(); ++row) {
				if (values[row] == 0) continue;
				used.insert(numbers[row]);
				ASSERT_LE(numbers[row], capacity);
				const auto* const value = ordinals.Find(numbers[row]);
				ASSERT_NE(value, nullptr);
				ASSERT_EQ(*value, values[row]);
			}
			ASSERT_EQ(used.size(), distinct.size()); // One number for each value.
			for (uint32_t number = 1; number <= capacity; ++number) {
				ASSERT_EQ(ordinals.Find(number) != nullptr, used.contains(number));
			}
		}
		if (capacity == 16u) EXPECT_GT(full, 10u);
	}
	Ordinals full;
	full.Begin(1);
	EXPECT_TRUE(full.Seed(5, 1));
	EXPECT_FALSE(full.Seed(6, 1));
	EXPECT_FALSE(full.Seed(6, 0));
	full.Ready();
	EXPECT_EQ(full.Acquire(7), 0u);
	EXPECT_EQ(full.Find(0), nullptr);
}

} // namespace

int main(int argc, char** argv) {
	testing::InitGoogleTest(&argc, argv);
	return RUN_ALL_TESTS();
}
