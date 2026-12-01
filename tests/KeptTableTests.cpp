#include "graphics/host_gpu/rangeSet.h"
#include "graphics/host_gpu/renderer/cache/keptTable.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <map>
#include <random>
#include <vector>

namespace Libs::Graphics {

struct TableRangesTestAccess {
	static size_t LookupCapacity(const TableRanges& ranges) { return ranges.m_lookups.capacity(); }
};

} // namespace Libs::Graphics

namespace {

using Common::SlotId;
using Libs::Graphics::BufferChangeLog;
using Libs::Graphics::BufferWrite;
using Libs::Graphics::RangeSet;
using Libs::Graphics::TableRanges;

constexpr uint64_t Base = 0x104ae00000ull;
constexpr uint64_t Page = 0x4000;

// Buffers own whole pages. Like BufferCache, a lookup that no buffer holds joins all it overlaps,
// and deleted slots are used again.
struct FakeCache {
	struct Buffer {
		uint64_t begin  = 0;
		uint64_t end    = 0;
		uint64_t serial = 0; // Unlike the slot, never used again.
	};

	BufferChangeLog       log;
	std::vector<Buffer>   slots;
	std::vector<uint32_t> free;
	uint64_t              serial  = 0;
	uint32_t              finds   = 0; // Group lookups.
	uint32_t              creates = 0;
	bool                  leap    = false;

	[[nodiscard]] const Buffer* Owner(uint64_t address) const {
		for (const auto& buffer: slots) {
			if (buffer.begin <= address && address < buffer.end) return &buffer;
		}
		return nullptr;
	}

	void Delete(uint32_t slot) {
		log.Add(slots[slot].begin, slots[slot].end);
		slots[slot] = {};
		free.push_back(slot);
	}

	// With `leap`, a buffer that joins others reserves more pages, so the order of lookups matters.
	SlotId Create(uint64_t begin, uint64_t end) {
		if (leap && std::ranges::any_of(slots, [&](const Buffer& buffer) {
			    return buffer.begin < end && begin < buffer.end;
		    })) {
			end += 3 * Page;
		}
		for (uint32_t slot = 0; slot < slots.size(); ++slot) {
			if (slots[slot].begin < end && begin < slots[slot].end) {
				begin = std::min(begin, slots[slot].begin);
				end   = std::max(end, slots[slot].end);
				Delete(slot);
			}
		}
		if (free.empty()) {
			free.push_back(static_cast<uint32_t>(slots.size()));
			slots.emplace_back();
		}
		const auto slot = free.back();
		free.pop_back();
		slots[slot] = {begin, end, ++serial};
		log.Add(begin, end);
		++creates;
		return slot;
	}

	[[nodiscard]] SlotId Cover(uint64_t address, uint64_t size) const {
		for (uint32_t slot = 0; slot < slots.size(); ++slot) {
			if (slots[slot].begin <= address && address + size <= slots[slot].end) return slot;
		}
		return {};
	}

	SlotId Find(uint64_t address, uint64_t size) {
		if (const auto id = Cover(address, size)) return id;
		return Create(address / Page * Page, (address + size + Page - 1) / Page * Page);
	}
};

struct Table {
	FakeCache&            cache;
	TableRanges           ranges;
	std::vector<uint64_t> bound; // The serial of each row's buffer.
	uint32_t              binds = 0;

	auto Cover() {
		return [this](uint64_t address, uint64_t size) {
			++cache.finds;
			return cache.Cover(address, size);
		};
	}
	auto Find() {
		return [this](uint64_t address, uint64_t size) { return cache.Find(address, size); };
	}
	auto Bind() {
		return [this](const TableRanges::Row& row, SlotId id) {
			bound[row.index] = cache.slots[id.index].serial;
			++binds;
		};
	}
	void Build(std::vector<TableRanges::Row> rows) {
		uint32_t count = 0;
		for (const auto& row: rows) count = std::max(count, row.index + 1u);
		bound.assign(count, 0);
		ranges.Build(std::move(rows), Page, cache.log, Cover(), Find(), Bind());
	}
	void Refresh() {
		cache.finds = cache.creates = binds = 0;
		ranges.Refresh(cache.log, Cover(), Find(), Bind());
	}

	// Every row and write range is in one current buffer, and the writes are the rows' union.
	void Check() const {
		RangeSet rows;
		RangeSet writes;
		for (const auto& row: ranges.Rows()) {
			const auto* owner = cache.Owner(row.address);
			ASSERT_NE(owner, nullptr);
			EXPECT_LE(row.address + row.size, owner->end);
			EXPECT_EQ(bound[row.index], owner->serial);
			EXPECT_TRUE(std::ranges::binary_search(ranges.Bases(), row.address));
			rows.Add(row.address, row.size);
		}
		std::vector<uint64_t> first_uses;
		for (const auto serial: bound) {
			if (serial != 0 && std::ranges::find(first_uses, serial) == first_uses.end()) {
				first_uses.push_back(serial);
			}
		}
		std::vector<uint64_t> buffers;
		for (const auto id: ranges.Buffers()) buffers.push_back(cache.slots[id.index].serial);
		EXPECT_EQ(buffers, first_uses);
		uint64_t end = 0;
		for (const auto& write: ranges.Writes()) {
			EXPECT_GE(write.begin, end);
			EXPECT_LT(write.begin, write.end);
			end                = write.end;
			const auto& buffer = cache.slots[write.id.index];
			EXPECT_LE(buffer.begin, write.begin);
			EXPECT_GE(buffer.end, write.end);
			writes.Add(write.begin, write.end - write.begin);
		}
		EXPECT_EQ(rows, writes);
		EXPECT_TRUE(std::ranges::is_sorted(ranges.Bases()));
		EXPECT_EQ(std::ranges::adjacent_find(ranges.Bases()), ranges.Bases().end());
	}
};

TEST(TableRanges, EmptyTable) {
	FakeCache cache;
	Table     table {cache};
	table.Build({});
	cache.Create(Base, Base + Page);
	table.Refresh();
	EXPECT_EQ(cache.finds, 0u);
	EXPECT_TRUE(table.ranges.Writes().empty());
}

TEST(TableRanges, RowsThatSharePagesShareABuffer) {
	FakeCache cache;
	Table     table {cache};
	// A chain of rows that each cross into the next page, in reverse order.
	std::vector<TableRanges::Row> rows;
	for (uint32_t i = 0; i < 64; ++i) {
		rows.push_back({Base + (63 - i) * Page + Page / 2, Page, i});
	}
	table.Build(rows);
	const auto live = [&] {
		return std::ranges::count_if(cache.slots, [](const auto& slot) { return slot.end != 0; });
	};
	EXPECT_EQ(live(), 1);
	EXPECT_EQ(table.ranges.Writes().size(), 1u);
	table.Check();
	// One lookup is enough while a buffer covers them all.
	cache.Create(Base - Page, Base + Page);
	table.Refresh();
	EXPECT_EQ(cache.finds, 1u);
	EXPECT_EQ(cache.creates, 0u);
	table.Check();
}

TEST(TableRanges, PageNeighborsStayApart) {
	FakeCache cache;
	Table     table {cache};
	// The second row starts on the page after the first one's end, and the others share a page.
	table.Build({{Base, Page, 0},
	                         {Base + Page, 16, 1},
	                         {Base + Page + 32, 16, 2},
	                         {Base + Page + 48, 16, 3},
	                         {Base + Page, 16, 4}});
	EXPECT_EQ(cache.creates, 2u);
	ASSERT_EQ(table.ranges.Writes().size(), 3u);
	EXPECT_NE(table.ranges.Writes()[0].id, table.ranges.Writes()[1].id);
	EXPECT_EQ(table.ranges.Writes()[1].id, table.ranges.Writes()[2].id);
	EXPECT_EQ(table.ranges.Bases().size(), 4u);
	table.Check();
}

TEST(TableRanges, RefreshWithoutChangesDoesNothing) {
	FakeCache cache;
	Table     table {cache};
	table.Build({{Base, 64, 0}, {Base + 8 * Page, 64, 1}});
	table.Refresh();
	EXPECT_EQ(cache.finds, 0u);
	EXPECT_EQ(table.binds, 0u);
}

TEST(TableRanges, RefreshLooksUpOnlyChangedGroups) {
	FakeCache cache;
	Table     table {cache};
	table.Build({{Base, 64, 0}, {Base + 8 * Page, 64, 1}, {Base + 16 * Page, 64, 2}});
	cache.Create(Base + 7 * Page, Base + 9 * Page); // Joins the second row's buffer.
	cache.Create(Base + 12 * Page, Base + 13 * Page); // In a gap.
	table.Refresh();
	EXPECT_EQ(cache.finds, 1u);
	EXPECT_EQ(table.binds, 1u);
	table.Check();
}

TEST(TableRanges, ReusedSlotIsBoundAgain) {
	FakeCache cache;
	Table     table {cache};
	table.Build({{Base, 64, 0}});
	const auto id = table.ranges.Writes()[0].id;
	cache.Delete(id.index);
	ASSERT_EQ(cache.Create(Base, Base + Page), id);
	table.Refresh();
	EXPECT_EQ(table.binds, 1u);
	table.Check();
}

TEST(TableRanges, DeletedBufferIsCreatedAgain) {
	FakeCache cache;
	Table     table {cache};
	table.Build({{Base, 64, 0}, {Base + 4 * Page, 64, 1}});
	cache.Delete(table.ranges.Writes()[1].id.index);
	table.Refresh();
	EXPECT_EQ(cache.creates, 1u);
	EXPECT_EQ(table.binds, 1u);
	table.Check();
}

TEST(TableRanges, LookupsThatJoinEarlierGroupsSettle) {
	FakeCache cache;
	Table     table {cache};
	// The second group's lookup joins a buffer that already holds the first one.
	cache.Create(Base, Base + 5 * Page);
	table.Build({{Base, 64, 0}, {Base + 4 * Page, 2 * Page, 1}});
	EXPECT_EQ(table.ranges.Writes()[0].id, table.ranges.Writes()[1].id);
	table.Check();
}

TEST(TableRanges, LogThatWrappedLooksUpEverything) {
	FakeCache cache;
	Table     table {cache};
	table.Build({{Base, 64, 0}, {Base + 4 * Page, 64, 1}});
	cache.Create(Base + 4 * Page, Base + 6 * Page);
	const auto& log      = cache.log;
	const auto  position = log.Head();
	while (log.Head() != position + BufferChangeLog::SIZE) {
		cache.log.Add(Base + 64 * Page, Base + 65 * Page);
	}
	EXPECT_TRUE(log.Reaches(position));
	EXPECT_FALSE(log.Reaches(position - 1));
	table.Refresh();
	EXPECT_EQ(cache.finds, 2u);
	table.Check();
}

TEST(TableRanges, ManyWideChangesLookUpEachGroupOnce) {
	FakeCache                     cache;
	Table                         table {cache};
	std::vector<TableRanges::Row> rows;
	for (uint32_t i = 0; i < 1000; ++i) rows.push_back({Base + 2 * i * Page, 64, i});
	table.Build(rows);
	// Overlapping and nested changes, in no order.
	for (uint32_t i = 0; i < 2000; ++i) {
		const auto first = i * 7 % 500;
		cache.log.Add(Base + 2 * first * Page, Base + 2 * (first + 100) * Page);
	}
	table.Refresh();
	EXPECT_EQ(cache.finds, 599u);
	EXPECT_EQ(table.binds, 599u);
	// Not one entry for each change and group, which would be 200,000.
	EXPECT_LE(Libs::Graphics::TableRangesTestAccess::LookupCapacity(table.ranges), 2000u);
	table.Check();
}

// The buffers must be those that finding every row in table order each time would leave.
TEST(TableRanges, LeavesTheBuffersOfOrderedLookups) {
	std::mt19937 random {113};
	const auto   pick   = [&](uint32_t count) { return random() % count; };
	const auto   layout = [](const FakeCache& cache) {
		std::vector<std::pair<uint64_t, uint64_t>> buffers;
		for (const auto& slot: cache.slots) {
			if (slot.end != 0) buffers.emplace_back(slot.begin, slot.end);
		}
		std::ranges::sort(buffers);
		return buffers;
	};
	for (int round = 0; round < 40; ++round) {
		FakeCache cache;
		FakeCache expected;
		cache.leap = expected.leap = true;
		Table                         table {cache};
		std::vector<TableRanges::Row> rows;
		for (uint32_t i = 0; i < 60; ++i) {
			rows.push_back({Base + pick(256 * Page / 16) * 16ull, 16 + pick(2 * Page), i});
		}
		const auto find_rows = [&] {
			for (const auto& row: rows) (void)expected.Find(row.address, row.size);
		};
		table.Build(rows);
		find_rows();
		ASSERT_EQ(layout(cache), layout(expected));
		for (int step = 0; step < 30; ++step) {
			for (uint32_t change = pick(4); change != 0; --change) {
				const auto address = Base + pick(256) * Page;
				if (pick(2) == 0) {
					for (auto* each: {&cache, &expected}) {
						if (const auto id = each->Cover(address, 1)) each->Delete(id.index);
					}
				} else {
					const auto end = address + (1 + pick(4)) * Page;
					cache.Create(address, end);
					expected.Create(address, end);
				}
			}
			table.Refresh();
			find_rows();
			ASSERT_EQ(layout(cache), layout(expected));
			table.Check();
		}
	}
}

TEST(TableRanges, MatchesTheCacheAfterRandomChanges) {
	std::mt19937 random {25};
	const auto   pick = [&](uint32_t count) { return random() % count; };
	for (int round = 0; round < 20; ++round) {
		FakeCache                     cache;
		Table                         table {cache};
		std::vector<TableRanges::Row> rows;
		for (uint32_t i = 0; i < 100; ++i) {
			rows.push_back({Base + pick(256 * Page / 16) * 16ull, 16 + pick(2 * Page), i});
		}
		table.Build(rows);
		table.Check();
		for (int step = 0; step < 50; ++step) {
			for (uint32_t change = pick(4); change != 0; --change) {
				const auto slot = pick(static_cast<uint32_t>(cache.slots.size()));
				if (pick(2) == 0 && cache.slots[slot].end != 0) {
					cache.Delete(slot);
				} else {
					const auto begin = Base + pick(256) * Page;
					cache.Create(begin, begin + (1 + pick(4)) * Page);
				}
			}
			table.Refresh();
			table.Check();
		}
	}
}

TEST(RangeSetSorted, MatchesOneRangeAtATime) {
	std::mt19937 random {72};
	for (int round = 0; round < 500; ++round) {
		RangeSet set;
		for (uint32_t i = random() % 20; i != 0; --i) {
			set.Add(random() % 400, 1 + random() % 20);
		}
		std::vector<BufferWrite> items;
		for (uint64_t at = random() % 30; at < 400;) {
			const auto end = at + 1 + random() % 30;
			items.push_back({at, end, {}});
			at = end + random() % 3 * 10; // Sometimes touches the next item.
		}

		RangeSet gaps;
		uint64_t last = 0;
		set.ForEachGap(items, [&](const BufferWrite& item, uint64_t begin, uint64_t end) {
			EXPECT_GE(begin, last);
			EXPECT_LT(begin, end);
			EXPECT_LE(item.begin, begin);
			EXPECT_LE(end, item.end);
			EXPECT_FALSE(set.Intersects(begin, end - begin));
			last = end;
			gaps.Add(begin, end - begin);
		});
		RangeSet expected_gaps;
		RangeSet left = set;
		for (const auto& item: items) {
			expected_gaps.Add(item.begin, item.end - item.begin);
			left.Subtract(item.begin, item.end - item.begin);
		}
		set.ForEach([&](uint64_t begin, uint64_t end) { expected_gaps.Subtract(begin, end - begin); });
		EXPECT_EQ(gaps, expected_gaps);

		RangeSet all = set;
		RangeSet sum = set;
		all.AddSorted(items);
		for (const auto& item: items) sum.Add(item.begin, item.end - item.begin);
		EXPECT_EQ(all, sum);

		set.SubtractSorted(items);
		EXPECT_EQ(set, left);
	}
}

} // namespace

int main(int argc, char** argv) {
	testing::InitGoogleTest(&argc, argv);
	return RUN_ALL_TESTS();
}
