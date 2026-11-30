#include "graphics/host_gpu/fetchOrder.h"
#include "graphics/host_gpu/rangeSet.h"

#include <gtest/gtest.h>

namespace {

using Libs::Graphics::FetchOrderTracker;
using Libs::Graphics::RangeSet;

constexpr uint64_t Base = 0x104ae00000ull;
constexpr uint64_t Page = 0x1000;

// Marks a written binding the way BufferCache::ObtainBuffer does.
void Mark(FetchOrderTracker& order, RangeSet& gpu_modified, uint64_t vaddr, uint64_t size) {
	order.NoteMarking(gpu_modified, vaddr, size);
	gpu_modified.Add(vaddr, size);
}

TEST(FetchOrder, MarkingInTheCurrentEpochIsUnordered) {
	FetchOrderTracker order;
	RangeSet          gpu_modified;
	Mark(order, gpu_modified, Base, 64 * Page);
	EXPECT_TRUE(order.IsUnordered(gpu_modified, Base + Page, 16));
}

TEST(FetchOrder, SynchronizationOrdersEarlierMarkings) {
	FetchOrderTracker order;
	RangeSet          gpu_modified;
	Mark(order, gpu_modified, Base, 64 * Page);
	order.Advance();
	EXPECT_FALSE(order.IsUnordered(gpu_modified, Base + Page, 16));
}

TEST(FetchOrder, RemarkingKeepsTheOlderMarking) {
	FetchOrderTracker order;
	RangeSet          gpu_modified;
	Mark(order, gpu_modified, Base, 64 * Page);
	order.Advance();
	// The same binding again: the bytes still hold writes from before the synchronization.
	Mark(order, gpu_modified, Base, 64 * Page);
	EXPECT_FALSE(order.IsUnordered(gpu_modified, Base + Page, 16));
}

TEST(FetchOrder, DownloadedBytesStartOver) {
	FetchOrderTracker order;
	RangeSet          gpu_modified;
	Mark(order, gpu_modified, Base, 64 * Page);
	order.Advance();
	gpu_modified.Subtract(Base, 64 * Page); // Downloaded.
	Mark(order, gpu_modified, Base, 64 * Page);
	EXPECT_TRUE(order.IsUnordered(gpu_modified, Base + Page, 16));
}

TEST(FetchOrder, OnlyTheOlderPartIsOrdered) {
	FetchOrderTracker order;
	RangeSet          gpu_modified;
	Mark(order, gpu_modified, Base, 4 * Page);
	order.Advance();
	Mark(order, gpu_modified, Base, 8 * Page);
	EXPECT_FALSE(order.IsUnordered(gpu_modified, Base + 3 * Page, 16));
	EXPECT_TRUE(order.IsUnordered(gpu_modified, Base + 5 * Page, 16));
	// A read across both parts needs the wait.
	EXPECT_FALSE(order.IsUnordered(gpu_modified, Base + 4 * Page - 8, 16));
}

TEST(FetchOrder, BytesWithoutGpuWritesAreUnordered) {
	FetchOrderTracker order;
	RangeSet          gpu_modified;
	Mark(order, gpu_modified, Base, Page);
	order.Advance();
	EXPECT_TRUE(order.IsUnordered(gpu_modified, Base + 2 * Page, 16));
}

TEST(FetchOrder, AnEmptyEpochStaysEmpty) {
	FetchOrderTracker order;
	RangeSet          gpu_modified;
	order.Advance();
	Mark(order, gpu_modified, Base, Page);
	order.Advance();
	order.Advance();
	EXPECT_FALSE(order.IsUnordered(gpu_modified, Base, 16));
}

} // namespace

int main(int argc, char** argv) {
	testing::InitGoogleTest(&argc, argv);
	return RUN_ALL_TESTS();
}
