#include "graphics/host_gpu/renderer/dispatchThreadCounts.h"

#include <gtest/gtest.h>

namespace {

using Libs::Graphics::PlaceDispatchWords;

TEST(DispatchThreadCounts, AlignedOffsetStartsTheBinding) {
	constexpr auto binding = PlaceDispatchWords(0x1200, 3, 0x100);
	EXPECT_EQ(binding.offset, 0x1200u);
	EXPECT_EQ(binding.range, 12u);
	EXPECT_EQ(binding.index, 0u);
}

TEST(DispatchThreadCounts, UnalignedOffsetBecomesAnIndex) {
	// Indirect arguments are only dword aligned in the guest's buffers.
	constexpr auto binding = PlaceDispatchWords(0x12f4, 3, 0x40);
	EXPECT_EQ(binding.offset, 0x12c0u);
	EXPECT_EQ(binding.index, (0x12f4u - 0x12c0u) / 4u);
	// The range covers the three words past the alignment boundary.
	EXPECT_EQ(binding.range, 0x12f4u - 0x12c0u + 12u);
	EXPECT_EQ(binding.offset + binding.index * 4u, 0x12f4u);
}

TEST(DispatchThreadCounts, ShaderDataWordsInsideTheUpload) {
	// The thread extent lives at the shader data's dispatch thread dword.
	constexpr uint64_t shader_data = 0x40000;
	constexpr uint32_t dword       = 21;
	constexpr auto     binding     = PlaceDispatchWords(shader_data + dword * 4u, 3, 0x100);
	EXPECT_EQ(binding.offset, shader_data);
	EXPECT_EQ(binding.index, dword);
	EXPECT_EQ(binding.range, (dword + 3u) * 4u);
}

TEST(DispatchThreadCounts, ByteAlignmentKeepsTheOffset) {
	constexpr auto binding = PlaceDispatchWords(0x1234, 3, 1);
	EXPECT_EQ(binding.offset, 0x1234u);
	EXPECT_EQ(binding.index, 0u);
	EXPECT_EQ(binding.range, 12u);
}

TEST(DispatchThreadCounts, HighAddressesKeepTheirUpperBits) {
	constexpr uint64_t offset  = 0x1'0000'0f0cull;
	constexpr auto     binding = PlaceDispatchWords(offset, 3, 0x100);
	EXPECT_EQ(binding.offset, 0x1'0000'0f00ull);
	EXPECT_EQ(binding.index, 3u);
}

} // namespace

int main(int argc, char** argv) {
	testing::InitGoogleTest(&argc, argv);
	return RUN_ALL_TESTS();
}
