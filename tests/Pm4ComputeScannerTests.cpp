#include "graphics/guest_gpu/pm4.h"
#include "graphics/guest_gpu/csRegisters.h"
#include "graphics/guest_gpu/pm4ComputeScanner.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

using namespace Libs::Graphics;

void Check(bool value, const char* text) {
	if (!value) {
		std::fprintf(stderr, "FAILED: %s\n", text);
		std::exit(1);
	}
}

using Stream = std::vector<uint32_t>;

void SetSh(Stream& s, uint32_t reg, std::initializer_list<uint32_t> values) {
	s.push_back(KYTY_PM4(2u + values.size(), Pm4::IT_SET_SH_REG, 0));
	s.push_back(reg);
	s.insert(s.end(), values.begin(), values.end());
}

void Dispatch(Stream& s, uint32_t x, uint32_t y, uint32_t z, uint32_t mode) {
	s.push_back(KYTY_PM4(5, Pm4::IT_DISPATCH_DIRECT, 0));
	s.insert(s.end(), {x, y, z, mode});
}

void Program(Stream& s, uint32_t lo, uint32_t hi) {
	SetSh(s, Pm4::COMPUTE_PGM_LO, {lo, hi});
	SetSh(s, Pm4::COMPUTE_PGM_RSRC1, {0x11u});
	SetSh(s, Pm4::COMPUTE_PGM_RSRC2, {0x22u});
	SetSh(s, Pm4::COMPUTE_NUM_THREAD_X, {64u, 1u, 2u});
}

void Indirect(Stream& s, const Stream& target) {
	const auto address = reinterpret_cast<uint64_t>(target.data());
	s.push_back(KYTY_PM4(4, Pm4::IT_INDIRECT_BUFFER, 0));
	s.insert(s.end(), {static_cast<uint32_t>(address), static_cast<uint32_t>(address >> 32u),
	                   static_cast<uint32_t>(target.size())});
}

void TestSingleDispatch() {
	Stream s;
	Program(s, 0x1234u, 0x5u);
	SetSh(s, Pm4::COMPUTE_USER_DATA_0, {10u, 11u, 12u});
	Dispatch(s, 4, 5, 6, 1);
	const auto found = ScanComputeDispatches(s);
	Check(found.size() == 1, "one dispatch");
	const auto& d = found[0];
	Check(d.regs.cs_regs.data_addr == ((0x1234ull << 8u) | (0x5ull << 40u)), "program address");
	{
		HW::CsStageRegisters expected;
		HW::ApplyCsRegister(expected, Pm4::COMPUTE_PGM_RSRC1, 0x11u);
		HW::ApplyCsRegister(expected, Pm4::COMPUTE_PGM_RSRC2, 0x22u);
		Check(d.regs.cs_regs.vgprs == expected.vgprs && d.regs.cs_regs.user_sgpr == expected.user_sgpr &&
		          expected.user_sgpr != 0u,
		      "resource registers decode like the command processor");
	}
	Check(d.regs.cs_regs.num_thread_x == 64u && d.regs.cs_regs.num_thread_y == 1u &&
	          d.regs.cs_regs.num_thread_z == 2u,
	      "thread dims");
	Check(d.regs.cs_user_sgpr.value[0] == 10u && d.regs.cs_user_sgpr.value[1] == 11u &&
	          d.regs.cs_user_sgpr.value[2] == 12u,
	      "user data");
	Check((d.user_data_valid & 0x7u) == 0x7u && (d.user_data_valid & 0x8u) == 0u, "user data mask");
	Check(d.groups[0] == 4u && d.groups[1] == 5u && d.groups[2] == 6u && d.mode == 1u, "groups");
	Check(!d.indirect && !d.uncertain, "direct and certain");
}

void TestStatePersists() {
	Stream s;
	Program(s, 0x100u, 0u);
	SetSh(s, Pm4::COMPUTE_USER_DATA_0, {1u, 2u});
	Dispatch(s, 1, 1, 1, 0);
	SetSh(s, Pm4::COMPUTE_USER_DATA_0 + 1u, {9u});
	Dispatch(s, 2, 1, 1, 0);
	SetSh(s, Pm4::COMPUTE_PGM_LO, {0x200u});
	Dispatch(s, 3, 1, 1, 0);
	const auto found = ScanComputeDispatches(s);
	Check(found.size() == 3, "three dispatches");
	Check(found[1].regs.cs_user_sgpr.value[0] == 1u && found[1].regs.cs_user_sgpr.value[1] == 9u, "second keeps slot 0, new slot 1");
	Check(found[1].regs.cs_regs.data_addr == found[0].regs.cs_regs.data_addr, "same program");
	Check(found[2].regs.cs_regs.data_addr == (0x200ull << 8u), "program changes");
	Check(found[2].regs.cs_user_sgpr.value[1] == 9u, "user data survives a program change");
}

void TestInitialStateFromPreviousSubmission() {
	ScannedDispatch initial;
	initial.regs.cs_regs.data_addr = 0x123400ull;
	initial.regs.cs_regs.user_sgpr = 2u;
	initial.regs.cs_user_sgpr.value[0] = 7u;
	initial.regs.cs_user_sgpr.value[1] = 8u;
	initial.user_data_valid = 0xffffu;
	Stream s;
	SetSh(s, Pm4::COMPUTE_USER_DATA_0 + 1u, {9u});
	Dispatch(s, 1, 2, 3, 0);
	const auto found = ScanComputeDispatches(s, initial);
	Check(found.size() == 1, "one dispatch with prior state");
	Check(found[0].regs.cs_regs.data_addr == 0x123400ull, "program address carries from prior submission");
	Check(found[0].regs.cs_user_sgpr.value[0] == 7u && found[0].regs.cs_user_sgpr.value[1] == 9u,
	      "user data carries and updates across submissions");
	Check(found[0].user_data_valid == 0xffffu, "inherited user data is known");
}
void TestIndirectBufferAndStreamState() {
	Stream inner;
	Dispatch(inner, 7, 1, 1, 0);
	Stream s;
	Program(s, 0x300u, 0u);
	SetSh(s, Pm4::COMPUTE_USER_DATA_0, {5u});
	Indirect(s, inner);
	Dispatch(s, 8, 1, 1, 0);
	const auto found = ScanComputeDispatches(s);
	Check(found.size() == 2, "dispatch inside the indirect buffer is found");
	Check(found[0].groups[0] == 7u && found[0].regs.cs_user_sgpr.value[0] == 5u, "inner dispatch sees outer state");
	Check(found[1].groups[0] == 8u, "outer dispatch comes after");
}

void TestUnrelatedPacketsAreSkipped() {
	Stream s;
	s.push_back(KYTY_PM4(3, Pm4::IT_SET_CONTEXT_REG, 0));
	s.push_back(0x10u);
	s.push_back(0x20u);
	s.push_back(0x80000000u); // single-dword filler
	s.push_back(KYTY_PM4(4, Pm4::IT_NOP, 0));
	s.insert(s.end(), {1u, 2u, 3u});
	Program(s, 0x400u, 0u);
	Dispatch(s, 1, 1, 1, 0);
	const auto found = ScanComputeDispatches(s);
	Check(found.size() == 1 && found[0].regs.cs_regs.data_addr == (0x400ull << 8u), "skips what it does not track");
}

void TestIndirectShaderRegistersPreserveState() {
	Stream s;
	Program(s, 0x500u, 0u);
	Dispatch(s, 1, 1, 1, 0);
	const std::array<uint32_t, 6> registers {
	    Pm4::COMPUTE_PGM_LO, 0x600u,
	    Pm4::COMPUTE_PGM_HI, 0u,
	    Pm4::COMPUTE_USER_DATA_0, 0x12345678u,
	};
	const auto address = reinterpret_cast<uint64_t>(registers.data());
	s.push_back(KYTY_PM4(5, Pm4::IT_SET_SH_REG_INDIRECT, 0));
	s.insert(s.end(), {static_cast<uint32_t>(address), static_cast<uint32_t>(address >> 32u),
	                   0x80000000u, static_cast<uint32_t>(registers.size() / 2u)});
	Dispatch(s, 2, 1, 1, 0);
	const auto found = ScanComputeDispatches(s);
	Check(found.size() == 2, "both dispatches reported");
	Check(!found[0].uncertain, "before the indirect write the state is known");
	Check(!found[1].uncertain, "a valid indirect shader-register write stays known");
	Check(found[1].regs.cs_regs.data_addr == (0x600ull << 8u),
	      "indirect compute program registers are applied");
	Check(found[1].regs.cs_user_sgpr.value[0] == 0x12345678u &&
	          (found[1].user_data_valid & 1u) != 0u,
	      "indirect compute user data is applied");
}

void TestMalformedIndirectShaderRegistersAreUncertain() {
	Stream s;
	Program(s, 0x500u, 0u);
	s.push_back(KYTY_PM4(4, Pm4::IT_SET_SH_REG_INDIRECT, 0));
	s.insert(s.end(), {0u, 0u, 0u});
	Dispatch(s, 2, 1, 1, 0);
	const auto found = ScanComputeDispatches(s);
	Check(found.size() == 1 && found[0].uncertain,
	      "malformed indirect register packet marks the state uncertain");
}

void TestIndirectDispatchIsMarked() {
	Stream s;
	Program(s, 0x600u, 0u);
	s.push_back(0xc0011600u);
	s.insert(s.end(), {0u, 0u});
	const auto found = ScanComputeDispatches(s);
	Check(found.size() == 1 && found[0].indirect, "GPU-sized dispatch is reported as indirect");
}

void TestTruncatedStreamAndLimits() {
	Stream s;
	Program(s, 0x700u, 0u);
	Dispatch(s, 1, 1, 1, 0);
	Dispatch(s, 2, 1, 1, 0);
	Dispatch(s, 3, 1, 1, 0);
	ScanLimits limits;
	limits.max_dispatches = 2;
	Check(ScanComputeDispatches(s, limits).size() == 2, "dispatch limit");
	s.pop_back();
	s.pop_back();
	const auto found = ScanComputeDispatches(s);
	Check(found.size() == 2, "a truncated last packet is dropped, not read past");
}

void TestTruncatedNestedBufferMarksOuterStateUncertain() {
	Stream inner;
	Dispatch(inner, 2, 1, 1, 0);
	inner.push_back(KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0));
	inner.push_back(Pm4::COMPUTE_PGM_LO); // Missing value in nested packet.
	Stream outer;
	Program(outer, 0x700u, 0u);
	Indirect(outer, inner);
	Dispatch(outer, 1, 1, 1, 0);
	const auto found = ScanComputeDispatches(outer);
	Check(found.size() == 2 && !found[0].uncertain && found[1].uncertain,
	      "truncated nested packet makes only later outer dispatch uncertain");
}

void TestPredicatedNestedPacketMarksOuterStateUncertain() {
	Stream inner;
	Dispatch(inner, 2, 1, 1, 0);
	inner.push_back(KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0) | 1u);
	inner.insert(inner.end(), {Pm4::COMPUTE_PGM_LO, 0x800u});
	Stream outer;
	Program(outer, 0x700u, 0u);
	Indirect(outer, inner);
	Dispatch(outer, 1, 1, 1, 0);
	const auto found = ScanComputeDispatches(outer);
	Check(found.size() == 2 && !found[0].uncertain && found[1].uncertain,
	      "predicated nested write makes only later outer dispatch uncertain");
}

void TestConditionalNestedPacketMarksOuterStateUncertain() {
	Stream inner;
	Dispatch(inner, 2, 1, 1, 0);
	const uint32_t condition = 1u;
	const auto address = reinterpret_cast<uint64_t>(&condition);
	inner.push_back(KYTY_PM4(5, Pm4::IT_COND_EXEC, 0));
	inner.insert(inner.end(), {static_cast<uint32_t>(address), static_cast<uint32_t>(address >> 32u), 0u, 3u});
	SetSh(inner, Pm4::COMPUTE_PGM_LO, {0x800u});
	Dispatch(inner, 3, 1, 1, 0);
	Stream outer;
	Program(outer, 0x700u, 0u);
	Indirect(outer, inner);
	Dispatch(outer, 1, 1, 1, 0);
	const auto found = ScanComputeDispatches(outer);
	Check(found.size() == 2 && !found[0].uncertain && found[1].uncertain,
	      "conditional nested execution makes only later outer dispatch uncertain");
}

void TestIndirectDepthLimit() {
	Stream leaf;
	Dispatch(leaf, 1, 1, 1, 0);
	Stream a;
	Program(a, 0x800u, 0u);
	Indirect(a, leaf);
	Stream b;
	Indirect(b, a);
	ScanLimits limits;
	limits.max_depth = 1;
	Check(ScanComputeDispatches(b, limits).empty(), "depth limit stops the walk");
	limits.max_depth = 2;
	Check(ScanComputeDispatches(b, limits).size() == 1, "within the limit it is found");
}

} // namespace

int main() {
	TestSingleDispatch();
	TestStatePersists();
	TestInitialStateFromPreviousSubmission();
	TestIndirectBufferAndStreamState();
	TestUnrelatedPacketsAreSkipped();
	TestIndirectShaderRegistersPreserveState();
	TestMalformedIndirectShaderRegistersAreUncertain();
	TestIndirectDispatchIsMarked();
	TestTruncatedStreamAndLimits();
	TestTruncatedNestedBufferMarksOuterStateUncertain();
	TestPredicatedNestedPacketMarksOuterStateUncertain();
	TestConditionalNestedPacketMarksOuterStateUncertain();
	TestIndirectDepthLimit();
	std::puts("pm4 compute scanner tests passed");
	return 0;
}
