#include "graphics/guest_gpu/pm4ComputeScanner.h"

#include "graphics/guest_gpu/csRegisters.h"
#include "graphics/guest_gpu/pm4.h"

namespace Libs::Graphics {

namespace {

constexpr uint32_t IndirectBufferChainBit = 1u << 20u;
constexpr uint32_t RegisterSelectorMask = 0x70000000u;

constexpr uint32_t NormalizeShRegister(uint32_t raw_offset) {
	return raw_offset & ~RegisterSelectorMask;
}

struct Scan {
	const ScanLimits&            limits;
	std::vector<ScannedDispatch> found;
	ScannedDispatch              state;
	uint64_t                     dwords_read = 0;

	bool Full() const {
		return found.size() >= limits.max_dispatches || dwords_read >= limits.max_dwords;
	}

	void SetRegister(uint32_t reg, uint32_t value) {
		if (reg >= Pm4::COMPUTE_USER_DATA_0 && reg < Pm4::COMPUTE_USER_DATA_0 + 16u) {
			const auto slot = reg - Pm4::COMPUTE_USER_DATA_0;
			state.regs.cs_user_sgpr.value[slot] = value;
			state.user_data_valid |= 1u << slot;
			return;
		}
		HW::ApplyCsRegister(state.regs.cs_regs, reg, value);
	}

	void SetIndirectShRegisters(const uint32_t* body, size_t length) {
		if (length != 5u) {
			state.uncertain = true;
			return;
		}
		const auto count   = body[3] & 0x3fffu;
		const auto address = (static_cast<uint64_t>(body[0]) & 0xfffffffcu) |
		                     (static_cast<uint64_t>(body[1]) << 32u);
		const uint64_t dwords = static_cast<uint64_t>(count) * 2u;
		if (count == 0u) return;
		if (address == 0u || dwords > limits.max_dwords - std::min(dwords_read, limits.max_dwords) ||
		    address > UINT64_MAX - dwords * sizeof(uint32_t)) {
			state.uncertain = true;
			return;
		}

		const auto* registers = reinterpret_cast<const uint32_t*>(address);
		for (uint32_t i = 0; i < count; ++i) {
			const auto raw_offset = registers[i * 2u];
			const auto reg        = NormalizeShRegister(raw_offset);
			if (reg == Pm4::SH_NOP || raw_offset == 0xffffffffu) continue;
			if (reg >= Pm4::SH_NUM) {
				state.uncertain = true;
				return;
			}
			SetRegister(reg, registers[i * 2u + 1u]);
		}
		dwords_read += dwords;
	}

	void Walk(std::span<const uint32_t> commands, uint32_t depth) {
		size_t offset = 0;
		while (offset < commands.size() && !Full()) {
			const auto header = commands[offset];
			if (header == 0x80000000u || Pm4::PacketSizeDw(header) == 1u) {
				offset++;
				dwords_read++;
				continue;
			}
			if ((header >> 30u) != 3u) {
				// Not a type-3 packet: the length is unknown, so nothing after it can be read.
				state.uncertain = true;
				return;
			}
			// The execution predicate is resolved at runtime and may skip this packet.
			// Stop predicting until the real processor has executed it.
			if ((header & 1u) != 0u) {
				state.uncertain = true;
				return;
			}
			const size_t length = KYTY_PM4_LEN(header);
			if (length > commands.size() - offset) {
				state.uncertain = true;
				return; // A truncated nested buffer may have changed later register state.
			}
			const auto* body   = commands.data() + offset + 1;
			const auto  opcode = (header >> 8u) & 0xffu;
			dwords_read += length;
			offset += length;

			switch (opcode) {
				case Pm4::IT_COND_EXEC:
					// A GPU-visible condition controls whether subsequent packets execute.
					state.uncertain = true;
					return;
				case Pm4::IT_SET_SH_REG: {
					if (length < 3u || body[0] >= Pm4::SH_NOP) break;
					for (uint32_t i = 0; i + 2u < length; i++) SetRegister(body[0] + i, body[1 + i]);
					break;
				}
				case Pm4::IT_SET_SH_REG_INDIRECT: SetIndirectShRegisters(body, length); break;
				case Pm4::IT_DISPATCH_DIRECT: {
					if (length != 5u) break;
					auto dispatch      = state;
					dispatch.groups    = {body[0], body[1], body[2]};
					dispatch.mode      = body[3];
					dispatch.indirect  = false;
					found.push_back(dispatch);
					break;
				}
				case Pm4::IT_DISPATCH_INDIRECT: {
					if (header != 0xc0011600u && header != 0xc0021600u) break;
					auto dispatch     = state;
					dispatch.groups   = {};
					dispatch.mode     = header == 0xc0021600u ? body[2] : body[1];
					dispatch.indirect = true;
					found.push_back(dispatch);
					break;
				}
				case Pm4::IT_INDIRECT_BUFFER: {
					if (length != 4u) {
						state.uncertain = true; // A branch: where it goes is not followed.
						return;
					}
					const uint32_t count = body[2] & 0xfffffu;
					const auto     address =
					    (body[0] & ~0x3u) | (static_cast<uint64_t>(body[1]) << 32u);
					if (count == 0u) break;
					if (address == 0u || depth >= limits.max_depth) {
						state.uncertain = true;
						break;
					}
					Walk({reinterpret_cast<const uint32_t*>(address), count}, depth + 1u);
					if ((body[2] & IndirectBufferChainBit) != 0u) return;
					break;
				}
				default: break;
			}
		}
	}
};

} // namespace

std::vector<ScannedDispatch> ScanComputeDispatches(std::span<const uint32_t> commands,
                                                   const ScanLimits& limits) {
	return ScanComputeDispatches(commands, ScannedDispatch {}, limits);
}

std::vector<ScannedDispatch> ScanComputeDispatches(std::span<const uint32_t> commands,
                                                   const ScannedDispatch& initial,
                                                   const ScanLimits& limits) {
	Scan scan {.limits = limits};
	scan.state = initial;
	scan.Walk(commands, 0u);
	return std::move(scan.found);
}

} // namespace Libs::Graphics
