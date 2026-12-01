#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_PM4_COMPUTE_SCANNER_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_PM4_COMPUTE_SCANNER_H_

#include "graphics/guest_gpu/hardwareContext.h"

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace Libs::Graphics {

// A compute dispatch found by reading a command stream ahead of its execution, with the compute
// shader state the stream has set up to that point. Nothing here is executed: the values are the
// register contents the command processor would hold at the dispatch.
struct ScannedDispatch {
	// What the compute registers hold at the dispatch, decoded as the command processor does.
	HW::ComputeShaderInfo   regs;
	uint32_t                user_data_valid = 0; // Bit i: user data slot i was written by the stream.
	std::array<uint32_t, 3> groups {};           // Zero for an indirect dispatch.
	uint32_t                mode     = 0;
	bool                    indirect = false;    // The groups come from GPU-visible memory.
	// The stream did something the scan does not follow (an indirect register write, an indirect
	// buffer past the depth limit, ...), so the state above may differ from the real one.
	bool                    uncertain = false;
};

struct ScanLimits {
	uint32_t max_dispatches = 256;     // Stop after this many dispatches.
	uint32_t max_depth      = 4;       // Indirect buffers nested below the stream.
	uint64_t max_dwords     = 1u << 20; // Dwords read in total, indirect buffers included.
};

// Walks the stream and its indirect buffers and returns the compute dispatches in execution order.
// It reads only the stream; a packet that does not fit in what is left of its buffer ends that
// buffer.
std::vector<ScannedDispatch> ScanComputeDispatches(std::span<const uint32_t> commands,
                                                   const ScanLimits&          limits = {});
std::vector<ScannedDispatch> ScanComputeDispatches(std::span<const uint32_t> commands,
                                                   const ScannedDispatch& initial,
                                                   const ScanLimits& limits = {});

} // namespace Libs::Graphics

#endif
