#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_CS_REGISTERS_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_CS_REGISTERS_H_

#include "graphics/guest_gpu/hardwareContext.h"

namespace Libs::Graphics::HW {

// Applies one write to a compute shader register (an SH-space offset such as COMPUTE_PGM_LO).
// Returns false, leaving regs alone, for a register this does not hold state for.
bool ApplyCsRegister(CsStageRegisters& regs, uint32_t reg, uint32_t value);

} // namespace Libs::Graphics::HW

#endif
