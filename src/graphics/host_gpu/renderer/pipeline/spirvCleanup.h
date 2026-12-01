#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SPIRVCLEANUP_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SPIRVCLEANUP_H_

#include <cstdint>
#include <vector>

namespace Libs::Graphics {

// Removes repeated instructions from a recompiled module with SPIRV-Tools' redundancy
// elimination, before the host driver sees it. Global cleanup also finds redundancy across
// dominating blocks; KYTY_SPIRV_CLEANUP=local or global enables it; off by default.
enum class SpirvCleanup : uint32_t { Off, Local, Global };

[[nodiscard]] SpirvCleanup SpirvCleanupMode();

// Replaces `spirv` with the cleaned module. A module the optimizer rejects stays as it was.
// Safe to call from several threads.
void CleanupSpirv(std::vector<uint32_t>& spirv, SpirvCleanup mode);

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SPIRVCLEANUP_H_
