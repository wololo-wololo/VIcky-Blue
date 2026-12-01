#include "graphics/host_gpu/renderer/pipeline/spirvCleanup.h"

#include <cstdio>
#include <cstdlib>
#include <spirv-tools/optimizer.hpp>
#include <string_view>
#include <utility>
#include <vector>

namespace Libs::Graphics {

SpirvCleanup SpirvCleanupMode() {
	static const SpirvCleanup mode = [] {
		const char* text  = std::getenv("KYTY_SPIRV_CLEANUP");
		const auto  value = std::string_view(text != nullptr ? text : "");
		// Off by default: the global pass of SPIRV-Tools copies its value map for every block,
		// which is O(blocks * values) in time and memory.
		const auto  chosen = value == "local"    ? SpirvCleanup::Local
		                     : value == "global" ? SpirvCleanup::Global
		                                         : SpirvCleanup::Off;
		if (chosen != SpirvCleanup::Off) {
			std::printf("SPIR-V cleanup: %s\n", chosen == SpirvCleanup::Local ? "local" : "global");
		} else if (!value.empty() && value != "off") {
			std::printf("SPIR-V cleanup: unknown KYTY_SPIRV_CLEANUP value, cleanup is off\n");
		}
		return chosen;
	}();
	return mode;
}

void CleanupSpirv(std::vector<uint32_t>& spirv, SpirvCleanup mode) {
	if (mode == SpirvCleanup::Off || spirv.empty()) {
		return;
	}
	// Keep the global optimizer off the many small modules; the largest modules are the ones
	// whose driver compile cost can justify the extra cleanup pass.
	if (mode == SpirvCleanup::Global && spirv.size() < 16u * 1024u) {
		return;
	}
	// An optimizer holds per-run state, so each call has its own.
	spvtools::Optimizer optimizer(SPV_ENV_VULKAN_1_3);
	// Redundancy elimination can leave operands unused; remove those definitions too.
	optimizer.RegisterPass(spvtools::CreateAggressiveDCEPass());
	optimizer.RegisterPass(mode == SpirvCleanup::Local
	                           ? spvtools::CreateLocalRedundancyEliminationPass()
	                           : spvtools::CreateRedundancyEliminationPass());
	optimizer.RegisterPass(spvtools::CreateAggressiveDCEPass());
	spvtools::OptimizerOptions options;
	// The recompiler's output is validated by --shader-validation, on the cleaned module.
	options.set_run_validator(false);
	options.set_preserve_bindings(true);
	options.set_preserve_spec_constants(true);
	const bool trace_size = [] {
		const char* trace = std::getenv("KYTY_SPIRV_SIZE_TRACE");
		return trace != nullptr && trace[0] == '1' && trace[1] == '\0';
	}();
	const auto words_before_cleanup = spirv.size();
	std::vector<uint32_t> cleaned;
	const bool succeeded = optimizer.Run(spirv.data(), spirv.size(), &cleaned, options);
	if (succeeded && !cleaned.empty()) {
		spirv = std::move(cleaned);
	}
	if (trace_size) {
		std::fprintf(stderr, "SPIR-V cleanup: before_words=%zu after_words=%zu succeeded=%u\n",
		             words_before_cleanup, spirv.size(), succeeded ? 1u : 0u);
	}
}

} // namespace Libs::Graphics
