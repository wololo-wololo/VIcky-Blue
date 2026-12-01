#include "graphics/shader/recompiler/backend/spirv/SpirvEmitter.h"

#include "common/assert.h"
#include "graphics/shader/recompiler/backend/spirv/SpirvOutliner.h"
#include "graphics/shader/recompiler/backend/spirv/spirvEmitterInternal.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <cstdio>
#include <cstdlib>

namespace Libs::Graphics::ShaderRecompiler::Spirv {

namespace {

[[noreturn]] void Fail(const IR::Program& program, const char* reason) {
	EXIT("SPIR-V validation failed: hash=0x%016" PRIx64 " stage=%u reason=%s\n",
	     program.shader_hash, static_cast<unsigned>(program.stage), reason);
	std::abort();
}

} // namespace

std::vector<uint32_t> EmitProgram(IR::Program& program, ShaderStageInputInfo input_info,
                                  IR::PushData::Window push_data, const Profile& profile,
                                  bool emit_debug_info) {
	using namespace Emitter;

	if (!program.srt_plan_complete || !program.resource_tracking_complete ||
	    !program.shader_info_complete) {
		Fail(program, "SPIR-V emitter requires a fully planned native shader program");
	}
	IR::ValidateProgram(program);
	program.bindings = {};
	EmitterState state(program, input_info, profile);
	state.push_data = push_data;
	if (emit_debug_info) {
		char name[64];
		std::snprintf(name, sizeof(name), "rdna2-%016" PRIx64 "-block-byte-pc-plus-one",
		              program.shader_hash);
		state.debug_source = state.builder.AddString(name);
		state.builder.EnableNames();
	}
	const auto* workgroup = ShaderWorkgroupInput(program.stage, input_info);
	const bool  single_lane_wave64 =
	    program.stage == ShaderType::Compute && !program.info.subgroup_ballot &&
	    !program.info.subgroup_vote && !program.info.subgroup_barrier &&
	    !program.info.subgroup_shuffle && !program.info.subgroup_arithmetic &&
	    !program.info.subgroup_local_invocation_id && !program.info.uses_lds;
	state.lane_count =
	    workgroup != nullptr && program.wave_size == 64u &&
	    workgroup->host_subgroup_size == 32u && !single_lane_wave64
	        ? 2u
	        : 1u;
	DefineModule(state);
	EmitProgram(state);
	state.builder.AddEntryPoint(ExecutionModelForStage(state.program.stage), state.main_func,
	                            "main", state.interface_variables);

	auto words = state.builder.Build();
	const size_t words_before_outlining = words.size();
	if (SpirvOutliningEnabled()) OutlineRepeatedRegions(words);
	if (const char* trace = std::getenv("KYTY_SPIRV_SIZE_TRACE"); trace != nullptr &&
	    trace[0] == '1' && trace[1] == '\0') {
		std::fprintf(stderr, "SPIR-V outlining: stage=%u shader=0x%016" PRIx64
		                     " before_words=%zu after_words=%zu\n",
		             static_cast<unsigned>(program.stage), program.shader_hash,
		             words_before_outlining, words.size());
	}
	return words;
}

} // namespace Libs::Graphics::ShaderRecompiler::Spirv
