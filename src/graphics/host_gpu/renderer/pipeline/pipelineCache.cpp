#include <intrin.h>
#include "graphics/host_gpu/accessBitmap.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"

#include "common/assert.h"
#include "common/debugCounters.h"
#include "common/emulatorConfig.h"
#include "common/file.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/stallReport.h"
#include "common/threads.h"
#include "graphics/guest_gpu/gpu_format.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/renderer/debug.h"
#include "graphics/host_gpu/renderer/image/imageView.h"
#include "graphics/host_gpu/renderer/image/textureCommon.h"
#include "graphics/host_gpu/renderer/pipeline/blendMapping.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/Tessellation.h"
#include "graphics/shader/recompiler/ir/Serialize.h"
#include "graphics/shader/recompiler/ir/passes/ResourceTracking.h"
#include "graphics/shader/shaderBindings.h"
#include "graphics/shader/shaderCompiler.h"
#include "kernel/memory.h"
#include "loader/systemContent.h"

#include <optional>
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fmt/format.h>
#include <limits>
#include <ranges>
#include <set>
#include <span>
#include <spirv-tools/libspirv.hpp>
#include <utility>
#include <vector>
#include <xxhash.h>

// ResourceMaterialization.cpp (memo counters since the last call).
namespace Libs::Graphics::ShaderRecompiler::IR {
std::string MaterializeMemoReport();
} // namespace Libs::Graphics::ShaderRecompiler::IR

namespace Libs::Graphics {

std::string BindMemoReport(); // descriptors.cpp (memo counters since the last call)

namespace {

constexpr auto DriverCacheSaveInterval = std::chrono::minutes {1};

bool ShaderTraceEnabled() {
	static const bool enabled = std::getenv("KYTY_SHADER_TRACE") != nullptr;
	return enabled;
}

uint8_t RemapSourceAlphaFactor(uint8_t factor) {
	switch (static_cast<Prospero::BlendFactor>(factor)) {
		case Prospero::BlendFactor::kSrcAlpha:
			return static_cast<uint8_t>(Prospero::BlendFactor::kSrc1Alpha);
		case Prospero::BlendFactor::kOneMinusSrcAlpha:
			return static_cast<uint8_t>(Prospero::BlendFactor::kOneMinusSrc1Alpha);
		default: return factor;
	}
}

vk::PolygonMode ResolvePolygonMode(const HW::ModeControl& mode, bool cull_front, bool cull_back) {
	// PA_SU_SC_MODE_CNTL.POLY_MODE disables both per-face modes when it is zero.
	if (mode.poly_mode == 0) {
		return vk::PolygonMode::eFill;
	}
	EXIT_NOT_IMPLEMENTED(mode.poly_mode != 1);
	if (cull_front && cull_back) {
		return vk::PolygonMode::eFill;
	}
	if (!cull_front && !cull_back && mode.polymode_front_ptype != mode.polymode_back_ptype) {
		EXIT("Pipeline: different polygon modes for two visible faces are unsupported\n");
	}
	// Vulkan has one polygon mode. A culled face does not constrain that mode.
	const auto polygon_mode = cull_front ? mode.polymode_back_ptype : mode.polymode_front_ptype;
	switch (polygon_mode) {
		case 0: return vk::PolygonMode::ePoint;
		case 1: return vk::PolygonMode::eLine;
		case 2: return vk::PolygonMode::eFill;
		default: EXIT("Pipeline: invalid polygon mode %u\n", polygon_mode);
	}
}

std::string DriverCacheSignature(const vk::PhysicalDeviceProperties& properties) {
	constexpr char hex[] = "0123456789abcdef";
	std::string    uuid(VK_UUID_SIZE * 2, '0');
	for (size_t i = 0; i < VK_UUID_SIZE; i++) {
		uuid[i * 2]     = hex[properties.pipelineCacheUUID[i] >> 4u];
		uuid[i * 2 + 1] = hex[properties.pipelineCacheUUID[i] & 0xfu];
	}
	// Driver cache entries already distinguish shader code and pipeline state across builds.
	return fmt::format("KytyPC2:{:08x}:{:08x}:{:08x}:{}\n",
	                   properties.vendorID, properties.deviceID, properties.driverVersion, uuid);
}

// Cache name of a title without an id; empty (no caches) unless the emulator sets one.
std::string g_untitled_cache_name;

std::string PipelineCacheTitleId() {
	std::string title_id;
	if ((!Loader::SystemContentParamSfoGetString("TITLE_ID", &title_id) || title_id.empty()) &&
	    (!Loader::SystemContentParamSfoGetString("CONTENT_ID", &title_id) || title_id.empty())) {
		return g_untitled_cache_name;
	}
	if (!std::ranges::all_of(title_id, [](unsigned char c) {
		    return std::isalnum(c) != 0 || c == '-' || c == '_';
	    })) {
		return {};
	}
	return title_id;
}

template <typename... Args>
void PipelineCacheLog(fmt::format_string<Args...> format, Args&&... args) {
	auto message = fmt::format(format, std::forward<Args>(args)...);
	message += '\n';
	Log::WriteToConsoleAndLog(message);
}

// An unsigned decimal environment value, clamped to [minimum, maximum]; fallback when unset.
uint32_t EnvU32(const char* name, uint32_t fallback, uint32_t minimum, uint32_t maximum) {
	const char* text = std::getenv(name);
	if (text == nullptr || *text == 0) return fallback;
	return static_cast<uint32_t>(
	    std::clamp<unsigned long long>(std::strtoull(text, nullptr, 10), minimum, maximum));
}

// KYTY_NULL_BUFFER_REUSE, set when the cache is made (before the GPU thread looks up modules).
bool g_null_buffer_reuse = true;
// KYTY_STRIDE_REUSE: a module serves a call that differs from it only in the stride of buffers
// that the program never indexes (no idxen, no ADD_TID, no swizzle): the stride does not reach the SPIR-V.
bool g_stride_reuse = true;

// PROGRAMCOST: per shader, calls, materialize + module match time, bind-buffers time and buffer
// count, the top 8 logged every 5 s (GPU thread only).
struct ProgramCostEntry {
	ShaderType stage          = ShaderType::Unknown;
	uint64_t   calls          = 0;
	int64_t    materialize_ns = 0;
	uint64_t   walks = 0, walk_ticks = 0, walk_reads = 0, walk_calls = 0;
	int64_t    bind_ns        = 0;
	uint64_t   binds          = 0;
	size_t     buffers        = 0;
	uint64_t   same           = 0; // Calls whose table candidates the tail memo kept.
	uint64_t   candidates     = 0; // coalesced binds: bound buffers, and ObtainBuffer calls.
	uint64_t   groups         = 0;
};
std::unordered_map<uint64_t, ProgramCostEntry> g_program_costs;
std::unordered_map<uint64_t, uint64_t>         g_last_tail_generation; // Program -> last call's.
std::chrono::steady_clock::time_point          g_program_costs_start;

int64_t NanosecondsSince(std::chrono::steady_clock::time_point start) {
	return (Common::StallReport::FastTime() - start).count();
}

void ReportProgramCosts() {
	const auto now = std::chrono::steady_clock::now();
	if (g_program_costs_start.time_since_epoch().count() == 0) g_program_costs_start = now;
	if (now - g_program_costs_start < std::chrono::seconds {5}) return;
	const auto seconds = std::chrono::duration<double>(now - g_program_costs_start).count();
	g_program_costs_start = now;
	std::vector<std::pair<uint64_t, ProgramCostEntry>> top(g_program_costs.begin(), g_program_costs.end());
	g_program_costs.clear();
	int64_t total_m = 0, total_b = 0;
	for (const auto& [hash, cost]: top) {
		total_m += cost.materialize_ns;
		total_b += cost.bind_ns;
	}
	const auto weight = [](const ProgramCostEntry& c) { return c.materialize_ns + c.bind_ns; };
	const auto count = std::min<size_t>(8, top.size());
	std::partial_sort(top.begin(), top.begin() + count, top.end(),
	                  [&](const auto& a, const auto& b) { return weight(a.second) > weight(b.second); });
	std::string line = fmt::format("PROGRAMCOST {:.1f} s: {} programs, materialize {:.0f} ms, bind buffers {:.0f} ms |",
	                               seconds, top.size(), total_m / 1e6, total_b / 1e6);
	for (size_t i = 0; i < count; ++i) {
		const auto& [hash, c] = top[i];
		line += fmt::format(" {} {:016x}: {} calls, {} binds, materialize {:.0f} ms, bind {:.0f} ms, {} buffers, {} same, {} candidates, {} groups;",
		                    ShaderRecompiler::StageName(c.stage), hash, c.calls, c.binds, c.materialize_ns / 1e6,
		                    c.bind_ns / 1e6, c.buffers, c.same, c.candidates, c.groups);
	}
	PipelineCacheLog("{}", line);
	{
		// The processor's counter and the clock over the window give the rate.
		static uint64_t last_ticks = 0;
		const auto      ticks      = __rdtsc();
		const double    us_per_tick = last_ticks == 0 ? 0.0 : seconds * 1e6 / static_cast<double>(ticks - last_ticks);
		last_ticks                  = ticks;
		ProgramCostEntry all;
		for (const auto& [hash, c]: top) {
			all.calls += c.calls;
			all.walks += c.walks;
			all.walk_ticks += c.walk_ticks;
			all.walk_reads += c.walk_reads;
			all.walk_calls += c.walk_calls;
		}
		std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.second.materialize_ns > b.second.materialize_ns; });
		int64_t sum = 0;
		size_t  half = 0, most = 0;
		for (const auto& [hash, c]: top) {
			if (sum * 2 < total_m) ++half;
			if (sum * 10 < total_m * 9) ++most;
			sum += c.materialize_ns;
		}
		std::string costs = fmt::format("WALKCOST {:.1f} s: {} calls, {} walks {:.0f} ms, {} words ({} by a call); half of materialize in {} "
		                                "programs, 90% in {} | words grouped {}, shared {}, vector {}, variable {}, few {}, other {} | checked {}, check differences {} (result {}, flat {}, count {}, descriptor {}, address {}) |",
		                                seconds, all.calls, all.walks, all.walk_ticks * us_per_tick / 1e3, all.walk_reads,
		                                all.walk_calls, half, most, g_walk_words[0], g_walk_words[1], g_walk_words[2],
		                                g_walk_words[3], g_walk_words[4], g_walk_words[5], g_walk_checked, g_walk_differences,
		                                g_walk_difference_kinds[0], g_walk_difference_kinds[1], g_walk_difference_kinds[2],
		                                g_walk_difference_kinds[3], g_walk_difference_kinds[4]);
		for (auto& words: g_walk_words) words = 0;
		for (size_t i = 0; i < std::min<size_t>(20, top.size()); ++i) {
			const auto& [hash, c] = top[i];
			costs += fmt::format(" {} {:016x}: {} calls {:.1f} ms, walk {:.1f} ms, {} words ({} by a call);",
			                     ShaderRecompiler::StageName(c.stage), hash, c.calls, c.materialize_ns / 1e6,
			                     c.walk_ticks * us_per_tick / 1e3, c.walk_reads, c.walk_calls);
		}
		PipelineCacheLog("{}", costs);
	}
	PipelineCacheLog("MATERIALIZEMEMO {:.1f} s: {}", seconds, ShaderRecompiler::IR::MaterializeMemoReport());
	PipelineCacheLog("BINDMEMO {:.1f} s: {}", seconds, BindMemoReport());
}

// Debug aid: KYTY_SKIP_SHADERS="<hex hash>[,<hex hash>...]" drops every dispatch or draw that uses
// one of the listed shaders, to bisect a host GPU fault down to a single guest shader.
bool DebugSkipShader(uint64_t hash) {
	static const std::vector<uint64_t> skipped = [] {
		std::vector<uint64_t> result;
		if (const char* text = std::getenv("KYTY_SKIP_SHADERS"); text != nullptr) {
			char* end = nullptr;
			for (const char* pos = text; *pos != 0; pos = *end == ',' ? end + 1 : end) {
				result.push_back(std::strtoull(pos, &end, 16));
				if (end == pos) break;
			}
		}
		return result;
	}();
	return std::ranges::find(skipped, hash) != skipped.end();
}

bool ReadShaderGuestMemory(void*, uint64_t address, std::span<uint32_t> values) {
	// Scalar and unformatted buffer dependencies use the same backing as native raw loads.
	// Image synchronization belongs to formatted buffer bindings, not these reads.
	return !values.empty() &&
	       Libs::LibKernel::Memory::TryReadBufferBacking(address, values.data(), values.size_bytes());
}

void DumpShader(std::span<const uint32_t> words, const std::string& name) {
	if (!Config::GraphicsDebugDumpEnabled()) {
		return;
	}
	const auto path = Config::GetShaderLogFolder() / name;
	Common::File::CreateDirectories(path.parent_path());
	Common::File file(path);
	if (file.IsInvalid()) {
		const auto path_text = Common::PathToString(path);
		LOGF_COLOR(Log::Color::BrightRed, "Can't create file: %s\n", path_text.c_str());
		return;
	}
	file.Write(words.data(), words.size_bytes());
}

void ValidateShaderSpirv(const char* stage, uint64_t shader_hash,
                         const std::vector<uint32_t>& spirv, bool maintenance8_enabled) {
	if (!Config::ShaderValidationEnabled()) {
		return;
	}
	spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
	std::string          messages;
	tools.SetMessageConsumer([&messages](spv_message_level_t, const char*,
	                                     const spv_position_t& position, const char* message) {
		messages += fmt::format("{}: {} ({}) {}\n", static_cast<int>(position.line),
		                        static_cast<int>(position.column), static_cast<int>(position.index),
		                        message);
	});
	spvtools::ValidatorOptions validator_options;
	validator_options.SetAllowOffsetTextureOperand(maintenance8_enabled);
	if (tools.Validate(spirv.data(), spirv.size(), validator_options)) {
		return;
	}
	spvtools::SpirvTools disassembler(SPV_ENV_VULKAN_1_2);
	std::string          text;
	disassembler.Disassemble(spirv, &text,
	                         static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_NO_HEADER) |
	                             static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_FRIENDLY_NAMES) |
	                             static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_COMMENT) |
	                             static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_INDENT) |
	                             static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_COLOR));
	LOGF("%s\n", text.c_str());
	EXIT("ShaderRecompiler %s SPIR-V validation failed hash=0x%016" PRIx64 ":\n%s", stage,
	     shader_hash, messages.c_str());
}

} // namespace

ShaderRecompiler::Spirv::Profile SpirvProfile(const GraphicContext& graphics) {
	// AMD GPUs (vendor 0x1002) run NMin/NMax as v_min/v_max, which give the guest's NaN and
	// signed-zero results; GLSL.std.450 alone does not order -0 below +0.
	return {.maintenance8           = graphics.maintenance8_enabled,
	        .native_float_min_max   = graphics.physical_device_properties.vendorID == 0x1002u,
	        .device_clock_period_ps = graphics.device_clock_period_ps,
	        .robust_buffer_access   = graphics.robust_buffer_access_enabled,
	        .r8_srgb_views          = graphics.r8_srgb_views,
	        .r8g8_srgb_views        = graphics.r8g8_srgb_views,
	        .relaxed_float          = Config::RelaxedShaderFloatEnabled(),
	        .ray_query              = graphics.ray_query_enabled};
}

void SetUntitledPipelineCacheName(std::string name) {
	g_untitled_cache_name = std::move(name);
}

std::filesystem::path ShaderStorePath() {
	if (KYTY_BUILD != KYTY_BUILD_RELEASE || !Config::ShaderCacheEnabled() ||
	    Config::GraphicsDebugDumpEnabled()) {
		return {};
	}
	const auto title_id = PipelineCacheTitleId();
	if (title_id.empty()) {
		return {};
	}
	return std::filesystem::path("_PipelineCache") / (title_id + ".shaders");
}

bool GraphicsPipelineKey::operator==(const GraphicsPipelineKey& other) const {
	return std::memcmp(this, &other, sizeof(*this)) == 0;
}

std::size_t PipelineCache::GraphicsPipelineKeyHash::operator()(const GraphicsPipelineKey& key) const {
	return XXH3_64bits(&key, sizeof(key));
}

std::span<const uint32_t> PipelineCache::Program::FunctionCode() const {
	return call_source
	    ? std::span<const uint32_t>(call_source->linked->code).subspan(call_source->code.size())
	    : std::span<const uint32_t>{};
}

bool PipelineCache::Program::RefreshCallSource(const ShaderRecompiler::IR::SrtRuntime& runtime) {
	const auto revision = call_source->revision;
	call_source->linked->resource_plan.emplace(std::move(resource_plan));
	// Layout history is indexed by this variant's resource roots.
	call_source->linked->specialization = std::move(specialization);
	call_source->linked->stride_free    = std::move(stride_free);
	ShaderRecompiler::RefreshShaderSource(*call_source, runtime);
	auto& linked = *call_source->linked;
	const bool needs_translation = !linked.resource_plan;
	resource_plan = needs_translation ? ShaderRecompiler::IR::ResourcePlan{}
	                                  : std::move(*linked.resource_plan);
	linked.resource_plan.reset();
	specialization = std::move(linked.specialization);
	stride_free    = std::move(linked.stride_free);
	linked.stride_free.clear();
	// Descriptors and read dependencies belong to this refresh, even for relocated code.
	if (revision != call_source->revision) resources = {};
	resource_plan.source_reads = call_source->reads;
	return needs_translation;
}

// Candidate.specialization == specialization, without comparing a big table's candidates again
// when they were equal for the same tail generation.
bool PipelineCache::Program::SameSpecialization(ShaderModule& candidate) const {
	const auto  generation = resources.tail_generation;
	const auto& have       = candidate.specialization;
	if (generation == 0 || candidate.tail_generation != generation) {
		if (have != specialization) return false;
		candidate.tail_generation = generation;
		return true;
	}
	return have.buffers.size() == specialization.buffers.size() &&
	       std::equal(have.buffers.begin(), have.buffers.begin() + resources.tail_first,
	                  specialization.buffers.begin()) &&
	       have.images == specialization.images && have.samplers == specialization.samplers &&
	       have.buffer_layout_classes == specialization.buffer_layout_classes;
}

template <bool HasCalls>
ShaderModule* PipelineCache::Program::FindModule(const ShaderRecompiler::IR::SrtRuntime& runtime,
                                                 ShaderRecompiler::IR::PushData::Window push_data,
                                                 bool&                                  specialized) {
	{
		Common::StallReport::CostScope materialize_cost(Common::StallReport::Cost::Materialize);
		specialized = ShaderRecompiler::IR::MaterializeResources(resource_plan, runtime, resources,
		                                                         specialization);
	}
	if (!specialized) return nullptr;
	for (auto& candidate: modules) {
		const auto& layout = candidate.info.bindings;
		if (layout.push_data_start_dword !=
		        push_data.StartFor(layout.ShaderDataDwords(), candidate.info.stage) ||
		    !SameSpecialization(candidate)) {
			continue;
		}
		if constexpr (HasCalls) {
			if (!std::ranges::equal(candidate.function_code, FunctionCode())) continue;
		}
		return &candidate;
	}
	return FindRelaxed<HasCalls>(push_data);
}

template <bool HasCalls>
ShaderModule* PipelineCache::Program::FindRelaxed(ShaderRecompiler::IR::PushData::Window push_data) {
	if ((!g_null_buffer_reuse && !g_stride_reuse) || modules.empty()) return nullptr;
	// Null buffers (no address or no size) bind 0 bytes, so every access is out of bounds
	// whatever stride the module assumes. A module that differs only in the stride of buffers
	// that are null in this call serves it, instead of a new variant (a full compile and build).
	// 2 = not yet known; a table's candidates never ask.
	std::vector<uint8_t> null_buffer(resources.tail_generation != 0 ? size_t {resources.tail_first}
	                                                                : specialization.buffers.size(), 2);
	const auto is_null = [&](size_t i) {
		if (null_buffer[i] == 2) {
			const auto& value = resources.buffers[i];
			ShaderBufferResource descriptor;
			bool null = false;
			if (value.dword_count == 4u) {
				std::memcpy(&descriptor, value.dwords.data(), sizeof(descriptor));
				null = descriptor.Base48() == 0 || descriptor.GetSize() == 0;
			}
			null_buffer[i] = null ? 1 : 0;
		}
		return null_buffer[i] == 1;
	};
	bool stride_only = false;
	const auto fits = [&](ShaderModule& module) {
		const auto& other = module.specialization;
		stride_only = false;
		if (other.buffers.size() != specialization.buffers.size() ||
		    specialization.buffers.size() > resources.buffers.size() || other.images != specialization.images ||
		    other.samplers != specialization.samplers ||
		    other.buffer_layout_classes != specialization.buffer_layout_classes) {
			return false;
		}
		const auto generation = resources.tail_generation;
		const auto count      = generation != 0 && module.tail_generation == generation
		                            ? size_t {resources.tail_first}
		                            : other.buffers.size();
		for (size_t i = 0; i < count; ++i) {
			const auto& want = specialization.buffers[i];
			const auto& have = other.buffers[i];
			if (want == have) continue;
			if (want.runtime_layout || have.runtime_layout ||
			    want.indirect_root != ShaderRecompiler::IR::BufferResource::NoIndirectBuffer) {
				return false;
			}
			auto relaxed          = want;
			relaxed.packed_stride = have.packed_stride;
			if (g_null_buffer_reuse && is_null(i)) {
				relaxed.zero_stride_oob = have.zero_stride_oob;
				if (!(relaxed == have)) return false;
				continue;
			}
			// The stride reaches the SPIR-V only through index * stride (idxen or ADD_TID) and the
			// swizzled address; with neither, any stride gives the same module. zero_stride_oob must match.
			constexpr uint32_t indexed_bits = (1u << 14u) | (1u << 20u);
			if (!g_stride_reuse || i >= stride_free.size() || stride_free[i] == 0 ||
			    ((want.packed_stride | have.packed_stride) & indexed_bits) != 0u || !(relaxed == have)) {
				return false;
			}
			stride_only = true;
		}
		// A table's candidates have the runtime layout, so all of them were equal.
		module.tail_generation = generation;
		return true;
	};
	for (auto& candidate: modules) {
		const auto& layout = candidate.info.bindings;
		if (layout.push_data_start_dword !=
		        push_data.StartFor(layout.ShaderDataDwords(), candidate.info.stage) ||
		    !fits(candidate)) {
			continue;
		}
		if constexpr (HasCalls) {
			if (!std::ranges::equal(candidate.function_code, FunctionCode())) continue;
		}
		static std::atomic<uint64_t> reused {0};
		static std::atomic<uint64_t> stride_reused {0};
		if (stride_only) {
			if (const auto n = stride_reused.fetch_add(1) + 1; n <= 16 || std::has_single_bit(n)) {
				PipelineCacheLog("Stride reuse: module {:016x} serves a call that differs from it only in the stride "
				                 "of buffers the shader does not index, no new variant ({} reuses so far)",
				                 candidate.id, n);
			}
		} else if (const auto n = reused.fetch_add(1) + 1; n <= 16 || std::has_single_bit(n)) {
			PipelineCacheLog("Null buffer reuse: module {:016x} serves a call that differs from it only in null "
			                 "buffers, no new variant ({} reuses so far)", candidate.id, n);
		}
		return &candidate;
	}
	return nullptr;
}

void PipelineCache::Program::ComputeStrideFree(const ShaderRecompiler::IR::Program& translated) {
	// A buffer is stride-free when no access names it with idxen: without idxen the index is the
	// constant 0 (translate Memory.cpp), so index * stride folds to 0 in CalculateBufferAddress.
	stride_free.assign(specialization.buffers.size(), 1);
	// Buffers of an indirect (GPU-selected) table: the emitter tests packed_stride == 0 for empty
	// candidates and roots (spirvEmitterMemory.cpp EmitBufferAccess), so their stride matters.
	const auto& buffers = translated.info.buffers;
	for (size_t i = 0; i < stride_free.size(); ++i) {
		if (i >= buffers.size() || buffers[i].source >= translated.descriptor_sources.size() ||
		    translated.descriptor_sources[buffers[i].source].indirect_descriptor.has_value() ||
		    !buffers[i].indirect_resources.empty() ||
		    buffers[i].indirect_root != ShaderRecompiler::IR::BufferResource::NoIndirectBuffer) {
			stride_free[i] = 0;
		}
	}
	for (const auto& memory: translated.memory_info) {
		if (memory.kind == ShaderRecompiler::IR::ResourceKind::Buffer && memory.idxen &&
		    memory.resource < stride_free.size()) {
			stride_free[memory.resource] = 0;
		}
	}
}

ShaderModule& PipelineCache::CompileModule(Program& program, const ProgramKey& key,
                                           ShaderRecompiler::CompileOptions       options,
                                           ShaderRecompiler::TranslateResult      translated,
                                           ShaderRecompiler::IR::PushData::Window push_data) {
	Common::DebugCounters::ScopedTimer timer(Common::DebugCounters::Counter::ShadersCompiled,
	                                         Common::DebugCounters::Counter::ShaderCompileNs,
	                                         Common::DebugCounters::Peak::ShaderCompileNs);
	const auto profile = SpirvProfile(m_graphics);
	options.profile    = &profile;
	auto result = ShaderRecompiler::CompileProgram(std::move(translated), options,
	                                               program.specialization, push_data);
	auto info = std::move(result.program).TakeCompiledInfo();

	// The same inputs give the same module id across runs.
	const auto function_code = program.FunctionCode();
	ShaderRecompiler::IR::Writer inputs;
	ShaderRecompiler::IR::IoAll(inputs, key.stage, key.hash, key.user_data_count, key.static_state,
	                            info.bindings.push_data_start_dword, program.specialization);
	inputs.Raw(function_code.data(), function_code.size_bytes()); // Last, so it needs no size.
	const auto id = XXH3_64bits(inputs.bytes.data(), inputs.bytes.size());

	const auto* stage = ShaderRecompiler::StageName(key.stage);
	Common::StallReport::NoteModule(id, stage, key.hash,
	                                result.spirv.size() * sizeof(*result.spirv.data()));
	DumpShader(result.spirv, fmt::format("{}_{:016x}_{:016x}.spv", stage, key.hash, id));
	ValidateShaderSpirv(stage, key.hash, result.spirv, profile.maintenance8);
	// One more module for a program that has some: say what differs from the last one, so a log
	// shows what makes variants. Variants 2-16, then every 16th.
	if (const auto variant = program.modules.size() + 1; variant > 1 && (variant <= 16 || variant % 16 == 0)) {
		const auto& last = program.modules.back();
		auto        why  = ShaderRecompiler::IR::DescribeSpecializationChange(last.specialization,
		                                                                     program.specialization);
		if (why.empty() && last.info.bindings.push_data_start_dword != info.bindings.push_data_start_dword) {
			why = fmt::format("push data start {} -> {}", last.info.bindings.push_data_start_dword,
			                  info.bindings.push_data_start_dword);
		}
		if (why.empty() && !std::ranges::equal(last.function_code, function_code)) {
			why = "callee code";
		}
		PipelineCacheLog("New variant {} of {} {:016x}: {}", variant, stage, key.hash,
		                 why.empty() ? std::string("same inputs") : why);
	}
	auto& module = program.modules.emplace_back(ShaderModule {
	    .id             = id,
	    .module         = CompileSPV(result.spirv, m_graphics.device),
	    .info           = std::move(info),
	    .specialization = program.specialization,
	    .function_code  = {function_code.begin(), function_code.end()},
	});
	m_compiled[static_cast<size_t>(key.stage)]++;
	// Guest geometry shaders are compiled through the host mesh stage.
	std::printf("Shaders: VS %u | PS %u | CS %u | GS %u | LS %u | HS %u | TES %u\n",
	            m_compiled[static_cast<size_t>(ShaderType::Vertex)],
	            m_compiled[static_cast<size_t>(ShaderType::Pixel)],
	            m_compiled[static_cast<size_t>(ShaderType::Compute)],
	            m_compiled[static_cast<size_t>(ShaderType::Mesh)],
	            m_compiled[static_cast<size_t>(ShaderType::Local)],
	            m_compiled[static_cast<size_t>(ShaderType::TessellationControl)],
	            m_compiled[static_cast<size_t>(ShaderType::TessellationEvaluation)]);
	// The inputs of these come from the stage's static key.
	if (key.stage == ShaderType::Pixel &&
	    options.input_info.pixel->parameter_mode == ShaderPixelParameterMode::Rectangle) {
		module.rect_parameters = RectListParameters(*options.input_info.pixel, module.info);
	} else if (key.stage == ShaderType::Mesh) {
		module.mesh_task = options.input_info.vertex->indirect_draw;
	}
	// Programs with GPU-selected calls depend on their callees' current code.
	if (program.call_source == nullptr) {
		StoreModule(key, program, module, result.spirv);
	}
	return module;
}

// TEMPORARY WORKAROUND: a compute program that specialized before can meet descriptor tables
// that no longer do, for instance rows the guest rewrote or has not filled yet. That dispatch is
// dropped, like a first-time failure, but the program stays usable for the next one. Graphics
// stages still stop here.
const ShaderModule* PipelineCache::SkipRespecialization(Program& program, uint64_t hash,
                                                        ShaderType stage) {
	EXIT_IF(stage != ShaderType::Compute);
	if (!program.respecialization_reported) {
		program.respecialization_reported = true;
		Common::StallReport::CountSkip();
		PipelineCacheLog("!!! TEMPORARY COMPUTE DISPATCH SKIP !!! shader=0x{:016x} "
		                 "reason=resource specialization failed on a later use; rendering is "
		                 "incomplete",
		                 hash);
	}
	return nullptr;
}

template <typename InputInfo>
const ShaderModule* PipelineCache::GetProgram(const ShaderParams& params, InputInfo& input_info,
                                              ShaderRecompiler::IR::PushData::Window& push_data) {
	const auto user_data = std::span(params.user_data).first(params.user_data_count);
	ShaderRecompiler::IR::SrtRuntime runtime {
	    .user_data                  = user_data,
	    .shader_base                = params.Base(),
	    .read_specialization_memory = ReadShaderGuestMemory,
	    .image_heap                 = m_image_heap,
	};
	ShaderRecompiler::CompileOptions options {.wave_size = input_info.wave_size};
	if constexpr (std::is_same_v<InputInfo, ShaderVertexInputInfo>) {
		options.stage            = input_info.logical_stage;
		options.input_info.vertex = &input_info;
		options.user_data_base   = 8;
		if (options.stage == ShaderType::Mesh ||
		    options.stage == ShaderType::TessellationControl) {
			options.user_data_base = 0;
		}
		if (options.stage == ShaderType::Mesh) {
			options.wave_size = input_info.mesh.wave_size;
		}
	} else if constexpr (std::is_same_v<InputInfo, ShaderPixelInputInfo>) {
		options.stage            = ShaderType::Pixel;
		options.input_info.pixel = &input_info;
	} else {
		static_assert(std::is_same_v<InputInfo, ShaderComputeInputInfo>);
		options.stage              = ShaderType::Compute;
		options.input_info.compute = &input_info;
		runtime.workgroup_counts   = input_info.workgroup_counts;
		runtime.indirect_args_address = input_info.indirect_args_address;
	}
	m_lookup_key.stage           = options.stage;
	m_lookup_key.hash            = params.hash;
	m_lookup_key.user_data_count = params.user_data_count;
	BuildStageStaticKey(input_info, m_lookup_key.static_state);
	if (DebugSkipShader(params.hash)) return nullptr;
	auto entry = m_program_cache.find(m_lookup_key);
	const auto bind = [&](const ShaderModule& module) {
		input_info.stage = {.module = &module, .resources = &entry->second.resources};
		module.info.bindings.AdvancePushData(push_data, module.info.stage);
		return &module;
	};
	bool source_changed = false;
	ReportProgramCosts();
	if (entry != m_program_cache.end()) {
		auto& cached = entry->second;
		if (cached.skip_dispatch) return nullptr;
		ShaderModule* module      = nullptr;
		bool          specialized = true;
		const auto    find_start  = Common::StallReport::FastTime();
		const auto    walks0 = g_walks, ticks0 = g_walk_ticks, reads0 = g_walk_reads, calls0 = g_walk_calls;
		Common::StallReport::t_materialize_hash = params.hash;
		if (cached.call_source) {
			source_changed = cached.RefreshCallSource(runtime);
			if (!source_changed) module = cached.FindModule<true>(runtime, push_data, specialized);
		} else {
			module = cached.FindModule<false>(runtime, push_data, specialized);
		}
		Common::StallReport::t_materialize_hash = 0;
		auto& cost = g_program_costs[params.hash];
		cost.stage = options.stage;
		++cost.calls;
		cost.materialize_ns += (Common::StallReport::FastTime() - find_start).count();
		cost.walks += g_walks - walks0;
		cost.walk_ticks += g_walk_ticks - ticks0;
		cost.walk_reads += g_walk_reads - reads0;
		cost.walk_calls += g_walk_calls - calls0;
		cost.buffers = cached.specialization.buffers.size();
		// Big tables: calls whose candidates the tail memo (ResourceMaterialization.cpp) kept.
		if (const auto generation = cached.resources.tail_generation; generation != 0) {
			auto& last = g_last_tail_generation[params.hash];
			cost.same += last == generation ? 1u : 0u;
			last = generation;
		}
		if (!specialized) return SkipRespecialization(cached, params.hash, options.stage);
		if (module != nullptr) return bind(*module);
	}

	options.shader_hash     = params.hash;
	// The stall report shows this compile while it runs (it ends with this function).
	Common::StallReport::GpuScope stall(Common::StallReport::Activity::Compiling,
	                                    ShaderRecompiler::StageName(options.stage), params.hash);
	options.user_data       = user_data;
	options.back_code       = params.back_code;
	options.dump_ir         = Config::GetShaderLogDirection() != Config::LogDirection::Silent;
	options.emit_debug_info = Config::GraphicsDebugDumpEnabled();
	const bool trace = ShaderTraceEnabled();
	const auto start = trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
	if (trace && entry != m_program_cache.end()) {
		std::fprintf(stderr, "shader trace: retranslate 0x%016" PRIx64 " stage=%u reason=%s",
		             params.hash, static_cast<unsigned>(options.stage),
		             source_changed ? "callee-changed" : "module-miss");
		if (source_changed)
			std::fprintf(stderr, " callee=0x%016" PRIx64, entry->second.call_source->linked->fingerprint);
		std::fputc('\n', stderr);
	}
	ShaderRecompiler::ShaderSource source;
	if (entry == m_program_cache.end()) {
		DumpShader(params.code, fmt::format("original/{}_{:016x}.bin",
		                                    ShaderRecompiler::StageName(options.stage), params.hash));
		source = ShaderRecompiler::PrepareShaderSource(params.code, options);
		if (source.unsupported_call_pc != UINT32_MAX) {
			Common::StallReport::CountSkip();
			PipelineCacheLog("!!! TEMPORARY COMPUTE DISPATCH SKIP !!! shader=0x{:016x} pc=0x{:08x} "
			                 "reason=unsupported GPU-selected callable target; rendering is incomplete",
			                 params.hash, source.unsupported_call_pc);
			m_program_cache.emplace(m_lookup_key, Program {.skip_dispatch = true});
			return nullptr;
		}
	}
	auto* current = entry == m_program_cache.end() ? &source : entry->second.call_source.get();
	ShaderRecompiler::TranslateResult translated;
	if (current != nullptr) {
		if (!current->calls.empty()) {
			if (entry == m_program_cache.end()) ShaderRecompiler::RefreshShaderSource(*current, runtime);
			translated = ShaderRecompiler::TranslateProgram(current->linked->decoded, options);
			translated.program.source_reads = current->reads;
		} else {
			translated = ShaderRecompiler::TranslateProgram(current->decoded, options);
		}
	} else {
		translated = ShaderRecompiler::TranslateProgram(params.code, options);
	}
	if (entry == m_program_cache.end()) {
		auto retained = !source.calls.empty()
		                    ? std::make_unique<ShaderRecompiler::ShaderSource>(std::move(source))
		                    : nullptr;
		entry = m_program_cache.emplace(m_lookup_key, Program {
		    .call_source   = std::move(retained),
		    .resource_plan = ShaderRecompiler::IR::ExtractResourcePlan(translated.program),
		    .translations  = 1,
		}).first;
		auto& program = entry->second;
		Common::StallReport::CostScope materialize_cost(Common::StallReport::Cost::Materialize);
		const bool materialized = ShaderRecompiler::IR::MaterializeResources(
		    program.resource_plan, runtime, program.resources, program.specialization);
		materialize_cost.End();
		if (!materialized) {
			// A compute shader whose resources cannot be specialized is skipped like an
			// unsupported callable target; graphics stages still stop here.
			EXIT_IF(options.stage != ShaderType::Compute);
			Common::StallReport::CountSkip();
			PipelineCacheLog("!!! TEMPORARY COMPUTE DISPATCH SKIP !!! shader=0x{:016x} "
			                 "reason=resource specialization failed; rendering is incomplete",
			                 params.hash);
			program.skip_dispatch = true;
			return nullptr;
		}
		program.ComputeStrideFree(translated.program);
	} else {
		++entry->second.translations;
	}
	if (source_changed) {
		entry->second.resource_plan = ShaderRecompiler::IR::ExtractResourcePlan(translated.program);
		entry->second.stride_free.clear();
		bool specialized = true;
		if (const auto* module = entry->second.FindModule<true>(runtime, push_data, specialized)) {
			if (trace)
				std::fprintf(stderr, "shader trace: reused 0x%016" PRIx64 " module after retranslate in %lld ms\n",
				             params.hash, static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(
				                 std::chrono::steady_clock::now() - start).count()));
			return bind(*module);
		}
		if (!specialized) return SkipRespecialization(entry->second, params.hash, options.stage);
		entry->second.ComputeStrideFree(translated.program);
		if (const auto* module = entry->second.FindRelaxed<true>(push_data)) return bind(*module);
	} else if (g_stride_reuse && entry->second.stride_free.empty()) {
		// The first miss of this program in this run; the translation tells which buffers the
		// shader never indexes, so a stored module may serve this call after all (no compile, no build).
		auto& program = entry->second;
		program.ComputeStrideFree(translated.program);
		const auto* module = program.call_source ? program.FindRelaxed<true>(push_data)
		                                         : program.FindRelaxed<false>(push_data);
		if (module != nullptr) return bind(*module);
	}
	const auto& module = CompileModule(entry->second, entry->first, options, std::move(translated), push_data);
	if (trace)
		std::fprintf(stderr, "shader trace: compiled 0x%016" PRIx64 " in %lld ms\n", params.hash,
		             static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(
		                 std::chrono::steady_clock::now() - start).count()));
	return bind(module);
}

void NoteProgramBindShape(uint64_t hash, uint64_t candidates, uint64_t groups) {
	auto& cost = g_program_costs[hash];
	cost.candidates += candidates;
	cost.groups += groups;
}

void NoteProgramBindCost(uint64_t hash, int64_t ns) {
	auto& cost = g_program_costs[hash];
	cost.bind_ns += ns;
	++cost.binds;
}

PipelineCache::PipelineCache(GraphicContext&                         graphics,
                             ShaderRecompiler::IR::ImageHeapSource* image_heap,
                             const std::filesystem::path&           shader_store)
    : m_graphics(graphics), m_image_heap(image_heap),
      m_next_driver_cache_save(std::chrono::steady_clock::now() + DriverCacheSaveInterval) {
	EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());
	// KYTY_RUNTIME_LAYOUT_MIN: GPU-selected buffer tables with at least this many candidates take
	// their candidates' layouts from runtime words, so new candidate sets do not make new modules.
	// Default 4; 256 is the old behaviour. Set before the warm-up, which matches stored modules.
	const auto threshold = EnvU32("KYTY_RUNTIME_LAYOUT_MIN", 4u, 1u, 65536u);
	ShaderRecompiler::IR::SetRuntimeLayoutMinCandidates(threshold);
	// KYTY_NULL_BUFFER_REUSE (1 = on, default): a module that differs only in the stride of buffers that are
	// null in this call serves it.
	g_null_buffer_reuse = EnvU32("KYTY_NULL_BUFFER_REUSE", 1u, 0u, 1u) != 0u;
	PipelineCacheLog("Pipeline cache: null buffer reuse {} (KYTY_NULL_BUFFER_REUSE)", g_null_buffer_reuse ? "on" : "off");
	g_stride_reuse = EnvU32("KYTY_STRIDE_REUSE", 1u, 0u, 1u) != 0u;
	PipelineCacheLog("Pipeline cache: stride reuse {} (KYTY_STRIDE_REUSE)", g_stride_reuse ? "on" : "off");
	PipelineCacheLog("Pipeline cache: buffer tables with {} or more candidates use runtime layouts "
	                 "(KYTY_RUNTIME_LAYOUT_MIN)",
	                 threshold);
	m_fast_build = EnvU32("KYTY_PIPELINE_FAST_BUILD", 0u, 0u, 1u) != 0u;
	PipelineCacheLog("Pipeline cache: fast unoptimized builds {} (KYTY_PIPELINE_FAST_BUILD)",
	                 m_fast_build ? "on" : "off");
	InitializeDriverCache();
	WarmUp(shader_store);
	// KYTY_ASYNC_PIPELINES (1 = on): new compute pipelines build on worker threads. A dispatch
	// waits up to KYTY_ASYNC_WAIT_MS for its pipeline (a driver-cache hit ends in time), then it
	// and the next dispatches of that pipeline are skipped until the build is done.
	if (EnvU32("KYTY_ASYNC_PIPELINES", 1u, 0u, 1u) != 0u) {
		const auto workers = EnvU32("KYTY_ASYNC_WORKERS", 2u, 1u, 16u);
		m_build_wait       = std::chrono::milliseconds(EnvU32("KYTY_ASYNC_WAIT_MS", 50u, 0u, 60000u));
		m_builder          = std::make_unique<Common::AsyncJobs>(workers);
		PipelineCacheLog("Pipeline cache: new compute pipelines build on {} worker threads; a dispatch waits up to "
		                 "{} ms, then is skipped until its pipeline is ready (KYTY_ASYNC_PIPELINES=1, "
		                 "KYTY_ASYNC_WORKERS, KYTY_ASYNC_WAIT_MS)",
		                 workers, m_build_wait.count());
	} else {
		PipelineCacheLog("Pipeline cache: new compute pipelines build on the GPU thread (KYTY_ASYNC_PIPELINES=0)");
	}
	if (EnvU32("KYTY_ASYNC_GRAPHICS", 1u, 0u, 1u) != 0u) {
		const auto workers = EnvU32("KYTY_ASYNC_GRAPHICS_WORKERS", 4u, 1u, 16u);
		m_graphics_wait    = std::chrono::milliseconds(EnvU32("KYTY_ASYNC_GRAPHICS_WAIT_MS", 300u, 0u, 60000u));
		m_graphics_builder = std::make_unique<Common::AsyncJobs>(workers);
		PipelineCacheLog("Pipeline cache: new graphics pipelines with a depth attachment and no shader writes build on "
		                 "{} workers; a draw waits up to {} ms, then is skipped until it is ready (KYTY_ASYNC_GRAPHICS)",
		                 workers, m_graphics_wait.count());
	} else {
		PipelineCacheLog("Pipeline cache: new graphics pipelines build on the GPU thread (KYTY_ASYNC_GRAPHICS=0)");
	}
}

void PipelineCache::FinishGraphicsBuild(const GraphicsPipelineKey& key, Pipeline& pipeline) {
	const auto found = m_graphics_builds.find(key);
	EXIT_IF(found == m_graphics_builds.end());
	auto& build = *found->second;
	if (!build.done.IsSet()) {
		++build.skipped;
		++m_graphics_skipped;
		return;
	}
	pipeline = build.pipeline;
	if (build.skipped != 0u) {
		PipelineCacheLog("Async graphics: {:016x} ready, built in {:.2f} s; {} draws were skipped in {:.2f} s ({} KB "
		                 "SPIR-V, {} builds waiting, {} draws skipped in all)",
		                 build.hash, static_cast<double>(build.build_ns) / 1e9, build.skipped,
		                 std::chrono::duration<double>(std::chrono::steady_clock::now() - build.start).count(),
		                 (build.spirv_bytes + 1023u) / 1024u, m_graphics_builds.size() - 1u, m_graphics_skipped);
	}
	m_graphics_builds.erase(found);
	CheckpointDriverCache();
}

void PipelineCache::PromoteOptimized() {
	if (m_optimizing == 0u || m_optimized->ready.load(std::memory_order_acquire) == 0u) return;
	std::scoped_lock lock(m_optimized->mutex);
	for (const auto& [pipeline, optimized]: m_optimized->finished) {
		m_replaced_pipelines.push_back(pipeline->pipeline);
		pipeline->pipeline    = optimized;
		pipeline->unoptimized = false;
		--m_optimizing;
		++m_promoted;
	}
	m_optimized->finished.clear();
	m_optimized->ready.store(0u, std::memory_order_release);
	CheckpointDriverCache();
	if (m_optimizing == 0u || m_promoted % 8u == 0u) {
		PipelineCacheLog("Fast pipelines: {} built unoptimized in {:.1f} s, {} replaced by optimized ones (built in "
		                 "{:.1f} s on workers), {} waiting",
		                 m_fast_built, static_cast<double>(m_fast_ns) / 1e9, m_promoted,
		                 static_cast<double>(m_optimized->build_ns.load()) / 1e9, m_optimizing);
	}
}

void PipelineCache::QueueOptimized(Pipeline& pipeline, int64_t fast_ns, std::function<void(Pipeline&)> build) {
	if (!pipeline.unoptimized) return;
	if (m_optimizer == nullptr) {
		m_optimized = std::make_shared<OptimizedBuilds>();
		m_optimizer = std::make_unique<Common::AsyncJobs>(EnvU32("KYTY_OPTIMIZER_THREADS", 2u, 1u, 16u));
	}
	++m_fast_built;
	m_fast_ns += static_cast<uint64_t>(fast_ns);
	if (m_fast_built <= 4u || m_fast_built % 16u == 0u) {
		PipelineCacheLog("Fast pipelines: build {} took {:.2f} s unoptimized ({:.1f} s in all)", m_fast_built,
		                 static_cast<double>(fast_ns) / 1e9, static_cast<double>(m_fast_ns) / 1e9);
	}
	auto layouts     = pipeline;
	layouts.pipeline = nullptr;
	// The maps' nodes stay put, so the target stays valid.
	m_optimizer->Post([target = &pipeline, layouts, build = std::move(build), builds = m_optimized,
	                   device = m_graphics.device]() mutable {
		const auto start = std::chrono::steady_clock::now();
		build(layouts);
		builds->build_ns += static_cast<uint64_t>(
		    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
		std::scoped_lock lock(builds->mutex);
		if (builds->stopping) {
			device.destroyPipeline(layouts.pipeline, nullptr);
		} else {
			builds->finished.emplace_back(target, layouts.pipeline);
			builds->ready.fetch_add(1u, std::memory_order_release);
		}
	});
	++m_optimizing;
}

PipelineCache::~PipelineCache() {
	// Workers use the driver cache and the shader modules, so they stop first.
	if (m_graphics_builder != nullptr) {
		const auto dropped = m_graphics_builder->Stop();
		PipelineCacheLog("Async graphics: at exit, {} pipelines were built on workers, {} not started, {} draws skipped",
		                 m_graphics_async, dropped, m_graphics_skipped);
		for (const auto& [key, build]: m_graphics_builds) {
			if (build->done.IsSet()) m_graphics_pipelines[key] = build->pipeline;
		}
		m_graphics_builds.clear();
		m_graphics_builder.reset();
	}
	StopComputeBuilds();
	if (m_optimizer != nullptr) {
		PromoteOptimized();
		{
			std::scoped_lock lock(m_optimized->mutex);
			m_optimized->stopping = true;
			for (const auto& finished: m_optimized->finished) {
				m_graphics.device.destroyPipeline(finished.second, nullptr);
			}
			m_optimized->finished.clear();
		}
		m_optimizer->Stop();
		m_optimizer.reset();
	}
	for (const auto pipeline: m_replaced_pipelines) m_graphics.device.destroyPipeline(pipeline, nullptr);
	Save();
	auto destroy = [this](const auto& pipelines) {
		for (const auto& pipeline: pipelines | std::views::values) {
			m_graphics.device.destroyPipeline(pipeline.pipeline, nullptr);
			m_graphics.device.destroyPipelineLayout(pipeline.pipeline_layout, nullptr);
			m_graphics.device.destroyDescriptorSetLayout(pipeline.descriptor_set_layout, nullptr);
		}
	};
	destroy(m_graphics_pipelines);
	destroy(m_compute_pipelines);
	for (const auto& program: m_program_cache | std::views::values) {
		for (const auto& module: program.modules) {
			m_graphics.device.destroyShaderModule(module.module, nullptr);
		}
	}
	m_graphics.device.destroyPipelineCache(m_driver_cache, nullptr);
}

void PipelineCache::StopComputeBuilds() {
	if (m_builder != nullptr) {
		size_t running = 0;
		for (const auto& build: m_compute_builds | std::views::values) running += !build->done.IsSet();
		const auto dropped = m_builder->Stop();
		if (running != 0u) {
			PipelineCacheLog("Async pipeline: at exit, {} compute pipelines were still building ({} not started, "
			                 "dropped)",
			                 running, dropped);
		}
	}
	// Builds that were skipped and never ran after: work the game asked for and never got.
	std::vector<std::string> lost;
	for (const auto& build: m_compute_builds | std::views::values) {
		if (build->skipped != 0u) {
			lost.push_back(fmt::format("CS {:016x} ({} skipped, {})", build->hash, build->skipped,
			                           build->done.IsSet() ? "built, never dispatched again" : "not built"));
		}
	}
	if (!lost.empty()) {
		std::ranges::sort(lost);
		const auto shown = std::min<size_t>(lost.size(), 20u);
		std::string text;
		for (size_t i = 0; i < shown; ++i) text += (i == 0 ? "" : "; ") + lost[i];
		PipelineCacheLog("Async pipeline: at exit, {} shaders had dispatches skipped and never ran after: {}{}",
		                 lost.size(), text, lost.size() > shown ? "; ..." : "");
	}
	// Finished builds own Vulkan objects; the destructor destroys them with the others.
	for (auto& [id, build]: m_compute_builds) {
		if (build->done.IsSet() && build->pipeline.pipeline != nullptr) {
			m_compute_pipelines.try_emplace(id, build->pipeline);
		}
	}
	m_compute_builds.clear();
	m_builder.reset();
}

void PipelineCache::InitializeDriverCache() {
	const auto title_id = PipelineCacheTitleId();
	if (title_id.empty()) {
		return;
	}
	if (KYTY_BUILD != KYTY_BUILD_RELEASE) {
		PipelineCacheLog("Vulkan pipeline cache: disabled (non-Release build)");
		return;
	}
	m_driver_cache_path     = std::filesystem::path("_PipelineCache") / (title_id + ".bin");
	const auto path         = Common::PathToString(m_driver_cache_path);
	const bool cache_exists = Common::File::IsFileExisting(m_driver_cache_path);
	if (cache_exists) {
		PipelineCacheLog("Vulkan pipeline cache: loading {}", path);
	} else {
		PipelineCacheLog("Vulkan pipeline cache: initializing {}", path);
	}
	std::vector<uint8_t> initial_data;
	if (cache_exists) {
		Common::File file(m_driver_cache_path, Common::File::Mode::Read);
		const auto   file_size = file.IsInvalid() ? 0 : file.Size();
		const auto   signature = DriverCacheSignature(m_graphics.GetPhysicalDeviceProperties());
		if (file_size >= signature.size() + sizeof(uint64_t) &&
		    file_size <= std::numeric_limits<uint32_t>::max()) {
			std::string cached_signature(signature.size(), '\0');
			uint64_t    payload_hash = 0;
			initial_data.resize(file_size - signature.size() - sizeof(payload_hash));
			uint32_t signature_read = 0;
			uint32_t hash_read      = 0;
			uint32_t payload_read   = 0;
			file.Read(cached_signature.data(), static_cast<uint32_t>(cached_signature.size()),
			          &signature_read);
			file.Read(&payload_hash, sizeof(payload_hash), &hash_read);
			file.Read(initial_data.data(), static_cast<uint32_t>(initial_data.size()),
			          &payload_read);
			file.Close();
			if (signature_read != cached_signature.size() || hash_read != sizeof(payload_hash) ||
			    payload_read != initial_data.size() || cached_signature != signature ||
			    XXH3_64bits(initial_data.data(), initial_data.size()) != payload_hash) {
				initial_data.clear();
				PipelineCacheLog(
				    "Vulkan pipeline cache: invalidating {} (driver or data mismatch)",
				    path);
			}
		} else {
			file.Close();
			PipelineCacheLog("Vulkan pipeline cache: invalidating {} (invalid file size)", path);
		}
	}

	vk::PipelineCacheCreateInfo create {};
	create.initialDataSize = initial_data.size();
	create.pInitialData    = initial_data.empty() ? nullptr : initial_data.data();
	auto result = m_graphics.device.createPipelineCache(&create, nullptr, &m_driver_cache);
	if (result != vk::Result::eSuccess && !initial_data.empty()) {
		PipelineCacheLog("Vulkan pipeline cache: driver rejected {} ({}); starting empty", path,
		                 vk::to_string(result));
		initial_data.clear();
		create.initialDataSize = 0;
		create.pInitialData    = nullptr;
		result = m_graphics.device.createPipelineCache(&create, nullptr, &m_driver_cache);
	}
	if (result != vk::Result::eSuccess) {
		PipelineCacheLog("Vulkan pipeline cache: disabled ({})", vk::to_string(result));
		m_driver_cache = nullptr;
		return;
	}
	if (!initial_data.empty()) {
		PipelineCacheLog("Vulkan pipeline cache: loaded {:.2f} MB from {}",
		                 static_cast<double>(initial_data.size()) / 1'000'000.0, path);
	} else {
		PipelineCacheLog("Vulkan pipeline cache: initialized empty");
	}
}

void PipelineCache::CheckpointDriverCache() {
	if (m_driver_cache == nullptr) {
		return;
	}
	m_driver_cache_dirty = true;
	if (const auto now = std::chrono::steady_clock::now(); now >= m_next_driver_cache_save) {
		m_driver_cache_dirty     = false;
		m_next_driver_cache_save = now + DriverCacheSaveInterval;
		// The cache object is internally synchronized, so pipelines may be created meanwhile.
		m_store.Post([this] { WriteDriverCache(); });
	}
}

void PipelineCache::Save() {
	m_store.Finish();
	if (m_driver_cache_dirty) {
		m_driver_cache_dirty = false;
		WriteDriverCache();
	}
}

void PipelineCache::WriteDriverCache() const {
	size_t               size = 0;
	vk::Result           result;
	std::vector<uint8_t> payload;
	for (uint32_t attempt = 0; attempt < 3; attempt++) {
		size   = 0;
		result = m_graphics.device.getPipelineCacheData(m_driver_cache, &size, nullptr);
		if (result != vk::Result::eSuccess || size == 0 ||
		    size > std::numeric_limits<uint32_t>::max()) {
			break;
		}
		payload.resize(size);
		result = m_graphics.device.getPipelineCacheData(m_driver_cache, &size, payload.data());
		if (result != vk::Result::eIncomplete) {
			break;
		}
	}
	if (result != vk::Result::eSuccess || size == 0 ||
	    size > std::numeric_limits<uint32_t>::max()) {
		PipelineCacheLog("Vulkan pipeline cache: save failed ({}, {:.2f} MB)",
		                 vk::to_string(result), static_cast<double>(size) / 1'000'000.0);
		return;
	}
	payload.resize(size);
	auto       prefix       = DriverCacheSignature(m_graphics.GetPhysicalDeviceProperties());
	const auto payload_hash = XXH3_64bits(payload.data(), payload.size());
	prefix.append(reinterpret_cast<const char*>(&payload_hash), sizeof(payload_hash));
	if (!Common::File::CreateDirectories(m_driver_cache_path.parent_path())) {
		PipelineCacheLog("Vulkan pipeline cache: failed to create cache directory");
		return;
	}
	auto temp_path = m_driver_cache_path;
	temp_path += ".tmp";
	Common::File file;
	uint32_t     prefix_written  = 0;
	uint32_t     payload_written = 0;
	if (file.Create(temp_path)) {
		file.Write(prefix.data(), static_cast<uint32_t>(prefix.size()), &prefix_written);
		file.Write(payload.data(), static_cast<uint32_t>(payload.size()), &payload_written);
	}
	const bool flushed = !file.IsInvalid() && file.Flush();
	file.Close();
	const bool written = prefix_written == prefix.size() && payload_written == payload.size() && flushed;
	std::error_code error;
	if (written) {
		std::filesystem::rename(temp_path, m_driver_cache_path, error);
	}
	if (!written || error) {
		PipelineCacheLog("Vulkan pipeline cache: failed to write {}",
		                 Common::PathToString(m_driver_cache_path));
		return;
	}
	PipelineCacheLog("Vulkan pipeline cache: saved {:.2f} MB to {}",
	                 static_cast<double>(payload.size()) / 1'000'000.0,
	                 Common::PathToString(m_driver_cache_path));
}

void PipelineCache::GetGraphicsPrograms(const CommandBuffer& command, DrawRenderState& state) {
	const auto& context           = command.GetRegisters();
	const auto& user_config       = command.GetUserConfig();
	const auto& sh                = context.GetShaderRegisters();
	const auto& vertex_regs       = command.GetShaders().GetVs();
	const auto& pixel_regs        = command.GetShaders().GetPs();
	auto&       vertex_info       = state.vertex_info;
	auto&       pixel_info        = state.ps_input_info;
	const bool  object_primitive_id = context.HasObjectPrimitiveIdOutput();
	const auto  write_mask          = context.GetRenderTargetMask() & sh.m_cbShaderMask;
	uint32_t    color_output_mask   = object_primitive_id ? 1u << 7u : 0;
	for (uint32_t index = 0; index < RENDER_COLOR_ATTACHMENTS_MAX; index++) {
		const auto slot = ShaderPixelExportTarget(sh.m_cbShaderMask, index);
		if (slot >= RENDER_COLOR_ATTACHMENTS_MAX) {
			break;
		}
		if (sh.target_output_mode[index] != 0 && render_target_mask_slot(write_mask, slot) != 0) {
			color_output_mask |= 1u << slot;
		}
	}
	const auto& db = sh.db_shader_control;
	// Without color outputs, a pixel shader still runs for its depth or coverage side effects.
	const bool pixel_active =
	    pixel_regs.ps_regs.data_addr != 0 &&
	    (color_output_mask != 0 || db.shader_kill_enable || db.shader_z_export_enable ||
	     db.shader_mask_export_enable || db.shader_dual_export_enable ||
	     db.shader_execute_on_noop || sh.AlphaToMask());
	state.ps_active = pixel_active;
	const bool tess_active = user_config.GetPrimType() == Prospero::PrimitiveType::kPatch;
	std::array<ShaderParams, 3> vertex_params;
	if (tess_active) {
		// Guest geometry shaders run as host mesh shaders, which cannot follow tessellation.
		if ((context.GetShaderStages() & 0x20u) != 0) {
			static std::atomic_bool warned = false;
			if (!warned.exchange(true, std::memory_order_relaxed)) {
				Log::WriteToConsoleAndLog(
				    "Warning: dropping tessellation draws with a geometry shader.\n");
			}
			return;
		}
		vertex_params = PrepareTessellationPrograms(vertex_regs, context, vertex_info);
		// Reflection decodes both programs; the key also covers the VGT fields in tess.
		const uint64_t layout_key[] = {vertex_params[0].hash, vertex_params[1].hash,
		                               uint64_t {sh.m_vgtLsHsConfig & 0xfff00u} << 32u |
		                                   sh.m_vgtTfParam};
		const auto [layout, inserted] = m_tess_layouts.try_emplace(
		    XXH3_64bits(layout_key, sizeof(layout_key)), vertex_info[0].tess);
		if (inserted) {
			ShaderRecompiler::AnalyzeTessellationPrograms(vertex_params[0].code,
			                                              vertex_params[1].code, layout->second);
			StoreLayout(layout->first, layout->second);
		}
		for (auto& stage: vertex_info) {
			stage.tess = layout->second;
		}
	} else {
		vertex_params[0] = PrepareProgram(vertex_regs, context, user_config, vertex_info[0]);
	}
	const bool mesh_active = vertex_info[0].logical_stage == ShaderType::Mesh;
	if (!tess_active && !mesh_active) {
		vertex_info[0].indirect_offsets = state.indirect_offsets;
		vertex_info[0].indirect_draw    = state.indirect_draw;
	}
	if (object_primitive_id) {
		// PA_CL_OBJPRIM_ID_CNTL = 2: VGT_OBJECT_ID plus the pipelined 32-bit primitive ID.
		EXIT_NOT_IMPLEMENTED(sh.m_paClObjprimIdCntl != 2u || !pixel_active ||
		                     (sh.m_vgtDrawPayloadCntl & 8u) == 0 ||
		                     (!mesh_active && user_config.GetPrimType() != Prospero::PrimitiveType::kTriList));
		const auto& target = context.GetRenderTarget(7);
		EXIT_NOT_IMPLEMENTED(Prospero::ResolveRenderTargetFormat(target.info.format,
		                                                       target.info.channel_type)
		                         .buffer_format != Prospero::BufferFormat::k32UInt);
	}
	if (mesh_active) {
		EXIT_NOT_IMPLEMENTED(!m_graphics.mesh_shader_enabled);
		auto& mesh              = vertex_info[0].mesh;
		mesh.output_primitive_id = object_primitive_id;
		mesh.host_subgroup_size = m_graphics.subgroup_size;
		const auto& limits      = m_graphics.mesh_shader_properties;
		const auto  logical_threads =
		    mesh.threads_num[0] * mesh.threads_num[1] * mesh.threads_num[2];
		const auto host_threads = ((logical_threads + mesh.wave_size - 1u) / mesh.wave_size) *
		                          std::min(mesh.host_subgroup_size, mesh.wave_size);
		if (host_threads > limits.maxMeshWorkGroupInvocations ||
		    host_threads > limits.maxMeshWorkGroupSize[0] ||
		    mesh.max_vertices > limits.maxMeshOutputVertices ||
		    mesh.max_primitives > limits.maxMeshOutputPrimitives ||
		    mesh.lds_size_dwords * sizeof(uint32_t) > limits.maxMeshSharedMemorySize) {
			static std::atomic_bool warned = false;
			if (!warned.exchange(true, std::memory_order_relaxed)) {
				Log::WriteToConsoleAndLog(fmt::format(
				    "Warning: dropping mesh draws the host does not support (shader 0x{:016x}).\n",
				    vertex_params[0].hash));
			}
			return;
		}
		// A task shader launches each record's groups and passes its draw parameters in a
		// payload beside the LDS, the allocation pair and the Layer array; without room for
		// it, the CPU reads the records.
		if (state.indirect_draw &&
		    (mesh.lds_size_dwords + 2u + mesh.max_vertices +
		     ShaderRecompiler::IR::PushData::MeshTaskPayloadDwordCount) * sizeof(uint32_t) <=
		        limits.maxMeshPayloadAndSharedMemorySize) {
			vertex_info[0].indirect_offsets = state.indirect_offsets;
			vertex_info[0].indirect_draw    = true;
		}
	}
	ShaderParams pixel_params;
	if (pixel_active) {
		std::array<Prospero::ColorComponentMapping, RENDER_COLOR_ATTACHMENTS_MAX>
		    target_export_mapping {};
		for (uint32_t slot = 0; slot < RENDER_COLOR_ATTACHMENTS_MAX; slot++) {
			const auto& rt = context.GetRenderTarget(slot);
			if ((color_output_mask & (1u << slot)) != 0 && rt.base.addr != 0) {
				target_export_mapping[slot] =
				    TextureGetRenderTargetFormat(m_graphics, rt.info.format, rt.info.channel_type,
				                                 rt.info.channel_order)
				        .export_mapping;
			}
		}
		pixel_params      = PrepareProgram(pixel_regs, sh, target_export_mapping, pixel_info);
		pixel_info.object_primitive_id = object_primitive_id;
		// The guest rejects a hidden pixel before the shader runs, so its storage writes never happen.
		// Vulkan runs a late-tested shader first. With discard, the early test is exact when nothing is written
		// to depth or stencil. Only for shaders known to write memory: the others give the same picture.
		static const bool early_side_effects = EnvU32("KYTY_EARLY_SIDE_EFFECTS", 1u, 0u, 1u) != 0u;
		if (early_side_effects && !pixel_info.ps_early_z && m_side_effect_pixels.contains(pixel_params.hash)) {
			const auto& z = context.GetDepthRenderTarget();
			const auto& dc = context.GetDepthControl();
			const auto& sm = context.GetStencilMask();
			const bool  depth_writes   = dc.z_enable && dc.z_write_enable && !z.depth_view.depth_write_disable;
			const bool  stencil_writes = dc.stencil_enable && !z.depth_view.stencil_write_disable &&
			                             (sm.stencil_writemask != 0 || (dc.backface_enable && sm.stencil_writemask_bf != 0));
			pixel_info.ps_early_z = (db.shader_z_behavior == 1 || db.shader_z_behavior == 3 || db.depth_before_shader) &&
			                        !db.shader_z_export_enable && !db.shader_mask_export_enable && !depth_writes &&
			                        !stencil_writes;
			static std::set<uint64_t> logged;
			if (logged.insert(pixel_params.hash).second) {
				PipelineCacheLog("Pixel shader {:016x} writes memory: z order {} depth first {} kill {} z export {} depth writes {} stencil writes {} -> early test {}",
				                 pixel_params.hash, db.shader_z_behavior, db.depth_before_shader, db.shader_kill_enable,
				                 db.shader_z_export_enable, depth_writes, stencil_writes, pixel_info.ps_early_z);
			}
		}
		for (uint32_t export_index = 0; export_index < 8u; export_index++) {
			const auto slot = ShaderPixelExportTarget(pixel_info.target_shader_mask, export_index);
			if (slot >= 8u || pixel_info.target_output_mode[export_index] == 0u) continue;
			const auto& rt = context.GetRenderTarget(slot);
			const auto target_mask = render_target_mask_slot(context.GetRenderTargetMask(), slot);
			if (rt.base.addr == 0 || target_mask == 0u) continue;
			if (rt.info.channel_type == Prospero::ChannelType::kUInt) {
				pixel_info.target_uint_mask |= 1u << export_index;
			} else if (rt.info.channel_type == Prospero::ChannelType::kSInt) {
				pixel_info.target_sint_mask |= 1u << export_index;
			}
			const auto format = Prospero::ResolveRenderTargetFormat(rt.info.format, rt.info.channel_type);
			if (format.buffer_format != Prospero::BufferFormat::k11_11_10UNorm) continue;
			const auto mapping = pixel_info.target_export_mapping[export_index];
			const auto shader_mask = render_target_mask_slot(pixel_info.target_shader_mask, slot);
			const bool blend = context.GetBlendControl(slot).enable && !rt.info.blend_bypass;
			if (blend || (mapping.ApplyMask(target_mask) & 7u) != 7u ||
			    (mapping.ApplyMask(shader_mask) & 7u) != 7u ||
			    pixel_info.target_output_mode[export_index] != 9u) {
				EXIT("unsupported packed UNorm render-target export: slot=%u export=%u mode=%u "
				     "target_mask=0x%x shader_mask=0x%x mapping=0x%02x blend=%u\n",
				     slot, export_index, pixel_info.target_output_mode[export_index], target_mask,
				     shader_mask, mapping.packed, static_cast<uint32_t>(blend));
			}
			pixel_info.target_packed_unorm_mask |= 1u << export_index;
			pixel_info.target_round_mode |= static_cast<uint8_t>(rt.info.round_mode) << export_index;
		}
		if (!mesh_active && !tess_active && Prospero::IsRectList(user_config.GetPrimType())) {
			pixel_info.parameter_mode = ShaderPixelParameterMode::Rectangle;
		} else if (context.GetModeControl().provoking_vtx_last) {
			pixel_info.parameter_mode = ShaderPixelParameterMode::LastVertex;
		} else {
			pixel_info.parameter_mode = ShaderPixelParameterMode::FirstVertex;
		}
		const auto& blend = context.GetBlendControl(0);
		pixel_info.dual_source_blending =
		    blend.enable && !context.GetRenderTarget(0).info.blend_bypass &&
		    (BlendFactorIsDualSource(blend.color_srcblend) ||
		     BlendFactorIsDualSource(blend.color_destblend) ||
		     (blend.separate_alpha_blend && (BlendFactorIsDualSource(blend.alpha_srcblend) ||
		                                     BlendFactorIsDualSource(blend.alpha_destblend))));
		if (pixel_info.dual_source_blending) {
			// MRT1 supplies the second blend source for target 0; blended targets are not integer.
			pixel_info.target_output_mode[1]    = pixel_info.target_output_mode[0];
			pixel_info.target_export_mapping[1] = pixel_info.target_export_mapping[0];
			pixel_info.target_uint_mask &= ~2u;
			pixel_info.target_sint_mask &= ~2u;
		} else if (blend.enable && !context.GetRenderTarget(0).info.blend_bypass &&
		           pixel_info.target_output_mode[0] != 0 && pixel_info.target_output_mode[0] != 7 &&
		           std::all_of(std::begin(pixel_info.target_output_mode) + 1,
		                       std::end(pixel_info.target_output_mode),
		                       [](uint8_t mode) { return mode == 0; })) {
			switch (ClassifyBlendMapping(blend, pixel_info.target_export_mapping[0])) {
				case BlendMappingSupport::SourceAlpha:
					pixel_info.alpha_blend_source = ShaderAlphaBlendSource::SourceAlpha;
					break;
				case BlendMappingSupport::SourceAlphaOne:
					pixel_info.alpha_blend_source = ShaderAlphaBlendSource::SourceAlphaOne;
					break;
				case BlendMappingSupport::SourceAlphaZero:
					pixel_info.alpha_blend_source = ShaderAlphaBlendSource::SourceAlphaZero;
					break;
				default: break;
			}
			if (pixel_info.alpha_blend_source != ShaderAlphaBlendSource::None) {
				pixel_info.dual_source_blending     = true;
				pixel_info.target_output_mode[1]    = pixel_info.target_output_mode[0];
				pixel_info.target_export_mapping[1] = {};
			}
		}
	}
	auto&       last_stage   = vertex_info[tess_active ? 2u : 0u];
	const auto& clip_control = context.GetClipControl();
	if (clip_control.clip_disable) {
		const auto& viewport = context.GetScreenViewport().viewports[0];
		const auto& limits   = m_graphics.GetPhysicalDeviceProperties().limits;
		auto&       clip     = last_stage.clip_space;
		clip.scale[0]        = viewport.xscale;
		clip.scale[1]        = viewport.yscale;
		clip.offset[0]       = viewport.xoffset;
		clip.offset[1]       = viewport.yoffset;
		clip.half_extent[0] =
		    static_cast<float>(std::min(limits.maxViewportDimensions[0], 16384u)) * 0.5f;
		clip.half_extent[1] =
		    static_cast<float>(std::min(limits.maxViewportDimensions[1], 16384u)) * 0.5f;
		clip.enabled = true;
	} else if (clip_control.user_clip_planes != 0) {
		// CLIP_DISABLE also disables user planes. How they combine with shader clip and cull
		// distances is unverified; draw push constants only reach VS/mesh and PS, and the
		// generated RECTLIST stages do not forward clip distances.
		EXIT_NOT_IMPLEMENTED((last_stage.pa_cl_vs_out_cntl & 0xffffu) != 0 || tess_active ||
		                     Prospero::IsRectList(user_config.GetPrimType()));
		last_stage.user_clip_planes = clip_control.user_clip_planes;
	}
	auto push_data = ShaderRecompiler::IR::PushData::GraphicsWindow(
	    mesh_active, object_primitive_id, last_stage.user_clip_planes);
	if (pixel_active) {
		const auto* pixel_program = GetProgram(pixel_params, pixel_info, push_data);
		if (pixel_program == nullptr) {
			// Debug-skipped pixel program (KYTY_SKIP_SHADERS): a null first vertex module makes
			// the caller drop the draw.
			vertex_info[0].stage = {};
			return;
		}
		const auto& pixel_module = *pixel_program;
		if (HasShaderBufferWrites(pixel_info.stage) || std::ranges::any_of(pixel_module.info.info.images, [](const auto& image) {
			    return image.written || image.atomic;
		    })) {
			m_side_effect_pixels.insert(pixel_params.hash);
		}
		for (const auto& output: pixel_module.info.info.outputs) {
			if (output.kind == ShaderRecompiler::IR::StageOutputKind::Mrt ||
			    output.kind == ShaderRecompiler::IR::StageOutputKind::ObjectPrimitiveId) {
				state.mrt_mask |= 1u << output.location;
			}
		}
		state.mrt_mask &= color_output_mask;
	}
	for (uint32_t i = 0; i < (tess_active ? 3u : 1u); i++) {
		if (GetProgram(vertex_params[i], vertex_info[i], push_data) == nullptr) {
			vertex_info[0].stage = {};
			return;
		}
	}
}

const ShaderModule* PipelineCache::GetComputeProgram(const HW::ComputeShaderInfo& regs,
                                                     ShaderComputeInputInfo&      input_info) {
	input_info.host_subgroup_size = m_graphics.SupportsComputeWave64() ? 64u : 32u;
	const auto        params      = PrepareProgram(regs, input_info);
	input_info.lds_storage = input_info.lds_size_dwords * 4u >
	    m_graphics.GetPhysicalDeviceProperties().limits.maxComputeSharedMemorySize;
	ShaderRecompiler::IR::PushData::Window push_data;
	const auto* module = GetProgram(params, input_info, push_data);
	// HW_ID2 reads are translated with the graphics compute queue's values.
	EXIT_NOT_IMPLEMENTED(module != nullptr && input_info.async_compute &&
	                     module->info.info.reads_queue_id);
	return module;
}

PipelineCache::Pipeline& PipelineCache::GetGraphicsPipeline(const CommandBuffer&   command,
                                                            const DrawRenderState& state,
                                                            const DrawTargets&     targets) {
	PromoteOptimized();
	const auto* colors        = targets.colors;
	const auto& depth         = targets.depth;
	const auto  vertex_info   = state.VertexStages();
	const auto& ps_input_info = state.ps_input_info;
	const auto& vs_input_info = vertex_info.front();
	KYTY_PROFILER_BLOCK("PipelineCache::CreatePipeline(Gfx)", profiler::colors::DeepOrangeA200);

	const bool ps_active    = state.ps_active;
	const bool tessellation = vertex_info.size() == 3;
	std::array<const ShaderModule*, 4> stages {};
	for (uint32_t i = 0; i < vertex_info.size(); i++) {
		stages[i] = vertex_info[i].stage.module;
	}
	if (ps_active) {
		stages[3] = ps_input_info.stage.module;
	}
	const bool mesh        = stages[0]->info.stage == ShaderType::Mesh;
	const auto color_count = targets.color_count;

	auto&             ctx = command.GetRegisters();

	const HW::ModeControl& mc = ctx.GetModeControl();

	GraphicsPipelineKey key {};
	for (uint32_t i = 0; i < stages.size(); i++) {
		if (stages[i] != nullptr) {
			key.stage_ids[i] = stages[i]->id;
		}
	}
	auto&    static_params      = key.static_params;
	auto&    rendering          = key.rendering;
	uint32_t attachment_samples = 0;
	for (uint32_t i = 0; i < color_count; i++) {
		const auto slot = colors[i].target_slot;
		EXIT_IF(slot >= RENDER_COLOR_ATTACHMENTS_MAX);
		rendering.color_count = std::max(rendering.color_count, slot + 1);
		EXIT_IF(!colors[i].image_id || colors[i].desc.view_info.format == vk::Format::eUndefined);
		static_params.color_mask[slot] = colors[i].export_mapping.ApplyMask(
		    render_target_mask_slot(ctx.GetRenderTargetMask(), colors[i].target_slot));
		if (colors[i].desc.info.guest_format == Prospero::BufferFormat::k11_11_10UNorm) {
			static_params.color_mask[slot] = 1u;
		}
		rendering.color_formats[slot] = colors[i].desc.view_info.format;
		if (attachment_samples == 0) {
			attachment_samples = colors[i].desc.info.samples;
		} else if (attachment_samples != colors[i].desc.info.samples) {
			EXIT("mixed color attachment sample counts are unsupported: %u and %u\n",
			     attachment_samples, colors[i].desc.info.samples);
		}
		const auto& rt                        = ctx.GetRenderTarget(colors[i].target_slot);
		const auto& bc                        = ctx.GetBlendControl(colors[i].target_slot);
		auto alpha_source = ShaderAlphaBlendSource::None;
		if (slot == 0 && ps_active) {
			alpha_source = ps_input_info.alpha_blend_source;
		}
		static_params.blend_enable[slot] = bc.enable && !rt.info.blend_bypass;
		if (static_params.blend_enable[slot] && alpha_source == ShaderAlphaBlendSource::None &&
		    ClassifyBlendMapping(bc, colors[i].export_mapping) != BlendMappingSupport::Direct) {
			static_params.blend_enable[slot] = false;
			static std::atomic_bool warned = false;
			if (!warned.exchange(true, std::memory_order_relaxed)) {
				Log::WriteToConsoleAndLog(fmt::format(
				    "Warning: blending disabled for unsupported color mapping "
				    "(slot={} mapping=0x{:02x} color={}/{} alpha={}/{} separate={}).\n",
				    slot, colors[i].export_mapping.packed, bc.color_srcblend, bc.color_destblend,
				    bc.alpha_srcblend, bc.alpha_destblend, bc.separate_alpha_blend ? 1 : 0));
			}
		}
		if (static_params.blend_enable[slot]) {
			auto blend = bc;
			switch (alpha_source) {
				case ShaderAlphaBlendSource::SourceAlpha:
					blend.color_srcblend  = RemapSourceAlphaFactor(blend.color_srcblend);
					blend.color_destblend = RemapSourceAlphaFactor(blend.color_destblend);
					blend.separate_alpha_blend = false;
					break;
				case ShaderAlphaBlendSource::SourceAlphaOne:
				case ShaderAlphaBlendSource::SourceAlphaZero:
					// The second source carries the mapped source factor; its alpha stays logical Sa.
					blend.color_srcblend = static_cast<uint8_t>(Prospero::BlendFactor::kSrc1Color);
					blend.color_destblend =
					    static_cast<uint8_t>(Prospero::BlendFactor::kOneMinusSrc1Alpha);
					blend.separate_alpha_blend = false;
					break;
				case ShaderAlphaBlendSource::None: break;
			}
			static_params.color_srcblend[slot]       = blend.color_srcblend;
			static_params.color_comb_fcn[slot]       = blend.color_comb_fcn;
			static_params.color_destblend[slot]      = blend.color_destblend;
			static_params.separate_alpha_blend[slot] = blend.separate_alpha_blend;
			if (blend.separate_alpha_blend) {
				static_params.alpha_srcblend[slot]  = blend.alpha_srcblend;
				static_params.alpha_comb_fcn[slot]  = blend.alpha_comb_fcn;
				static_params.alpha_destblend[slot] = blend.alpha_destblend;
			}
		}
	}
	const bool with_depth =
	    depth.desc.view_info.format != vk::Format::eUndefined && static_cast<bool>(depth.image_id);
	if (with_depth) {
		const auto aspects       = depth.desc.view_info.aspect;
		rendering.depth_format   = aspects & vk::ImageAspectFlagBits::eDepth
		                               ? depth.desc.view_info.format
		                               : vk::Format::eUndefined;
		rendering.stencil_format = aspects & vk::ImageAspectFlagBits::eStencil
		                               ? depth.desc.view_info.format
		                               : vk::Format::eUndefined;
		if (attachment_samples == 0) {
			attachment_samples = depth.desc.info.samples;
		} else if (attachment_samples != depth.desc.info.samples) {
			EXIT("mixed color/depth sample counts are unsupported: %u and %u\n", attachment_samples,
			     depth.desc.info.samples);
		}
	}
	if (color_count == 0 && !with_depth) {
		attachment_samples = render_sample_count(ctx.GetAaConfig().msaa_num_samples);
		EXIT_IF(!static_cast<bool>(
		    m_graphics.GetPhysicalDeviceProperties().limits.framebufferNoAttachmentsSampleCounts &
		    vulkan_sample_count(attachment_samples)));
	}
	EXIT_IF(attachment_samples == 0 ||
	        vulkan_sample_count(attachment_samples) == vk::SampleCountFlagBits {});

	const auto& clip_control               = ctx.GetClipControl();
	static_params.negative_one_to_one      = !clip_control.dx_clip_space;
	static_params.depth_clip_enable        = clip_control.IsZClipEnabled();
	static_params.topology                 = state.topology;
	static_params.primitive_restart_enable = state.primitive_restart_enable;
	static_params.samples                  = attachment_samples;
	static_params.sample_shading_enable =
	    ps_active && attachment_samples > 1 && ps_input_info.ps_sample_shading;
	static_params.alpha_to_coverage_enable = ps_active && ctx.GetShaderRegisters().AlphaToMask();
	const bool rect_list = Prospero::IsRectList(command.GetUserConfig().GetPrimType());
	static_params.provoking_vtx_last = mc.provoking_vtx_last;
	static_params.polygon_mode =
	    ResolvePolygonMode(mc, !rect_list && mc.cull_front, !rect_list && mc.cull_back);
	if (tessellation) {
		static_params.patch_control_points = vs_input_info.tess.input_control_points;
	} else if (!mesh && static_params.topology == vk::PrimitiveTopology::ePatchList) {
		// Rectangle lists expand through generated tessellation stages.
		static_params.patch_control_points = 3;
	}

	if (!mesh) {
		EXIT_IF(vs_input_info.buffers_num < 0 ||
		        vs_input_info.buffers_num > ShaderVertexInputInfo::RES_MAX ||
		        vs_input_info.resources_num < 0 ||
		        vs_input_info.resources_num > ShaderVertexInputInfo::RES_MAX);
		key.vertex_input.binding_count   = static_cast<uint8_t>(vs_input_info.buffers_num);
		key.vertex_input.attribute_count = static_cast<uint8_t>(vs_input_info.resources_num);
		for (int binding = 0; binding < vs_input_info.buffers_num; binding++) {
			const auto& buffer = vs_input_info.buffers[binding];
			key.vertex_input.bindings[binding] = {.stride   = buffer.stride,
			                                      .instance = buffer.fetch_index != 0};
		}
		for (int attribute = 0; attribute < vs_input_info.resources_num; attribute++) {
			const auto binding = vs_input_info.resources_dst[attribute].buffer_index;
			EXIT_IF(binding < 0 || binding >= vs_input_info.buffers_num);
			key.vertex_input.attributes[attribute] = {
			    .offset = static_cast<uint32_t>(vs_input_info.resources[attribute].Base48() -
			                                    vs_input_info.buffers[binding].addr),
			    .binding = static_cast<uint8_t>(binding),
			    .format  = vs_input_info.resources[attribute].RawFormat(),
			};
		}
	}

	auto [iter, inserted] = m_graphics_pipelines.try_emplace(key);
	auto& pipeline        = iter->second;
	if (!inserted) {
		if (pipeline.pipeline == nullptr) FinishGraphicsBuild(key, pipeline);
		return pipeline;
	}

	// A draw whose result is only geometry can be left out until its pipeline is built.
	const auto leave_out = [&] {
		if (m_graphics_builder == nullptr || !with_depth || static_params.patch_control_points != 0u) return false;
		const auto writes = [](const ShaderStageRuntime& stage) {
			return HasShaderBufferWrites(stage) || std::ranges::any_of(stage.module->info.info.images, [](const auto& image) {
				       return image.written || image.atomic;
			       });
		};
		if (std::ranges::any_of(vertex_info, [&](const auto& info) { return writes(info.stage); })) return false;
		return !ps_active || !writes(ps_input_info.stage);
	};
	if (leave_out()) {
		auto build = std::make_shared<GraphicsBuild>();
		build->key = key;
		build->spirv_bytes = 0;
		for (size_t i = 0; i < stages.size(); i++) {
			if (stages[i] == nullptr) continue;
			build->modules[i].emplace(ShaderModule {.id = stages[i]->id, .module = stages[i]->module, .info = stages[i]->info,
			                                        .rect_parameters = stages[i]->rect_parameters,
			                                        .mesh_task = stages[i]->mesh_task});
			build->spirv_bytes += Common::StallReport::ModuleSpirvBytes(stages[i]->id);
		}
		build->hash            = stages[0]->info.shader_hash;
		build->start           = std::chrono::steady_clock::now();
		m_graphics_builds[key] = build;
		++m_graphics_async;
		m_graphics_builder->Post([build, &graphics = m_graphics, driver_cache = m_driver_cache] {
			const auto start = std::chrono::steady_clock::now();
			std::array<const ShaderModule*, 4> copies {};
			for (size_t i = 0; i < copies.size(); i++) {
				if (build->modules[i]) copies[i] = &*build->modules[i];
			}
			CreatePipelineInternal(graphics, build->pipeline, build->key, copies, driver_cache, PipelineBuild::Full);
			build->build_ns =
			    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
			build->done.Set();
		});
		// GPU-thread time only: the wait for a driver-cache hit.
		Common::DebugCounters::ScopedTimer timer(Common::DebugCounters::Counter::PipelinesCreated,
		                                         Common::DebugCounters::Counter::PipelineCreateNs,
		                                         Common::DebugCounters::Peak::PipelineCreateNs);
		(void)build->done.WaitFor(m_graphics_wait);
		StorePipeline(key);
		FinishGraphicsBuild(key, pipeline);
		return pipeline;
	}

	if (graphics_debug_dump_enabled()) {
		ShaderDbgDumpInputInfo(vs_input_info);
		if (ps_active) {
			ShaderDbgDumpInputInfo(ps_input_info);
		}
	}

	{
		Common::DebugCounters::ScopedTimer timer(Common::DebugCounters::Counter::PipelinesCreated,
		                                         Common::DebugCounters::Counter::PipelineCreateNs,
		                                         Common::DebugCounters::Peak::PipelineCreateNs);
		Common::StallReport::GpuScope stall(
		    Common::StallReport::Activity::CreatingPipeline, "graphics", 0,
		    Common::StallReport::PickLargestModule(key.stage_ids.data(), key.stage_ids.size()));
		const auto start = std::chrono::steady_clock::now();
		CreatePipelineInternal(m_graphics, pipeline, key, stages, m_driver_cache,
		                       m_fast_build ? PipelineBuild::Fast : PipelineBuild::Full);
		if (pipeline.unoptimized) {
			// The worker gets copies: program module lists may grow while it builds.
			auto modules = std::make_shared<std::array<std::optional<ShaderModule>, 4>>();
			for (size_t i = 0; i < stages.size(); i++) {
				if (stages[i] == nullptr) continue;
				(*modules)[i].emplace(
				    ShaderModule {.id = stages[i]->id, .module = stages[i]->module, .info = stages[i]->info,
				                  .rect_parameters = stages[i]->rect_parameters, .mesh_task = stages[i]->mesh_task});
			}
			const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
			                    std::chrono::steady_clock::now() - start)
			                    .count();
			QueueOptimized(pipeline, ns, [this, key, modules](Pipeline& layouts) {
				std::array<const ShaderModule*, 4> copies {};
				for (size_t i = 0; i < copies.size(); i++) {
					if ((*modules)[i]) copies[i] = &*(*modules)[i];
				}
				CreatePipelineInternal(m_graphics, layouts, key, copies, m_driver_cache, PipelineBuild::Optimize);
			});
		}
	}
	StorePipeline(key);
	CheckpointDriverCache();

	return pipeline;
}

PipelineCache::Pipeline* PipelineCache::GetComputePipeline(const ShaderComputeInputInfo& input_info) {
	PromoteOptimized();
	const auto& module = *input_info.stage.module;
	if (const auto found = m_compute_pipelines.find(module.id); found != m_compute_pipelines.end()) {
		return &found->second;
	}
	KYTY_PROFILER_BLOCK("PipelineCache::CreatePipeline(Compute)", profiler::colors::RedA100);
	using Common::DebugCounters::Counter;

	auto build = m_compute_builds[module.id];
	if (build == nullptr) {
		if (graphics_debug_dump_enabled()) {
			ShaderDbgDumpInputInfo(input_info);
		}
		build = std::make_shared<ComputeBuild>();
		m_compute_builds[module.id] = build;
		build->module      = ShaderModule {.id = module.id, .module = module.module, .info = module.info};
		build->hash        = module.info.shader_hash;
		build->spirv_bytes = Common::StallReport::ModuleSpirvBytes(module.id);
		build->start       = std::chrono::steady_clock::now();
		// The same job runs on a worker or, without workers, here.
		auto job = [build, &graphics = m_graphics, driver_cache = m_driver_cache,
		            kind = m_fast_build ? PipelineBuild::Fast : PipelineBuild::Full] {
			const auto start = std::chrono::steady_clock::now();
			{
				Common::DebugCounters::ScopedTimer timer(Counter::AsyncPipelineBuildNs);
				CreatePipelineInternal(graphics, build->pipeline, build->module, driver_cache, kind);
			}
			build->build_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
			                      std::chrono::steady_clock::now() - start)
			                      .count();
			Common::DebugCounters::Add(Counter::AsyncPipelinesReady);
			build->done.Set();
		};
		// GPU-thread time only: the inline build, or the wait for the worker.
		Common::DebugCounters::ScopedTimer timer(Counter::PipelinesCreated, Counter::PipelineCreateNs,
		                                         Common::DebugCounters::Peak::PipelineCreateNs);
		Common::StallReport::GpuScope stall(Common::StallReport::Activity::CreatingPipeline, "compute", 0,
		                                    module.id);
		Common::DebugCounters::Add(Counter::AsyncPipelinesStarted);
		if (m_builder == nullptr) {
			job();
		} else {
			m_builder->Post(std::move(job));
			if (!build->done.WaitFor(m_build_wait)) {
				PipelineCacheLog("Async pipeline: CS {:016x} not ready after {} ms; its dispatches are skipped until it "
				                 "is ({} KB SPIR-V)",
				                 build->hash, m_build_wait.count(), (build->spirv_bytes + 1023u) / 1024u);
			}
		}
	}
	if (!build->done.IsSet()) {
		++build->skipped;
		Common::DebugCounters::Add(Counter::SkippedDispatches);
		return nullptr;
	}
	// Built: this dispatch is the first to use it.
	auto& pipeline = m_compute_pipelines.try_emplace(module.id, build->pipeline).first->second;
	if (build->skipped != 0u) {
		PipelineCacheLog("Async pipeline: CS {:016x} ready, built in {:.2f} s; {} dispatches were skipped, it runs "
		                 "again after {:.2f} s",
		                 build->hash, static_cast<double>(build->build_ns) / 1e9, build->skipped,
		                 std::chrono::duration<double>(std::chrono::steady_clock::now() - build->start).count());
	}
	QueueOptimized(pipeline, build->build_ns, [this, build](Pipeline& layouts) {
		CreatePipelineInternal(m_graphics, layouts, build->module, m_driver_cache, PipelineBuild::Optimize);
	});
	m_compute_builds.erase(module.id);
	CheckpointDriverCache();
	return &pipeline;
}
} // namespace Libs::Graphics
