#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINECACHE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINECACHE_H_

#include "common/abi.h"
#include "common/asyncJobs.h"
#include "common/assert.h"
#include "common/common.h"
#include "common/file.h"
#include "common/uniqueFunction.h"
#include "graphics/host_gpu/renderer/colorRenderTarget.h"
#include "graphics/host_gpu/renderer/depthRenderTarget.h"
#include "graphics/host_gpu/renderer/renderTarget.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/rectListShader.h"
#include "graphics/shader/shader.h"

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <atomic>
#include <filesystem>
#include <memory>
#include <mutex>
#include <queue>
#include <span>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Libs::Graphics {

struct GraphicContext;
struct ShaderParams;
class CommandBuffer;

namespace ShaderRecompiler {
struct CompileOptions;
struct ShaderSource;
struct TranslateResult;
} // namespace ShaderRecompiler

namespace ShaderRecompiler::IR {
class ImageHeapSource;
} // namespace ShaderRecompiler::IR

namespace ShaderRecompiler::Spirv {
struct Profile;
} // namespace ShaderRecompiler::Spirv

#pragma pack(push, 1)

struct PipelineStaticParameters {
	bool                       negative_one_to_one      = false;
	bool                       depth_clip_enable        = true;
	vk::PrimitiveTopology      topology                 = vk::PrimitiveTopology::ePointList;
	// 0 without tessellation, 3 for a rectangle list, else the input control points.
	uint32_t                   patch_control_points     = 0;
	bool                       primitive_restart_enable = false;
	uint32_t                   samples                  = 1;
	bool                       sample_shading_enable    = false;
	bool                       alpha_to_coverage_enable = false;
	uint32_t                   color_mask[RENDER_COLOR_ATTACHMENTS_MAX]           = {};
	bool                       provoking_vtx_last                                 = false;
	vk::PolygonMode            polygon_mode                                       = vk::PolygonMode::eFill;
	uint8_t                    color_srcblend[RENDER_COLOR_ATTACHMENTS_MAX]       = {};
	uint8_t                    color_comb_fcn[RENDER_COLOR_ATTACHMENTS_MAX]       = {};
	uint8_t                    color_destblend[RENDER_COLOR_ATTACHMENTS_MAX]      = {};
	uint8_t                    alpha_srcblend[RENDER_COLOR_ATTACHMENTS_MAX]       = {};
	uint8_t                    alpha_comb_fcn[RENDER_COLOR_ATTACHMENTS_MAX]       = {};
	uint8_t                    alpha_destblend[RENDER_COLOR_ATTACHMENTS_MAX]      = {};
	bool                       separate_alpha_blend[RENDER_COLOR_ATTACHMENTS_MAX] = {};
	bool                       blend_enable[RENDER_COLOR_ATTACHMENTS_MAX]         = {};
};

struct PipelineRenderingState {
	std::array<vk::Format, RENDER_COLOR_ATTACHMENTS_MAX> color_formats {};
	vk::Format                                           depth_format   = vk::Format::eUndefined;
	vk::Format                                           stencil_format = vk::Format::eUndefined;
	uint32_t                                             color_count    = 0;
};

struct PipelineVertexInputState {
	struct Binding {
		uint32_t stride   = 0;
		uint8_t  instance = 0;
	};
	struct Attribute {
		uint32_t offset  = 0;
		uint8_t  binding = 0;
		uint8_t  format  = 0; // Guest buffer format.
	};

	std::array<Binding, ShaderVertexInputInfo::RES_MAX>   bindings {};
	std::array<Attribute, ShaderVertexInputInfo::RES_MAX> attributes {};
	uint8_t                                               binding_count   = 0;
	uint8_t                                               attribute_count = 0;
};

// Everything a graphics pipeline is made of besides the stage modules its ids name. Aligned so
// that rendering.color_formats can be passed to Vulkan.
struct alignas(4) GraphicsPipelineKey {
	// VS, LS or mesh; HS; TES; PS. 0 marks an absent stage.
	std::array<uint64_t, 4>  stage_ids {};
	PipelineRenderingState   rendering;
	PipelineVertexInputState vertex_input;
	PipelineStaticParameters static_params;

	bool operator==(const GraphicsPipelineKey& other) const;
};

#pragma pack(pop)

// Keys are compared and hashed as bytes.
static_assert(std::has_unique_object_representations_v<GraphicsPipelineKey>);

// A compiled stage with what pipeline creation needs from it besides the key.
struct ShaderModule {
	uint64_t                                     id     = 0;
	vk::ShaderModule                             module = nullptr;
	ShaderRecompiler::IR::CompiledShaderInfo     info;
	ShaderRecompiler::IR::ResourceSpecialization specialization;
	std::vector<uint32_t>                        function_code;
	// Rectangle-list PS: the parameters it reads.
	std::vector<RectListParameter>               rect_parameters;
	// Indirect mesh draw: a task shader reads the records and launches the groups.
	bool                                         mesh_task = false;
	// Specialization.buffers[tail_first..] equals the program's for this
	// ResourceSnapshot::tail_generation.
	uint64_t                                     tail_generation = 0;
};

// A draw's depth target and its first color_count color targets.
struct DrawTargets {
	RenderDepthInfo depth;
	RenderColorInfo colors[RENDER_COLOR_ATTACHMENTS_MAX];
	uint32_t        color_count = 0;
};

// A draw's topology and shader stages (from PipelineCache::GetGraphicsPrograms).
struct DrawRenderState {
	// Color targets the pixel program writes.
	uint32_t                             mrt_mask = 0;
	vk::PrimitiveTopology                topology = vk::PrimitiveTopology::ePointList;
	bool                                 primitive_restart_enable = false;
	bool                                 ps_active                = false;
	std::array<ShaderVertexInputInfo, 3> vertex_info;
	ShaderPixelInputInfo                 ps_input_info;
	// Input: the user-data slots a GPU-read indirect draw patches.
	ShaderIndirectOffsets                indirect_offsets;
	bool                                 indirect_draw = false;

	[[nodiscard]] std::span<const ShaderVertexInputInfo> VertexStages() const {
		return {vertex_info.data(), vertex_info[1].stage ? 3u : 1u};
	}
};

// Writes the shader store on its own thread, running jobs in the order they were posted.
class ShaderStoreWriter {
public:
	ShaderStoreWriter();
	// Keeps the first `kept` bytes of the store at `path`, or starts it over with `header`.
	void Open(const std::filesystem::path& path, std::span<const uint8_t> header, uint64_t kept);
	// Whether the store is open.
	explicit operator bool() const { return !m_file.IsInvalid(); }
	// Compresses `record` and appends it on the store thread, in call order.
	void Append(std::vector<uint8_t>&& record);
	void Post(Common::UniqueFunction<void>&& job);
	// Runs the queued jobs and stops the thread; jobs posted later never run. Safe to call again.
	void Finish() { m_thread = {}; }

private:
	friend struct PipelineCacheTestAccess;

	Common::File                             m_file;
	std::mutex                               m_mutex;
	std::condition_variable_any              m_ready;
	std::queue<Common::UniqueFunction<void>> m_jobs;
	// Declared last, so it drains the queue and joins before the rest is destroyed.
	std::jthread m_thread;
};

// Full: built optimized. Fast: taken from the driver cache, else built unoptimized
// (Pipeline::unoptimized). Optimize: the optimized build of a Fast one, whose layouts it is given.
enum class PipelineBuild { Full, Fast, Optimize };

// The owning renderer serializes access, including saves while the GPU is running.
class PipelineCache {
public:
	// Without a shader store path nothing is kept across runs.
	PipelineCache(GraphicContext& graphics, ShaderRecompiler::IR::ImageHeapSource* image_heap,
	              const std::filesystem::path& shader_store = {});
	~PipelineCache();
	KYTY_CLASS_NO_COPY(PipelineCache);
	// Finishes the queued writes and stops the store thread, then writes the driver cache if it
	// changed.
	void Save();

	struct Pipeline {
		vk::PipelineLayout      pipeline_layout       = nullptr;
		vk::Pipeline            pipeline              = nullptr;
		vk::DescriptorSetLayout descriptor_set_layout = nullptr;
		// The push constant range's stages, which every update names.
		vk::ShaderStageFlags    push_stages;
		bool                    uses_push_descriptors = false;
		bool                    uses_image_heap       = false;
		// Built without optimization; its optimized build replaces `pipeline` when done.
		bool                    unoptimized           = false;
	};

	// Reads the shaders and registers bound in `command` into the state's shader stages.
	void GetGraphicsPrograms(const CommandBuffer& command, DrawRenderState& state);
	// Null skips the dispatch.
	const ShaderModule* GetComputeProgram(const HW::ComputeShaderInfo& regs,
	                                      ShaderComputeInputInfo&      input_info);

	// `pipeline` is null while a worker builds it: the caller skips the draw.
	Pipeline& GetGraphicsPipeline(const CommandBuffer& command, const DrawRenderState& state,
	                              const DrawTargets& targets);
	// Null while the pipeline is still being built on a worker (KYTY_ASYNC_PIPELINES): the caller
	// skips the dispatch.
	Pipeline* GetComputePipeline(const ShaderComputeInputInfo& input_info);

private:
	friend struct PipelineCacheTestAccess;

	struct Program {
		std::unique_ptr<ShaderRecompiler::ShaderSource> call_source;
		ShaderRecompiler::IR::ResourcePlan           resource_plan;
		ShaderRecompiler::IR::ResourceSnapshot       resources;
		ShaderRecompiler::IR::ResourceSpecialization specialization;
		std::vector<ShaderModule>                    modules;
		// Observed by cache tests, including translations that reuse a module.
		uint64_t                                     translations = 0;
		bool                                         skip_dispatch = false;
		// Set once a dispatch was skipped because the program no longer specialized.
		bool                                         respecialization_reported = false;
		// Per buffer, 1 when no access of the translated program indexes it (no idxen), so
		// its stride never reaches the SPIR-V. Empty until the program is translated in this run.
		std::vector<uint8_t>                         stride_free;

		[[nodiscard]] std::span<const uint32_t> FunctionCode() const;
		// True only when the selected callee variant needs a resource plan translated.
		bool RefreshCallSource(const ShaderRecompiler::IR::SrtRuntime& runtime);
		// Returns the module matching the current resources, or null. `specialized` is false
		// when the resources no longer specialize at all (the guest rewrote a descriptor table).
		template <bool HasCalls>
		ShaderModule* FindModule(const ShaderRecompiler::IR::SrtRuntime& runtime,
		                         ShaderRecompiler::IR::PushData::Window  push_data,
		                         bool&                                   specialized);
		// The relaxed second pass of FindModule on the current specialization (null buffers,
		// stride-free buffers). No materialization.
		template <bool HasCalls>
		ShaderModule* FindRelaxed(ShaderRecompiler::IR::PushData::Window push_data);
		[[nodiscard]] bool SameSpecialization(ShaderModule& candidate) const;
		void          ComputeStrideFree(const ShaderRecompiler::IR::Program& translated);
	};

	struct ProgramKey {
		ShaderType            stage           = ShaderType::Unknown;
		uint64_t              hash            = 0;
		uint32_t              user_data_count = 0;
		std::vector<uint32_t> static_state;

		bool operator==(const ProgramKey&) const = default;
	};

	// Variants of one source share a bucket; ProgramKey equality compares the state.
	struct ProgramKeyHash {
		std::size_t operator()(const ProgramKey& key) const { return key.hash; }
	};

	struct GraphicsPipelineKeyHash {
		std::size_t operator()(const GraphicsPipelineKey& key) const;
	};

	using ModuleMap = std::unordered_map<uint64_t, const ShaderModule*>;

	// A compute pipeline being built. The worker reads only `module` (a copy of the handle and the
	// info, since Program::modules can move) and writes `pipeline`, then sets `done`.
	struct ComputeBuild {
		ShaderModule       module;
		uint64_t           hash        = 0;
		uint64_t           spirv_bytes = 0;
		Pipeline           pipeline;
		int64_t            build_ns = 0;
		Common::Completion done;
		// GPU thread only.
		uint32_t                              skipped = 0;
		std::chrono::steady_clock::time_point start;
	};

	GraphicContext&                        m_graphics;
	ShaderRecompiler::IR::ImageHeapSource* m_image_heap;
	std::unordered_map<ProgramKey, Program, ProgramKeyHash> m_program_cache;
	// Modules compiled per stage.
	std::array<uint32_t, static_cast<size_t>(ShaderType::TessellationEvaluation) + 1> m_compiled {};
	ProgramKey                             m_lookup_key;
	std::unordered_set<uint64_t>           m_side_effect_pixels; // Pixel shaders that write memory.
	vk::PipelineCache             m_driver_cache = nullptr;
	std::filesystem::path         m_driver_cache_path;
	std::chrono::steady_clock::time_point m_next_driver_cache_save;
	bool                          m_driver_cache_dirty = false;
	std::unordered_map<GraphicsPipelineKey, Pipeline, GraphicsPipelineKeyHash> m_graphics_pipelines;
	std::unordered_map<uint64_t, Pipeline>                                     m_compute_pipelines;
	// Compute pipelines still building, or built and not yet dispatched (then moved to
	// m_compute_pipelines).
	std::unordered_map<uint64_t, std::shared_ptr<ComputeBuild>>               m_compute_builds;
	// KYTY_ASYNC_GRAPHICS: pipelines of draws with a depth attachment and without shader writes
	// build on workers. The worker reads only `modules` and `key` and writes `pipeline`, then sets `done`.
	struct GraphicsBuild {
		GraphicsPipelineKey                        key;
		std::array<std::optional<ShaderModule>, 4> modules;
		uint64_t                                   hash        = 0;
		uint64_t                                   spirv_bytes = 0;
		Pipeline                                   pipeline;
		int64_t                                    build_ns = 0;
		Common::Completion                         done;
		// GPU thread only.
		uint32_t                              skipped = 0;
		std::chrono::steady_clock::time_point start;
	};
	std::unordered_map<GraphicsPipelineKey, std::shared_ptr<GraphicsBuild>, GraphicsPipelineKeyHash> m_graphics_builds;
	std::unique_ptr<Common::AsyncJobs> m_graphics_builder;
	std::chrono::milliseconds          m_graphics_wait {30};
	uint32_t                           m_graphics_async   = 0;
	uint64_t                           m_graphics_skipped = 0;
	// Puts the result of a done build in, or counts a skipped draw.
	void FinishGraphicsBuild(const GraphicsPipelineKey& key, Pipeline& pipeline);
	// Null when builds run on the GPU thread (KYTY_ASYNC_PIPELINES=0).
	std::unique_ptr<Common::AsyncJobs>                                         m_builder;
	std::chrono::milliseconds                                                  m_build_wait {50};
	// KYTY_PIPELINE_FAST_BUILD=1 (off by default: the NVIDIA driver builds both the same way): a pipeline no cache holds is built unoptimized first and
	// optimized on a worker. After `stopping` a build destroys its own pipeline.
	struct OptimizedBuilds {
		std::mutex                                      mutex;
		bool                                            stopping = false;
		std::vector<std::pair<Pipeline*, vk::Pipeline>> finished;
		std::atomic_uint32_t                            ready {0};
		std::atomic_uint64_t                            build_ns {0};
	};
	bool                               m_fast_build = false;
	std::shared_ptr<OptimizedBuilds>   m_optimized;
	std::unique_ptr<Common::AsyncJobs> m_optimizer;
	// Optimized builds queued and not promoted yet, and the totals for the log.
	uint32_t                           m_optimizing = 0;
	uint32_t                           m_fast_built = 0;
	uint32_t                           m_promoted   = 0;
	uint64_t                           m_fast_ns    = 0;
	// Unoptimized handles replaced; recorded commands may still use them until the cache dies.
	std::vector<vk::Pipeline>          m_replaced_pipelines;
	void PromoteOptimized();
	// An unoptimized `pipeline`: `build` makes its optimized build on a worker, into a copy that
	// has its layouts.
	void QueueOptimized(Pipeline& pipeline, int64_t fast_ns, std::function<void(Pipeline&)> build);
	std::unordered_map<uint64_t, ShaderTessellationInputInfo>                  m_tess_layouts;
	// Records everything first created if a shader store is open, and writes the driver cache.
	ShaderStoreWriter m_store;

	template <typename InputInfo>
	const ShaderModule* GetProgram(const ShaderParams& params, InputInfo& input_info,
	                               ShaderRecompiler::IR::PushData::Window& push_data);
	static const ShaderModule* SkipRespecialization(Program& program, uint64_t hash,
	                                                ShaderType stage);
	ShaderModule& CompileModule(Program& program, const ProgramKey& key,
	                            ShaderRecompiler::CompileOptions       options,
	                            ShaderRecompiler::TranslateResult      translated,
	                            ShaderRecompiler::IR::PushData::Window push_data);
	void InitializeDriverCache();
	// Stops the builders and reports the builds that were not finished or never dispatched.
	void StopComputeBuilds();
	// Marks the driver cache changed and, once per interval, has the store thread write it.
	void CheckpointDriverCache();
	void WriteDriverCache() const;

	// pipelineSerialization.cpp
	void WarmUp(const std::filesystem::path& path);
	bool LoadRecord(std::span<const uint8_t>& records);
	void StoreModule(const ProgramKey& key, const Program& program, const ShaderModule& module,
	                 const std::vector<uint32_t>& spirv);
	void StorePipeline(const GraphicsPipelineKey& key);
	void StoreLayout(uint64_t key, const ShaderTessellationInputInfo& layout);
	// Every module by id, with id 0 naming an absent stage.
	[[nodiscard]] ModuleMap MapModules() const;
	// False when a stage id of the key is not in `modules`.
	bool CreateGraphicsPipeline(Pipeline& pipeline, const GraphicsPipelineKey& key,
	                            const ModuleMap& modules);
};

// Names the caches of a title that has no id (a dump without sce_sys/param.json). Without a
// call such a title has no caches, which is what the unit tests rely on. Its caches then share
// one name, like its sandbox directories: the driver cache keys entries by content and the
// shader store is rebuilt when its header differs.
void SetUntitledPipelineCacheName(std::string name);
// The shader store of the running title; empty unless --shader-cache is on in a Release build
// without debug dumps, which change the SPIR-V.
std::filesystem::path ShaderStorePath();
// Host capabilities that change the emitted SPIR-V.
ShaderRecompiler::Spirv::Profile SpirvProfile(const GraphicContext& graphics);

// Stages are indexed like GraphicsPipelineKey::stage_ids.
void CreatePipelineInternal(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                            const GraphicsPipelineKey&                 key,
                            const std::array<const ShaderModule*, 4>& stages,
                            vk::PipelineCache                          driver_cache,
                            PipelineBuild                              build = PipelineBuild::Full);
void CreatePipelineInternal(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                            const ShaderModule& module, vk::PipelineCache driver_cache,
                            PipelineBuild build = PipelineBuild::Full);

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINECACHE_H_
