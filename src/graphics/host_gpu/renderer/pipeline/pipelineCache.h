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
#include "graphics/guest_gpu/pm4ComputeScanner.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/rectListShader.h"
#include "graphics/shader/shader.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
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

// The driver's caches. Drivers may leave the disable-optimization flag out of their cache key (the
// NVIDIA driver does), so in one cache an optimized build would be given the unoptimized pipeline.
// Neither is externally synchronized, so any thread may create pipelines with them without a lock.
struct DriverCaches {
	vk::PipelineCache optimized = nullptr;
	vk::PipelineCache fast      = nullptr; // Unoptimized pipelines; null without fast builds.
};

// Full: built optimized. Fast: taken from a driver cache, else built unoptimized
// (Pipeline::unoptimized).
// Optimize: rebuild a Fast pipeline with its existing layouts.
// LayoutOnly: create compute layouts without compiling. Speculative: compile using those layouts,
// reporting failure so the real dispatch can fall back.
// Cached: created only if that needs no compile, else left null, with its layouts.
enum class PipelineBuild { Full, Fast, Optimize, LayoutOnly, Speculative, Cached };

// The owning renderer serializes access, including saves while the GPU is running.
// The input info the render path builds for a direct dispatch of the compute registers cs with
// these group counts (or thread counts, if mode asks for them).
ShaderComputeInputInfo MakeDirectComputeInputInfo(const HW::CsStageRegisters& cs,
                                                  std::array<uint32_t, 3> groups, uint32_t mode,
                                                  bool async_compute);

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
	// Builds the module and queues its compute pipeline before the dispatch runs. It uses the state
	// the command processor will have at that point; speculative failures never mark the program
	// as skipped. Null when the stream state is incomplete or the module cannot be built.
	const ShaderModule* PrecompileComputeProgram(const ScannedDispatch& dispatch, bool async_compute);
	// Async compute (fast builds, unless KYTY_ASYNC_COMPUTE=0): false while the pipeline of
	// `module` is built in the background, which this starts; the dispatch is skipped meanwhile,
	// as a draw is while its graphics pipeline builds. True when GetComputePipeline can go on.
	bool ComputePipelineReady(const ShaderModule& module);
	[[nodiscard]] bool AsyncCompute() const { return m_async_compute; }
	const ShaderModule* GetComputeProgram(const HW::ComputeShaderInfo& regs,
	                                      ShaderComputeInputInfo&      input_info);

	// Without `required`, a pipeline still building is returned empty and its draw is skipped,
	// unless KYTY_ASYNC_GRAPHICS=0.
	Pipeline& GetGraphicsPipeline(const CommandBuffer& command, const DrawRenderState& state,
	                              const DrawTargets&        targets,
	                              PipelineStaticParameters* live_static_params = nullptr,
	                              uint32_t*                 live_color_count   = nullptr,
	                              bool required = false);
	Pipeline& GetComputePipeline(const ShaderComputeInputInfo& input_info);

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
		bool                                         sharing_reported          = false;

		[[nodiscard]] std::span<const uint32_t> FunctionCode() const;
		// Gives unbound buffers the layouts of the latest modules of the same code that have one,
		// before a module is compiled: O(modules * resources).
		void KeepBufferLayouts();
		// True only when the selected callee variant needs a resource plan translated.
		bool RefreshCallSource(const ShaderRecompiler::IR::SrtRuntime& runtime);
		// Returns the module matching the current resources exactly, else one that covers them
		// (SpecializationCovers), else null: O(modules * resources). `specialized` is false
		// when the resources no longer specialize at all (the guest rewrote a descriptor table).
		template <bool HasCalls>
		ShaderModule* FindModule(const ShaderRecompiler::IR::SrtRuntime& runtime,
		                         ShaderRecompiler::IR::PushData::Window  push_data,
		                         bool&                                   specialized);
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
	struct AsyncGraphicsBuild {
		std::mutex mutex;
		std::condition_variable ready;
		bool claimed = false; // By the worker, or by a draw that needs it.
		bool done = false;
		Pipeline pipeline;
		std::shared_ptr<std::array<std::optional<ShaderModule>, 4>> modules;
	};

	using ModuleMap = std::unordered_map<uint64_t, const ShaderModule*>;

	GraphicContext&                        m_graphics;
	ShaderRecompiler::IR::ImageHeapSource* m_image_heap;
	std::unordered_map<ProgramKey, Program, ProgramKeyHash> m_program_cache;
	// Modules compiled per stage.
	std::array<uint32_t, static_cast<size_t>(ShaderType::TessellationEvaluation) + 1> m_compiled {};
	ProgramKey                             m_lookup_key;
	DriverCaches                  m_driver_caches;
	// The size the driver gave for what each file holds; 0: unknown. Used where the caches are
	// loaded and written, which never overlap.
	size_t                        m_saved_optimized_size = 0;
	size_t                        m_saved_fast_size      = 0;
	// What the driver cache files hold together, for DriverCacheSaveInterval. Any thread.
	std::atomic<uint64_t>         m_driver_cache_bytes {0};
	std::filesystem::path         m_driver_cache_path;
	std::filesystem::path         m_fast_driver_cache_path;
	std::chrono::steady_clock::time_point m_next_driver_cache_save;
	bool                          m_driver_cache_dirty = false;
	std::unordered_map<GraphicsPipelineKey, Pipeline, GraphicsPipelineKeyHash> m_graphics_pipelines;
	std::unordered_map<GraphicsPipelineKey, std::shared_ptr<AsyncGraphicsBuild>, GraphicsPipelineKeyHash>
	    m_async_graphics_builds;
	std::unordered_map<uint64_t, Pipeline>                                     m_compute_pipelines;
	std::unordered_map<uint64_t, ShaderTessellationInputInfo>                  m_tess_layouts;
	// KYTY_PIPELINE_FAST_BUILD=0 turns it off: a pipeline no cache holds is built unoptimized
	// first and optimized on a worker.
	bool                                           m_fast_build = true;
	bool                                           m_async_compute = false;
	// KYTY_ASYNC_GRAPHICS=0: a draw waits for its modules and pipeline instead of being skipped.
	// It builds a pipeline that the recipe rebuild is already building a second time.
	bool                                           m_async_graphics = true;
	// Set while PrecompileComputeProgram builds: failures leave no trace in m_program_cache.
	bool                                           m_speculative = false;
	// Optimized builds finished, for PromoteOptimized; after `stopping` a build destroys its own.
	struct OptimizedBuilds {
		std::mutex                                     mutex;
		bool                                           stopping = false;
		std::vector<std::pair<Pipeline*, vk::Pipeline>> finished;
	};
	struct PendingOptimization {
		Pipeline*                      target = nullptr;
		Pipeline                       layouts;
		std::function<void(Pipeline&)> build;
	};
	struct SpeculativeComputeBuild {
		std::mutex              mutex;
		std::condition_variable ready;
		bool                    claimed = false; // By the worker, or by a dispatch that needs it.
		bool                    done = false;
		bool                    success = false;
		bool                    unoptimized = false;
		vk::Pipeline            pipeline = nullptr;
	};
	// Background optimizer workers: all but two hardware threads (the render and guest threads
	// keep theirs), 2 to 12; KYTY_PIPELINE_OPT_THREADS overrides.
	uint32_t                                       m_optimizer_threads = 2;
	static constexpr auto                          OptimizerIdleDelay = std::chrono::milliseconds(500);
	std::shared_ptr<OptimizedBuilds>               m_optimized;
	std::unique_ptr<Common::AsyncJobs<bool>>       m_optimizer;
	std::deque<PendingOptimization>                m_pending_optimizations;
	std::unordered_map<uint64_t, std::shared_ptr<SpeculativeComputeBuild>>
	                                               m_speculative_compute_builds;
	std::chrono::steady_clock::time_point          m_last_cold_build {};
	// Optimized builds queued (waiting or in-flight) and not promoted yet.
	uint32_t                                       m_optimizing           = 0;
	uint32_t                                       m_optimizing_in_flight = 0;
	// Unoptimized handles replaced; recorded commands may still use them until the cache dies.
	std::vector<vk::Pipeline>                      m_replaced_pipelines;
	// Records everything first created if a shader store is open, and writes the driver cache.
	ShaderStoreWriter m_store;
	// Each module's inputs, which outlive the store's recompiler build: a stale store is rebuilt
	// from them, in the background with fast builds (pipelineSerialization.cpp).
	ShaderStoreWriter m_recipes;

	template <typename InputInfo>
	const ShaderModule* GetProgram(const ShaderParams& params, InputInfo& input_info,
	                               ShaderRecompiler::IR::PushData::Window& push_data);
	static const ShaderModule* SkipRespecialization(Program& program, uint64_t hash,
	                                                ShaderType stage);
	ShaderModule& CompileModule(Program& program, const ProgramKey& key,
	                            ShaderRecompiler::CompileOptions       options,
	                            ShaderRecompiler::TranslateResult      translated,
	                            ShaderRecompiler::IR::PushData::Window push_data,
	                            std::span<const uint32_t>              code);
	struct BuiltModule {
		ShaderModule          module;
		std::vector<uint32_t> spirv;
	};
	// Compiles a translated program into a module without touching the cache, so start-up can
	// rebuild modules on several threads.
	static BuiltModule BuildModule(const GraphicContext& graphics, const ProgramKey& key,
	                               ShaderRecompiler::CompileOptions                    options,
	                               ShaderRecompiler::TranslateResult                   translated,
	                               const ShaderRecompiler::IR::ResourceSpecialization& specialization,
	                               std::span<const uint32_t>                           function_code,
	                               ShaderRecompiler::IR::PushData::Window              push_data);
	// Puts finished optimized builds in place of their unoptimized pipelines.
	[[nodiscard]] PipelineBuild FirstBuild() const;
	void PromoteOptimized();
	void PromoteGraphicsBuilds();
	// An unoptimized `pipeline`: `build` makes its optimized build on a worker, into a copy that
	// has its layouts.
	void QueueOptimized(Pipeline& pipeline, std::function<void(Pipeline&)> build);
	void InitializeDriverCache();
	// The least time between two saves during a run.
	[[nodiscard]] std::chrono::steady_clock::duration DriverCacheSaveInterval() const;
	vk::PipelineCache LoadDriverCache(const std::filesystem::path& path, size_t& saved_size) const;
	// Marks the driver cache changed and, once per interval, has the store thread write it.
	void CheckpointDriverCache();
	// Writes the driver caches that changed size since they were loaded or written.
	void WriteDriverCaches();
	void WriteDriverCache(vk::PipelineCache cache, const std::filesystem::path& path,
	                      size_t& saved_size) const;

	// pipelineSerialization.cpp
	void WarmUp(const std::filesystem::path& path);
	// Loads the records up to the first bad one, and returns the size of those loaded.
	size_t LoadRecords(std::span<const uint8_t> records);
	struct StoreRecord;
	// Any thread.
	[[nodiscard]] StoreRecord DecodeRecord(std::span<const uint8_t> frame) const;
	void                      AddRecord(StoreRecord record);
	void StoreModule(const ProgramKey& key, const Program& program, const ShaderModule& module,
	                 const std::vector<uint32_t>& spirv);
	// Also into the recipes, unless they come from there.
	void StorePipeline(const GraphicsPipelineKey& key, bool recipe = true);
	void StoreLayout(uint64_t key, const ShaderTessellationInputInfo& layout, bool recipe = true);
	void StoreRecipe(const ProgramKey& key, const Program& program, const ShaderModule& module,
	                 const ShaderRecompiler::CompileOptions& options, std::span<const uint32_t> code,
	                 ShaderRecompiler::IR::PushData::Window push_data);
	// Opens the recipes next to the store at `path`, keeping their complete records. Returns the
	// records if `load`, or none when they are of another format.
	std::vector<std::vector<uint8_t>> OpenRecipes(const std::filesystem::path& path, bool load);
	// Compiles every module the recipes describe into the program cache and the store, and loads
	// their pipeline keys and tessellation layouts.
	void RebuildFromRecipes(std::span<const std::vector<uint8_t>> recipes);
	struct Recipe;
	struct RecipeBuilt;
	// A stored compute module without a pipeline, and its program's key in m_program_cache.
	struct StoredCompute {
		const ProgramKey*   key    = nullptr;
		const ShaderModule* module = nullptr;
	};
	struct RecipeWarmup;
	// Decodes module recipes (one per module id, in first-use order) and tessellation layouts.
	// Graphics pipeline keys go into `graphics_keys` when given, else into m_graphics_pipelines.
	std::vector<Recipe> ParseRecipes(std::span<const std::vector<uint8_t>> records,
	                                 uint64_t trace_hash, size_t& skipped,
	                                 std::vector<GraphicsPipelineKey>* graphics_keys);
	// Thread safe; empty when the recipe no longer translates or specializes.
	static std::optional<RecipeBuilt> BuildRecipe(const GraphicContext& graphics,
	                                              const Recipe& recipe, uint64_t trace_hash);
	// Puts a built module into the program cache and the store. False, keeping nothing, when the
	// program already has a module of that id; the caller then owns its handle.
	bool AdoptRecipeModule(const ProgramKey& key, RecipeBuilt built);
	// A compute pipeline built with `module`, unless the cache has one.
	void AdoptRecipeCompute(uint64_t id, Pipeline pipeline, const ShaderModule& module);
	void DestroyLayouts(const Pipeline& pipeline);
	// Rebuilds `recipes`, the compute pipelines of the `compute` modules, which the store had,
	// and `graphics` pipelines as their stages are built (from `recipes` or `loaded`), on
	// background threads while the title runs. m_recipe_warmup is null otherwise.
	void StartRecipeWarmup(std::vector<Recipe> recipes, std::vector<GraphicsPipelineKey> graphics,
	                       std::span<const StoredCompute> compute, const ModuleMap& loaded,
	                       size_t skipped);
	// Takes the finished background modules (of `only`, if given) and pipelines. Only where no
	// module pointer into those programs is in use: adopting may grow a program's module list.
	// Ends the rebuild once everything is taken.
	void AdoptRecipeWarmup(const ProgramKey* only = nullptr);
	// Before a lookup of `key`: builds its recipes not started yet, waits for those building, and
	// takes them. A speculative lookup, and a graphics one unless KYTY_ASYNC_GRAPHICS=0, only
	// takes finished ones; false when some are not.
	bool AwaitRecipes(const ProgramKey& key);
	// For tests: waits until the background rebuild's workers end, without adopting anything.
	// False on timeout.
	bool WaitForRecipeWorkers(std::chrono::milliseconds timeout) const;
	// Whether the rebuild builds the compute pipeline of module `module_id`, which has none in
	// m_compute_pipelines. None: the caller has to. Pending: the first request moves it ahead of
	// the other pipelines, if it has not started. Done: TakeRecipeCompute has it. Never waits.
	enum class RecipeCompute : uint8_t { None, Pending, Done };
	RecipeCompute RequestRecipeCompute(uint64_t module_id);
	// Takes that pipeline from the rebuild, waiting if a worker is building it. Empty when the
	// rebuild has none or has not started it, which leaves it to the caller.
	Pipeline TakeRecipeCompute(uint64_t module_id);
	// True when the rebuild delivers graphics pipeline `key` by itself; otherwise the caller
	// builds it, and the rebuild leaves it.
	bool ClaimRecipeGraphics(const GraphicsPipelineKey& key);
	// Where the background rebuild is with the recipe of module `module_id`, for logs.
	const char* RecipeState(uint64_t module_id) const;
	// Moves the modules of `key` to the front of the background rebuild, and then their compute
	// pipelines, even if the modules are taken. Never waits; true when no module is left to build.
	bool QueueRecipes(const ProgramKey& key);
	// Builds the pipeline of `module` on the optimizer pool, with the layouts `pipeline` has.
	void StartComputeBuild(const Pipeline& pipeline, const ShaderModule& module, bool log_slow);
	// Joins the workers and destroys what was never adopted.
	void StopRecipeWarmup();
	// Marks the store as holding every recipe.
	void StoreComplete();
	bool m_store_complete = false;
	// What LoadRecords loaded, in the order the title first used it. Only WarmUp uses it.
	struct {
		std::vector<std::pair<const ProgramKey*, uint64_t>> modules; // Program, module id.
		std::vector<GraphicsPipelineKey>                    graphics;
	} m_load_order;
	// Pipelines the store has that the load did not create: not stored again once built.
	std::unordered_set<GraphicsPipelineKey, GraphicsPipelineKeyHash> m_stored_graphics;
	// Modules a rebuild made that the run already had; queued builds may use them until the end.
	std::vector<vk::ShaderModule> m_recipe_orphans;
	std::shared_ptr<RecipeWarmup> m_recipe_warmup;
	// Every module by id, with id 0 naming an absent stage.
	[[nodiscard]] ModuleMap MapModules() const;
	// False when a stage id of the key is not in `modules`.
	bool CreateGraphicsPipeline(Pipeline& pipeline, const GraphicsPipelineKey& key,
	                            const ModuleMap& modules,
	                            PipelineBuild build = PipelineBuild::Full);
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
vk::BlendFactor VulkanBlendFactor(uint32_t factor);
vk::BlendOp     VulkanBlendOp(uint32_t op);

// Stages are indexed like GraphicsPipelineKey::stage_ids.
void CreatePipelineInternal(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                            const GraphicsPipelineKey&                 key,
                            const std::array<const ShaderModule*, 4>& stages,
                            const DriverCaches& driver_caches,
                            PipelineBuild                              build = PipelineBuild::Full);
bool CreatePipelineInternal(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                            const ShaderModule& module, const DriverCaches& driver_caches,
                            PipelineBuild build = PipelineBuild::Full);

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINECACHE_H_
