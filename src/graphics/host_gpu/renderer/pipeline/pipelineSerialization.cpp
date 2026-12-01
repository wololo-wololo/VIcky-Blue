#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/pipeline/spirvCleanup.h"

#include "common/threads.h"
#include "common/emulatorConfig.h"
#include "common/logging/log.h"
#include "common/parallelFor.h"
#include "common/stringUtils.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/backend/spirv/SpirvOutliner.h"
#include "graphics/shader/recompiler/ir/Serialize.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <latch>
#include <mutex>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fmt/format.h>
#include <numeric>
#include <optional>
#include <ranges>
#include <thread>
#include <type_traits>
#include <unordered_set>
#include <xxhash.h>
#include <zstd.h>

#include "kytyShaderStoreVersion.h"

// The shader store: a header, then zstd-compressed records of everything a run created first.
// Records are only appended, so a store cut short by a crash keeps every complete record.
namespace Libs::Graphics {

namespace {

using ShaderRecompiler::IR::IoAll;
using ShaderRecompiler::IR::Reader;
using ShaderRecompiler::IR::Writer;

// Complete: every recipe of the run that wrote the store is in it (StoreComplete).
enum class Record : uint8_t { Module, GraphicsPipeline, TessellationLayout, Complete };

// Precedes each record's zstd frame.
struct Frame {
	uint32_t compressed_size = 0;
	uint32_t raw_size        = 0;
	uint64_t checksum        = 0; // XXH3 of the compressed bytes.
};

// Hash of the recompiler and pipeline sources (shader_store_version.cmake): it changes with
// any change to how records are encoded or what they hold, and not with unrelated rebuilds.
uint64_t BuildStamp() {
	return KYTY_SHADER_STORE_VERSION;
}

// What every record depends on besides its own fields; empty when the build is unknown.
std::vector<uint8_t> StoreHeader(const GraphicContext& graphics) {
	const auto stamp = BuildStamp();
	if (stamp == 0) {
		return {};
	}
	Writer header;
	IoAll(header, stamp, SpirvProfile(graphics),
	      graphics.GetPhysicalDeviceProperties().limits.maxComputeSharedMemorySize);
	// Modules cleaned differently are not mixed: a store of another mode is rebuilt. Off adds
	// nothing.
	if (const auto cleanup = SpirvCleanupMode(); cleanup != SpirvCleanup::Off) {
		IoAll(header, static_cast<uint32_t>(cleanup));
	}
	// The same for outlining. The value is not a cleanup mode, so the two cannot be confused.
	if (ShaderRecompiler::Spirv::SpirvOutliningEnabled()) {
		IoAll(header, uint32_t {0x4f55544cu});
	}
	return std::move(header.bytes);
}

// Record fields, shared by writing and reading.
template <class S, class Key> void IoKey(S& io, Key& key) {
	auto& [stage, hash, user_data_count, static_state] = key;
	IoAll(io, stage, hash, user_data_count, static_state);
}

template <class S, class Module> void IoModule(S& io, Module& stage) {
	// The handle comes from the SPIR-V; stored programs have no function code.
	auto& [id, handle, info, specialization, function_code, rect_parameters, mesh_task] = stage;
	IoAll(io, id, info, specialization, rect_parameters, mesh_task);
}

// Warm-up runs before the title, so it can take all but one hardware thread.
// KYTY_WARMUP_THREADS=<1..64> overrides it, for instance to limit memory use.
size_t WarmUpThreads() {
	if (const char* text = std::getenv("KYTY_WARMUP_THREADS"); text != nullptr) {
		const auto requested = std::strtoul(text, nullptr, 10);
		if (requested >= 1u && requested <= 64u) return requested;
	}
	const auto hardware = std::thread::hardware_concurrency();
	return hardware > 2u ? hardware - 1u : 1u;
}

void SeedBufferLayoutClasses(ShaderRecompiler::IR::ResourceSpecialization&       target,
                             const ShaderRecompiler::IR::ResourceSpecialization& source) {
	if (source.buffer_layout_classes.empty()) return;
	auto& classes = target.buffer_layout_classes;
	classes.insert(classes.end(), source.buffer_layout_classes.begin(),
	               source.buffer_layout_classes.end());
	std::ranges::sort(classes);
	classes.erase(std::unique(classes.begin(), classes.end()), classes.end());
}

// Takes the next frame off `records`, decompressed into `raw` unless that is null. False, with
// `records` unchanged, when the frame is cut short or damaged.
bool NextFrame(std::span<const uint8_t>& records, std::vector<uint8_t>* raw) {
	Frame frame;
	if (records.size() < sizeof(frame)) {
		return false;
	}
	std::memcpy(&frame, records.data(), sizeof(frame));
	if (records.size() - sizeof(frame) < frame.compressed_size) {
		return false;
	}
	const auto compressed = records.subspan(sizeof(frame), frame.compressed_size);
	if (XXH3_64bits(compressed.data(), compressed.size()) != frame.checksum ||
	    ZSTD_getFrameContentSize(compressed.data(), compressed.size()) != frame.raw_size) {
		return false;
	}
	if (raw != nullptr) {
		raw->resize(frame.raw_size);
		if (ZSTD_decompress(raw->data(), raw->size(), compressed.data(), compressed.size()) !=
		    raw->size()) {
			return false;
		}
	}
	records = records.subspan(sizeof(frame) + compressed.size());
	return true;
}

// The first whole frame of `records`, unchecked. Empty when it is cut short.
std::span<const uint8_t> FirstFrame(std::span<const uint8_t> records) {
	Frame frame;
	if (records.size() < sizeof(frame)) return {};
	std::memcpy(&frame, records.data(), sizeof(frame));
	if (records.size() - sizeof(frame) < frame.compressed_size) return {};
	return records.first(sizeof(frame) + frame.compressed_size);
}

std::vector<uint8_t> ReadWholeFile(const std::filesystem::path& path) {
	std::vector<uint8_t> bytes;
	if (Common::File file;
	    Common::File::IsFileExisting(path) && file.Open(path, Common::File::Mode::Read)) {
		bytes.resize(file.Size());
		uint32_t read = 0;
		file.Read(bytes.data(), static_cast<uint32_t>(bytes.size()), &read);
		bytes.resize(read);
	}
	return bytes;
}

bool TraceCachedComputeSpirv(const char* phase, ShaderType stage, uint64_t shader_hash,
                             uint64_t module_id, std::span<const uint32_t> spirv) {
	const char* folder = std::getenv("KYTY_PIPELINE_TRACE_CACHED");
	if (folder == nullptr || folder[0] == '\0' || stage != ShaderType::Compute || spirv.empty()) {
		return false;
	}
	const char* hash_text = std::getenv("KYTY_PIPELINE_TRACE_HASH");
	if (hash_text != nullptr && std::strtoull(hash_text, nullptr, 0) != shader_hash) return false;
	const auto path = std::filesystem::u8path(folder) /
	                  fmt::format("CS_{}_{}_{:016x}_{:016x}.spv", phase,
	                              static_cast<uint64_t>(spirv.size()), shader_hash, module_id);
	if (!Common::File::CreateDirectories(path.parent_path())) return false;
	Common::File file(path);
	if (!file.IsInvalid()) file.Write(spirv.data(), static_cast<uint32_t>(spirv.size_bytes()));
	return true;
}

// The recipes keep each module's inputs: the stage's code and input info, the resource
// specialization and the push-data window. Unlike the store they do not depend on the recompiler
// build, only on their own encoding, so a store of another build can be rebuilt from them.
// Bump RecipeFormatVersion when that encoding, or a type it copies as bytes, changes meaning.
constexpr uint32_t RecipeMagic         = 0x4352594bu; // "KYRC"
constexpr uint32_t RecipeFormatVersion = 1u;

std::vector<uint8_t> RecipeHeader() {
	Writer header;
	IoAll(header, RecipeMagic, RecipeFormatVersion,
	      static_cast<uint32_t>(sizeof(ShaderVertexInputInfo)),
	      static_cast<uint32_t>(sizeof(ShaderPixelInputInfo)),
	      static_cast<uint32_t>(sizeof(ShaderComputeInputInfo)),
	      static_cast<uint32_t>(sizeof(GraphicsPipelineKey)),
	      static_cast<uint32_t>(sizeof(ShaderTessellationInputInfo)));
	return std::move(header.bytes);
}

// A stage's input info as bytes, without its runtime pointers.
template <class Info> std::vector<uint8_t> InputInfoBytes(const Info& info) {
	static_assert(std::is_trivially_copyable_v<Info>);
	Info copy  = info;
	copy.stage = {};
	std::vector<uint8_t> bytes(sizeof(Info));
	std::memcpy(bytes.data(), &copy, sizeof(Info));
	return bytes;
}

template <class Info> bool InputInfoFromBytes(std::span<const uint8_t> bytes, Info& info) {
	static_assert(std::is_trivially_copyable_v<Info>);
	if (bytes.size() != sizeof(Info)) return false;
	std::memcpy(&info, bytes.data(), sizeof(Info));
	return true;
}

} // namespace

void ShaderStoreWriter::Open(const std::filesystem::path& path, std::span<const uint8_t> header,
                             uint64_t kept) {
	Common::File::CreateDirectories(path.parent_path());
	if (kept == 0) {
		if (m_file.Create(path)) {
			m_file.Write(header.data(), static_cast<uint32_t>(header.size()));
		}
	} else if (m_file.Open(path, Common::File::Mode::ReadWrite)) {
		m_file.Truncate(kept);
		m_file.Seek(kept);
	}
}

ShaderStoreWriter::ShaderStoreWriter() {
	m_thread = std::jthread([this](std::stop_token stop) {
		std::unique_lock lock(m_mutex);
		// Once stop is requested the wait returns false only when the queue is empty.
		while (m_ready.wait(lock, stop, [this] { return !m_jobs.empty(); })) {
			const auto job = std::move(m_jobs.front());
			m_jobs.pop();
			lock.unlock();
			job();
			lock.lock();
		}
	});
}

void ShaderStoreWriter::Append(std::vector<uint8_t>&& record) {
	Post([this, record = std::move(record)] {
		std::vector<uint8_t> bytes(sizeof(Frame) + ZSTD_compressBound(record.size()));
		const auto size = ZSTD_compress(bytes.data() + sizeof(Frame), bytes.size() - sizeof(Frame),
		                                record.data(), record.size(), 3);
		EXIT_IF(ZSTD_isError(size));
		const Frame frame {.compressed_size = static_cast<uint32_t>(size),
		                   .raw_size        = static_cast<uint32_t>(record.size()),
		                   .checksum        = XXH3_64bits(bytes.data() + sizeof(Frame), size)};
		std::memcpy(bytes.data(), &frame, sizeof(frame));
		// A failed write leaves a partial record; the next run drops it and everything after it.
		m_file.Write(bytes.data(), static_cast<uint32_t>(sizeof(Frame) + size));
	});
}

void ShaderStoreWriter::Post(Common::UniqueFunction<void>&& job) {
	{
		std::scoped_lock lock(m_mutex);
		m_jobs.push(std::move(job));
	}
	m_ready.notify_one();
}

struct PipelineCache::Recipe {
	ProgramKey                                   key;
	uint64_t                                     id = 0;
	std::vector<uint8_t>                         input;
	uint32_t                                     wave_size       = 64;
	uint32_t                                     user_data_base  = 0;
	uint32_t                                     user_data_count = 0;
	std::vector<uint32_t>                        code;
	std::vector<uint32_t>                        back_code;
	ShaderRecompiler::IR::PushData::Window       push_data;
	ShaderRecompiler::IR::ResourceSpecialization specialization;
	uint32_t                                     min_candidates = 0;
	std::vector<uint32_t>                        slots;
};

struct PipelineCache::RecipeBuilt {
	ShaderRecompiler::IR::ResourcePlan plan;
	BuiltModule                        module;
};

// Background builds of what a stale or unfinished store lacks, and of stored pipelines that the
// load could not create without a compile, in the order the title first used things.
// Each recipe is claimed once, by a worker or by the render thread when it needs that program
// first, so no module is compiled twice and none is waited for longer than its own build. A
// recorded graphics pipeline is built as soon as its last stage module is, not after all modules.
struct PipelineCache::RecipeWarmup {
	enum class State : uint8_t { Queued, Building, Done, Adopted };
	// None: no module, or not a compute one. Taken: the render thread has it or builds it.
	enum class ComputeState : uint8_t { None, Queued, Building, Done, Taken };
	struct Item {
		Recipe recipe;
		State  state = State::Queued;
		// Written once, before Done; then `built` is the render thread's, and `module` is read
		// by pipeline builds of the workers.
		std::optional<RecipeBuilt>  built;
		std::optional<ShaderModule> module;
		Pipeline                    compute; // Set while `compute_state` is Done.
		ComputeState                compute_state = ComputeState::None;
		std::vector<uint32_t>       dependents; // Graphics pipelines waiting for this module.
		bool                        urgent = false; // A skipped draw or a lookahead needs it.
		bool                        compute_requested = false; // A dispatch needs its pipeline.
	};
	// Taken: the render thread builds it itself. Dead: a stage failed to build.
	enum class GraphicsState : uint8_t { Waiting, Ready, Building, Done, Taken, Dead };
	struct Graphics {
		GraphicsPipelineKey    key;
		std::array<int32_t, 4> items {-1, -1, -1, -1}; // Stage items; -1: none or `loaded`.
		uint32_t               missing = 0;
		GraphicsState          state   = GraphicsState::Waiting;
	};
	struct KeyItems {
		std::vector<uint32_t> items;
		// Only the render thread uses these.
		bool taken  = false; // All adopted.
		bool queued = false; // QueueRecipes has nothing left to do.
	};
	struct GraphicsBuilt {
		GraphicsPipelineKey key;
		Pipeline            pipeline; // Null when the build failed.
	};

	// Immutable once the workers start, but for item states and `by_id`.
	std::vector<Item>                                                           items;
	std::vector<Graphics>                                                       graphics;
	std::unordered_map<ProgramKey, KeyItems, ProgramKeyHash> by_key;
	std::unordered_map<GraphicsPipelineKey, uint32_t, GraphicsPipelineKeyHash> graphics_index;
	// By recipe id, and once adopted by the id of the rebuilt module, which can differ. Only the
	// render thread uses it.
	std::unordered_map<uint64_t, uint32_t>                                      by_id;
	// Stages the store already had, copied: the program cache's own may move.
	std::unordered_map<uint64_t, ShaderModule> loaded;
	size_t compute_items = 0; // Items before it are compute ones.
	// Items before it are modules the store had, Adopted from the start: only their compute
	// pipelines are built. They have no recipe.
	size_t stored = 0;

	// Under `mutex`: item and graphics states, and everything below but `pending`.
	std::mutex                 mutex;
	std::condition_variable    changed;
	size_t                     next      = 0; // Items before it are not Queued.
	size_t                     in_flight = 0; // Items Building.
	size_t                     workers_left = 0;
	std::deque<uint32_t>       ready_graphics;
	std::deque<uint32_t>       urgent; // Items a skipped draw or a lookahead needs: built first.
	// Items whose compute pipeline is Queued, but for stale entries: at most three per item.
	// Built in this order: the exact pipelines a dispatch or a lookahead asked for, then every
	// variant of the programs a lookahead saw, then the rest.
	std::deque<uint32_t>       requested_compute;
	std::deque<uint32_t>       urgent_compute;
	std::deque<uint32_t>       ready_compute;
	size_t                     compute_building = 0; // Workers building compute pipelines.
	std::vector<uint32_t>      finished_compute; // Was Done when added; may be Taken since.
	std::vector<uint32_t>      finished; // Done, not adopted.
	std::vector<GraphicsBuilt> finished_graphics;
	size_t                     adopted        = 0;
	size_t                     built          = 0;
	size_t                     skipped        = 0; // Recipes that did not parse, too.
	size_t                     done           = 0; // Items Done or Adopted.
	size_t                     compute_built  = 0;
	size_t                     graphics_built = 0;
	bool                       stop           = false;
	std::chrono::steady_clock::time_point last_report = std::chrono::steady_clock::now();
	// What the render thread has to take, read without the lock: finished items and pipelines,
	// plus one when the last worker ends.
	std::atomic<size_t> pending {0};
	std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
	std::vector<std::thread>              workers;

	// A progress line, if none was made for 15 seconds, for WriteReport without the lock. Under
	// `mutex`.
	std::string Report() {
		const auto now = std::chrono::steady_clock::now();
		if (now - last_report < std::chrono::seconds(15)) return {};
		last_report = now;
		return fmt::format(
		    "Shader cache: rebuilt {} of {} modules, {} compute and {} of {} graphics pipelines\n",
		    done - stored, items.size() - stored, compute_built, graphics_built, graphics.size());
	}
	static void WriteReport(const std::string& report) {
		if (!report.empty()) Log::WriteToConsoleAndLog(report);
	}

	// Keeps the built compute pipeline of item `i`. Under `mutex`.
	void KeepCompute(uint32_t i, Pipeline pipeline) {
		auto& item         = items[i];
		item.compute       = pipeline;
		item.compute_state = ComputeState::Done;
		compute_built += pipeline.pipeline != nullptr ? 1u : 0u;
		finished_compute.push_back(i);
		pending.fetch_add(1, std::memory_order_release);
	}

	// Takes the next compute pipeline to build from `queue`. Under `mutex`.
	bool NextCompute(std::deque<uint32_t>& queue, uint32_t& index) {
		while (!queue.empty()) {
			index = queue.front();
			queue.pop_front();
			if (items[index].compute_state == ComputeState::Queued) {
				items[index].compute_state = ComputeState::Building;
				return true;
			}
		}
		return false;
	}

	// Marks item `i` Done and releases the pipelines that waited only for it. A compute module's
	// pipeline is queued for the workers, unless it comes along in `compute`: the module is not
	// held back for a driver build of many seconds that its program may not even need. Takes the
	// lock itself.
	void Finish(uint32_t i, std::optional<RecipeBuilt> result, Pipeline compute = {}) {
		std::string report;
		{
			std::lock_guard lock(mutex);
			auto& item = items[i];
			if (result) {
				item.module = result->module.module;
				item.built  = std::move(result);
				built++;
			} else {
				skipped++;
			}
			if (compute.pipeline != nullptr) {
				KeepCompute(i, compute);
			} else if (item.module && item.module->info.stage == ShaderType::Compute &&
			           item.compute_state == ComputeState::None) {
				item.compute_state = ComputeState::Queued;
				(item.urgent ? urgent_compute : ready_compute).push_back(i);
			}
			item.state = State::Done;
			done++;
			in_flight--;
			finished.push_back(i);
			pending.fetch_add(1, std::memory_order_release);
			for (const auto d: item.dependents) {
				auto& g = graphics[d];
				if (g.state != GraphicsState::Waiting) continue;
				if (!item.module) {
					g.state = GraphicsState::Dead;
				} else if (--g.missing == 0) {
					g.state = GraphicsState::Ready;
					ready_graphics.push_back(d);
				}
			}
			report = Report();
		}
		changed.notify_all();
		WriteReport(report);
	}

	// The stage modules of graphics pipeline `g`, all built.
	std::array<const ShaderModule*, 4> Stages(uint32_t g) const {
		std::array<const ShaderModule*, 4> stages {};
		const auto&                        entry = graphics[g];
		for (size_t s = 0; s < stages.size(); s++) {
			if (entry.items[s] >= 0) {
				stages[s] = &*items[entry.items[s]].module;
			} else if (entry.key.stage_ids[s] != 0) {
				stages[s] = &loaded.at(entry.key.stage_ids[s]);
			}
		}
		return stages;
	}
};

void PipelineCache::WarmUp(const std::filesystem::path& path) {
	if (path.empty()) {
		return;
	}
	const auto header = StoreHeader(m_graphics);
	if (header.empty()) {
		return;
	}
	const auto start = std::chrono::steady_clock::now();
	const auto bytes = ReadWholeFile(path);
	Log::WriteToConsoleAndLog(fmt::format(
	    "Shader cache: loading shaders and pipelines from {} ({:.1f} MB) with {} threads\n",
	    Common::PathToString(path), static_cast<double>(bytes.size()) / 1'000'000.0,
	    WarmUpThreads()));
	auto       records = std::span<const uint8_t>(bytes);
	m_store_complete   = false;
	const bool reusable =
	    records.size() >= header.size() && std::ranges::equal(records.first(header.size()), header);
	if (reusable) {
		records = records.subspan(header.size());
		records = records.subspan(LoadRecords(records));
	}
	const auto records_end = std::chrono::steady_clock::now();
	// A damaged record ends the store; the records before it stay.
	m_store.Open(path, header, reusable ? bytes.size() - records.size() : 0);
	// A store missing recipes (stale, or left by a run that ended before its rebuild did) has
	// them rebuilt. Fast startup does that in the background while the title runs, and a program
	// the title needs first is built (or waited for) at that moment. The cache builder and a
	// targeted trace still rebuild the full set before the title runs.
	const bool rebuild    = !reusable || !m_store_complete;
	const bool background = m_fast_build && !Config::BuildShaderCache() &&
	                        std::getenv("KYTY_PIPELINE_TRACE_HASH") == nullptr;
	const auto recipes    = OpenRecipes(path, rebuild);
	std::vector<Recipe>              pending;
	std::vector<GraphicsPipelineKey> pending_graphics;
	size_t                           parse_skipped = 0;
	if (rebuild && background) {
		pending = ParseRecipes(recipes, 0, parse_skipped, &pending_graphics);
	} else if (rebuild && !recipes.empty()) {
		RebuildFromRecipes(recipes);
	} else if (rebuild) {
		StoreComplete();
	}

	const auto modules = MapModules();
	const auto first_build = FirstBuild();
	// In the background mode the title does not wait for compiles here: only what needs none is
	// created, and the rest is built while the title runs. A kind with its async builds off is
	// still built here, in parallel: later each pipeline would be built alone when needed.
	const bool defer_graphics = background && m_async_graphics;
	const bool defer_compute  = background && m_async_compute;
	const auto graphics_build = defer_graphics ? PipelineBuild::Cached : first_build;
	const auto compute_build  = defer_compute ? PipelineBuild::Cached : first_build;
	std::vector<Common::UniqueFunction<void>> jobs;
	jobs.reserve(m_graphics_pipelines.size() + modules.size());
	for (auto& node: m_graphics_pipelines) {
		jobs.emplace_back([this, &modules, &node, graphics_build] {
			CreateGraphicsPipeline(node.second, node.first, modules, graphics_build);
		});
	}
	// A compute pipeline depends only on its module.
	for (const auto* module: modules | std::views::values) {
		if (module != nullptr && module->info.stage == ShaderType::Compute) {
			jobs.emplace_back([this, module, compute_build,
			                   &pipeline = m_compute_pipelines[module->id]] {
				CreatePipelineInternal(m_graphics, pipeline, *module, m_driver_caches, compute_build);
			});
		}
	}
	Common::ParallelFor(jobs.size(), WarmUpThreads(), [&](size_t i) { jobs[i](); });
	// What would have needed a compile, in first-use order. A key with a stage missing from the
	// store keeps no pipeline either, and the background builds leave it out if no recipe
	// provides that stage.
	std::vector<GraphicsPipelineKey> uncached_graphics;
	std::vector<StoredCompute>       uncached_compute;
	for (const auto& key: m_load_order.graphics) {
		const auto found = m_graphics_pipelines.find(key);
		if (found == m_graphics_pipelines.end() || found->second.pipeline != nullptr) continue;
		DestroyLayouts(found->second);
		m_graphics_pipelines.erase(found);
		m_stored_graphics.insert(key);
		if (defer_graphics) uncached_graphics.push_back(key);
	}
	// Without a store to load, RebuildFromRecipes can leave keys of its own.
	std::erase_if(m_graphics_pipelines,
	              [](const auto& entry) { return entry.second.pipeline == nullptr; });
	if (defer_compute) {
		for (const auto& [key, id]: m_load_order.modules) {
			const auto found = m_compute_pipelines.find(id);
			if (found == m_compute_pipelines.end() || found->second.pipeline != nullptr) continue;
			DestroyLayouts(found->second);
			m_compute_pipelines.erase(found);
			uncached_compute.push_back({key, modules.at(id)});
		}
	}
	m_load_order = {};
	if (first_build == PipelineBuild::Fast) {
		for (auto& [key, pipeline]: m_graphics_pipelines) {
			if (!pipeline.unoptimized) continue;
			auto copies = std::make_shared<std::array<std::optional<ShaderModule>, 4>>();
			for (size_t i = 0; i < copies->size(); i++) {
				const auto found = modules.find(key.stage_ids[i]);
				if (found != modules.end() && found->second != nullptr) {
					(*copies)[i] = *found->second;
				}
			}
			QueueOptimized(pipeline, [this, key, copies](Pipeline& layouts) {
				std::array<const ShaderModule*, 4> stages {};
				for (size_t i = 0; i < stages.size(); i++) {
					if ((*copies)[i]) stages[i] = &*(*copies)[i];
				}
				CreatePipelineInternal(m_graphics, layouts, key, stages, m_driver_caches, PipelineBuild::Optimize);
			});
		}
		for (auto& [id, pipeline]: m_compute_pipelines) {
			if (!pipeline.unoptimized) continue;
			const auto found = modules.find(id);
			if (found == modules.end() || found->second == nullptr) continue;
			auto module = std::make_shared<ShaderModule>(*found->second);
			QueueOptimized(pipeline, [this, module](Pipeline& layouts) {
				CreatePipelineInternal(m_graphics, layouts, *module, m_driver_caches, PipelineBuild::Optimize);
			});
		}
	}
	if (!m_graphics_pipelines.empty() || !m_compute_pipelines.empty()) {
		CheckpointDriverCache();
	}
	const auto uncached = uncached_graphics.size() + uncached_compute.size();
	if (background && (rebuild || uncached != 0)) {
		// What the store already has is not built again.
		std::erase_if(pending, [&](const Recipe& recipe) { return modules.contains(recipe.id); });
		std::erase_if(pending_graphics, [&](const GraphicsPipelineKey& key) {
			return m_graphics_pipelines.contains(key);
		});
		pending_graphics.insert(pending_graphics.begin(), uncached_graphics.begin(),
		                        uncached_graphics.end());
		StartRecipeWarmup(std::move(pending), std::move(pending_graphics), uncached_compute,
		                  modules, parse_skipped);
	}
	Log::WriteToConsoleAndLog(fmt::format(
	    "Shader cache: loaded {} programs, {} modules, {} pipelines ({} not cached) in {} ms, "
	    "{} ms of it for the records\n",
	    m_program_cache.size(), modules.size() - 1,
	    m_graphics_pipelines.size() + m_compute_pipelines.size(), uncached,
	    std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() -
	                                                          start)
	        .count(),
	    std::chrono::duration_cast<std::chrono::milliseconds>(records_end - start).count()));
}

struct PipelineCache::StoreRecord {
	bool                               ok   = false; // Whole, undamaged and of a known type.
	Record                             type = Record::Module;
	ProgramKey                         key;
	ShaderRecompiler::IR::ResourcePlan plan;
	ShaderModule                       module;
	GraphicsPipelineKey                graphics;
	uint64_t                           layout_key = 0;
	ShaderTessellationInputInfo        layout;
};

size_t PipelineCache::LoadRecords(std::span<const uint8_t> records) {
	// Decoding decompresses a record, compiles its plan's walker and creates its shader module.
	// A batch bounds the number of records (not their bytes) that are decoded but not added yet,
	// and how many are decoded for nothing after a damaged one.
	constexpr size_t BatchSize = 256;
	// The cached-module trace is a debugging aid: it runs on this thread only.
	const size_t threads =
	    std::getenv("KYTY_PIPELINE_TRACE_CACHED") != nullptr ? 1u : WarmUpThreads();
	size_t loaded = 0;
	for (bool ok = true; ok;) {
		std::vector<std::span<const uint8_t>> frames;
		for (auto rest = records.subspan(loaded); frames.size() < BatchSize;) {
			const auto frame = FirstFrame(rest);
			if (frame.empty()) break;
			frames.push_back(frame);
			rest = rest.subspan(frame.size());
		}
		if (frames.empty()) break;
		// The largest first, so that no thread starts a long one when the others are done.
		std::vector<size_t> order(frames.size());
		std::iota(order.begin(), order.end(), size_t {0});
		std::ranges::sort(order, std::greater {}, [&](size_t i) { return frames[i].size(); });
		std::vector<StoreRecord> decoded(frames.size());
		Common::ParallelFor(frames.size(), threads, [&](size_t i) {
			decoded[order[i]] = DecodeRecord(frames[order[i]]);
		});
		// In file order, up to the first bad one. The modules after it have no owner.
		for (size_t i = 0; i < decoded.size(); i++) {
			ok = ok && decoded[i].ok;
			if (ok) {
				AddRecord(std::move(decoded[i]));
				loaded += frames[i].size();
			} else {
				m_graphics.device.destroyShaderModule(decoded[i].module.module, nullptr);
			}
		}
	}
	return loaded;
}

PipelineCache::StoreRecord PipelineCache::DecodeRecord(std::span<const uint8_t> frame) const {
	StoreRecord          record;
	std::vector<uint8_t> raw;
	if (!NextFrame(frame, &raw)) {
		return record;
	}
	Reader     reader {raw};
	const auto complete = [&] { return reader.ok && reader.bytes.empty(); };
	IoAll(reader, record.type);
	switch (record.type) {
		case Record::Module: {
			auto&                 module = record.module;
			std::vector<uint8_t>  plan;
			std::vector<uint32_t> spirv;
			IoKey(reader, record.key);
			IoAll(reader, plan);
			IoModule(reader, module);
			IoAll(reader, spirv);
			if (!complete()) {
				break;
			}
			raw = std::vector<uint8_t>(); // Read in full: free it before the larger allocations.
			if (!ShaderRecompiler::IR::LoadResourcePlan(plan, record.plan)) {
				break;
			}
			plan = std::vector<uint8_t>();
			if (TraceCachedComputeSpirv("before", record.key.stage, record.key.hash, module.id,
			                            spirv)) {
				CleanupSpirv(spirv, SpirvCleanupMode());
				TraceCachedComputeSpirv("after", record.key.stage, record.key.hash, module.id,
				                        spirv);
			}
			module.module = CompileSPV(spirv, m_graphics.device);
			record.ok     = true;
			break;
		}
		case Record::GraphicsPipeline:
			reader.Raw(&record.graphics, sizeof(record.graphics));
			record.ok = complete();
			break;
		case Record::TessellationLayout:
			IoAll(reader, record.layout_key, record.layout);
			record.ok = complete();
			break;
		case Record::Complete: record.ok = complete(); break;
		default: break;
	}
	return record;
}

void PipelineCache::AddRecord(StoreRecord record) {
	switch (record.type) {
		case Record::Module: {
			const auto [it, inserted] = m_program_cache.try_emplace(std::move(record.key));
			auto& program             = it->second;
			if (inserted) {
				program.resource_plan = std::move(record.plan);
			} else {
				// A later record's plan carries what the program learned since its first:
				// lowered runtime layout threshold and grown table slots.
				ShaderRecompiler::IR::MergeRuntimeLayoutState(program.resource_plan, record.plan);
			}
			SeedBufferLayoutClasses(program.specialization, record.module.specialization);
			m_load_order.modules.emplace_back(&it->first, record.module.id);
			program.modules.push_back(std::move(record.module));
			break;
		}
		case Record::GraphicsPipeline:
			// WarmUp creates the pipeline once every record is loaded.
			if (m_graphics_pipelines.try_emplace(record.graphics).second) {
				m_load_order.graphics.push_back(record.graphics);
			}
			break;
		case Record::TessellationLayout:
			m_tess_layouts.try_emplace(record.layout_key, record.layout);
			break;
		case Record::Complete: m_store_complete = true; break;
		default: break;
	}
}

// Records are encoded here, since programs and modules change later.
void PipelineCache::StoreModule(const ProgramKey& key, const Program& program,
                                const ShaderModule& module, const std::vector<uint32_t>& spirv) {
	if (!m_store) {
		return;
	}
	Writer record;
	IoAll(record, Record::Module);
	IoKey(record, key);
	IoAll(record, ShaderRecompiler::IR::SaveResourcePlan(program.resource_plan));
	IoModule(record, module);
	IoAll(record, spirv);
	m_store.Append(std::move(record.bytes));
}

void PipelineCache::StorePipeline(const GraphicsPipelineKey& key, bool recipe) {
	if (!m_store || m_stored_graphics.contains(key)) {
		return;
	}
	Writer record;
	IoAll(record, Record::GraphicsPipeline);
	record.Raw(&key, sizeof(key));
	if (recipe && m_recipes) {
		m_recipes.Append(std::vector<uint8_t>(record.bytes));
	}
	m_store.Append(std::move(record.bytes));
}

void PipelineCache::StoreLayout(uint64_t key, const ShaderTessellationInputInfo& layout,
                                bool recipe) {
	if (!m_store) {
		return;
	}
	Writer record;
	IoAll(record, Record::TessellationLayout, key, layout);
	if (recipe && m_recipes) {
		m_recipes.Append(std::vector<uint8_t>(record.bytes));
	}
	m_store.Append(std::move(record.bytes));
}

void PipelineCache::StoreRecipe(const ProgramKey& key, const Program& program,
                                const ShaderModule& module,
                                const ShaderRecompiler::CompileOptions& options,
                                std::span<const uint32_t> code,
                                ShaderRecompiler::IR::PushData::Window push_data) {
	if (!m_recipes) {
		return;
	}
	std::vector<uint8_t> input;
	switch (key.stage) {
		case ShaderType::Pixel: input = InputInfoBytes(*options.input_info.pixel); break;
		case ShaderType::Compute: input = InputInfoBytes(*options.input_info.compute); break;
		default: input = InputInfoBytes(*options.input_info.vertex); break;
	}
	Writer record;
	IoAll(record, Record::Module);
	IoKey(record, key);
	IoAll(record, module.id, input, options.wave_size, options.user_data_base,
	      static_cast<uint32_t>(options.user_data.size()),
	      std::vector<uint32_t>(code.begin(), code.end()),
	      std::vector<uint32_t>(options.back_code.begin(), options.back_code.end()),
	      push_data.begin, push_data.end, program.specialization,
	      program.resource_plan.runtime_layout_min_candidates,
	      program.resource_plan.runtime_layout_slots);
	m_recipes.Append(std::move(record.bytes));
}

std::vector<std::vector<uint8_t>> PipelineCache::OpenRecipes(const std::filesystem::path& store,
                                                             bool                         load) {
	const auto path   = std::filesystem::path(store).replace_extension(".recipes");
	const auto header = RecipeHeader();
	const auto bytes  = ReadWholeFile(path);
	std::vector<std::vector<uint8_t>> records;
	uint64_t                          kept = 0;
	if (bytes.size() >= header.size() &&
	    std::ranges::equal(std::span(bytes).first(header.size()), header)) {
		auto                 rest = std::span<const uint8_t>(bytes).subspan(header.size());
		std::vector<uint8_t> raw;
		while (NextFrame(rest, load ? &raw : nullptr)) {
			if (load) records.push_back(std::move(raw));
		}
		// A damaged record ends the recipes; the records before it stay.
		kept = bytes.size() - rest.size();
	}
	m_recipes.Open(path, header, kept);
	return records;
}

std::vector<PipelineCache::Recipe>
PipelineCache::ParseRecipes(std::span<const std::vector<uint8_t>> records, uint64_t trace_hash,
                            size_t& skipped, std::vector<GraphicsPipelineKey>* graphics_keys) {
	std::vector<Recipe>          recipes;
	std::unordered_set<uint64_t> ids;
	for (const auto& raw: records) {
		Reader     reader {raw};
		auto       type     = Record::Module;
		const auto complete = [&] { return reader.ok && reader.bytes.empty(); };
		IoAll(reader, type);
		switch (type) {
			case Record::Module: {
				Recipe recipe;
				IoKey(reader, recipe.key);
				IoAll(reader, recipe.id, recipe.input, recipe.wave_size, recipe.user_data_base,
				      recipe.user_data_count, recipe.code, recipe.back_code, recipe.push_data.begin,
				      recipe.push_data.end, recipe.specialization, recipe.min_candidates,
				      recipe.slots);
				if (!complete()) {
					skipped++;
				} else if (trace_hash != 0u && recipe.key.hash != trace_hash) {
					// A targeted trace only rebuilds the requested shader's module recipes.
				} else if (ids.insert(recipe.id).second) {
					recipes.push_back(std::move(recipe));
				}
				break;
			}
			case Record::GraphicsPipeline: {
				if (trace_hash != 0u) break;
				GraphicsPipelineKey key;
				reader.Raw(&key, sizeof(key));
				if (!complete()) break;
				if (graphics_keys != nullptr) {
					graphics_keys->push_back(key);
				} else if (m_graphics_pipelines.try_emplace(key).second) {
					// WarmUp creates the pipeline once the modules are built.
					StorePipeline(key, false);
				}
				break;
			}
			case Record::TessellationLayout: {
				if (trace_hash != 0u) break;
				uint64_t                    key = 0;
				ShaderTessellationInputInfo layout;
				IoAll(reader, key, layout);
				if (complete() && m_tess_layouts.try_emplace(key, layout).second) {
					StoreLayout(key, layout, false);
				}
				break;
			}
			default: skipped++; break;
		}
	}
	if (graphics_keys != nullptr) {
		// Recipes are only appended, so a key can repeat across runs: keep its first record.
		std::unordered_set<GraphicsPipelineKey, GraphicsPipelineKeyHash> seen;
		seen.reserve(graphics_keys->size());
		std::erase_if(*graphics_keys, [&](const GraphicsPipelineKey& key) {
			return !seen.insert(key).second;
		});
	}
	return recipes;
}

std::optional<PipelineCache::RecipeBuilt>
PipelineCache::BuildRecipe(const GraphicContext& graphics, const Recipe& recipe, uint64_t trace_hash) {
	try {
		ShaderVertexInputInfo            vertex {};
		ShaderPixelInputInfo             pixel {};
		ShaderComputeInputInfo           compute {};
		ShaderRecompiler::CompileOptions options;
		bool                             input = false;
		switch (recipe.key.stage) {
			case ShaderType::Pixel:
				input                    = InputInfoFromBytes(recipe.input, pixel);
				options.input_info.pixel = &pixel;
				break;
			case ShaderType::Compute:
				input                      = InputInfoFromBytes(recipe.input, compute);
				options.input_info.compute = &compute;
				break;
			default:
				input                     = InputInfoFromBytes(recipe.input, vertex);
				options.input_info.vertex = &vertex;
				break;
		}
		if (!input) return std::nullopt;
		const std::vector<uint32_t> user_data(recipe.user_data_count);
		options.stage           = recipe.key.stage;
		options.wave_size       = recipe.wave_size;
		options.user_data_base  = recipe.user_data_base;
		options.shader_hash     = recipe.key.hash;
		options.dump_ir         = trace_hash != 0u && recipe.key.hash == trace_hash;
		options.emit_debug_info = Config::GraphicsDebugDumpEnabled();
		options.user_data       = user_data;
		options.back_code       = recipe.back_code;
		// Only programs without GPU-selected calls have recipes.
		const auto source = ShaderRecompiler::PrepareShaderSource(recipe.code, options);
		if (source.unsupported_call_pc != UINT32_MAX || !source.calls.empty()) return std::nullopt;
		auto        translated = ShaderRecompiler::TranslateProgram(source.decoded, options);
		const auto& info       = translated.program.info;
		const auto& resources  = recipe.specialization;
		if (resources.buffers.size() < info.buffers.size() ||
		    resources.images.size() < info.images.size() ||
		    resources.samplers.size() < info.samplers.size()) {
			return std::nullopt;
		}
		auto plan = ShaderRecompiler::IR::ExtractResourcePlan(translated.program);
		plan.runtime_layout_min_candidates = recipe.min_candidates;
		plan.runtime_layout_slots          = recipe.slots;
		auto module = BuildModule(graphics, recipe.key, options, std::move(translated),
		                          recipe.specialization, {}, recipe.push_data);
		return RecipeBuilt {.plan = std::move(plan), .module = std::move(module)};
	} catch (...) {
		// Anything the recompiler throws leaves the program to compile at run time.
		return std::nullopt;
	}
}

bool PipelineCache::AdoptRecipeModule(const ProgramKey& key, RecipeBuilt built) {
	auto& [plan, module]           = built;
	const auto [program, inserted] = m_program_cache.try_emplace(key);
	if (inserted) {
		program->second.resource_plan = std::move(plan);
	} else {
		// The run may have compiled this very module itself meanwhile.
		if (std::ranges::any_of(program->second.modules,
		                        [&](const ShaderModule& m) { return m.id == module.module.id; })) {
			return false;
		}
		ShaderRecompiler::IR::MergeRuntimeLayoutState(program->second.resource_plan, plan);
	}
	StoreModule(program->first, program->second, module.module, module.spirv);
	// As for a module loaded from the store (AddRecord).
	SeedBufferLayoutClasses(program->second.specialization, module.module.specialization);
	program->second.modules.push_back(std::move(module.module));
	return true;
}

void PipelineCache::RebuildFromRecipes(std::span<const std::vector<uint8_t>> records) {
	const auto start = std::chrono::steady_clock::now();
	const char* trace_hash_text = std::getenv("KYTY_PIPELINE_TRACE_HASH");
	const auto  trace_hash =
	    trace_hash_text != nullptr ? std::strtoull(trace_hash_text, nullptr, 0) : 0u;
	size_t skipped_parse = 0;
	auto   recipes       = ParseRecipes(records, trace_hash, skipped_parse, nullptr);
	// What an unfinished store already has is not built again.
	const auto loaded = MapModules();
	std::erase_if(recipes, [&](const Recipe& recipe) { return loaded.contains(recipe.id); });

	std::vector<std::optional<RecipeBuilt>> built(recipes.size());
	Common::ParallelFor(recipes.size(), WarmUpThreads(), [&](size_t i) {
		built[i] = BuildRecipe(m_graphics, recipes[i], trace_hash);
	});

	size_t rebuilt = 0;
	for (size_t i = 0; i < recipes.size(); i++) {
		if (!built[i]) continue;
		const auto handle = built[i]->module.module.module;
		if (!AdoptRecipeModule(recipes[i].key, std::move(*built[i]))) {
			m_graphics.device.destroyShaderModule(handle, nullptr);
			continue;
		}
		rebuilt++;
	}
	Log::WriteToConsoleAndLog(fmt::format(
	    "Shader cache: rebuilt {} modules from recipes ({} skipped) in {} ms\n", rebuilt,
	    skipped_parse + (recipes.size() - rebuilt),
	    std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() -
	                                                          start)
	        .count()));
	if (trace_hash == 0u) StoreComplete();
}

void PipelineCache::StoreComplete() {
	if (!m_store || m_store_complete) return;
	Writer record;
	IoAll(record, Record::Complete);
	m_store.Append(std::move(record.bytes));
	m_store_complete = true;
}

void PipelineCache::StartRecipeWarmup(std::vector<Recipe> recipes,
                                      std::vector<GraphicsPipelineKey> graphics,
                                      std::span<const StoredCompute> compute,
                                      const ModuleMap& loaded, size_t skipped) {
	using GraphicsState = RecipeWarmup::GraphicsState;
	auto warmup     = std::make_shared<RecipeWarmup>();
	warmup->skipped = skipped;
	// Compute first, in first-use order: the render thread has to wait for a compute pipeline,
	// while a draw whose graphics pipeline is missing is skipped until an async build ends.
	const auto compute_end = std::stable_partition(recipes.begin(), recipes.end(), [](const Recipe& r) {
		return r.key.stage == ShaderType::Compute;
	});
	warmup->stored  = compute.size();
	warmup->done    = compute.size();
	warmup->adopted = compute.size();
	warmup->compute_items =
	    compute.size() + static_cast<size_t>(compute_end - recipes.begin());
	warmup->items.reserve(compute.size() + recipes.size());
	auto& by_id = warmup->by_id;
	by_id.reserve(compute.size() + recipes.size());
	for (const auto& [key, module]: compute) {
		const auto index = static_cast<uint32_t>(warmup->items.size());
		warmup->by_key[*key].items.push_back(index);
		auto&      item  = warmup->items.emplace_back();
		item.state         = RecipeWarmup::State::Adopted;
		item.module        = *module;
		item.compute_state = RecipeWarmup::ComputeState::Queued;
		warmup->ready_compute.push_back(index);
		by_id.emplace(module->id, index);
	}
	for (auto& recipe: recipes) {
		const auto index = static_cast<uint32_t>(warmup->items.size());
		warmup->by_key[recipe.key].items.push_back(index);
		by_id.emplace(recipe.id, index);
		warmup->items.push_back({.recipe = std::move(recipe)});
	}
	// Each stage is a module of this rebuild or one the store already had; a pipeline with a
	// stage in neither is left to the run.
	warmup->graphics.reserve(graphics.size());
	for (const auto& key: graphics) {
		if (warmup->graphics_index.contains(key)) continue;
		RecipeWarmup::Graphics entry {.key = key};
		bool                   complete = true;
		for (size_t s = 0; s < entry.items.size() && complete; s++) {
			const auto id = key.stage_ids[s];
			if (id == 0) continue;
			if (const auto found = by_id.find(id); found != by_id.end()) {
				entry.items[s] = static_cast<int32_t>(found->second);
				entry.missing++;
			} else if (const auto module = loaded.find(id);
			           module != loaded.end() && module->second != nullptr) {
				warmup->loaded.try_emplace(id, *module->second);
			} else {
				complete = false;
			}
		}
		if (!complete) continue;
		const auto index = static_cast<uint32_t>(warmup->graphics.size());
		for (const auto item: entry.items) {
			if (item >= 0) warmup->items[item].dependents.push_back(index);
		}
		if (entry.missing == 0) {
			entry.state = GraphicsState::Ready;
			warmup->ready_graphics.push_back(index);
		}
		warmup->graphics_index.emplace(key, index);
		warmup->graphics.push_back(entry);
	}
	if (warmup->items.empty() && warmup->graphics.empty()) {
		StoreComplete();
		return;
	}
	// Half the host: the render thread's own compiles and the driver's must not wait for these,
	// which also run at a lower priority. KYTY_WARMUP_THREADS overrides.
	const size_t threads = std::getenv("KYTY_WARMUP_THREADS") != nullptr
	                           ? WarmUpThreads()
	                           : std::max<size_t>(WarmUpThreads() / 2u, 1u);
	warmup->workers_left = threads;
	const auto build     = FirstBuild();
	Log::WriteToConsoleAndLog(fmt::format(
	    "Shader cache: rebuilding {} modules ({} compute), {} stored modules' compute pipelines and "
	    "{} graphics pipelines in the background with {} threads\n",
	    warmup->items.size() - warmup->stored, warmup->compute_items - warmup->stored,
	    warmup->stored, warmup->graphics.size(), threads));

	// Raw pointers: the cache joins the workers before it releases these.
	auto* state        = warmup.get();
	auto* graphics_ctx = &m_graphics;
	const auto driver_caches = m_driver_caches;
	for (size_t t = 0; t < threads; t++) {
		warmup->workers.emplace_back([=] {
			using State = RecipeWarmup::State;
			enum class Job : uint8_t { Module, Compute, Graphics };
			Common::Thread::LowerCurrentThreadPriority();
			for (;;) {
				Job      job   = Job::Graphics;
				uint32_t index = 0;
				{
					std::unique_lock lock(state->mutex);
					bool             found = false;
					while (!found) {
						if (state->stop) break;
						while (!found && !state->urgent.empty()) {
							const auto u = state->urgent.front();
							state->urgent.pop_front();
							if (state->items[u].state != State::Queued) continue;
							index                 = u;
							state->items[u].state = State::Building;
							state->in_flight++;
							job   = Job::Module;
							found = true;
						}
						if (found) break;
						while (state->next < state->items.size() &&
						       state->items[state->next].state != State::Queued) {
							state->next++;
						}
						// Then compute pipelines, which can take many seconds each. With
						// several workers, one does none of them while a module is Queued:
						// skipped draws wait for their modules. Pipelines not asked for
						// themselves leave at least half of the workers free while a compute
						// module is: a program whose modules are missing has the render thread
						// build them. A lone worker builds the pipelines first. A worker that
						// these limits stop always has other work, so none sleeps because of
						// them.
						const size_t limit =
						    state->next < state->items.size() ? std::max<size_t>(threads - 1u, 1u)
						                                      : threads;
						const size_t other_limit = state->next < state->compute_items
						                               ? std::max<size_t>(threads / 2u, 1u)
						                               : limit;
						if ((state->compute_building < limit &&
						     state->NextCompute(state->requested_compute, index)) ||
						    (state->compute_building < other_limit &&
						     (state->NextCompute(state->urgent_compute, index) ||
						      state->NextCompute(state->ready_compute, index)))) {
							state->compute_building++;
							job   = Job::Compute;
							found = true;
							break;
						}
						// Then a ready pipeline: its modules were needed at about this point.
						if (state->next >= state->compute_items && !state->ready_graphics.empty()) {
							index = state->ready_graphics.front();
							state->ready_graphics.pop_front();
							auto& g = state->graphics[index];
							if (g.state != GraphicsState::Ready) continue; // Taken meanwhile.
							g.state = GraphicsState::Building;
							found   = true;
							break;
						}
						if (state->next < state->items.size()) {
							index = static_cast<uint32_t>(state->next++);
							state->items[index].state = State::Building;
							state->in_flight++;
							job   = Job::Module;
							found = true;
							break;
						}
						// Modules the render thread builds can still release pipelines.
						if (state->in_flight == 0) break;
						state->changed.wait(lock);
					}
					if (!found) break;
				}
				if (job == Job::Module) {
					state->Finish(index, BuildRecipe(*graphics_ctx, state->items[index].recipe, 0));
					continue;
				}
				Pipeline pipeline;
				if (job == Job::Compute) {
					CreatePipelineInternal(*graphics_ctx, pipeline, *state->items[index].module,
					                       driver_caches, build);
					std::string report;
					{
						std::lock_guard lock(state->mutex);
						state->compute_building--;
						state->KeepCompute(index, pipeline);
						report = state->Report();
					}
					state->changed.notify_all();
					RecipeWarmup::WriteReport(report);
					continue;
				}
				CreatePipelineInternal(*graphics_ctx, pipeline, state->graphics[index].key,
				                       state->Stages(index), driver_caches, build);
				std::string report;
				{
					std::lock_guard lock(state->mutex);
					state->graphics[index].state = GraphicsState::Done;
					state->finished_graphics.push_back({state->graphics[index].key, pipeline});
					state->graphics_built += pipeline.pipeline != nullptr ? 1u : 0u;
					state->pending.fetch_add(1, std::memory_order_release);
					report = state->Report();
				}
				RecipeWarmup::WriteReport(report);
			}
			{
				std::lock_guard lock(state->mutex);
				if (--state->workers_left == 0) {
					state->pending.fetch_add(1, std::memory_order_release);
					Log::WriteToConsoleAndLog(fmt::format(
					    "Shader cache: background rebuild finished: {} modules ({} skipped), {} "
					    "compute and {} graphics pipelines in {} ms\n",
					    state->built, state->skipped, state->compute_built, state->graphics_built,
					    std::chrono::duration_cast<std::chrono::milliseconds>(
					        std::chrono::steady_clock::now() - state->start)
					        .count()));
				}
			}
			state->changed.notify_all();
		});
	}
	m_recipe_warmup = std::move(warmup);
}

void PipelineCache::AdoptRecipeCompute(uint64_t id, Pipeline pipeline, const ShaderModule& module) {
	auto [it, inserted] = m_compute_pipelines.try_emplace(id, pipeline);
	if (!inserted && it->second.pipeline == nullptr && !m_speculative_compute_builds.contains(id)) {
		// A layout without a pipeline that nothing will fill: take ours instead.
		DestroyLayouts(it->second);
		it->second = pipeline;
		inserted   = true;
	}
	if (!inserted) {
		m_graphics.device.destroyPipeline(pipeline.pipeline, nullptr);
		DestroyLayouts(pipeline);
		return;
	}
	if (it->second.unoptimized) {
		QueueOptimized(it->second, [this, copy = std::make_shared<ShaderModule>(module)](
		                               Pipeline& layouts) {
			CreatePipelineInternal(m_graphics, layouts, *copy, m_driver_caches,
			                       PipelineBuild::Optimize);
		});
	}
}

void PipelineCache::DestroyLayouts(const Pipeline& pipeline) {
	if (pipeline.pipeline_layout) m_graphics.device.destroyPipelineLayout(pipeline.pipeline_layout, nullptr);
	if (pipeline.descriptor_set_layout) {
		m_graphics.device.destroyDescriptorSetLayout(pipeline.descriptor_set_layout, nullptr);
	}
}

void PipelineCache::AdoptRecipeWarmup(const ProgramKey* only) {
	auto* warmup = m_recipe_warmup.get();
	if (warmup == nullptr || warmup->pending.load(std::memory_order_acquire) == 0) return;
	using State = RecipeWarmup::State;
	std::vector<uint32_t>                       taken;
	std::vector<RecipeWarmup::GraphicsBuilt>    graphics;
	std::vector<std::pair<uint32_t, Pipeline>> computes;
	bool                                        complete = false;
	{
		std::lock_guard lock(warmup->mutex);
		std::erase_if(warmup->finished, [&](uint32_t i) {
			auto& item = warmup->items[i];
			if (only != nullptr && !(item.recipe.key == *only)) return false;
			item.state = State::Adopted;
			taken.push_back(i);
			return true;
		});
		// A pipeline is no module pointer: it can be taken at any lookup.
		for (const auto i: warmup->finished_compute) {
			auto& item = warmup->items[i];
			if (item.compute_state != RecipeWarmup::ComputeState::Done) continue;
			item.compute_state = RecipeWarmup::ComputeState::Taken;
			computes.emplace_back(i, std::exchange(item.compute, {}));
		}
		warmup->finished_compute.clear();
		graphics.swap(warmup->finished_graphics);
		warmup->adopted += taken.size();
		complete = warmup->workers_left == 0 && warmup->finished.empty() &&
		           warmup->adopted == warmup->items.size();
		warmup->pending.store(warmup->finished.size(), std::memory_order_relaxed);
	}
	for (const auto i: taken) {
		auto& item = warmup->items[i];
		if (!item.built) continue;
		if (i < warmup->compute_items) warmup->by_id.try_emplace(item.module->id, i);
		const auto handle = item.built->module.module.module;
		if (!AdoptRecipeModule(item.recipe.key, std::move(*item.built))) {
			// The run built this module itself. Copies of it may sit in queued builds.
			m_recipe_orphans.push_back(handle);
		}
		item.built.reset();
	}
	bool created = !computes.empty();
	for (auto& [i, pipeline]: computes) {
		if (pipeline.pipeline == nullptr) {
			DestroyLayouts(pipeline);
			continue;
		}
		const auto& module = *warmup->items[i].module;
		AdoptRecipeCompute(module.id, pipeline, module);
	}
	for (auto& [key, pipeline]: graphics) {
		auto it = m_graphics_pipelines.find(key);
		if (pipeline.pipeline == nullptr) {
			// Failed: an empty slot left for this build is freed, so the next draw builds it.
			DestroyLayouts(pipeline);
			if (it != m_graphics_pipelines.end() && it->second.pipeline == nullptr &&
			    !m_async_graphics_builds.contains(key)) {
				DestroyLayouts(it->second);
				m_graphics_pipelines.erase(it);
			}
			continue;
		}
		if (it == m_graphics_pipelines.end()) {
			it = m_graphics_pipelines.emplace(key, pipeline).first;
		} else if (it->second.pipeline == nullptr && !m_async_graphics_builds.contains(key)) {
			DestroyLayouts(it->second);
			it->second = pipeline;
		} else {
			m_graphics.device.destroyPipeline(pipeline.pipeline, nullptr);
			DestroyLayouts(pipeline);
			continue;
		}
		StorePipeline(key, false);
		if (it->second.unoptimized) {
			auto copies = std::make_shared<std::array<std::optional<ShaderModule>, 4>>();
			const auto stages = warmup->Stages(warmup->graphics_index.at(key));
			for (size_t s = 0; s < stages.size(); s++) {
				if (stages[s] != nullptr) (*copies)[s] = *stages[s];
			}
			QueueOptimized(it->second, [this, key, copies](Pipeline& layouts) {
				std::array<const ShaderModule*, 4> stages {};
				for (size_t s = 0; s < stages.size(); s++) {
					if ((*copies)[s]) stages[s] = &*(*copies)[s];
				}
				CreatePipelineInternal(m_graphics, layouts, key, stages, m_driver_caches, PipelineBuild::Optimize);
			});
		}
		created = true;
	}
	if (created) CheckpointDriverCache();
	if (complete) {
		// Every recipe is in the store now: the next run rebuilds no module.
		StopRecipeWarmup();
		if (!m_store_complete) Log::WriteToConsoleAndLog("Shader cache: store complete\n");
		StoreComplete();
	}
}

bool PipelineCache::QueueRecipes(const ProgramKey& key) {
	auto* warmup = m_recipe_warmup.get();
	if (warmup == nullptr) return true;
	const auto found = warmup->by_key.find(key);
	if (found == warmup->by_key.end() || found->second.queued) return true;
	using State        = RecipeWarmup::State;
	using ComputeState = RecipeWarmup::ComputeState;
	bool ready  = true;
	bool queued = false;
	{
		std::lock_guard lock(warmup->mutex);
		for (const auto i: found->second.items) {
			auto& item = warmup->items[i];
			if (item.state < State::Done) ready = false;
			// Once per item. One being built gets its pipeline queued as urgent when it is done.
			if (std::exchange(item.urgent, true)) continue;
			if (item.state == State::Queued) {
				warmup->urgent.push_back(i);
				queued = true;
			} else if (item.compute_state == ComputeState::Queued) {
				warmup->urgent_compute.push_back(i);
				queued = true;
			}
		}
	}
	found->second.queued = ready; // All are done, and their pipelines urgent.
	if (queued) warmup->changed.notify_all();
	return ready;
}

bool PipelineCache::AwaitRecipes(const ProgramKey& key) {
	auto* warmup = m_recipe_warmup.get();
	if (warmup == nullptr) return true;
	const auto found = warmup->by_key.find(key);
	if (found == warmup->by_key.end() || found->second.taken) return true;
	using State      = RecipeWarmup::State;
	const auto& list = found->second.items;
	// A lookahead never waits: its modules are built ahead of the others, and then their compute
	// pipelines. Unless KYTY_ASYNC_GRAPHICS=0, a draw is skipped until the workers have
	// built its modules; draws are skipped for their pipelines anyway. A dispatch waits for its
	// modules: what it writes decides whether it may be skipped, and only its module tells. It
	// does not wait here for their pipelines, but without async compute builds those of the
	// modules it builds.
	if (m_speculative || (m_async_graphics && key.stage != ShaderType::Compute)) {
		if (!QueueRecipes(key)) return false;
		found->second.taken = true; // First: adopting may end the rebuild.
		AdoptRecipeWarmup(&key);
		return true;
	}
	const auto            start = std::chrono::steady_clock::now();
	std::vector<uint32_t> claimed;
	{
		std::lock_guard lock(warmup->mutex);
		for (const auto i: list) {
			if (warmup->items[i].state != State::Queued) continue;
			warmup->items[i].state = State::Building;
			warmup->in_flight++;
			claimed.push_back(i);
		}
	}
	// Not started yet: build them here, all variants at once.
	if (!claimed.empty()) {
		// Without async compute, a compute variant's pipeline too: otherwise each would be built
		// alone at its dispatch.
		std::vector<std::optional<RecipeBuilt>> results(claimed.size());
		std::vector<Pipeline>                   computes(claimed.size());
		const auto                              build = FirstBuild();
		Common::ParallelFor(claimed.size(), std::min(claimed.size(), WarmUpThreads()), [&](size_t k) {
			results[k] = BuildRecipe(m_graphics, warmup->items[claimed[k]].recipe, 0);
			if (!m_async_compute && results[k] &&
			    results[k]->module.module.info.stage == ShaderType::Compute) {
				CreatePipelineInternal(m_graphics, computes[k], results[k]->module.module,
				                       m_driver_caches, build);
			}
		});
		for (size_t k = 0; k < claimed.size(); k++) {
			warmup->Finish(claimed[k], std::move(results[k]), computes[k]);
		}
	}
	{
		std::unique_lock lock(warmup->mutex);
		warmup->changed.wait(lock, [&] {
			return std::ranges::none_of(
			    list, [&](uint32_t i) { return warmup->items[i].state == State::Building; });
		});
	}
	const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
	                    std::chrono::steady_clock::now() - start)
	                    .count();
	if (ms >= 100) {
		Log::WriteToConsoleAndLog(fmt::format(
		    "recipe modules on the render thread: {} ms, shader=0x{:016x}, {} variants, {} built here\n",
		    ms, key.hash, list.size(), claimed.size()));
	}
	// Only this key's modules: other programs may have module pointers in use.
	found->second.taken = true; // First: adopting may end the rebuild.
	AdoptRecipeWarmup(&key);
	return true;
}

PipelineCache::RecipeCompute PipelineCache::RequestRecipeCompute(uint64_t module_id) {
	auto* warmup = m_recipe_warmup.get();
	if (warmup == nullptr) return RecipeCompute::None;
	const auto found = warmup->by_id.find(module_id);
	if (found == warmup->by_id.end() || found->second >= warmup->compute_items) {
		return RecipeCompute::None;
	}
	using ComputeState = RecipeWarmup::ComputeState;
	{
		std::lock_guard lock(warmup->mutex);
		auto&           item = warmup->items[found->second];
		if (item.module && item.module->id != module_id) return RecipeCompute::None;
		switch (item.compute_state) {
			case ComputeState::None:
				// The run translated this module itself: its pipeline is the caller's to build.
				if (item.state < RecipeWarmup::State::Done) item.compute_state = ComputeState::Taken;
				return RecipeCompute::None;
			case ComputeState::Taken: return RecipeCompute::None;
			case ComputeState::Done: return RecipeCompute::Done;
			case ComputeState::Building: return RecipeCompute::Pending;
			case ComputeState::Queued: break;
		}
		if (std::exchange(item.compute_requested, true)) return RecipeCompute::Pending;
		warmup->requested_compute.push_back(found->second);
	}
	warmup->changed.notify_all();
	return RecipeCompute::Pending;
}

PipelineCache::Pipeline PipelineCache::TakeRecipeCompute(uint64_t module_id) {
	auto* warmup = m_recipe_warmup.get();
	if (warmup == nullptr) return {};
	const auto found = warmup->by_id.find(module_id);
	if (found == warmup->by_id.end() || found->second >= warmup->compute_items) return {};
	using ComputeState = RecipeWarmup::ComputeState;
	Pipeline pipeline;
	{
		std::unique_lock lock(warmup->mutex);
		auto&            item = warmup->items[found->second];
		if (item.module && item.module->id != module_id) return {};
		warmup->changed.wait(lock, [&] { return item.compute_state != ComputeState::Building; });
		item.compute_state = ComputeState::Taken;
		pipeline           = std::exchange(item.compute, {});
	}
	if (pipeline.pipeline == nullptr) {
		DestroyLayouts(pipeline);
		return {};
	}
	return pipeline;
}

bool PipelineCache::WaitForRecipeWorkers(std::chrono::milliseconds timeout) const {
	auto* warmup = m_recipe_warmup.get();
	if (warmup == nullptr) return true;
	std::unique_lock lock(warmup->mutex);
	return warmup->changed.wait_for(lock, timeout, [&] { return warmup->workers_left == 0; });
}

const char* PipelineCache::RecipeState(uint64_t module_id) const {
	auto* warmup = m_recipe_warmup.get();
	if (warmup == nullptr) return "no rebuild";
	const auto found = warmup->by_id.find(module_id);
	if (found == warmup->by_id.end()) return "no recipe";
	std::lock_guard lock(warmup->mutex);
	if (warmup->items[found->second].compute_state == RecipeWarmup::ComputeState::Queued) {
		return "recipe pipeline queued";
	}
	switch (warmup->items[found->second].state) {
		case RecipeWarmup::State::Queued: return "recipe queued";
		case RecipeWarmup::State::Building: return "recipe building";
		case RecipeWarmup::State::Done: return "recipe done";
		default: return "recipe adopted";
	}
}

bool PipelineCache::ClaimRecipeGraphics(const GraphicsPipelineKey& key) {
	auto* warmup = m_recipe_warmup.get();
	if (warmup == nullptr) return false;
	const auto found = warmup->graphics_index.find(key);
	if (found == warmup->graphics_index.end()) return false;
	using GraphicsState = RecipeWarmup::GraphicsState;
	std::lock_guard lock(warmup->mutex);
	auto&           state = warmup->graphics[found->second].state;
	switch (state) {
		case GraphicsState::Waiting:
		case GraphicsState::Ready: state = GraphicsState::Taken; return false;
		// Its draws are skipped until the next lookup takes the finished pipeline.
		case GraphicsState::Building:
		case GraphicsState::Done: return true;
		default: return false;
	}
}

void PipelineCache::StopRecipeWarmup() {
	auto warmup = std::move(m_recipe_warmup);
	if (warmup == nullptr) return;
	{
		std::lock_guard lock(warmup->mutex);
		warmup->stop = true;
	}
	warmup->changed.notify_all();
	for (auto& worker: warmup->workers) worker.join();
	// What was never adopted. A queued optimized build of an adopted pipeline may still
	// use such a module, so modules go with the orphans, destroyed after the optimizer stops.
	for (auto& item: warmup->items) {
		if (item.built) m_recipe_orphans.push_back(item.built->module.module.module);
		if (item.compute.pipeline != nullptr) {
			m_graphics.device.destroyPipeline(item.compute.pipeline, nullptr);
		}
		DestroyLayouts(item.compute);
	}
	for (auto& built: warmup->finished_graphics) {
		if (built.pipeline.pipeline != nullptr) m_graphics.device.destroyPipeline(built.pipeline.pipeline, nullptr);
		DestroyLayouts(built.pipeline);
	}
}

PipelineCache::ModuleMap PipelineCache::MapModules() const {
	ModuleMap modules {{0, nullptr}};
	for (const auto& program: m_program_cache | std::views::values) {
		for (const auto& module: program.modules) {
			modules.emplace(module.id, &module);
		}
	}
	return modules;
}

bool PipelineCache::CreateGraphicsPipeline(Pipeline& pipeline, const GraphicsPipelineKey& key,
                                           const ModuleMap& modules, PipelineBuild build) {
	std::array<const ShaderModule*, 4> stages {};
	for (size_t i = 0; i < stages.size(); i++) {
		const auto found = modules.find(key.stage_ids[i]);
		if (found == modules.end()) {
			return false;
		}
		stages[i] = found->second;
	}
	CreatePipelineInternal(m_graphics, pipeline, key, stages, m_driver_caches,
	                       build);
	return true;
}

} // namespace Libs::Graphics
