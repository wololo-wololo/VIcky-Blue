#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_TABLEWATCH_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_TABLEWATCH_H_

#include "common/logging/log.h"
#include "common/stallReport.h"
#include "graphics/host_gpu/accessBitmap.h"
#include "graphics/host_gpu/pageManager.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fmt/format.h>
#include <mutex>
#include <vector>

namespace Libs::Graphics {

// Big descriptor tables that the CPU seldom writes. Their pages are write-protected (a page
// watcher, as the image heap does for its tables), so a call knows without a read that the bytes are
// the ones of the last call. A table that changes at more than half of its calls is left for 2000 calls.
// KYTY_TABLE_WATCH=0: off.
class TableWatch {
public:
	static TableWatch& Get() {
		static TableWatch watch;
		return watch;
	}
	static bool Enabled() {
		static const bool on = [] {
			const char* value = std::getenv("KYTY_TABLE_WATCH");
			return value == nullptr || *value != '0';
		}();
		return on;
	}

	// The range is mapped and has no GPU-dirty bytes. GPU thread.
	uint64_t Version(PageManager& pages, uint64_t address, uint64_t size) {
		std::scoped_lock lock {m_mutex};
		Report();
		++m_calls;
		auto found = std::ranges::find_if(m_tables, [&](const Table& t) { return t.address == address && t.size == size; });
		if (found == m_tables.end()) {
			if (m_tables.size() >= MAX_TABLES) {
				auto old = std::ranges::min_element(m_tables, {}, &Table::used);
				Unwatch(pages, *old);
				m_tables.erase(old);
				++m_evicted;
			}
			const auto first = address / PAGE, last = (address + size - 1u) / PAGE;
			m_tables.push_back({.address = address, .size = size, .first = first,
			                    .dirty = std::vector<uint8_t>(static_cast<size_t>(last - first + 1u), uint8_t {1})});
			found = m_tables.end() - 1;
			UpdateBounds();
		}
		auto& table = *found;
		table.used  = ++m_use;
		if (table.rest != 0u) {
			--table.rest;
			++m_rests;
			return 0;
		}
		++table.calls;
		bool changed = table.version == 0u || table.written;
		if (table.any) {
			for (size_t i = 0; i < table.dirty.size();) {
				if (table.dirty[i] == 0u) {
					++i;
					continue;
				}
				const auto begin = i;
				while (i < table.dirty.size() && table.dirty[i] != 0u) table.dirty[i++] = 0u;
				pages.UpdatePageWatchers<true>((table.first + begin) * PAGE, (i - begin) * PAGE);
			}
			table.any = false;
			changed   = true;
		}
		table.written = false;
		if (changed) {
			table.version = ++m_version;
			++table.changes;
			++m_changes;
		}
		if (table.calls >= 64u) {
			if (table.changes * 2u > table.calls) {
				Unwatch(pages, table);
				table.rest = 2000u;
				++m_stops;
			}
			table.calls = table.changes = 0u;
			if (table.rest != 0u) return 0;
		}
		return table.version;
	}

	// A CPU write (before it, on a fault).
	void InvalidateMemory(PageManager& pages, uint64_t address, uint64_t size) {
		if (Outside(address, size)) return;
		std::scoped_lock lock {m_mutex};
		for (auto& table: m_tables) {
			const auto begin = std::max(address / PAGE, table.first);
			const auto end   = std::min((address + size - 1u) / PAGE + 1u, table.first + table.dirty.size());
			for (auto page = begin; page < end; ++page) {
				auto& dirty = table.dirty[static_cast<size_t>(page - table.first)];
				if (dirty != 0u) continue;
				dirty     = 1u;
				table.any = true;
				pages.UpdatePageWatchers<false>(page * PAGE, PAGE);
			}
		}
	}
	// A write that does not fault.
	void BackingWritten(uint64_t address, uint64_t size) noexcept {
		if (Outside(address, size)) return;
		std::scoped_lock lock {m_mutex};
		for (auto& table: m_tables) {
			if (address < table.address + table.size && table.address < address + size) table.written = true;
		}
	}
	void UnmapMemory(PageManager& pages, uint64_t address, uint64_t size) {
		std::scoped_lock lock {m_mutex};
		std::erase_if(m_tables, [&](Table& table) {
			if (address >= (table.first + table.dirty.size()) * PAGE || table.first * PAGE >= address + size) return false;
			Unwatch(pages, table);
			return true;
		});
		UpdateBounds();
	}

private:
	static constexpr uint64_t PAGE       = 4096;
	static constexpr size_t   MAX_TABLES = 64;
	struct Table {
		uint64_t             address = 0, size = 0, first = 0;
		std::vector<uint8_t> dirty; // Not watched.
		bool                 any     = true;
		bool                 written = false;
		uint64_t             version = 0;
		uint64_t             used    = 0;
		uint32_t             calls = 0, changes = 0, rest = 0;
	};

	[[nodiscard]] bool Outside(uint64_t address, uint64_t size) const noexcept {
		return size == 0 || address >= m_high.load(std::memory_order_acquire) ||
		       address + size <= m_low.load(std::memory_order_acquire);
	}
	void Unwatch(PageManager& pages, Table& table) {
		for (size_t i = 0; i < table.dirty.size(); ++i) {
			if (table.dirty[i] != 0u) continue;
			table.dirty[i] = 1u;
			pages.UpdatePageWatchers<false>((table.first + i) * PAGE, PAGE);
		}
		table.any = true;
	}
	void UpdateBounds() {
		uint64_t low = UINT64_MAX, high = 0;
		for (const auto& table: m_tables) {
			low  = std::min(low, table.first * PAGE);
			high = std::max(high, (table.first + table.dirty.size()) * PAGE);
		}
		m_low.store(low, std::memory_order_release);
		m_high.store(high, std::memory_order_release);
	}
	void Report() {
		const auto now = Common::StallReport::FastTime();
		if (now - m_report < std::chrono::seconds(5)) return;
		m_report = now;
		Log::WriteToConsoleAndLog(fmt::format("TABLEWATCH {} tables, {} calls: {} changed, {} at rest, {} stops, {} evicted\n",
		                                      m_tables.size(), m_calls, m_changes, m_rests, m_stops, m_evicted));
		m_calls = m_changes = m_rests = m_stops = m_evicted = 0;
	}

	std::mutex                            m_mutex;
	std::vector<Table>                    m_tables;
	std::atomic<uint64_t>                 m_low {UINT64_MAX}, m_high {0};
	uint64_t                              m_version = 0, m_use = 0;
	uint64_t                              m_calls = 0, m_changes = 0, m_rests = 0, m_stops = 0, m_evicted = 0;
	std::chrono::steady_clock::time_point m_report = Common::StallReport::FastTime();
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_TABLEWATCH_H_
