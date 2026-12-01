#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_KEPTTABLE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_KEPTTABLE_H_

#include "common/assert.h"
#include "common/slotVector.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

namespace Libs::Graphics {

// The guest ranges of the last SIZE cached buffers that were added or removed. GPU thread only.
class BufferChangeLog final {
public:
	static constexpr uint64_t SIZE = 4096;

	struct Change {
		uint64_t begin = 0;
		uint64_t end   = 0;
	};

	void Add(uint64_t begin, uint64_t end) { m_changes[m_head++ % SIZE] = {begin, end}; }

	[[nodiscard]] uint64_t Head() const noexcept { return m_head; }
	// Whether the log still holds every change since `position`.
	[[nodiscard]] bool Reaches(uint64_t position) const noexcept {
		return position <= m_head && m_head - position <= SIZE;
	}
	[[nodiscard]] const Change& At(uint64_t position) const noexcept {
		return m_changes[position % SIZE];
	}

private:
	std::array<Change, SIZE> m_changes {};
	uint64_t                 m_head = 0;
};

// A guest range that a dispatch can write, inside one cached buffer.
struct BufferWrite {
	uint64_t       begin = 0;
	uint64_t       end   = 0;
	Common::SlotId id;
};

// Where the bound rows of a written buffer table are, by address. Cached buffers own whole pages,
// so rows that are connected through shared pages are always in one buffer: a group. While one
// buffer covers a group, finding its rows one at a time would change nothing, so a group needs one
// lookup. Otherwise its rows are found one at a time in table order, as without a kept table: the
// order decides how large the buffers get, and later work can depend on that.
class TableRanges final {
public:
	struct Row {
		uint64_t address = 0;
		uint64_t size    = 0;
		uint32_t index   = 0; // In the table.
	};

	// cover(address, size) returns the buffer that holds the range, or none, and changes nothing.
	// find(address, size) makes sure that a buffer holds it, and can add and remove buffers.
	// bind(row, id) runs for the rows whose buffer can have changed, once all lookups are done.
	// `page_size` is that of the cached buffers. O(n log n).
	template <typename Cover, typename Find, typename Bind>
	void Build(std::vector<Row> rows, uint64_t page_size, const BufferChangeLog& log,
	           Cover&& cover, Find&& find, Bind&& bind) {
		m_rows = std::move(rows);
		std::ranges::sort(m_rows, [](const Row& a, const Row& b) {
			return a.address != b.address ? a.address < b.address : a.index < b.index;
		});
		m_groups.clear();
		m_writes.clear();
		m_bases.clear();
		for (uint32_t i = 0; i < m_rows.size(); ++i) {
			const auto begin = m_rows[i].address;
			const auto end   = begin + m_rows[i].size;
			if (m_bases.empty() || m_bases.back() != begin) {
				m_bases.push_back(begin);
			}
			if (m_groups.empty() ||
			    begin / page_size > (m_groups.back().end - 1u) / page_size) {
				m_groups.push_back({begin, end, i, static_cast<uint32_t>(m_writes.size()),
				                    m_rows[i].index});
				m_writes.push_back({begin, end, {}});
				continue;
			}
			m_groups.back().end         = std::max(m_groups.back().end, end);
			m_groups.back().first_index = std::min(m_groups.back().first_index, m_rows[i].index);
			if (begin <= m_writes.back().end) {
				m_writes.back().end = std::max(m_writes.back().end, end);
			} else {
				m_writes.push_back({begin, end, {}});
			}
		}
		m_order.resize(m_groups.size());
		std::iota(m_order.begin(), m_order.end(), 0u);
		std::ranges::sort(m_order, {}, [this](uint32_t i) { return m_groups[i].first_index; });
		m_buffers.clear();
		m_built = false;
		Refresh(log, cover, find, bind);
	}

	// Looks up again only the groups that buffer changes since the last call overlap, or all of them
	// when the log no longer holds these changes. O(c log(c n) + g log g) for c changes and the g
	// groups they overlap, plus O(r log r) for the r rows of the groups that no buffer covers and
	// the rows to bind. If any group's buffer changed, listing the buffers adds O(n log n) for all n
	// groups. A new buffer covers all that it replaces, so a later pass finds no rows.
	template <typename Cover, typename Find, typename Bind>
	void Refresh(const BufferChangeLog& log, Cover&& cover, Find&& find, Bind&& bind) {
		constexpr int MaxPasses = 8;
		m_changed.clear();
		bool moved = false;
		for (int pass = 0; pass <= MaxPasses; ++pass) {
			const auto head = log.Head();
			if (m_built && m_position == head) {
				if (moved) {
					ListBuffers();
				}
				MakeSet(m_changed);
				for (const auto index: m_changed) {
					BindGroup(index, bind);
				}
				return;
			}
			m_lookups.clear();
			if (!m_built || !log.Reaches(m_position)) {
				for (uint32_t index = 0; index < m_groups.size(); ++index) {
					m_lookups.push_back(index);
				}
			} else {
				// Changes can overlap the same groups many times, so merge their spans first.
				m_spans.clear();
				for (auto position = m_position; position != head; ++position) {
					const auto& change = log.At(position);
					const auto  first  = std::ranges::partition_point(
					    m_groups, [&](const Group& g) { return g.end <= change.begin; });
					const auto last = std::partition_point(
					    first, m_groups.end(), [&](const Group& g) { return g.begin < change.end; });
					if (first != last) {
						m_spans.emplace_back(static_cast<uint32_t>(first - m_groups.begin()),
						                     static_cast<uint32_t>(last - m_groups.begin()));
					}
				}
				std::ranges::sort(m_spans);
				uint32_t next = 0;
				for (const auto& [first, last]: m_spans) {
					for (next = std::max(next, first); next < last; ++next) {
						m_lookups.push_back(next);
					}
				}
			}
			m_missing.clear();
			for (const auto index: m_lookups) {
				auto& group = m_groups[index];
				const auto id = cover(group.begin, group.end - group.begin);
				moved |= id != group.id;
				group.id = id;
				if (!group.id) {
					const auto end = EndRow(index);
					for (auto row = group.first_row; row < end; ++row) {
						m_missing.push_back(row);
					}
				}
			}
			std::ranges::sort(m_missing, {}, [this](uint32_t row) { return m_rows[row].index; });
			for (const auto row: m_missing) {
				(void)find(m_rows[row].address, m_rows[row].size);
			}
			m_changed.insert(m_changed.end(), m_lookups.begin(), m_lookups.end());
			// The lookups can change buffers too, so the next pass starts before them.
			m_position = head;
			m_built    = true;
		}
		EXIT("buffer table lookups keep changing buffers\n");
	}

	[[nodiscard]] const std::vector<Row>& Rows() const noexcept { return m_rows; }
	// Rows that overlap or touch in one group share a range. Sorted and disjoint.
	[[nodiscard]] const std::vector<BufferWrite>& Writes() const noexcept { return m_writes; }
	// The distinct buffers, by their first row in the table.
	[[nodiscard]] const std::vector<Common::SlotId>& Buffers() const noexcept { return m_buffers; }
	// The distinct row addresses, ascending.
	[[nodiscard]] const std::vector<uint64_t>& Bases() const noexcept { return m_bases; }

private:
	friend struct TableRangesTestAccess;

	struct Group {
		uint64_t       begin       = 0;
		uint64_t       end         = 0;
		uint32_t       first_row   = 0;
		uint32_t       first_write = 0;
		uint32_t       first_index = 0; // The lowest index of its rows.
		Common::SlotId id          = {};
	};

	static void MakeSet(std::vector<uint32_t>& indices) {
		std::ranges::sort(indices);
		indices.erase(std::unique(indices.begin(), indices.end()), indices.end());
	}

	void ListBuffers() {
		m_spans.clear();
		for (uint32_t i = 0; i < m_order.size(); ++i) {
			m_spans.emplace_back(m_groups[m_order[i]].id.index, i);
		}
		std::ranges::sort(m_spans);
		const auto same = std::ranges::unique(m_spans, {}, &std::pair<uint32_t, uint32_t>::first);
		m_spans.erase(same.begin(), same.end());
		std::ranges::sort(m_spans, {}, &std::pair<uint32_t, uint32_t>::second);
		m_buffers.clear();
		for (const auto& [id, position]: m_spans) {
			m_buffers.emplace_back(id);
		}
	}

	[[nodiscard]] uint32_t EndRow(uint32_t index) const {
		return index + 1u == m_groups.size() ? static_cast<uint32_t>(m_rows.size())
		                                     : m_groups[index + 1u].first_row;
	}

	template <typename Bind>
	void BindGroup(uint32_t index, Bind& bind) {
		const auto& group = m_groups[index];
		const bool  last  = index + 1u == m_groups.size();
		const auto  rows  = EndRow(index);
		const auto  writes = last ? m_writes.size() : m_groups[index + 1u].first_write;
		for (size_t i = group.first_row; i < rows; ++i) {
			bind(std::as_const(m_rows[i]), group.id);
		}
		for (size_t i = group.first_write; i < writes; ++i) {
			m_writes[i].id = group.id;
		}
	}

	std::vector<Row>         m_rows;
	std::vector<Group>       m_groups;
	std::vector<BufferWrite> m_writes;
	std::vector<uint64_t>    m_bases;
	std::vector<uint32_t>    m_order; // Groups by first_index.
	std::vector<Common::SlotId> m_buffers;
	std::vector<std::pair<uint32_t, uint32_t>> m_spans; // Scratch.
	std::vector<uint32_t>    m_lookups; // Groups to look up in a pass.
	std::vector<uint32_t>    m_missing; // Rows of groups that no buffer covers.
	std::vector<uint32_t>    m_changed; // Groups to bind after the last pass.
	uint64_t                 m_position = 0; // In the log.
	bool                     m_built    = false;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_KEPTTABLE_H_
