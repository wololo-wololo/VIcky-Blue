#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RANGESET_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RANGESET_H_

#include "common/assert.h"

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace Libs::Graphics {

class RangeSet final {
public:
	void Add(uint64_t address, uint64_t size) {
		const auto end = End(address, size);
		if (m_ranges.empty()) {
			m_ranges.emplace_back(address, end);
			return;
		}
		// Fast path for monotonically increasing or repeated tail additions.
		if (auto& back = m_ranges.back(); address >= back.first) {
			if (address <= back.second) {
				if (end > back.second) {
					back.second = end;
				}
				return;
			}
			m_ranges.emplace_back(address, end);
			return;
		}

		// First range whose end >= address (can merge with [address, end)).
		auto it = std::lower_bound(m_ranges.begin(), m_ranges.end(), address,
		                           [](const Range& r, uint64_t addr) { return r.second < addr; });
		if (it == m_ranges.end() || it->first > end) {
			m_ranges.emplace(it, address, end);
			return;
		}
		if (it->first <= address && it->second >= end) {
			return;
		}
		it->first  = std::min(it->first, address);
		it->second = std::max(it->second, end);

		auto merge_end = it + 1;
		while (merge_end != m_ranges.end() && merge_end->first <= it->second) {
			it->second = std::max(it->second, merge_end->second);
			++merge_end;
		}
		if (merge_end != it + 1) {
			m_ranges.erase(it + 1, merge_end);
		}
	}

	void Subtract(uint64_t address, uint64_t size) {
		const auto end = End(address, size);
		if (m_ranges.empty() || end <= m_ranges.front().first || address >= m_ranges.back().second) {
			return;
		}
		auto it = std::lower_bound(m_ranges.begin(), m_ranges.end(), address,
		                           [](const Range& r, uint64_t addr) { return r.second <= addr; });
		if (it == m_ranges.end() || it->first >= end) {
			return;
		}
		// Single interval strictly split into two pieces.
		if (it->first < address && it->second > end) {
			const auto tail_end = it->second;
			it->second          = address;
			m_ranges.emplace(it + 1, end, tail_end);
			return;
		}
		// Trim left partial overlap in-place.
		if (it->first < address) {
			it->second = address;
			++it;
		}
		auto erase_begin = it;
		while (it != m_ranges.end() && it->second <= end) {
			++it;
		}
		// Trim right partial overlap in-place.
		if (it != m_ranges.end() && it->first < end) {
			it->first = end;
		}
		if (erase_begin != it) {
			m_ranges.erase(erase_begin, it);
		}
	}

	template <typename Func>
	void ForEach(Func&& func) const {
		for (const auto& [begin, end]: m_ranges) {
			func(begin, end);
		}
	}

	[[nodiscard]] bool Intersects(uint64_t address, uint64_t size) const {
		const auto end = End(address, size);
		if (m_ranges.empty() || end <= m_ranges.front().first || address >= m_ranges.back().second) {
			return false;
		}
		const auto it =
		    std::lower_bound(m_ranges.begin(), m_ranges.end(), address,
		                     [](const Range& r, uint64_t addr) { return r.second <= addr; });
		return it != m_ranges.end() && it->first < end;
	}

	[[nodiscard]] bool Contains(uint64_t address, uint64_t size) const {
		const auto end = End(address, size);
		if (m_ranges.empty() || address < m_ranges.front().first || end > m_ranges.back().second) {
			return false;
		}
		const auto it =
		    std::lower_bound(m_ranges.begin(), m_ranges.end(), address,
		                     [](const Range& r, uint64_t addr) { return r.second <= addr; });
		return it != m_ranges.end() && it->first <= address && it->second >= end;
	}

	template <typename Func>
	void ForEachInRange(uint64_t address, uint64_t size, Func&& func) const {
		const auto end = End(address, size);
		if (m_ranges.empty() || end <= m_ranges.front().first || address >= m_ranges.back().second) {
			return;
		}
		auto it = std::lower_bound(m_ranges.begin(), m_ranges.end(), address,
		                           [](const Range& r, uint64_t addr) { return r.second <= addr; });
		for (; it != m_ranges.end() && it->first < end; ++it) {
			const auto begin = std::max(address, it->first);
			const auto last  = std::min(end, it->second);
			if (begin < last) {
				func(begin, last);
			}
		}
	}

	// Calls func(item, begin, end) for the parts of each item's [begin, end) that are not in the set,
	// in ascending order. The items are sorted and disjoint, and func must not change the set.
	// O(items + ranges).
	template <typename Items, typename Func>
	void ForEachGap(const Items& items, Func&& func) const {
		auto it = m_ranges.begin();
		for (const auto& item: items) {
			auto at = item.begin;
			while (it != m_ranges.end() && it->second <= at) {
				++it;
			}
			// The last range can also reach the next item, so it stays current.
			for (auto next = it; at < item.end; ++next) {
				if (next == m_ranges.end() || next->first >= item.end) {
					func(item, at, item.end);
					break;
				}
				if (next->first > at) {
					func(item, at, next->first);
				}
				at = next->second;
				it = next;
			}
		}
	}

	// Adds every item's [begin, end). The items are sorted and disjoint. O(items + ranges).
	template <typename Items>
	void AddSorted(const Items& items) {
		if (items.empty()) {
			return;
		}
		std::vector<Range> all;
		all.reserve(m_ranges.size() + items.size());
		const auto append = [&all](uint64_t begin, uint64_t end) {
			if (!all.empty() && begin <= all.back().second) {
				all.back().second = std::max(all.back().second, end);
			} else {
				all.emplace_back(begin, end);
			}
		};
		auto range = m_ranges.begin();
		for (const auto& item: items) {
			for (; range != m_ranges.end() && range->first < item.begin; ++range) {
				append(range->first, range->second);
			}
			append(item.begin, item.end);
		}
		for (; range != m_ranges.end(); ++range) {
			append(range->first, range->second);
		}
		m_ranges.swap(all);
	}

	// Subtracts every item's [begin, end). The items are sorted and disjoint. O(items + ranges).
	template <typename Items>
	void SubtractSorted(const Items& items) {
		if (m_ranges.empty()) {
			return;
		}
		std::vector<Range> left;
		left.reserve(m_ranges.size());
		auto item = items.begin();
		for (const auto& [begin, end]: m_ranges) {
			auto at = begin;
			while (item != items.end() && item->end <= at) {
				++item;
			}
			for (auto next = item; next != items.end() && next->begin < end; ++next) {
				if (next->begin > at) {
					left.emplace_back(at, next->begin);
				}
				at   = std::max(at, next->end);
				item = next;
			}
			if (at < end) {
				left.emplace_back(at, end);
			}
		}
		m_ranges.swap(left);
	}

	[[nodiscard]] bool Empty() const { return m_ranges.empty(); }

	bool operator==(const RangeSet& other) const = default;

private:
	using Range = std::pair<uint64_t, uint64_t>;

	static uint64_t End(uint64_t address, uint64_t size) {
		if (size == 0 || size > UINT64_MAX - address) {
			EXIT("invalid range-set address or size\n");
		}
		return address + size;
	}

	std::vector<Range> m_ranges;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RANGESET_H_
