#ifndef KYTY_COMMON_SERIALINDEX_H_
#define KYTY_COMMON_SERIALINDEX_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <unordered_map>
#include <vector>

namespace Common {

// Maps a 64-bit serial to the element indices that hold it, so a lookup by serial does not scan
// every element. The owner calls Add when an element takes a serial and Remove when it drops it;
// several elements can hold one serial.
class SerialIndex {
public:
	// Adds index under serial; adding a pair that is already there does nothing.
	void Add(uint64_t serial, uint32_t index) {
		auto& indices = m_map[serial];
		if (std::ranges::find(indices, index) == indices.end()) indices.push_back(index);
	}
	// Removes the pair if it is there.
	void Remove(uint64_t serial, uint32_t index) {
		const auto found = m_map.find(serial);
		if (found == m_map.end()) return;
		std::erase(found->second, index);
		if (found->second.empty()) m_map.erase(found);
	}
	// Appends the indices of the serial of every item in range (proj gives it) to out, then sorts
	// out and drops duplicates.
	template <typename Range, typename Proj = std::identity>
	void Collect(const Range& range, std::vector<uint32_t>& out, Proj proj = {}) const {
		for (const auto& item: range) {
			const uint64_t serial = std::invoke(proj, item);
			if (const auto found = m_map.find(serial); found != m_map.end()) {
				out.insert(out.end(), found->second.begin(), found->second.end());
			}
		}
		std::ranges::sort(out);
		out.erase(std::ranges::unique(out).begin(), out.end());
	}
	// Serials with at least one index.
	[[nodiscard]] size_t Serials() const { return m_map.size(); }
	void                 Clear() { m_map.clear(); }

private:
	std::unordered_map<uint64_t, std::vector<uint32_t>> m_map;
};

} // namespace Common

#endif // KYTY_COMMON_SERIALINDEX_H_
