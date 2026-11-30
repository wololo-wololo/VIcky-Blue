#ifndef KYTY_COMMON_RANGEJOURNAL_H_
#define KYTY_COMMON_RANGEJOURNAL_H_

#include <cstddef>
#include <cstdint>
#include <vector>

namespace Common {

// The last address ranges that changed, numbered from 1 on. Head() is the number of the next one, so a
// reader that keeps Head() can ask later whether a change since then touched its range. One thread.
class RangeJournal {
public:
	static constexpr uint64_t SIZE = 4096;

	[[nodiscard]] uint64_t Head() const noexcept { return m_head; }

	void Push(uint64_t address, uint64_t size) noexcept {
		m_ranges[static_cast<size_t>(m_head % SIZE)] = {address, size};
		++m_head;
	}

	// Whether the changes from `since` on are all still here.
	[[nodiscard]] bool Reaches(uint64_t since) const noexcept { return since != 0 && since <= m_head && m_head - since <= SIZE; }

	// Whether one of the changes from `since` on overlaps the range. Reaches(since) holds.
	[[nodiscard]] bool Touches(uint64_t since, uint64_t address, uint64_t size) const noexcept {
		for (auto index = since; index < m_head; ++index) {
			const auto& range = m_ranges[static_cast<size_t>(index % SIZE)];
			if (range.address < address + size && address < range.address + range.size) return true;
		}
		return false;
	}

private:
	struct Range {
		uint64_t address = 0;
		uint64_t size    = 0;
	};
	uint64_t                  m_head = 1;
	// On the heap: the journal is part of objects that can live on the stack.
	std::vector<Range>      m_ranges = std::vector<Range>(SIZE);
};

} // namespace Common

#endif // KYTY_COMMON_RANGEJOURNAL_H_
