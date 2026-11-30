#ifndef KYTY_COMMON_STABLEORDINALS_H_
#define KYTY_COMMON_STABLEORDINALS_H_

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace Common {

// Numbers 1..capacity for values, with use counts. A value keeps its number while it has a use. A number
// without uses goes to the next new value; its old value can come back to it until then.
template <typename Value, typename Hash>
class StableOrdinals {
public:
	[[nodiscard]] bool Empty() const noexcept { return m_slots.empty(); }

	void Clear() {
		m_slots.clear();
		m_free.clear();
		m_numbers.clear();
	}

	void Begin(uint32_t capacity) {
		Clear();
		m_slots.resize(size_t {capacity} + 1u);
		m_numbers.reserve(capacity);
	}

	// A use of a value that has this number. False when value and number do not agree.
	[[nodiscard]] bool Seed(const Value& value, uint32_t number) {
		if (number == 0 || number >= m_slots.size()) return false;
		auto& slot = m_slots[number];
		if (slot.uses == 0) {
			if (!m_numbers.emplace(value, number).second) return false;
			slot.value = value;
			slot.named = true;
		} else if (!(slot.value == value)) {
			return false;
		}
		++slot.uses;
		return true;
	}

	// After the seeds: the numbers without uses, lowest first out.
	void Ready() {
		for (auto number = static_cast<uint32_t>(m_slots.size()); number-- > 1u;) {
			if (m_slots[number].uses == 0) m_free.push_back(number);
		}
	}

	[[nodiscard]] bool Release(uint32_t number) {
		if (number == 0 || number >= m_slots.size() || m_slots[number].uses == 0) return false;
		if (--m_slots[number].uses == 0) m_free.push_back(number);
		return true;
	}

	// 0: all numbers are in use.
	[[nodiscard]] uint32_t Acquire(const Value& value) {
		if (const auto found = m_numbers.find(value); found != m_numbers.end()) {
			++m_slots[found->second].uses;
			return found->second;
		}
		while (!m_free.empty()) {
			const auto number = m_free.back();
			m_free.pop_back();
			auto& slot = m_slots[number];
			if (slot.uses != 0) continue; // Its value came back.
			if (slot.named) m_numbers.erase(slot.value);
			slot = {.value = value, .uses = 1, .named = true};
			m_numbers.emplace(value, number);
			return number;
		}
		return 0;
	}

	// The value of a number, or nullptr while it has no use.
	[[nodiscard]] const Value* Find(uint32_t number) const {
		return number < m_slots.size() && m_slots[number].uses != 0 ? &m_slots[number].value : nullptr;
	}

private:
	struct Slot {
		Value    value {};
		uint32_t uses  = 0;
		bool     named = false;
	};
	std::vector<Slot>                         m_slots; // [0] is not used.
	std::vector<uint32_t>                     m_free;  // Can hold numbers that came back to use.
	std::unordered_map<Value, uint32_t, Hash> m_numbers;
};

} // namespace Common

#endif // KYTY_COMMON_STABLEORDINALS_H_
