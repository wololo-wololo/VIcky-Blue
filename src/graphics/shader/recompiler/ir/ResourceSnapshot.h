#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_RESOURCESNAPSHOT_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_RESOURCESNAPSHOT_H_

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <new>
#include <utility>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::IR {

struct DescriptorValue {
	std::array<uint32_t, 8> dwords      = {};
	uint32_t                dword_count = 0;

	bool operator==(const DescriptorValue& other) const {
		return dword_count == other.dword_count && dwords == other.dwords;
	}
};

enum class UniformFillKind { None, Buffer, Image };

struct UniformFill {
	UniformFillKind          kind         = UniformFillKind::None;
	uint32_t                 resource     = 0;
	std::array<uint32_t, 3> group_stride {};
	uint32_t                 words        = 0;
	uint32_t                 value        = 0;
	uint32_t                 bounded_elements = 0;

	bool operator==(const UniformFill&) const = default;
};

// Resize() leaves new words as the memory has them (a big table's words stay from the last call).
template <typename T>
struct KeepAllocator: std::allocator<T> {
	template <typename U>
	struct rebind {
		using other = KeepAllocator<U>;
	};
	KeepAllocator() = default;
	template <typename U>
	KeepAllocator(const KeepAllocator<U>&) noexcept {}
	template <typename U>
	void construct(U* p) noexcept {
		::new (static_cast<void*>(p)) U;
	}
	template <typename U, typename... Args>
	void construct(U* p, Args&&... args) {
		::new (static_cast<void*>(p)) U(std::forward<Args>(args)...);
	}
};
using FlatWords = std::vector<uint32_t, KeepAllocator<uint32_t>>;
inline bool operator==(const FlatWords& a, const std::vector<uint32_t>& b) {
	return std::equal(a.begin(), a.end(), b.begin(), b.end());
}

struct ResourceSnapshot {
	std::vector<DescriptorValue> buffers;
	std::vector<DescriptorValue> images;
	std::vector<DescriptorValue> samplers;
	FlatWords                    flattened_srt;
	std::vector<uint32_t>        user_data;
	std::vector<std::pair<uint64_t, uint64_t>> specialization_reads;
	UniformFill                 uniform_fill;
	// Names the content of buffers[tail_first..] (a big table's candidates) and of the same
	// entries of the specialization; unique in the process. 0: not known.
	uint64_t                    tail_generation = 0;
	uint32_t                    tail_first      = 0;
	// With tail_generation, the words of the table in flattened_srt.
	uint32_t                    tail_offset     = 0;
	uint32_t                    tail_words      = 0;
};

} // namespace Libs::Graphics::ShaderRecompiler::IR

#endif // EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_RESOURCESNAPSHOT_H_
