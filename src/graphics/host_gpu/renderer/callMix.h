#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CALLMIX_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CALLMIX_H_

#include "common/logging/log.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fmt/format.h>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics {

// KYTY_CALL_MIX=1: which shaders the calls use: calls, time on the GPU thread (all of it), groups.
// GPU thread only.
class CallMix {
public:
	static bool Enabled() {
		static const bool on = [] {
			const char* value = std::getenv("KYTY_CALL_MIX");
			return value != nullptr && *value == '1';
		}();
		return on;
	}
	// From here to the end of the scope. kind: D dispatch, I indirect dispatch, A draw, B indirect draw,
	// X indexed draw, Y indexed indirect draw. hash: set when known; 0 = the call ended before.
	struct Scope {
		explicit Scope(char call_kind): kind(call_kind) {
			if (Enabled()) start = std::chrono::steady_clock::now();
		}
		~Scope() {
			if (Enabled()) Get().Note(*this);
		}
		char                                  kind;
		uint64_t                              hash   = 0;
		uint64_t                              groups = 0;
		std::chrono::steady_clock::time_point start {};
	};

private:
	struct Entry {
		uint64_t calls = 0, groups = 0, ones = 0;
		int64_t  ns = 0;
	};
	static CallMix& Get() {
		static CallMix mix;
		return mix;
	}
	void Note(const Scope& scope) {
		const auto now   = std::chrono::steady_clock::now();
		auto&      entry = m_entries[scope.hash * 8u + (static_cast<uint64_t>(scope.kind) & 7u)];
		++entry.calls;
		entry.groups += scope.groups;
		entry.ones += scope.groups == 1u;
		entry.ns += (now - scope.start).count();
		m_kinds[static_cast<uint8_t>(scope.kind) & 127u].calls += 1;
		m_kinds[static_cast<uint8_t>(scope.kind) & 127u].ns += (now - scope.start).count();
		m_names[scope.hash * 8u + (static_cast<uint64_t>(scope.kind) & 7u)] = {scope.kind, scope.hash};
		if (now - m_report < std::chrono::seconds(5)) return;
		m_report = now;
		std::string text = "CALLMIX";
		for (int i = 0; i < 128; ++i) {
			if (m_kinds[i].calls != 0) text += fmt::format(" {} {} calls {:.0f} ms,", static_cast<char>(i), m_kinds[i].calls, m_kinds[i].ns / 1e6);
			m_kinds[i] = {};
		}
		std::vector<std::pair<uint64_t, Entry>> all(m_entries.begin(), m_entries.end());
		const auto list = [&](const char* name, size_t count, auto&& weight) {
			count = std::min(count, all.size());
			std::partial_sort(all.begin(), all.begin() + static_cast<ptrdiff_t>(count), all.end(),
			                  [&](const auto& a, const auto& b) { return weight(a.second) > weight(b.second); });
			text += name;
			for (size_t i = 0; i < count; ++i) {
				const auto& [kind, hash] = m_names[all[i].first];
				const auto& e            = all[i].second;
				text += fmt::format(" {} {:016x} {}x {:.0f} ms groups {} ones {};", kind, hash, e.calls, e.ns / 1e6, e.groups, e.ones);
			}
		};
		list(" | by calls:", 30, [](const Entry& e) { return static_cast<int64_t>(e.calls); });
		list(" | by time:", 40, [](const Entry& e) { return e.ns; });
		Log::WriteToConsoleAndLog(text + fmt::format(" | {} programs\n", all.size()));
		m_entries.clear();
		m_names.clear();
	}

	std::unordered_map<uint64_t, Entry>                     m_entries;
	std::unordered_map<uint64_t, std::pair<char, uint64_t>> m_names;
	Entry                                                   m_kinds[128] {};
	std::chrono::steady_clock::time_point                   m_report = std::chrono::steady_clock::now();
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CALLMIX_H_
