#pragma once

#include <chrono>

namespace playgta6::os::middleware {
// Test-only: replace the Bink clock only when no movie handles are live. Null restores the real clock.
// The callback runs under the Bink mutex and must remain valid and non-reentrant until reset.
using BinkTestClock = std::chrono::steady_clock::time_point (*)();
bool set_bink_test_clock(BinkTestClock clock);
}
