#pragma once

#include <chrono>

namespace playgta6::os::middleware {
// Tests may replace the Bink clock only when no movie handles are live. Null restores the real clock.
using BinkTestClock = std::chrono::steady_clock::time_point (*)();
bool set_bink_test_clock(BinkTestClock clock);
}
