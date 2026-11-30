// Unit tests for the compute-written texture read-back re-tile (runtime/gpu/compute_texture_readback.h)
// and its round trip against gfx10_detile. Synthetic data only.
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#include "gpu/compute_texture_readback.h"
#include "gpu/d3d12_guest_objects.h"
#include "gpu/d3d12_readback.h"
#include "gpu/gfx10_detile.h"

namespace {
int g_failures = 0;
void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_compute_texture_readback.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6::gpu;
namespace cr = playgta6::gpu::compute_readback;

bool issue_submission(d3d12_guest::ReadbackGate& gate,
                      const std::shared_ptr<d3d12_guest::ReadbackGate::SubmissionTicket>& ticket,
                      std::vector<d3d12_guest::ReadbackGate::SubmissionIssue>& issues,
                      std::vector<std::function<void()>>& retired) {
    while (!gate.try_issue_submission(ticket, issues, retired)) gate.wait_for_registration();
    gate.finish_submission(ticket);
    return true;
}

std::vector<uint8_t> synth(size_t n, uint32_t seed) {
    std::vector<uint8_t> v(n);
    uint32_t x = seed * 2654435761u + 1u;
    for (size_t i = 0; i < n; ++i) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        v[i] = static_cast<uint8_t>(x & 0x7Fu);  // never all-0xFF
    }
    return v;
}

// Every swizzle mode the detiler supports (console layout 0x100 | mode) x the float formats:
// re-tile -> detile is the identity, and the bytes outside the mip are untouched.
void test_round_trip_all_modes() {
    const uint32_t modes[] = {0, 1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 25, 26, 27, 29, 30, 31};
    const uint32_t formats[] = {41, 54, 16, 34, 10, 2};
    const uint32_t sizes[][2] = {{256, 256}, {64, 32}, {100, 60}, {17, 5}};
    uint32_t seed = 1;
    uint32_t planned = 0;
    for (uint32_t mode : modes) {
        if (!gfx10::is_swizzle_supported(static_cast<gfx10::SwizzleMode>(mode))) continue;
        for (uint32_t f : formats) {
            for (const auto& sz : sizes) {
                for (uint32_t mips : {1u, 4u}) {
                    cr::Target t;
                    t.dxgi_format = f;
                    t.width = sz[0];
                    t.height = sz[1];
                    t.mip_levels = mips;
                    t.d3d12_layout = 0x100u | mode;
                    t.is_2d = true;
                    for (uint32_t mip = 0; mip < mips; ++mip) {
                        const cr::Plan p = cr::plan_readback(t, mip);
                        if (!p.ok) continue;  // unplaceable combination: nothing to read back
                        ++planned;
                        const std::vector<uint8_t> lin = synth(p.linear_bytes, ++seed);
                        std::vector<uint8_t> surface(p.surface_bytes, 0xA5);
                        CHECK(cr::retile_into_guest(p, lin.data(), lin.size(), surface.data(), surface.size()));
                        std::vector<uint8_t> back;
                        const gfx10::DetileResult r =
                            gfx10::detile_surface_subresource(p.desc, mip, 0u, surface.data(), surface.size(), back);
                        CHECK(r.ok);
                        CHECK(back == lin);
                        // a second mip written afterwards must not disturb this one
                        if (mip + 1 < mips) {
                            const cr::Plan q = cr::plan_readback(t, mip + 1);
                            if (q.ok) {
                                const std::vector<uint8_t> lin2 = synth(q.linear_bytes, ++seed);
                                CHECK(cr::retile_into_guest(q, lin2.data(), lin2.size(), surface.data(),
                                                            surface.size()));
                                gfx10::detile_surface_subresource(p.desc, mip, 0u, surface.data(), surface.size(), back);
                                CHECK(back == lin);
                            }
                        }
                    }
                }
            }
        }
    }
    CHECK(planned > 100);
}

void test_plan_rejects() {
    cr::Target t;
    t.dxgi_format = 41;
    t.width = t.height = 256;
    t.d3d12_layout = 0x100u | 9u;
    t.is_2d = true;
    CHECK(cr::plan_readback(t, 0).ok);
    CHECK(cr::plan_readback(t, 0).row_bytes == 1024u);
    CHECK(!cr::plan_readback(t, 1).ok);  // one mip level only
    cr::Target u = t;
    u.is_2d = false;
    CHECK(!cr::plan_readback(u, 0).ok);
    u = t;
    u.dxgi_format = 28;  // R8G8B8A8_UNORM is not a float format
    CHECK(!cr::plan_readback(u, 0).ok);
    u = t;
    u.d3d12_layout = 1;  // D3D12 ROW_MAJOR: not a console layout
    CHECK(!cr::plan_readback(u, 0).ok);
    u = t;
    u.width = u.height = 1024;  // 4 MiB tight: over the cap
    CHECK(!cr::plan_readback(u, 0).ok);
    u = t;
    u.d3d12_layout = 0x100u | 4u;  // undocumented swizzle mode
    CHECK(!cr::plan_readback(u, 0).ok);
}

// Only real GPU results: an untouched (sentinel) scratch is never written to the guest.
void test_never_fabricated() {
    cr::Target t;
    t.dxgi_format = 41;
    t.width = t.height = 64;
    t.d3d12_layout = 0x100u | 10u;
    t.is_2d = true;
    const cr::Plan p = cr::plan_readback(t, 0);
    CHECK(p.ok);
    std::vector<uint8_t> scratch(p.linear_bytes);
    cr::fill_sentinel(scratch.data(), scratch.size());
    CHECK(!cr::was_delivered(scratch.data(), scratch.size()));
    std::vector<uint8_t> surface(p.surface_bytes, 0x5A);
    const std::vector<uint8_t> before = surface;
    CHECK(!cr::retile_into_guest(p, scratch.data(), scratch.size(), surface.data(), surface.size()));
    CHECK(surface == before);
    scratch[scratch.size() / 2] = 0x00;  // the consumer wrote something
    CHECK(cr::was_delivered(scratch.data(), scratch.size()));
    CHECK(cr::retile_into_guest(p, scratch.data(), scratch.size(), surface.data(), surface.size()));
    // short buffers are rejected
    CHECK(!cr::retile_into_guest(p, scratch.data(), scratch.size() - 4, surface.data(), surface.size()));
    CHECK(!cr::retile_into_guest(p, scratch.data(), scratch.size(), surface.data(), surface.size() - 1));
}

// The gate runs a read-back's completion callback once, in order, only after the consumer reported
// it done (the consumer adds 1 to the u32 at done_address), and marks no guest range for va 0.
void test_gate_completion_callback() {
    d3d12_guest::ReadbackGate gate(/*hold=*/false, std::chrono::milliseconds(5000));
    std::vector<int> order;
    const uint32_t s1 = gate.issue_with_completion(0, 0, d3d12_guest::ReadbackKind::Texture, 0, [&] { order.push_back(1); });
    const uint32_t s2 = gate.issue_with_completion(0, 0, d3d12_guest::ReadbackKind::Texture, 0, [&] { order.push_back(2); });
    CHECK(s1 == 1 && s2 == 2);
    CHECK(gate.pending_count() == 2);
    gate.poll();
    CHECK(order.empty());  // nothing completed yet: no callback
    auto* done = reinterpret_cast<std::atomic<uint32_t>*>(gate.done_address());
    done->fetch_add(1);
    CHECK(gate.try_poll_slot(1));
    CHECK(order.size() == 1 && order[0] == 1);
    done->fetch_add(1);
    CHECK(gate.try_poll_slot(2));
    CHECK(order.size() == 2 && order[1] == 2);
    gate.poll();
    CHECK(order.size() == 2);  // never run twice
}

void test_gate_reserves_preparing_submissions() {
    d3d12_guest::ReadbackGate gate(/*hold=*/true, std::chrono::milliseconds(5000));
    const auto first = gate.reserve_submission();
    std::atomic<bool> signalled{false};
    CHECK(gate.park([&] { signalled.store(true); }));
    const auto second = gate.reserve_submission();
    std::vector<d3d12_guest::ReadbackGate::SubmissionIssue> short_issue(1), long_issue(1);
    std::vector<std::function<void()>> retired;
    CHECK(issue_submission(gate, second, short_issue, retired));
    CHECK(short_issue[0].seq == 1);
    auto* done = reinterpret_cast<std::atomic<uint32_t>*>(gate.done_address());
    done->fetch_add(1);
    gate.poll();
    CHECK(!signalled.load()); // The earlier submission has not been emitted yet.
    CHECK(issue_submission(gate, first, long_issue, retired));
    CHECK(long_issue[0].seq == 2);
    gate.poll();
    CHECK(!signalled.load());
    done->fetch_add(1);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!signalled.load() && std::chrono::steady_clock::now() < deadline) {
        gate.poll();
        std::this_thread::yield();
    }
    CHECK(signalled.load());
}

void test_gate_cancels_only_failed_preparations() {
    std::atomic<unsigned> signals{0};
    std::weak_ptr<d3d12_guest::ReadbackGate::SubmissionTicket> first_weak;
    {
        d3d12_guest::ReadbackGate gate(/*hold=*/true, std::chrono::milliseconds(5000));
        CHECK(gate.issue(0, 0) == 1);
        CHECK(gate.park([&] { signals.fetch_or(1); })); // Earlier signal excludes the ticket.
        auto first = gate.reserve_submission();
        first_weak = first;
        auto retained = std::shared_ptr<int>(new int(0), [&gate](int* p) { delete p; (void)gate.stats(); });
        std::weak_ptr<int> retained_weak = retained;
        CHECK(gate.park([&, retained] { signals.fetch_or(2); }));
        retained.reset();
        auto second = gate.reserve_submission();
        CHECK(gate.cancel_submission(first));
        CHECK(retained_weak.expired()); // Capture destruction may re-enter the gate.
        CHECK(!gate.cancel_submission(first));
        CHECK(gate.stats().preparation_failures == 1);
        auto* done = reinterpret_cast<std::atomic<uint32_t>*>(gate.done_address());
        done->fetch_add(1);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (signals.load() != 1 && std::chrono::steady_clock::now() < deadline) {
            gate.poll();
            std::this_thread::yield();
        }
        CHECK(signals.load() == 1); // Earlier signal can complete; dependent signal cannot.
        std::vector<d3d12_guest::ReadbackGate::SubmissionIssue> issues(1);
        std::vector<std::function<void()>> retired;
        CHECK(issue_submission(gate, second, issues, retired));
        CHECK(issues[0].seq == 2);
        done->fetch_add(1);
        gate.poll();
        CHECK(gate.park([&] { signals.fetch_or(4); })); // Later signal also depends on failure.
        gate.poll();
        CHECK(signals.load() == 1);
        first.reset();
        CHECK(first_weak.expired()); // Failed signals release their captures without firing.
    }
    CHECK(first_weak.expired());
    CHECK(signals.load() == 1);
}

void test_gate_batch_failure_is_atomic() {
    std::atomic<bool> signalled{false};
    std::atomic<bool> later_signalled{false};
    std::atomic<unsigned> callback_mask{0};
    std::atomic<unsigned> callback_count{0};
    d3d12_guest::ReadbackGate gate(/*hold=*/true, std::chrono::milliseconds(5000));
    CHECK(gate.issue(0, 0) == 1);
    const auto ticket = gate.reserve_submission();
    CHECK(gate.park([&] { signalled.store(true); }));
    std::vector<d3d12_guest::ReadbackGate::SubmissionIssue> issues(2);
    issues[0].on_complete = [&] { callback_mask.fetch_or(1); callback_count.fetch_add(1); };
    issues[1].on_complete = [&] { callback_mask.fetch_or(2); callback_count.fetch_add(1); };
    std::vector<std::function<void()>> retired;
    const auto issued_before = gate.stats().issued;
    const auto work_before = d3d12_guest::work_total(d3d12_guest::Work::ReadbacksIssued);
    gate.fail_submission_after_for_testing(1);
    bool threw = false;
    try { issue_submission(gate, ticket, issues, retired); } catch (const std::bad_alloc&) { threw = true; }
    CHECK(threw);
    CHECK(gate.stats().issued == issued_before && gate.pending_count() == 1);
    CHECK(d3d12_guest::work_total(d3d12_guest::Work::ReadbacksIssued) == work_before);
    CHECK(issues[0].seq == 0 && issues[1].seq == 0 && issues[0].on_complete && issues[1].on_complete);
    CHECK(callback_count.load() == 0 && !signalled.load());
    CHECK(gate.cancel_submission(ticket));
    CHECK(gate.stats().preparation_failures == 1);
    auto* done = reinterpret_cast<std::atomic<uint32_t>*>(gate.done_address());
    done->fetch_add(1);
    gate.poll();
    CHECK(!signalled.load());
    const auto next = gate.reserve_submission();
    CHECK(issue_submission(gate, next, issues, retired));
    CHECK(issues[0].seq == 2 && issues[1].seq == 3); // No hole from the failed batch.
    done->fetch_add(2);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (callback_count.load() != 2 && std::chrono::steady_clock::now() < deadline) {
        gate.poll();
        std::this_thread::yield();
    }
    CHECK(callback_count.load() == 2 && callback_mask.load() == 3);
    CHECK(gate.park([&] { later_signalled.store(true); }));
    gate.poll();
    CHECK(!signalled.load() && !later_signalled.load());
}

void test_gate_reservation_failure_barrier_is_bounded() {
    std::atomic<unsigned> signals{0};
    d3d12_guest::ReadbackGate gate(/*hold=*/true, std::chrono::milliseconds(5000));
    CHECK(gate.issue(0, 0) == 1);
    CHECK(gate.park([&] { signals.fetch_or(1); })); // Before the failed reservation.
    gate.fail_reservation_for_testing();
    bool threw = false;
    try { (void)gate.reserve_submission(); } catch (const std::bad_alloc&) { threw = true; }
    CHECK(threw && gate.stats().preparation_failures == 1);
    for (int i = 0; i < 1000; ++i) {
        auto ticket = gate.reserve_submission();
        std::weak_ptr<d3d12_guest::ReadbackGate::SubmissionTicket> weak = ticket;
        CHECK(gate.cancel_submission(ticket));
        ticket.reset();
        CHECK(weak.expired()); // Canceled reservations do not accumulate in the gate.
        auto token = std::make_shared<int>(0);
        std::weak_ptr<int> callback_weak = token;
        CHECK(gate.park([token, &signals] { signals.fetch_or(2); }));
        token.reset();
        CHECK(callback_weak.expired()); // Suppressed later signals are not retained either.
    }
    CHECK(gate.stats().signals_pending == 1 && gate.stats().preparation_failures == 1001);
    reinterpret_cast<std::atomic<uint32_t>*>(gate.done_address())->fetch_add(1);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (signals.load() != 1 && std::chrono::steady_clock::now() < deadline) {
        gate.poll();
        std::this_thread::yield();
    }
    CHECK(signals.load() == 1);
}

void test_gate_reservation_failure_without_consumer() {
    d3d12_guest::ReadbackGate gate(/*hold=*/false, std::chrono::milliseconds(5000));
    gate.fail_reservation_for_testing();
    bool threw = false;
    try { (void)gate.reserve_submission(); } catch (const std::bad_alloc&) { threw = true; }
    CHECK(threw && gate.stats().preparation_failures == 1);
    for (int i = 0; i < 1000; ++i) {
        auto ticket = gate.reserve_submission();
        std::weak_ptr<d3d12_guest::ReadbackGate::SubmissionTicket> weak = ticket;
        CHECK(gate.cancel_submission(ticket));
        ticket.reset();
        CHECK(weak.expired());
        CHECK(!gate.park([] {})); // No-consumer mode keeps its documented no-hold contract.
    }
    CHECK(gate.stats().signals_pending == 0 && gate.stats().preparation_failures == 1001);
}

void test_gate_failed_handoff_does_not_retire_missing_readbacks() {
    std::atomic<unsigned> callbacks{0};
    std::atomic<bool> signalled{false};
    d3d12_guest::ReadbackGate gate(/*hold=*/true, std::chrono::milliseconds(5000));
    auto ticket = gate.reserve_submission();
    std::vector<d3d12_guest::ReadbackGate::SubmissionIssue> issues(1);
    std::vector<std::function<void()>> retired;
    issues[0].on_complete = [&] { callbacks.fetch_add(1); };
    while (!gate.try_issue_submission(ticket, issues, retired)) gate.wait_for_registration();
    CHECK(gate.park([&] { signalled.store(true); }));
    gate.fail_handoff(ticket);
    gate.retire_failed_handoff(ticket);
    reinterpret_cast<std::atomic<uint32_t>*>(gate.done_address())->fetch_add(1);
    gate.poll();
    CHECK(!signalled.load() && callbacks.load() == 0 && !gate.is_complete(1));
    d3d12_guest::ReadbackSlot slot;
    CHECK(!gate.try_poll_slot(1, &slot) && !slot.completed);
    std::vector<d3d12_guest::ReadbackSlot> drained;
    CHECK(gate.drain_completed_slots(&drained) == 0 && drained.empty());
    CHECK(gate.stats().completed == 0 && gate.stats().pending == 1);
    auto next = gate.reserve_submission();
    bool rejected = false;
    try { (void)issue_submission(gate, next, issues, retired); }
    catch (const std::runtime_error&) { rejected = true; }
    CHECK(rejected && gate.cancel_submission(next));
}

void test_gate_submission_wraps_32_bit_sequence() {
    d3d12_guest::ReadbackGate gate(/*hold=*/true, std::chrono::milliseconds(5000));
    CHECK(gate.seed_sequence_for_testing(0xfffffffeULL));
    const auto ticket = gate.reserve_submission();
    std::atomic<bool> signalled{false};
    CHECK(gate.park([&] { signalled.store(true); }));
    std::vector<d3d12_guest::ReadbackGate::SubmissionIssue> issues(2);
    std::vector<std::function<void()>> retired;
    CHECK(issue_submission(gate, ticket, issues, retired));
    CHECK(issues[0].seq == 0xffffffffu && issues[1].seq == 0u);
    auto* done = reinterpret_cast<std::atomic<uint32_t>*>(gate.done_address());
    done->fetch_add(1);
    gate.poll();
    CHECK(!signalled.load());
    done->fetch_add(1);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!signalled.load() && std::chrono::steady_clock::now() < deadline) {
        gate.poll();
        std::this_thread::yield();
    }
    CHECK(signalled.load());
    CHECK(gate.completed_count() == 0x100000000ULL);
}

void test_gate_idle_fast_paths_respect_batch_and_failure() {
    using Gate = d3d12_guest::ReadbackGate;
    Gate gate(/*hold=*/true, std::chrono::milliseconds(5000));
    auto ticket = gate.reserve_submission();
    std::atomic<unsigned> callbacks{0};
    std::vector<Gate::SubmissionIssue> issues(1);
    issues[0].on_complete = [&] { callbacks.fetch_add(1); };
    std::vector<std::function<void()>> retired;
    CHECK(issue_submission(gate, ticket, issues, retired));
    reinterpret_cast<std::atomic<uint32_t>*>(gate.done_address())->fetch_add(1);
    gate.poll(); // No parked signal: the fast path must still reconcile batch-issued work.
    CHECK(callbacks.load() == 1 && gate.is_complete(1));

    Gate failed(/*hold=*/true, std::chrono::milliseconds(5000));
    failed.fail_unreserved_submission();
    bool released = false;
    CHECK(failed.park([&] { released = true; }));
    CHECK(!released && failed.stats().signals_pending == 0);
}

// Exercises ReadbackGate lock-free idle park/poll/is_complete fast paths, fixed-size circular
// completed_ring_ wraparound, 32-bit sequence wraparound, and concurrent park/release FIFO order.
void test_readback_gate_fast_paths_and_ring_wrap() {
    d3d12_guest::ReadbackGate gate(/*hold=*/true, std::chrono::milliseconds(5000), /*ring_capacity=*/16);
    auto* done = reinterpret_cast<std::atomic<uint32_t>*>(gate.done_address());

    // 1. Idle fast path: park() returns false and poll() returns 0 with zero readbacks issued.
    bool ran = false;
    CHECK(!gate.park([&] { ran = true; }));
    CHECK(!ran);
    CHECK(gate.poll() == 0);
    CHECK(gate.is_complete(0));
    CHECK(!gate.is_complete(1));

    // 2. Issue 24 readbacks (> ring_capacity 16), complete them all, verify circular completed_ring_
    //    retains the newest 16 in exact FIFO order and lock-free is_complete() returns true.
    for (uint32_t i = 1; i <= 24; ++i) {
        const uint64_t seq = gate.issue64(0, 64, d3d12_guest::ReadbackKind::ComputeReadback, i);
        CHECK(seq == i);
    }
    CHECK(gate.pending_count() == 24);
    CHECK(!gate.is_complete(1));
    done->fetch_add(24, std::memory_order_release);
    CHECK(gate.try_poll_slot(24));
    CHECK(gate.is_complete(1));
    CHECK(gate.is_complete(24));
    CHECK(gate.pending_count() == 0);

    // Partial drain (6 slots), then full drain (10 slots) -> total 16 newest (seq 9..24).
    std::vector<d3d12_guest::ReadbackSlot> drained;
    CHECK(gate.drain_completed_slots(&drained, 6) == 6);
    CHECK(drained.size() == 6);
    CHECK(gate.drain_completed_slots(&drained, 0) == 10);
    CHECK(drained.size() == 16);
    for (size_t i = 0; i < drained.size(); ++i) {
        CHECK(drained[i].seq == 9u + i);
        CHECK(drained[i].tag == 9u + i);
        CHECK(drained[i].completed);
    }
    CHECK(gate.drain_completed_slots(nullptr, 0) == 0);

    // Now completely idle again -> lock-free park() returns false!
    CHECK(!gate.park([&] { ran = true; }));
    CHECK(!ran);

    // 3. 32-bit wraparound across 0xFFFFFFFF -> 0x100000000 with parked FIFO signals.
    CHECK(gate.seed_sequence_for_testing(0xFFFFFFFEull));
    const uint64_t w1 = gate.issue64(0, 16, d3d12_guest::ReadbackKind::Buffer, 101);
    const uint64_t w2 = gate.issue64(0, 16, d3d12_guest::ReadbackKind::Buffer, 102);
    const uint64_t w3 = gate.issue64(0, 16, d3d12_guest::ReadbackKind::Buffer, 103);
    CHECK(w1 == 0xFFFFFFFFull && w2 == 0x100000000ull && w3 == 0x100000001ull);
    struct Released { std::mutex mutex; std::vector<int> values; std::atomic<unsigned> count{0}; };
    auto released = std::make_shared<Released>();
    auto release = [released](int value) {
        std::lock_guard<std::mutex> lock(released->mutex);
        released->values.push_back(value);
        released->count.fetch_add(1, std::memory_order_release);
    };
    CHECK(gate.park([release] { release(1); }));
    CHECK(gate.park([release] { release(2); }));
    {
        std::lock_guard<std::mutex> lock(released->mutex);
        CHECK(released->values.empty());
    }
    done->fetch_add(3, std::memory_order_release);
    gate.notify();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (released->count.load(std::memory_order_acquire) != 2 && std::chrono::steady_clock::now() < deadline) {
        gate.poll();
        std::this_thread::yield();
    }
    CHECK(gate.stats().signals_pending == 0);
    CHECK(gate.is_complete(w3));
    {
        std::lock_guard<std::mutex> lock(released->mutex);
        CHECK(released->values.size() == 2 && released->values[0] == 1 && released->values[1] == 2);
    }

    // Drain with null out pointer resets completed_count_ cleanly.
    CHECK(gate.drain_completed_slots(nullptr, 2) == 2);
    CHECK(gate.drain_completed_slots(nullptr, 0) == 1);
    CHECK(gate.drain_completed_slots(nullptr, 0) == 0);
}
}  // namespace

int main() {
    test_round_trip_all_modes();
    test_plan_rejects();
    test_never_fabricated();
    test_gate_completion_callback();
    test_gate_reserves_preparing_submissions();
    test_gate_cancels_only_failed_preparations();
    test_gate_batch_failure_is_atomic();
    test_gate_reservation_failure_barrier_is_bounded();
    test_gate_reservation_failure_without_consumer();
    test_gate_failed_handoff_does_not_retire_missing_readbacks();
    test_gate_submission_wraps_32_bit_sequence();
    test_gate_idle_fast_paths_respect_batch_and_failure();
    test_readback_gate_fast_paths_and_ring_wrap();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("test_compute_texture_readback: OK");
    return 0;
}
