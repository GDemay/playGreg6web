#pragma once

// GPU -> CPU read-back ordering and non-blocking readback ring (G66, G84).
//
// Copies into CPU-visible memory (readback-heap buffers, texture regions copied into a placed
// footprint), occlusion queries, GPU pass timestamps, and compute readbacks (auto-exposure / GPU
// culling) become ReadbackBuffer / ReadbackTexture packets (playgta6_abi.h). The existing u32
// completion counter assumes the consumer delivers these writes in stream order. Async consumer
// maps can settle out of order; producer-side ordering alone does not fix that separate ABI gap.
// Fences are signalled on the CPU at submission (CommandQueue::Signal), so
// without a hold the title would see a fence complete before its read-back data arrived.
//
// The gate counts the read-backs it issued and tracks bounded ring metadata per readback kind so
// callers can poll completion non-blockingly (`is_complete`, `try_poll_slot`,
// `drain_completed_slots`) without stalling the main thread. A queue signal issued while some
// readbacks are still outstanding (or while earlier signals are held) is parked with the issue
// count at that moment and released, in order, once the completion counter reaches it. Release
// calls the signal itself (Fence::signal_from_queue), so the fence publish rules
// (DeviceOptions::fence_publish_lag) apply unchanged afterwards: this is an extra hold in front of
// them, not a change to them.
//
// A held signal is released only when its assumed ordered completions arrive. `timeout` is a
// diagnostic: a signal held longer logs a loud warning once and is
// counted (ReadbackTimeouts), but stays held. Builds without a consumer construct the gate with
// hold = false, so they never park.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace playgta6::gpu::d3d12_guest {

// Categorises GPU -> CPU readbacks tracked in the non-blocking readback ring.
enum class ReadbackKind : uint8_t {
    Buffer = 0,
    Texture = 1,
    OcclusionQuery = 2,
    TimestampQuery = 3,
    ComputeReadback = 4,
    Count = 5,
};

// Snapshot of a single readback ring slot returned by non-blocking query / drain helpers.
struct ReadbackSlot {
    uint64_t seq = 0;           // 1-based monotonic 64-bit sequence number
    uint64_t guest_va = 0;      // guest virtual address written by consumer
    uint64_t bytes = 0;         // byte count written by consumer (0 allowed)
    ReadbackKind kind = ReadbackKind::Buffer;
    uint32_t tag = 0;           // caller-defined tag (e.g. query index, pass id, dispatch id)
    uint32_t ring_index = 0;    // seq % ring_capacity
    bool completed = false;
};

class ReadbackGate {
public:
    static constexpr size_t kDefaultRingCapacity = 256;
    static constexpr size_t kMinRingCapacity = 16;
    static constexpr size_t kMaxRingCapacity = 16384;
    static constexpr size_t kKindCount = static_cast<size_t>(ReadbackKind::Count);

    struct Stats {
        uint64_t issued = 0;
        uint64_t bytes = 0;
        uint64_t completed = 0;       // monotonic 64-bit counter value seen (completions the consumer reported)
        uint64_t timeouts = 0;        // held signals that passed the diagnostic timeout
        uint64_t signals_held = 0;    // queue signals parked behind a read-back
        uint64_t signals_pending = 0; // parked now
        uint64_t preparation_failures = 0; // reservations canceled before any packet was issued
        bool holding = false;         // signals are held (enabled and not given up)
        // Non-blocking readback ring telemetry (G84).
        uint64_t pending = 0;              // in-flight readbacks (issued - completed, clamped >= 0)
        uint64_t pending_high_water = 0;   // peak concurrent in-flight readbacks observed
        uint64_t ring_capacity = 0;        // bounded metadata ring capacity
        uint64_t ring_overflows = 0;       // ring slot overwritten while its prior entry was still pending
        std::array<uint64_t, kKindCount> issued_by_kind{};
        std::array<uint64_t, kKindCount> completed_by_kind{};
        std::array<uint64_t, kKindCount> bytes_by_kind{};
    };

    // Prepared without the device submit lock; registered as one batch in stream order.
    struct SubmissionIssue {
        uint64_t guest_va = 0;
        uint64_t bytes = 0;
        ReadbackKind kind = ReadbackKind::Buffer;
        uint32_t tag = 0;
        std::function<void()> on_complete;
        uint32_t seq = 0;
        uint64_t destination = 0;
        bool patch_destination = false;
    };

    // A submission reserves its fence dependency before CPU-side preparation, then binds it to
    // packet-order sequences at emission. A signal racing the preparation must still wait.
    struct SubmissionTicket {
        bool registered = false; // protected by State::mutex_
        bool handed_off = false; // protected by State::mutex_
        std::atomic<bool> failed{false};
        uint64_t first_seq = 0;
        uint64_t last_seq = 0;
    };
    std::shared_ptr<SubmissionTicket> reserve_submission();
    // Conservatively poison the timeline if preparation fails before a ticket can be reserved.
    void fail_unreserved_submission();
    // Cancels only an unregistered reservation. Caller must surface the failure. With holding
    // enabled, dependent and subsequent signals remain held without a guest-visible outcome.
    bool cancel_submission(const std::shared_ptr<SubmissionTicket>& ticket);

    // Does not wait for the gate or invoke completion callbacks. The caller must release the
    // device submit lock and wait_for_registration() before retrying a false result. `retired`
    // keeps discarded closures alive until the caller is outside that lock.
    bool try_issue_submission(const std::shared_ptr<SubmissionTicket>& ticket, std::vector<SubmissionIssue>& issues,
                              std::vector<std::function<void()>>& retired);
    // Complete only after every packet in this batch has been handed to the sink.
    void finish_submission(const std::shared_ptr<SubmissionTicket>& ticket);
    // Called while holding the submit lock: atomically poison the timeline without acquiring gate locks.
    void fail_handoff(const std::shared_ptr<SubmissionTicket>& ticket) noexcept;
    void retire_failed_handoff(const std::shared_ptr<SubmissionTicket>& ticket);
    void wait_for_registration();
    // Test-only fault injection: throw after N entries have been appended during the next batch.
    void fail_submission_after_for_testing(size_t count);
    // Test-only fault injection: throw while reserving the next submission ticket.
    void fail_reservation_for_testing();
    void fail_list_array_for_testing();
    void check_list_array_for_testing();

    // `hold`: park queue signals behind outstanding read-backs (a consumer answers).
    ReadbackGate(bool hold, std::chrono::milliseconds timeout, size_t ring_capacity = kDefaultRingCapacity);
    ~ReadbackGate();
    ReadbackGate(const ReadbackGate&) = delete;
    ReadbackGate& operator=(const ReadbackGate&) = delete;

    // Host address of the u32 completion counter (the packets' done_addr).
    uint64_t done_address() const { return reinterpret_cast<uintptr_t>(&state_->done_); }

    // Issues one read-back that will write `bytes` at guest address `guest_va`; returns its 1-based
    // 32-bit sequence number (for packet headers). The range is marked written (guest_window) when
    // it completes. Backward-compatible with 2-argument callers.
    uint32_t issue(uint64_t guest_va, uint64_t bytes, ReadbackKind kind = ReadbackKind::Buffer, uint32_t tag = 0);

    // Issues one typed read-back and returns its full 64-bit monotonic sequence number (wrap-safe).
    uint64_t issue64(uint64_t guest_va, uint64_t bytes, ReadbackKind kind = ReadbackKind::Buffer, uint32_t tag = 0);

    // Like issue(), plus `on_complete`, run once when the consumer has reported this read-back done
    // (delivered or failed: the callback must check what it was given), in sequence order, on
    // whichever thread observed the completion. It runs under the gate's lock: keep it short and
    // never call back into the gate. `guest_va` / `bytes` may be 0 when the bytes land in a scratch
    // buffer the callback owns (no guest range is then marked written).
    uint32_t issue_with_completion(uint64_t guest_va, uint64_t bytes, ReadbackKind kind, uint32_t tag,
                                   std::function<void()> on_complete);

    // Convenience typed issuers for non-blocking occlusion queries, GPU pass timestamps, and
    // compute readbacks (auto-exposure / GPU culling).
    ReadbackSlot issue_occlusion_query(uint64_t guest_va, uint64_t bytes = 8, uint32_t query_index = 0);
    ReadbackSlot issue_timestamp_query(uint64_t guest_va, uint64_t bytes = 8, uint32_t pass_id = 0);
    ReadbackSlot issue_compute_readback(uint64_t guest_va, uint64_t bytes, uint32_t tag = 0);

    // Non-blocking completion check for a 64-bit sequence number (0 is trivially complete).
    // Never blocks or stalls the caller.
    bool is_complete(uint64_t seq) const;

    // Non-blocking poll for a specific readback slot: advances completion tracking, marks newly
    // completed guest-window ranges written, and returns true if `seq` has completed. If `out` is
    // non-null, fills it with the slot metadata (when still resident in the ring, or a summary
    // with `seq` and `completed` if overwritten).
    bool try_poll_slot(uint64_t seq, ReadbackSlot* out = nullptr);

    // Non-blocking drain of newly completed slots in FIFO order (up to `max_slots`, 0 = all
    // available). Advances completion tracking first and never blocks.
    size_t drain_completed_slots(std::vector<ReadbackSlot>* out = nullptr, size_t max_slots = 0);

    // Non-blocking counts of currently pending and total completed readbacks (64-bit wrap-safe).
    uint64_t pending_count() const;
    uint64_t completed_count() const;
    size_t ring_capacity() const { return state_->ring_capacity_; }

    // Optional consumer hint: wakes the background poller immediately with minimum latency.
    void notify();

    // A queue signal. If read-backs are outstanding or signals are already held, `release` is
    // parked (run later by poll / the poller thread, in order) and true is returned; otherwise false
    // and the caller signals now.
    bool park(std::function<void()> release);

    // Releases the parked signals whose read-backs completed (or logs diagnostic timeouts); returns
    // how many signals were released. Never blocks.
    size_t poll();

    Stats stats() const;

    // Test helper: seeds the internal 64-bit sequence and 32-bit atomic counter (only when no
    // readbacks or signals are pending) so 32-bit wraparound can be exercised deterministically.
    bool seed_sequence_for_testing(uint64_t base_seq);

    // Test helper: disable this gate's background poller before its first park attempt. This lets
    // a test exercise foreground poll() return counts without a scheduling race. No guest ABI.
    bool disable_background_poller_for_testing();

private:
    struct Parked {
        uint64_t needed;  // completion count that releases it
        std::chrono::steady_clock::time_point at;
        std::function<void()> release;
        bool warned = false;
        std::vector<std::shared_ptr<SubmissionTicket>> tickets;
    };
    struct PendingRange {
        uint64_t seq = 0;
        uint64_t va = 0;
        uint64_t bytes = 0;
        ReadbackKind kind = ReadbackKind::Buffer;
        uint32_t tag = 0;
        std::function<void()> on_complete;
    };
    // Shared state outlives ReadbackGate if destruction occurs on the poller thread from inside a
    // parked callback (avoids self-join std::terminate() and post-callback UAF).
    struct State {
        const std::chrono::milliseconds timeout_;
        const size_t ring_capacity_;
        const bool hold_;
        alignas(8) std::atomic<uint32_t> done_{0};
        // Lock-free mirrors of hot idle-check state (updated under mutex_, read on park/poll/is_complete).
        std::atomic<uint64_t> fast_issued_{0};
        std::atomic<uint64_t> fast_reconciled_{0};
        std::atomic<uint64_t> fast_parked_or_releasing_{0};
        std::atomic<uint32_t> fast_done_last_{0};
        // Covers unnumbered reservations and sticky failures that fast_issued_ cannot represent.
        std::atomic<bool> fast_reservation_barrier_{false};
        mutable std::mutex mutex_;
        std::condition_variable cv_;
        bool stop_ = false;
        bool releasing_ = false;
        std::atomic<bool> poller_configuration_closed_{false};
        bool poller_disabled_for_testing_ = false;
        std::thread::id releasing_thread_{};
        uint64_t wake_gen_ = 0;
        uint64_t issued_ = 0;
        uint64_t bytes_ = 0;
        uint64_t seen_ = 0;           // completions whose ranges were marked written
        uint64_t reported_seen_ = 0;  // consumer completions already counted
        uint64_t done_wraps_ = 0;     // high 32 bits of the u32 counter
        uint32_t done_last_ = 0;
        uint64_t timeouts_ = 0;
        uint64_t signals_held_ = 0;
        uint64_t pending_high_water_ = 0;
        uint64_t ring_overflows_ = 0;
        uint64_t preparation_failures_ = 0;
        bool preparation_failed_ = false; // sticky no-allocation barrier for later signals
        std::atomic<bool> handoff_failed_{false};
        std::atomic<uint64_t> completion_limit_{UINT64_MAX};
        bool fail_reservation_ = false;
        std::atomic<bool> fail_list_array_{false};
        size_t fail_submission_after_ = SIZE_MAX;
        std::array<uint64_t, kKindCount> issued_by_kind_{};
        std::array<uint64_t, kKindCount> completed_by_kind_{};
        std::array<uint64_t, kKindCount> bytes_by_kind_{};
        std::vector<ReadbackSlot> ring_;            // fixed-size metadata ring indexed by seq % ring_capacity_
        std::deque<PendingRange> ranges_;           // issued, not yet marked written
        std::vector<std::shared_ptr<SubmissionTicket>> preparing_; // not yet numbered submissions
        std::vector<ReadbackSlot> completed_ring_;  // fixed-size circular FIFO for drain_completed_slots
        size_t completed_head_ = 0;
        size_t completed_count_ = 0;
        std::deque<Parked> parked_;

        State(bool hold, std::chrono::milliseconds timeout, size_t ring_capacity)
            : timeout_(timeout),
              ring_capacity_(ring_capacity),
              hold_(hold),
              ring_(ring_capacity),
              completed_ring_(ring_capacity) {}
    };
    static void discard_failed_parked(State& st, std::unique_lock<std::mutex>& lock,
                                      const std::shared_ptr<SubmissionTicket>& ticket);
    static void sync_parked_atomic_locked(State& st) noexcept {
        st.fast_parked_or_releasing_.store(
            static_cast<uint64_t>(st.parked_.size()) + (st.releasing_ ? 1ull : 0ull),
            std::memory_order_release);
    }
    static uint64_t peek_completed_locked(const State& st);
    static uint64_t completed_locked(State& st);
    static ReadbackSlot issue_slot_locked(State& st, uint64_t done, uint64_t guest_va, uint64_t bytes,
                                           ReadbackKind kind, uint32_t tag, std::function<void()> on_complete);
    static size_t poll_state(State& st);
    void start_poller_locked();
    ReadbackSlot issue_slot_impl(uint64_t guest_va, uint64_t bytes, ReadbackKind kind, uint32_t tag,
                                 std::function<void()> on_complete = {});

    const bool hold_;
    std::shared_ptr<State> state_;
    std::thread poller_;
};

}  // namespace playgta6::gpu::d3d12_guest
