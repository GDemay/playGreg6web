# Packed sparse staging of fragmented CPU-visible buffers

On a primed fragmented translated buffer, the flush reads only marked candidate pages but previously requested a temporary allocation equal to the entire resource. This change packs those pages in candidate order. First, dense, untracked, unscanned and verified paths retain the bulk/full-compare fallback. Packet offsets, ordering and bytes are unchanged in these synthetic tests.

## Measurements

The 64 MiB fragmented buffer workload changes one 4 KiB page per flush, causing one 64 KiB slot to be examined. Eight primed flushes on the same Apple M5, macOS 27 and Emscripten 4.0.10 binaries, first base `cc13c816cb0d3d39625759e6e68719365d1b2102` and then candidate, gave the following instrumented allocation counts in **both Node 24.19 and Chrome 158**:

| Metric | Before | After | Change |
| --- | ---: | ---: | ---: |
| Largest C++ scalar/array `new` request | 67,108,864 B | 65,536 B | −67,043,328 B (−99.90%) |
| Total C++ scalar/array `new` requests, 8 flushes | 536,904,744 B | 558,120 B | −536,346,624 B (−99.90%) |
| C++ scalar/array `new` calls, 8 flushes | 65 | 65 | 0 (0%) |
| Shadow bytes compared, 8 flushes | 524,288 B | 524,288 B | 0 B (0%) |
| Encoded payload bytes, 8 flushes | 32,768 B | 32,768 B | 0 B (0%) |
| Wasm linear-memory size before priming and during flushes | 15,032,647,680 B | 15,032,647,680 B | 0 B (0%) |

The allocation counter covers scalar and array C++ `operator new` calls during the flush; it excludes `malloc`, aligned allocations, fixture work and GPU memory. Bytes are requested amounts, not RSS. The linear-memory size is sampled before and after priming and immediately after every flush. Wasm linear memory is monotonic, so the post-flush samples include growth by `realloc` or any other mechanism, not just C++ `new`. This is not resident memory. It was already large due to the fixture's arena, and this experiment does **not** show that linear memory shrank or that physical memory use fell. Initial priming still uses the full allocation. A separate temporary source-attribution probe reports for both variants 524,288 B of successful guest reads, 524,288 B scratch zero initialization, 32,768 B copied into upload packets and 32,768 B copied into shadow storage. It excludes allocator bookkeeping and vector reallocations. Thus no payload-copy or upload reduction is claimed. The attribution and browser samples were collected locally; raw result files are not included.

The seven-pair Node/Wasm64 samples and a separate bounded no-build rerun were collected sequentially with identical fixtures, settings and machine, but unrelated host workloads were active. In the rerun, sparse median was 0.126416→0.129436 ms/flush (ranges 0.122848–0.188120 and 0.120464–0.308620); quarter-dirty was 0.401424→0.407360 ms/flush (ranges 0.383616–0.543392 and 0.365792–0.559056). The unchanged contiguous control was 0.120392→0.120120 ms/flush (ranges 0.119576–0.126000 and 0.117824–0.125216). The apparent increases overlap the observed spread: **timing is inconclusive**, including possible regressions. Chrome was run once per variant for output/allocation evidence and is not a timing comparison. Neither run executes WebGPU, measures GPU memory, game frame time/FPS or game workloads.

## Correctness and scope

The fixture validates complete upload packet headers, offsets, order and bytes, with identical packet digests between variants. It covers sparse and separated dirty pages, adjacent and dense runs, initial nonzero uploads, short tails, fragmented and contiguous mappings, and verification/direct/unscanned fallbacks. The registered CTest case `fragmented_buffer_alias_remap` additionally verifies two aliased slots, a remap to distinct data, and a host-thread write after the mark snapshot delivered by the next submission. That synchronized case is not proof of all possible simultaneous writers. The Wasm64 D3D12 XS export test and concurrent window remap stress test passed. The general Wasm64 guest-window suite had the same four 7–16 GiB arena-capacity failures on base and candidate because the local test build configures a 4 GiB process arena. A complete audit of host writers and real-game mark coverage remains open.

## Reproduction

Build base and candidate separately with the *same* candidate version of `tests/bench_fragmented_buffer_flush.cpp` copied into each isolated scratch worktree. Use Emscripten 4.0.10 and Node 24+, and do not build during timed samples:

```sh
emcmake cmake -S runtime -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DPLAYGTA6_WASM_TESTS=ON -DPLAYGTA6_OPUS=OFF
cmake --build "$BUILD" --parallel 4 --target test_fragmented_buffer_flush
node "$BUILD/test_fragmented_buffer_flush.js" 2 2 fragmented-alias-remap
python3 tools/bench_wasm_fragmented_flush.py --node node \
  --before "$BASE_BUILD/test_fragmented_buffer_flush.js" \
  --after "$CANDIDATE_BUILD/test_fragmented_buffer_flush.js" \
  --baseline-commit cc13c816cb0d3d39625759e6e68719365d1b2102 --output samples.json
```

For the browser check, in each separate **scratch** build change the test executable's CMake link settings from `-sENVIRONMENT=node -sNODERAWFS=1` to `-sENVIRONMENT=web,worker -sNODERAWFS=0`; rebuild the same fixture and run:

```sh
node tools/browser_perf/check_wasm_fragmented_flush.cjs "$BASE_BUILD" "$CANDIDATE_BUILD" "$CHROME"
```

The browser harness serves the files with cross-origin isolation and executes the test's real Wasm64 submission path; its command sink does not submit to a GPU. `tools/instrument_packed_flush_copies.py SCRATCH_WORKTREE` temporarily edits a scratch worktree to count the named copy paths; build and run the fixture after applying it, then discard that temporary instrumentation. Do not use its timings as benchmark results.

## Original-main revalidation

After transplanting this change to original main `e036c3ac3dc1a7d546782b2cc0faf12d805006db`, separate Emscripten 4.0.10 Wasm64 builds on the same Apple M5 ran seven sequential alternating Node 24.19 pairs per control. The baseline used the candidate fixture without the production change. In the 64 MiB sparse case, over 64 flushes, the largest C++ `new` request changed from 67,108,864 to 65,536 B; total requested bytes changed from 4,295,237,896 to 4,464,904 B (both 513 calls). Both variants compared 4,194,304 B, uploaded 4,096 B per flush, reported digest `b4510a1f94ac6e65`, and sampled the same 15,032,647,680 B linear-memory size. This measures requested allocations, not physical memory or peak GPU usage.

Sparse median time changed from 0.124700 to 0.123948 ms/flush, with ranges 0.122792–0.128036 and 0.122096–0.125472 ms; the contiguous control changed from 0.119080 to 0.119512 ms, and the quarter-dirty control from 0.381568 to 0.380976 ms. Ranges overlap and the host's background load was not controlled; timing remains inconclusive. This test does not execute WebGPU or measure game FPS. Candidate Wasm CTest passed the sparse, unaligned-tail, alias/remap and dense cases; baseline and candidate alias/remap outputs matched.

A fresh Chrome 158 Wasm64 run against the original-main builds also passed once per variant: over eight flushes the largest C++ `new` request was 67,108,864→65,536 B, total requests were 536,904,744→558,120 B, and compared/uploaded bytes and packet digest `a81aff9e06b97d4d` matched. This browser fixture exercises the production flush path but does not submit GPU work. It is not a timing comparison.

## Synthetic browser GPU readback

The optional browser GPU check uses the same fragmented Wasm fixture and actual
`Device::flush_cpu_buffers` path. For each variant it captures eight production
`WriteBuffer` packets, sends them in order to that checkout's real
`wgpu_worker.js`, and reads back a 2 MiB GPU buffer through the worker's
`ReadbackBuffer` opcode without a Present. An independent oracle checks every
byte, including untouched zeroes. The test rejects wrong packet offsets/order,
missing writes, validation errors, device loss, pending shader work and worker
errors. The synthetic workload requests no draws, dispatches or shaders. It does
not measure frame time, game output, or GPU performance.

To reproduce on a WebGPU-capable machine, use Node 24+, Chrome and Emscripten
4.0.10. Set `CAND_REF` to this PR's exact head and run from a repository checkout;
`BASE_REF` is the original-main parent against which this candidate was tested.
The fixture source is copied into the baseline scratch worktree so both variants
run identical test code. The temporary CMake edits only select the browser test
link environment; production source is unchanged.

```sh
BASE_REF=e5fb84e3cc87cfb7e9eedd7b4fd018a5e3187d76
CAND_REF=<exact-pr-head>
CHROME=<path-to-chrome>
scratch=$(mktemp -d)
git worktree add --detach "$scratch/base" "$BASE_REF"
git worktree add --detach "$scratch/candidate" "$CAND_REF"
cp "$scratch/candidate/tests/bench_fragmented_buffer_flush.cpp" "$scratch/base/tests/bench_fragmented_buffer_flush.cpp"
python3 - "$scratch/base" "$scratch/candidate" <<'PY'
from pathlib import Path
import sys
for root in sys.argv[1:]:
    p = Path(root) / 'runtime/CMakeLists.txt'
    text = p.read_text()
    assert text.count('-sENVIRONMENT=node') == 1 and text.count('-sNODERAWFS=1') == 1
    p.write_text(text.replace('-sENVIRONMENT=node', '-sENVIRONMENT=web,worker')
                     .replace('-sNODERAWFS=1', '-sNODERAWFS=0'))
PY
for variant in base candidate; do
  emcmake cmake -S "$scratch/$variant/runtime" -B "$scratch/$variant-build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DPLAYGTA6_WASM_TESTS=ON -DPLAYGTA6_OPUS=OFF
  cmake --build "$scratch/$variant-build" --target test_fragmented_buffer_flush --parallel 4
done
node "$scratch/candidate/tools/browser_perf/check_wasm_fragmented_flush.cjs" \
  "$scratch/base-build" "$scratch/candidate-build" "$CHROME" --gpu \
  "$scratch/base" "$scratch/candidate"
```

The runner serves each variant's own worker files with cross-origin isolation,
checks the readback and worker diagnostics, and rejects baseline/candidate
packet digest or work-counter differences. Build artifacts stay in the scratch
directory; remove the scratch worktrees with `git worktree remove --force` after
use.

On Apple M5/macOS, Chrome 158 and Emscripten 4.0.10, the baseline
`e5fb84e3` and candidate `be171853` runtime trees both passed this GPU check:
eight packets and 32,768 uploaded bytes, 524,288 shadow bytes compared, matching
packet digest `a81aff9e06b97d4d`, and all 2,097,152 readback bytes correct.
Both worker reports had zero validation errors, device losses, skipped draws,
fallback draw/sampler bindings and pending shader work. As a negative control,
zeroing the first captured packet in a separate scratch copy failed at byte
4096. These checks are synthetic and make no timing or game-playability claim.

## Synthetic guest queue and loader transport

A second synthetic runtime exercises the normal C++ `CommandQueue::execute`
submission path: a closed empty command list causes each translated-buffer
flush, and the default `os::wgpu_submit` sink calls the production Wasm host
import. The real browser loader forwards the commands to its real GPU worker.
A synthetic readback packet submitted through the same sink copies the complete
2 MiB GPU buffer into shared Wasm memory; the fixture checks every byte against
an independent oracle and checks actual upload and comparison counters. No
Present is sent. This enters the queue implementation directly from synthetic
C++; it does not exercise guest COM-vtable dispatch, a game's code, or the
pthread MessagePort transport branch. It makes no timing or playability claim.

On Apple M5/macOS with Chrome 158 and Emscripten 4.0.10, baseline main
`57e4684f46f1f666c85ce40668b10e7db839f1d8` and the candidate runtime both passed
with the default profile and with the loader asked for `memoryProfile=low`.
Each observed eight uploads / 32,768 bytes, 524,288 compared bytes, 12 worker
packets and a byte-exact readback. There were no reported errors, device losses,
draws or dispatches. Telemetry after resource teardown still reported one
2,097,152-byte deferred destroy in each run; this check does not establish when
that resource is physically reclaimed. The low-profile run checks compatibility,
not the profile's configured staging limits.

The following uses fresh scratch worktrees and builds the same fixture against
both variants. Activate Emscripten 4.0.10 first, set `CAND_REF` to the reviewed
PR head, and set `CHROME` to a Chrome executable. Node 24+ and WebGPU are needed.
The missing `host_log` and `host_wgpu_submit` linker warnings are expected: the
real loader installs those imports, and the run fails if the transport does not
complete. The 4 GiB guest arena is the existing Wasm test configuration.

```sh
: "${CAND_REF:?Set CAND_REF to the exact PR head}"
: "${CHROME:?Set CHROME to the Chrome executable}"
BASE_REF=57e4684f46f1f666c85ce40668b10e7db839f1d8
scratch=$(mktemp -d)
git worktree add --detach "$scratch/base" "$BASE_REF"
git worktree add --detach "$scratch/candidate" "$CAND_REF"
for variant in base candidate; do
  emcmake cmake -S "$scratch/$variant/runtime" -B "$scratch/$variant-build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DPLAYGTA6_WASM_TESTS=ON -DPLAYGTA6_OPUS=OFF
  cmake --build "$scratch/$variant-build" --target playgta6_core --parallel 4
  mkdir -p "$scratch/$variant-transport"
  em++ -DPLAYGTA6_PROCESS_GUEST_SPACE_SIZE=4294967296ULL -I "$scratch/candidate/runtime" \
    -O3 -DNDEBUG -std=c++20 -pthread -sMEMORY64=1 -fexceptions \
    -sPTHREAD_POOL_SIZE=4 -sMODULARIZE=1 -sEXPORT_NAME=createRuntimeModule \
    -sALLOW_MEMORY_GROWTH=1 -sMAXIMUM_MEMORY=16GB -Wl,--wrap=sbrk \
    -sENVIRONMENT=worker -sERROR_ON_UNDEFINED_SYMBOLS=0 -lexports.js \
    "$scratch/candidate/tests/wasm_fragmented_queue_transport.cpp" \
    "$scratch/$variant-build/libplaygta6_core.a" -o "$scratch/$variant-transport/runtime.js"
done
for profile in default low; do
  node "$scratch/candidate/tools/browser_perf/check_wasm_fragmented_flush.cjs" \
    "$scratch/base-transport" "$scratch/candidate-transport" "$CHROME" --transport \
    "$scratch/base" "$scratch/candidate" "$profile"
done
```

For a negative control, compile the same fixture with
`-DPG6_SYNTHETIC_DROP_WRITE` into a separate baseline transport directory and
rerun the final command with that directory in place of `base-transport`. The
runner must fail on the first missing value at GPU readback byte 4096. The
fixture does not alter the oracle in that mode. Remove the scratch worktrees
with `git worktree remove --force` when finished.

## Current-main integration and transport

Against original main `7ea5e124` plus the merged shader-test fixture prerequisite, separate Emscripten 4.0.10 Wasm64 builds ran identical synthetic workloads on the same Apple M5 with Node 24.19, using seven sequential alternating pairs after warmup and a second seven-pair no-build run. For a 64 MiB fragmented buffer over 64 flushes, the largest C++ `new` request changed from 67,108,864 to 65,536 B; total requested changed from 4,295,237,896 to 4,464,904 B with 513 calls in both. Compared bytes (4,194,304), uploaded bytes (262,144), and packet digest `b4510a1f94ac6e65` matched. For the 8 MiB quarter-dirty workload over 16 flushes, total requested changed from 134,291,272 to 33,627,976 B, with 273 calls and 33,554,432 compared/uploaded bytes in both. Sampled linear memory stayed 15,032,647,680 B; allocation requests are not RSS or GPU memory.

Timing remains inconclusive under heavy, uncontrolled host load. Quarter-dirty median was 0.514032 to 0.764416 ms/flush in the first run (ranges 0.504976–1.171216 and 0.485696–1.028784), and 1.898816 to 2.195216 ms/flush in the rerun (ranges 1.381536–4.883888 and 1.190688–8.534832). A slowdown is possible; these samples do not establish its magnitude or a speedup.

The production queue transport proof above was rerun using current-main worker and loader files at `57e4684f`, with both default and requested low profiles. Baseline and candidate both matched the full 2 MiB GPU readback, with eight uploads totaling 32,768 B, 524,288 compared bytes and 12 worker packets. There were no reported device errors or losses. Telemetry showed one 2 MiB deferred destroy pending at observation; actual physical reclamation was not measured. The fixture does not exercise guest COM-vtable dispatch or the pthread MessagePort branch, and requesting the low profile here does not independently establish its staging limits. A dropped-write negative control failed at byte 4,096 as expected.

Upstream `873255a1` later changed virtual-memory held-pointer locking. Its interaction with this flush path requires a fresh build and alias/remap/concurrent-write validation; the above results do not establish behavior for that revision.
