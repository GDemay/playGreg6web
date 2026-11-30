# Proposal: exact readback completion and bounded ordering

Status: design for review; no packet or behavior change. This is independent of
the WGPK shader-rejection proposal. It addresses two observed problems on main
`873255a13a165895fc48430a856dac9f7fb78ea4`:

* `done_addr` is a count, but callbacks for distinct `mapAsync` buffers may
  settle out of order. A later completion can make `ReadbackGate` mark an
  earlier request complete and publish its fence before the earlier bytes
  arrive. The same ordering is possible in the native asynchronous map path.
* The compute-texture retile path uses all-`0xff` bytes as a delivery sentinel.
  A valid all-`0xff` result collides with it, and its current 4-byte scan also
  rejects a two-byte 1×1 R16_FLOAT result. Completion alone cannot distinguish
  successful delivery from failure: the existing ABI increments the counter in
  both cases.

The standalone probes under `tools/readback_probes/` reproduce the defects with
original synthetic data. They deliberately assert the *existing* defect and
are not registered as passing CI tests. The browser order probe uses real GPU
buffers and the real worker; a test-only wrapper withholds the first map promise
until the controller releases it. The unmodified-worker control reads both
buffers correctly. The native probe invokes the production native delivery
helper and the real gate in a forced order; it is not a Dawn GPU validation.
The sentinel probe performs actual WebGPU texture readbacks before calling the
production gate callback and retile function. In the all-`0xff` case the GPU
readback destination starts at zero, independently demonstrating the returned
bytes before passing those bytes to the retile function.

## Required contract

1. Completions must represent a contiguous prefix **per completion stream**,
   across command batches and submissions, including success and failure. A
   later map settling first must not complete an earlier request or its fence.
   Also defer writes to guest destinations in stream order: simply delaying the
   counter can corrupt overlapping destinations when later data is copied first.
2. Every admitted request needs an unambiguous per-request result: pending,
   delivered in full, or failed. A consumer publishes data and a terminal
   status before the associated ordered completion with release ordering; the
   producer observes status and data after acquire. Status storage must have
   checked bounds/alignment and stay alive until the request and all possible
   callbacks retire. Failure must remain visible, not masquerade as valid data.
3. Negotiate support before using any new packet or status field. Existing
   opcodes and their failure-completion meaning remain intact for old peers;
   unknown opcodes are skipped by old consumers, so silently sending a new one
   is unsafe. An older consumer cannot distinguish valid sentinel data from a
   failure; the fallback must explicitly report unsupported behavior rather than
   silently claiming exact readback. The precise capability handshake and opcode
   layout need an ABI review before implementation.
4. Across lost devices, teardown, failed mapping, invalid destinations and
   recovery, each admitted request must reach one terminal outcome exactly
   once. Failed requests still allow the ordered prefix to make progress, with
   failures reported; late callbacks from a canceled or prior-generation device
   cannot write into a new guest memory or publish twice. Already delivered
   successes must not be overwritten by a later failure.
5. A stalled early request cannot cause unbounded retained work. The current
   gate records ring overflow; it does not provide a hard admission bound, and
   the browser's Present backpressure is not a readback acknowledgement. A
   lossless solution therefore needs producer-to-consumer admission/backpressure
   or a reviewed alternative. Wait outside submission/arena locks, continue
   submitting work needed for the awaited maps, and make progress without
   Present. Multi-readback command lists larger than the bound need an explicit
   design that preserves packet ordering and avoids waiting for work that has
   not yet been submitted. Do not drop work or use arbitrary loop/time caps.

A consumer-only FIFO using the existing ABI can address prefix order, provided
it orders both data and completions across submissions and handles all failure
and recovery paths. It does **not** solve the sentinel/status ambiguity and is
not by itself proof of an end-to-end memory bound. Holding later mapped buffers
behind a stalled earlier request without producer backpressure retains an
unbounded number of later requests. This proposal intentionally leaves the
admission mechanism and ABI encoding open for joint review.

## Validation required for an implementation

* Deterministically force second-before-first map completion, including across
  different submissions, and assert no early guest callback, fence or data
  publication. Cover overlapping destinations, multiple streams/devices,
  completion-counter wrap, no Present, and normal unforced real WebGPU output.
* Exercise R16_FLOAT 1×1, all-`0xff` R32_FLOAT, and normal control data through
  GPU readback and the actual retile callback with an independent byte oracle.
  Inject invalid ranges, map rejection, device loss, teardown/recovery and late
  callbacks; verify explicit failures, exactly-once completion and no stale
  guest writes. Retain these errors in diagnostics.
* Stress the agreed admission bound with stalled and then resumed maps, batches
  larger than the ordinary window, aliases and concurrent writers; measure
  pending/peak bytes and prove progress rather than dropping work.
* Run affected Wasm tests and real browser/WebGPU readback, Linux C++ runtime
  tests, and Windows Dawn validation on the exact candidate head. Mocked maps
  establish scheduling behavior only; they are not GPU speed evidence.

## Reproduce the baseline findings

Run from the root of a clean checkout of this proposal's exact review head,
which contains `tools/readback_probes/`. The pinned production baseline
`873255a13a165895fc48430a856dac9f7fb78ea4` does not itself contain those probe
files. The first command below verifies that the proposal checkout's production
runtime and web sources are unchanged from that baseline. Activate Emscripten
4.0.10 and set `CHROME` to a WebGPU-capable Chrome executable. The probes
require Node 24+. They use only synthetic 4-byte buffers and 1×1 textures and
load that checkout's actual loader and GPU worker. All output and build files
go to a scratch directory. Their success means the *baseline defect was
reproduced*, not that readback behavior is correct.

```sh
: "${CHROME:?Set CHROME to the Chrome executable}"
BASELINE=873255a13a165895fc48430a856dac9f7fb78ea4
git diff --exit-code "$BASELINE" -- runtime web
test -r tools/readback_probes/wasm_order.cpp && test -r tools/readback_probes/sentinel.cpp
scratch=$(mktemp -d)
emcmake cmake -S runtime -B "$scratch/wasm-build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DPLAYGTA6_WASM_TESTS=ON -DPLAYGTA6_OPUS=OFF
cmake --build "$scratch/wasm-build" --target playgta6_core --parallel 4
for variant in control forced sentinel; do
  mkdir -p "$scratch/$variant"
  define=
  source_file=tools/readback_probes/wasm_order.cpp
  if [ "$variant" = forced ]; then define=-DPG6_FORCE_OUT_OF_ORDER; fi
  if [ "$variant" = sentinel ]; then source_file=tools/readback_probes/sentinel.cpp; fi
  em++ $define -DPLAYGTA6_PROCESS_GUEST_SPACE_SIZE=4294967296ULL -I runtime \
    -O3 -DNDEBUG -std=c++20 -pthread -sMEMORY64=1 -fexceptions \
    -sPTHREAD_POOL_SIZE=4 -sMODULARIZE=1 -sEXPORT_NAME=createRuntimeModule \
    -sALLOW_MEMORY_GROWTH=1 -sMAXIMUM_MEMORY=16GB -Wl,--wrap=sbrk \
    -sENVIRONMENT=worker -sERROR_ON_UNDEFINED_SYMBOLS=0 -lexports.js \
    "$source_file" "$scratch/wasm-build/libplaygta6_core.a" -o "$scratch/$variant/runtime.js"
done
node tools/readback_probes/browser.cjs order "$scratch/control" "$scratch/forced" "$CHROME" "$PWD"
node tools/readback_probes/browser.cjs sentinel "$scratch/sentinel" "$scratch/sentinel" "$CHROME" "$PWD"
cmake -S runtime -B "$scratch/native-build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DPLAYGTA6_OPUS=OFF
cmake --build "$scratch/native-build" --target playgta6_core --parallel 4
c++ -std=c++20 -O3 -DNDEBUG -I runtime tools/readback_probes/native_order.cpp \
  "$scratch/native-build/libplaygta6_core.a" -o "$scratch/native-order"
"$scratch/native-order"
```

The Wasm linker warnings for `host_log` and `host_wgpu_submit` are expected;
the production loader supplies those imports. The browser order result includes
`ORDER_FORCED_EARLY` with `done=1`, first bytes `00000000`, second bytes
`22222222`, and the first callback and fence already signaled; after the
explicit release both results are correct. The unmodified worker control has
both expected outputs. The native CPU-model probe reports the same early and
final states when the native delivery helper is invoked in reverse order. The
sentinel probe reports that R16_FLOAT `0x3c00` and R32_FLOAT `0xffffffff` were
read from the GPU but not retiled, while R32_FLOAT `0x3f800000` was retiled.
These are baseline correctness observations, not performance measurements.
