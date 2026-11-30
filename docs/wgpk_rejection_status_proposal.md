# Proposal: atomic WGPK rejected-stage status

Status: **draft ABI proposal; not implemented or an active contract**. This
document requests review before dependent cross-track code changes, as required
by CONTRIBUTING. It accompanies the best-effort manifest blocker in #2424.

## Problem and scope

Today a WGPK entry represents WGSL, not an explicit translation failure. Omitting
a rejected stage makes its hash indistinguishable from an ordinary cache miss.
The default browser worker can then select a builtin shader. An offline summary
does not make this distinction available to the production draw path.

This proposal provides a partial explicit-failure mechanism: consumers can report
that required work could not execute. It does **not** implement exact interstage
or storage lowering, prove a valid interface unsupported, preserve an affected
draw, solve PARAM aliasing, or establish gameplay correctness. No implementation,
fallback default, packet layout or current pack format changes in this PR.

## Proposed wire format (requires ABI approval)

Reserve WGPK version **3**, with the existing 16-byte header and the v2 24-byte
TOC record layout. Integers are little-endian; offsets are absolute byte offsets.
Header flags remain zero. Version 3 gives these previously reserved bytes meaning:

| Record offset | Type | Meaning |
| --- | --- | --- |
| 0 | u64 | Existing resolved pack hash |
| 8 | u8 | Existing pack stage tag: 1 vertex, 2 fragment, 3 compute |
| 9 | u8 | Status: 0 WGSL, 1 rejected |
| 10 | u16 | Reason code: 0 for WGSL; nonzero for rejected |
| 12 | u32 | Payload length in bytes |
| 16 | u64 | Payload offset |

WGSL payloads retain current UTF-8 source semantics. Rejected payloads contain
only a sanitized UTF-8 diagnostic, 1 through 4096 bytes, and are never compiled.
Proposed reason code 1 means `unresolved_active_interstage_input`: the producer
could not lower a manifest pair safely, not that the guest workload is invalid.
Unknown versions, status tags, reason codes, invalid stage tags, invalid diagnostic
UTF-8, arithmetic overflow and out-of-file ranges fail pack activation explicitly.
Existing structural validation remains mandatory; all rejection diagnostics are
validated before activation, including for ranged loading.
For lazy WGSL payloads, validate UTF-8 on acquisition; malformed or unavailable
source becomes `LoadFailed` with an explicit pipeline error and no fallback.

The TOC status and identity are authoritative in the same artifact as the WGSL.
A late, absent or stale optional summary/sidecar must never determine whether a
hash is rejected. JSON summaries mirror status/reason for diagnostics; they are
not required to enforce it. This proposal does not extend shader-index.json v1;
that representation must fail an attempted export containing rejection records
until a separately reviewed status-capable schema exists.

## Identity, collisions and producer obligations

Preserve existing resolved 64-bit pack keys, including mesh-compute salting. The
hash remains the lookup identity; stage is a validated tag, not an additional
namespace that permits two different entries at one hash. Byte-identical records
may deduplicate. Different stage, status, reason or payload at one resolved hash
is an explicit collision error, including across packs in one activation set.
Existing keys do not prove absence of hash collisions.

A manifest rejection is authoritative over additional raw-directory inputs in
the same producer invocation: tombstone the exact resolved rejected key before
merging those inputs. Neither filler generation nor a second source may silently
resurrect it. Preserve an independently keyed salted mesh role. Streaming and
in-memory writers, parallel and serial preparation must produce the same status
set and counts (one rejection per resolved stage, not per referencing pair).
Merging independently produced success and rejection records is a collision,
requiring explicit user resolution rather than implicit source ordering.

Strict mode still fails without publishing a partial pack. A future explicitly
selected status-capable best-effort mode can retain unrelated successful entries
and rejection records, with a clearly non-success translation summary and counts
of affected required stages. Writers publish atomically and retain the previous
artifact on failure. No v1/v2 writer may discard required status silently.

Rejection of a shared VS key affects **every** dependent pipeline, including a
pair that could otherwise work. Per-pair rejection would require a different
pipeline/interface identity contract. This proposal does not solve that coupling;
approval of this format alone must not authorize #2424 to omit a shared VS
without separately reviewing that behavior and its loss of executable work.

## Consumer state and activation

Expose distinct `Ready`, `Pending`, `Missing`, `Rejected` and `LoadFailed` states
with resolved hash, stage and pack-generation identity. Only an ordinary proven
`Missing` keeps existing missing-shader fallback policy. A known `Rejected` must
produce an explicit pipeline error before any builtin or compile-error fallback.
`Pending` waits or reports pending; `LoadFailed` reports loading failure. Neither
may be converted to an ordinary miss. Stage mismatch is an explicit error.
Classification precedes dynamic WGSL registrations, cached successful modules,
inline overrides and router recovery. None may erase a rejection for a hash-only
request in the current generation. An explicit inline-source shader has its own
source identity; it must not register that source as a repair for the rejected
pack hash. Only activating a replacement generation can change that pack status.

Activate a pack set transactionally only after its complete index, rejection
records and collision checks have passed. Before that boundary, requests use the
previous valid generation or wait; they cannot assume absence in the pending
generation. Ranged WGSL fetches may remain lazy after classification. An initial
failed activation leaves the pack unavailable with an explicit load error; it
does not activate an empty pack. A failed replacement leaves the old generation
active and reports failure rather than pretending replacement succeeded.
All ranges belong to one immutable artifact snapshot: use immutable content URLs
or a strong validator with conditional range requests and verified responses.
Changed or missing validators, unexpected full responses and mismatched ranges
must not combine a prior index with new bytes. If a server cannot prove snapshot
consistency, fetch one validated whole artifact instead. A consistency failure
reports loading failure and requires a new activation, never a missing shader.

Cache keys include generation, resolved hash and validated stage. Replacement
invalidates dependent module/pipeline/error caches atomically. Late async replies
from an old generation cannot overwrite current status or complete a current
pipeline. Releasing fetched source bytes retains the authoritative CPU index and
rejection records. GPU device recovery retains these states while rebuilding
device objects. Only a successfully activated new generation can repair a
rejection; retrying compilation cannot turn it into fallback WGSL.

Browser sync and async pipeline creation, native execution, render and compute
paths must expose the same rejection. Binding a failed pipeline cannot leave a
previous pipeline silently active. Affected draws/dispatches are counted as
unexecuted required work with hash, stage and reason diagnostics; they cannot be
reported as successful rendering. Unrelated valid pipelines continue. Define
and test the concrete browser/native error surfaces in the implementation PR;
an offline warning alone is insufficient.

## Compatibility and rollout

WGPK v1/v2 bytes and ordinary missing-entry behavior remain unchanged. Readers
that only support v1/v2 cannot enforce rejected status; unsupported-version
handling in existing consumers is not a safety guarantee. Version 3 is opt-in
until all participating consumers are upgraded and tested. Retain existing
`auto` v1/v2 selection until a separate capability policy is approved. Explicit
v1/v2 output with required rejected entries fails rather than omitting them.
Deployment must gate v3 delivery on consumer support; never silently downgrade.

Implementation obligations span Rust pack/read/stream writers, browser binary
and ranged loaders, pack caches, fallback router and resource/pipeline paths,
the native shader pack index and executor, and Python WGPK readers/merge/subset/
inspection tools. Each must preserve status and reason or reject the format.
Tools may remove explicitly unselected records when subsetting, but may not
convert selected rejection records into success or absence. Existing GPU command
packets and HASH_ONLY identity remain unchanged under this proposal.

## Synthetic acceptance gates before implementation readiness

1. Round-trip original synthetic success/rejection packs through Rust serial,
   parallel and streaming paths and Python merge/subset/inspection. Cover unknown
   tags/codes, invalid UTF-8, truncated/ranged files, overflow, duplicate/conflicting
   hashes, mesh salted roles, authoritative raw-input tombstones and filler passes.
2. Load a pack through the production browser pack/cache path, then issue hash-only
   shader and pipeline commands with default fallback enabled. One valid pipeline
   must render the expected pixel; one rejected stage must produce the explicit
   error and zero builtin substitutions. Exercise render and compute, both sync
   and async, and failure after previously binding a valid pipeline.
3. Repeat with delayed index/payload ranges, failed activation, pack-set collisions,
   replacement during outstanding requests, source-byte release and device
   recovery, dynamic-source overrides and HTTP artifact replacement between
   ranges. Verify no stale success/fallback resurrects a rejected current hash,
   while unrelated valid work survives. Record actual errors and unexecuted work.
4. Run equivalent real native executor pack-to-pipeline/readback controls (Dawn on
   Windows and available local backend), including shared-VS collateral rejection
   as an explicit limitation. No injected WGSL bypass of pack status in the oracle.
5. Retain v1/v2 fixture bytes and ordinary-miss fallback tests unchanged. Prove new
   readers reject malformed v3 and version-limited readers refuse it; test the
   deployment support gate rather than relying on legacy failure behavior.

These gates specify future evidence, not results obtained by this documentation
PR. Required decisions are the version/status encoding, reason-code policy,
transactional activation/error surfaces, capability gate and acceptance of the
stage-level scope. Merge the dedicated ABI agreement before dependent code;
then review implementation and the separate #2424 behavior on their own evidence.
