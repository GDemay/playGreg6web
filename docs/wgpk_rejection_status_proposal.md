# Proposal: WGPK v3 rejected-stage records

**Proposed codec; not an approved runtime contract.** The accompanying writer and
inspectors are opt-in tools for a complete in-memory artifact. Existing pack
activation, hash-only shader lookup, range loading and fallback continue to
accept only v1/v2 and reject v3. This does not yet make a failed stage safe to
omit from a usable pack. In particular, an outer application may handle a failed
pack load by falling back to builtins; callers must not deploy v3 to the current
runtime or treat version rejection as a fail-closed execution guarantee.

## Encoding

All integers are little-endian. The 16-byte header has magic `WGPK`, version
`3`, entry count, and flags `0`. Each entry is 24 bytes:

| Bytes | Meaning |
| --- | --- |
| 0–7 | shader hash, u64 |
| 8 | stage: 1 vertex, 2 fragment, 3 compute |
| 9 | status: 0 WGSL, 1 rejected |
| 10–11 | reason, u16: 0 for WGSL; 1 for unresolved active interstage input |
| 12–15 | payload length in bytes, u32 |
| 16–23 | absolute payload offset, u64 |

WGSL is strict UTF-8 and may be empty. A rejected payload is a sanitized UTF-8
diagnostic of 1–4096 bytes; the producer is responsible for ensuring it does not
contain game data or secrets. Unknown versions, nonzero v3 flags, unknown
status/reason combinations, invalid stages or UTF-8, duplicate hashes,
overlapping ranges, and out-of-bounds or truncated tables or payloads are
errors. Zero-length ranges may touch another range's boundary but cannot lie
inside a nonempty range. All offsets, including empty payloads, must be at or
after the end of the table.

For v1/v2, bytes 9–11 of every entry remain reserved and must be zero. The Rust,
native, browser, and inspected offline Python readers now reject previously
tolerated nonzero values; other legacy semantics remain unchanged. The signature
scanner inspects only a bounded sample and cannot validate the whole pack.
Version 3 must not be passed through a legacy index or cache.

## Capability and follow-up

The separate inspection APIs return typed WGSL/rejection records and have no
runtime lookup call sites. Opting into the writer or inspector is not agreement
to load v3 in a game. Before runtime activation, a separate implementation and
review must specify sticky rejection through native and browser lookup, async
loads, caches, HTTP ranges, atomic generation changes, recovery, and all
fallback/compatibility paths. Ordinary missing shaders and explicit rejection
must remain distinguishable, without dropping required draws or dispatches.

A vertex stage can be shared by multiple pairs. The reported manifest has 16
flagged vertex stages associated with 121 pairs, including 99 associations not
flagged by the original guard; rejecting a stage can therefore affect more
pairs than the failing one. Those counts are attributed to the maintainer's
reported manifest, not a claim that all unflagged pairs are valid. The runtime
owner's explicit decision on shared-stage handling is still needed. This format
proposal does not solve exact lowering, shared-stage collateral loss, or prove
correct game output.
