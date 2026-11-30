//! Opt-in, full-buffer WGPK v3 **inspection codec**.
//!
//! This module does not activate a pack or participate in runtime shader lookup.
//! Legacy pack readers continue to reject version 3 until runtime consumers can
//! enforce rejected-stage status without fallback.
use std::collections::HashSet;
use std::fmt;

use crate::convert::ShaderStage;
use crate::pack::{
    PACK_ENTRY_BYTES_V2, PACK_HEADER_BYTES, PACK_VERSION_V2, PackError, PackVersion, TocEntry,
    encode_pack_toc, plan_pack_entry_offsets, read_pack_toc,
};

pub const WGPK_V3: u32 = 3;
pub const MAX_REJECTION_DIAGNOSTIC_BYTES: usize = 4096;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum V3Payload {
    Wgsl(String),
    /// Reason code 1: a live interstage input could not be lowered safely.
    UnresolvedActiveInterstageInput(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct V3Entry {
    pub hash: u64,
    pub stage: ShaderStage,
    pub payload: V3Payload,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum V3CodecError {
    Legacy(PackError),
    Invalid(String),
}
impl fmt::Display for V3CodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Legacy(e) => write!(f, "{e}"),
            Self::Invalid(e) => f.write_str(e),
        }
    }
}
impl std::error::Error for V3CodecError {}
impl From<PackError> for V3CodecError {
    fn from(e: PackError) -> Self {
        Self::Legacy(e)
    }
}

fn payload(entry: &V3Entry) -> Result<(&str, u8, u16), V3CodecError> {
    match &entry.payload {
        V3Payload::Wgsl(text) => Ok((text, 0, 0)),
        V3Payload::UnresolvedActiveInterstageInput(text) => {
            if text.is_empty() || text.len() > MAX_REJECTION_DIAGNOSTIC_BYTES {
                return Err(V3CodecError::Invalid(
                    "v3 rejection diagnostic length must be 1..=4096 bytes".into(),
                ));
            }
            Ok((text, 1, 1))
        }
    }
}

/// Build an opt-in v3 artifact for codec validation. It is not enabled by the
/// existing `pack-rdna2` writer or accepted by normal runtime readers.
pub fn write_v3_inspection_pack(entries: &[V3Entry]) -> Result<Vec<u8>, V3CodecError> {
    let mut seen = HashSet::with_capacity(entries.len());
    let mut lengths = Vec::with_capacity(entries.len());
    for entry in entries {
        if !seen.insert(entry.hash) {
            return Err(V3CodecError::Invalid("duplicate v3 hash".into()));
        }
        let (text, _, _) = payload(entry)?;
        lengths.push(
            u32::try_from(text.len())
                .map_err(|_| V3CodecError::Invalid("v3 payload too large".into()))?,
        );
    }
    let (layout, ranges) = plan_pack_entry_offsets(&lengths, PackVersion::V2)?;
    let total = usize::try_from(layout.total_size)
        .map_err(|_| V3CodecError::Invalid("v3 pack exceeds address space".into()))?;
    let toc: Vec<TocEntry> = entries
        .iter()
        .zip(ranges)
        .map(|(entry, (offset, length))| TocEntry {
            hash: entry.hash,
            stage: entry.stage,
            offset,
            length,
        })
        .collect();
    let mut bytes = encode_pack_toc(PACK_VERSION_V2, 0, &toc)?;
    bytes
        .try_reserve_exact(total - bytes.len())
        .map_err(|_| V3CodecError::Invalid("v3 pack allocation failed".into()))?;
    bytes[4..8].copy_from_slice(&WGPK_V3.to_le_bytes());
    for (i, entry) in entries.iter().enumerate() {
        let (text, status, reason) = payload(entry)?;
        let pos = PACK_HEADER_BYTES + i * PACK_ENTRY_BYTES_V2;
        bytes[pos + 9] = status;
        bytes[pos + 10..pos + 12].copy_from_slice(&reason.to_le_bytes());
        bytes.extend_from_slice(text.as_bytes());
    }
    Ok(bytes)
}

/// Inspect a complete v3 artifact. This returns inert status records, never a
/// `ShaderPack`, and is intentionally not available to normal runtime lookup.
pub fn inspect_v3_pack(bytes: &[u8]) -> Result<Vec<V3Entry>, V3CodecError> {
    if bytes.len() < PACK_HEADER_BYTES || &bytes[..4] != b"WGPK" {
        return Err(V3CodecError::Invalid(
            "invalid or truncated v3 header".into(),
        ));
    }
    if u32::from_le_bytes(bytes[4..8].try_into().unwrap()) != WGPK_V3 {
        return Err(V3CodecError::Invalid("expected WGPK v3".into()));
    }
    if bytes[12..16] != [0; 4] {
        return Err(V3CodecError::Invalid("nonzero v3 header flags".into()));
    }
    let count = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let end = count
        .checked_mul(PACK_ENTRY_BYTES_V2)
        .and_then(|n| PACK_HEADER_BYTES.checked_add(n))
        .filter(|&n| n <= bytes.len())
        .ok_or_else(|| V3CodecError::Invalid("truncated v3 table".into()))?;
    // Reuse the production v2 TOC validator for stage, unique hash, bounds and
    // overlap checks. Only the small TOC is copied, not the shader payload.
    let mut toc = bytes[..end].to_vec();
    toc[4..8].copy_from_slice(&PACK_VERSION_V2.to_le_bytes());
    for i in 0..count {
        let p = PACK_HEADER_BYTES + i * PACK_ENTRY_BYTES_V2;
        toc[p + 9..p + 12].fill(0);
    }
    let parsed = read_pack_toc(&toc, bytes.len() as u64)?;
    let mut result = Vec::with_capacity(count);
    for (i, record) in parsed.entries.into_iter().enumerate() {
        let p = PACK_HEADER_BYTES + i * PACK_ENTRY_BYTES_V2;
        let status = bytes[p + 9];
        let reason = u16::from_le_bytes([bytes[p + 10], bytes[p + 11]]);
        let start = usize::try_from(record.offset)
            .map_err(|_| V3CodecError::Invalid("v3 offset exceeds address space".into()))?;
        let end = start
            .checked_add(record.length as usize)
            .filter(|&n| n <= bytes.len())
            .ok_or_else(|| V3CodecError::Invalid("v3 payload out of bounds".into()))?;
        let text = std::str::from_utf8(&bytes[start..end])
            .map_err(|_| V3CodecError::Invalid("v3 payload is not UTF-8".into()))?
            .to_owned();
        let payload = match (status, reason) {
            (0, 0) => V3Payload::Wgsl(text),
            (1, 1) if !text.is_empty() && text.len() <= MAX_REJECTION_DIAGNOSTIC_BYTES => {
                V3Payload::UnresolvedActiveInterstageInput(text)
            }
            _ => {
                return Err(V3CodecError::Invalid(format!(
                    "invalid v3 status/reason or diagnostic at entry {i}"
                )));
            }
        };
        result.push(V3Entry {
            hash: record.hash,
            stage: record.stage,
            payload,
        });
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack::{PackEntry, read_pack, read_pack_toc, write_pack, write_pack_versioned};

    fn sample() -> Vec<V3Entry> {
        vec![
            V3Entry {
                hash: 1,
                stage: ShaderStage::Vertex,
                payload: V3Payload::Wgsl("@vertex fn main() {}".into()),
            },
            V3Entry {
                hash: 2,
                stage: ShaderStage::Fragment,
                payload: V3Payload::UnresolvedActiveInterstageInput("missing input λ".into()),
            },
            V3Entry {
                hash: 3,
                stage: ShaderStage::Compute,
                payload: V3Payload::Wgsl(String::new()),
            },
        ]
    }
    #[test]
    fn round_trip_and_legacy_readers_reject_v3() {
        let entries = sample();
        let bytes = write_v3_inspection_pack(&entries).unwrap();
        assert_eq!(&bytes[4..8], &3u32.to_le_bytes());
        assert_eq!(&bytes[16 + 24 + 9..16 + 24 + 12], &[1, 1, 0]);
        assert_eq!(inspect_v3_pack(&bytes).unwrap(), entries);
        assert!(read_pack(&bytes).is_err());
        assert!(read_pack_toc(&bytes, bytes.len() as u64).is_err());
    }
    #[test]
    fn rejects_malformed_metadata_and_payloads() {
        let bytes = write_v3_inspection_pack(&sample()).unwrap();
        let mut cases = Vec::new();
        cases.push(bytes[..15].to_vec());
        cases.push(bytes[..16 + 24].to_vec());
        for (at, value) in [
            (4, 4),
            (12, 1),
            (16 + 8, 0),
            (16 + 9, 2),
            (16 + 10, 1),
            (16 + 24 + 10, 2),
        ] {
            let mut b = bytes.clone();
            b[at] = value;
            cases.push(b);
        }
        let mut b = bytes.clone();
        b[16 + 24..16 + 24 + 8].copy_from_slice(&1u64.to_le_bytes());
        cases.push(b);
        let mut b = bytes.clone();
        b[16 + 24 + 16..16 + 24 + 24].copy_from_slice(&u64::MAX.to_le_bytes());
        cases.push(b);
        let mut b = bytes.clone();
        b[16 + 24 + 16..16 + 24 + 24].copy_from_slice(&(16u64 + 3 * 24).to_le_bytes());
        cases.push(b);
        let mut b = bytes.clone();
        let start = u64::from_le_bytes(b[32..40].try_into().unwrap()) as usize;
        b[start] = 0xff;
        cases.push(b);
        let mut b = bytes.clone();
        b[16 + 24 + 12..16 + 24 + 16].copy_from_slice(&0u32.to_le_bytes());
        cases.push(b);
        for (i, b) in cases.iter().enumerate() {
            assert!(inspect_v3_pack(b).is_err(), "case {i}");
        }
        let mut duplicate = sample();
        duplicate[1].hash = 1;
        assert!(write_v3_inspection_pack(&duplicate).is_err());
        for text in [String::new(), "x".repeat(4097)] {
            let mut entries = sample();
            entries[1].payload = V3Payload::UnresolvedActiveInterstageInput(text);
            assert!(write_v3_inspection_pack(&entries).is_err());
        }
    }
    #[test]
    fn legacy_readers_reject_each_reserved_byte() {
        let entry = PackEntry {
            hash: 7,
            stage: ShaderStage::Compute,
            wgsl: "x".into(),
        };
        for bytes in [
            write_pack(&[entry.clone()], 0).unwrap(),
            write_pack_versioned(&[entry], 0, PackVersion::V2).unwrap(),
        ] {
            for offset in 9..12 {
                let mut malformed = bytes.clone();
                malformed[16 + offset] = 1;
                assert!(read_pack(&malformed).is_err());
                assert!(read_pack_toc(&malformed, malformed.len() as u64).is_err());
            }
        }
    }
}
