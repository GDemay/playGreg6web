"""Synthetic cross-reader tests for reserved bytes in legacy WGPK entries."""
import io
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import diff_missing_shaders as diff
import inspect_wgsl_pack as inspect
import merge_wgsl_packs as merge
import pack_rdna2_fallback_shaders as fallback
import preflight
import prepare_local
import scan_shaders
import stage_browser_boot as browser
import stage_reflection_sidecar as reflection
import subset_wgsl_pack as subset
import verify_frame1_replay as replay
import verify_browser_boot_bundle as bundle
import wgpk_io


def pack(version):
    source = b"@compute @workgroup_size(1) fn main() {}"
    header = struct.pack("<4sIII", b"WGPK", version, 1, 0)
    if version == 1:
        entry = struct.pack("<QB3sII", 1, 3, bytes(3), 36, len(source))
    else:
        entry = struct.pack("<QB3sIQ", 1, 3, bytes(3), len(source), 40)
    return header + entry + source


class LegacyReservedBytes(unittest.TestCase):
    def test_all_entry_readers_reject_each_reserved_byte(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.pack"
            for version in (1, 2):
                valid = pack(version)
                path.write_bytes(valid)
                self.assertEqual(len(inspect.parse_wgpk(valid).entries), 1)
                self.assertTrue(prepare_local.validate_shader_pack_header(path)["ok"])
                self.assertTrue(browser.validate_wgpk_pack(path)[0])
                self.assertTrue(bundle.inspect_wgsl_pack_file("synthetic.pack", path)[0]["ok"])
                self.assertEqual(len(reflection.parse_wgpk_toc_bytes(valid)), 1)
                self.assertEqual(len(merge.read_toc(path)), 1)
                self.assertEqual(len(subset.read_toc(path)), 1)
                self.assertEqual(len(diff.read_wgpk_toc(path).entries), 1)
                if version == 1:
                    self.assertTrue(preflight.inspect_wgpk_header(path)["headerValid"])
                    self.assertEqual(len(replay.parse_wgpk_bytes(valid).entries), 1)
                    self.assertEqual(len(fallback.verify_wgpk_pack(valid).entries), 1)
                    self.assertIsNotNone(scan_shaders._validate_wgpk_at(valid, 0, 0, len(valid)))
                for pos in (9, 10, 11):
                    with self.subTest(version=version, byte=pos):
                        bad = bytearray(valid)
                        bad[16 + pos] = 1
                        path.write_bytes(bad)
                        with self.assertRaises(inspect.WgpkParseError) as exc:
                            inspect.parse_wgpk(bad)
                        self.assertEqual(exc.exception.code, "invalid_reserved")
                        with self.assertRaises(inspect.WgpkParseError):
                            inspect.parse_wgpk_toc(bad)
                        with self.assertRaises(inspect.WgpkParseError):
                            inspect.load_wgpk_toc_streaming(io.BytesIO(bad))
                        self.assertIn("invalid_reserved", [v.code for v in inspect.verify_wgsl_pack_syntax(bad).violations])
                        with self.assertRaisesRegex(ValueError, "reserved"):
                            reflection.parse_wgpk_toc_bytes(bad)
                        for reader in (merge.read_toc, subset.read_toc, diff.read_wgpk_toc):
                            with self.assertRaisesRegex(ValueError, "reserved"):
                                reader(path)
                        self.assertFalse(prepare_local.validate_shader_pack_header(path)["ok"])
                        self.assertFalse(browser.validate_wgpk_pack(path)[0])
                        self.assertFalse(bundle.inspect_wgsl_pack_file("synthetic.pack", path)[0]["ok"])
                        if version == 1:
                            self.assertFalse(preflight.inspect_wgpk_header(path)["headerValid"])
                            with self.assertRaisesRegex(ValueError, "reserved"):
                                replay.parse_wgpk_bytes(bad)
                            with self.assertRaisesRegex(ValueError, "reserved"):
                                fallback.verify_wgpk_pack(bad)
                            self.assertIsNone(scan_shaders._validate_wgpk_at(bad, 0, 0, len(bad)))

    def test_v3_never_activates_legacy_readers(self):
        raw = bytearray(pack(2))
        raw[4] = 3
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.pack"
            path.write_bytes(raw)
            for reader in (inspect.parse_wgpk, inspect.parse_wgpk_toc,
                           reflection.parse_wgpk_toc_bytes, replay.parse_wgpk_bytes,
                           fallback.verify_wgpk_pack):
                with self.assertRaisesRegex(ValueError, "version"):
                    reader(raw)
            for reader in (merge.read_toc, subset.read_toc, diff.read_wgpk_toc):
                with self.assertRaises(ValueError):
                    reader(path)
            self.assertFalse(prepare_local.validate_shader_pack_header(path)["ok"])
            self.assertFalse(browser.validate_wgpk_pack(path)[0])
            self.assertFalse(bundle.inspect_wgsl_pack_file("synthetic.pack", path)[0]["ok"])
            self.assertFalse(preflight.inspect_wgpk_header(path)["headerValid"])
            self.assertIsNone(scan_shaders._validate_wgpk_at(raw, 0, 0, len(raw)))

    def test_later_chunk_reports_offending_entry(self):
        raw = bytearray(pack(1))
        original = bytes(raw[16:36])
        records = original + original
        records = bytearray(records)
        records[20 + 11] = 1
        with self.assertRaises(wgpk_io.ReservedBytesError) as ctx:
            list(wgpk_io.iter_toc_chunks(io.BytesIO(records), 1, 2, chunk_entries=1))
        self.assertEqual(ctx.exception.index, 1)

    def test_chunk_helper_refuses_unsupported_versions(self):
        with self.assertRaisesRegex(ValueError, "version"):
            list(wgpk_io.iter_toc_chunks(io.BytesIO(b""), 3, 0))


if __name__ == "__main__":
    unittest.main()
