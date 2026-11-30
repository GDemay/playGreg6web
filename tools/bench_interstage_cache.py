#!/usr/bin/env python3
"""Compare two server modules on original synthetic reflection; no HTTP/game timing.

Example: python tools/bench_interstage_cache.py --baseline-server /tmp/base/server/serve_local.py
The candidate defaults to this checkout. Output contains hashes, not input paths.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import statistics
import sys
import tempfile
import time


def load_module(name: str, path: Path):
    sys.path.insert(0, str(path.parent))
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    # Exercise the Windows policy without claiming to emulate Windows I/O.
    module._INTERSTAGE_METADATA_CACHE_RELIABLE = False
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-server", type=Path, required=True)
    parser.add_argument("--candidate-server", type=Path,
                        default=Path(__file__).resolve().parents[1] / "server/serve_local.py")
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--cold-samples", type=int, default=4)
    parser.add_argument("--sizes-mib", type=int, nargs="+", default=[8, 80])
    args = parser.parse_args()
    if min(args.samples, args.cold_samples, *args.sizes_mib) < 1:
        parser.error("sizes and sample counts must be positive")
    paths = {"baseline": args.baseline_server, "candidate": args.candidate_server}
    modules = {label: load_module(label, path) for label, path in paths.items()}
    result = {"python": platform.python_version(), "platform": platform.platform(),
              "source_sha256": {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in paths.items()},
              "samples": [], "summary": [], "mismatches": 0}
    with tempfile.TemporaryDirectory(prefix="pg6-synthetic-sidecar-") as directory:
        for size in args.sizes_mib:
            path = Path(directory) / "synthetic.reflect.json"
            # A large ignored field isolates full JSON decoding from compact output.
            document = {"schema": "playgta6-stage-reflection", "stages": {
                "0x1": {"stage": "vertex", "vs_outputs": [{"semantic_reg": 0, "location": 0}]}},
                "unrelated": "x" * (size * 1024 * 1024)}
            path.write_text(json.dumps(document), encoding="utf-8")
            del document
            caches = {k: m._InterstageSidecarCache() for k, m in modules.items()}
            expected = caches["baseline"].get_or_build(path)[0]
            for cache in caches.values():
                assert cache.get_or_build(path)[0] == expected
            for mode, count in (("warm", args.samples), ("cold-cache", args.cold_samples)):
                for iteration in range(count):
                    labels = ["baseline", "candidate"]
                    if iteration % 2:
                        labels.reverse()
                    for label in labels:
                        cache = caches[label] if mode == "warm" else modules[label]._InterstageSidecarCache()
                        start = time.perf_counter()
                        data, _ = cache.get_or_build(path)
                        elapsed = (time.perf_counter() - start) * 1000
                        if data != expected:
                            raise RuntimeError("compact output mismatch")
                        result["samples"].append({"MiB": size, "mode": mode, "label": label,
                                                  "iteration": iteration, "ms": elapsed})
                for label in modules:
                    values = [s["ms"] for s in result["samples"]
                              if (s["MiB"], s["mode"], s["label"]) == (size, mode, label)]
                    result["summary"].append({"MiB": size, "mode": mode, "label": label,
                                              "n": len(values), "median_ms": statistics.median(values),
                                              "min_ms": min(values), "max_ms": max(values)})
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
