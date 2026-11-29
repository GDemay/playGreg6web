#!/usr/bin/env python3
"""Sequential matched Wasm64 submission probes; all inputs are synthetic."""
import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import time
from pathlib import Path

CASES = [
    ('fragmented', 64, 32), ('fragmented-quarter', 8, 8), ('fragmented-half', 8, 8),
    ('fragmented-nearly-dense', 8, 8), ('fragmented-dense-resident', 8, 8),
    ('contiguous', 8, 16), ('fragmented-unaligned', 2, 8),
]
CONTROLS = [('contiguous', 8, 32), ('fragmented', 64, 64), ('fragmented-quarter', 8, 16)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--node', required=True, help='Node 24+ executable')
    p.add_argument('--before', required=True, help='baseline Emscripten .js executable')
    p.add_argument('--after', required=True, help='candidate Emscripten .js executable')
    p.add_argument('--baseline-commit', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--samples', type=int, default=7)
    p.add_argument('--controls', action='store_true', help='bounded no-build drift rerun')
    a = p.parse_args()
    if a.samples < 1:
        p.error('samples must be positive')
    paths = {'before': Path(a.before), 'after': Path(a.after)}
    cpu = platform.processor()
    if platform.system() == 'Darwin':
        cpu = subprocess.check_output(['sysctl', '-n', 'machdep.cpu.brand_string'], text=True).strip()
    result = {'base': a.baseline_commit, 'node': subprocess.check_output([a.node, '--version'], text=True).strip(),
              'os': platform.platform(), 'processor': cpu,
              'sampling': 'sequential alternating pairs; one warm invocation per binary and case; '
                          'instrumented C++ scalar/array operator new; timed flush excludes fixture writes and '
                          'packet checks; competing host work is not controlled',
              'unmeasured': 'browser/GPU/game timing, physical RSS, malloc and aligned allocations',
              'binaries': {}, 'cases': []}
    for label, path in paths.items():
        result['binaries'][label] = {suffix + '_sha256': hashlib.sha256(path.with_suffix('.' + suffix).read_bytes()).hexdigest()
                                     for suffix in ('js', 'wasm')}
    def load():
        return os.getloadavg() if hasattr(os, 'getloadavg') else None
    for mode, size, frames in (CONTROLS if a.controls else CASES):
        def run(label):
            start = load()
            t = time.monotonic()
            process = subprocess.run([a.node, str(paths[label]), str(size), str(frames), mode], text=True,
                                     capture_output=True, check=True, timeout=180)
            data = json.loads(process.stdout.strip().splitlines()[-1])
            if not data['correct']:
                raise RuntimeError('fixture output was not correct')
            data.update(host_load_start=start, host_load_end=load(), process_wall_s=time.monotonic() - t)
            return data
        run('before')
        run('after')
        row = {'mode': mode, 'size_mib': size, 'flushes': frames, 'before': [], 'after': []}
        for pair in range(a.samples):
            for label in (('before', 'after') if pair % 2 == 0 else ('after', 'before')):
                row[label].append(run(label))
        all_values = row['before'] + row['after']
        for field in ('digest', 'compared_bytes', 'written_bytes_per_flush', 'bytes'):
            if len({str(v[field]) for v in all_values}) != 1:
                raise RuntimeError(f'{mode}: baseline/candidate {field} differs')
        row['median_ms_per_flush'] = {k: statistics.median(v['wall_ms'] / frames for v in row[k]) for k in paths}
        row['range_ms_per_flush'] = {k: [min(v['wall_ms'] / frames for v in row[k]),
                                         max(v['wall_ms'] / frames for v in row[k])] for k in paths}
        result['cases'].append(row)
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps({'case': mode, 'median_ms_per_flush': row['median_ms_per_flush'],
                          'range_ms_per_flush': row['range_ms_per_flush']}), flush=True)


if __name__ == '__main__':
    main()
