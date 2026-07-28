#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from pathlib import Path
from collections import Counter

PAT = re.compile(r'(\d+)(?=\.[^.]+$)')


def list_files(folder: Path, n: int = 5):
    files = sorted([p for p in folder.iterdir() if p.is_file()]) if folder.exists() else []
    return files[:n], files


def ext_counts(files):
    c = Counter(p.suffix.lower() or '<noext>' for p in files)
    return dict(c)


def ids(files):
    out = set()
    for p in files:
        m = PAT.search(p.name)
        if m:
            out.add(int(m.group(1)))
    return out


def main():
    ap = argparse.ArgumentParser(description='Inspect raw DeepSense S32/S33 folder layout and shared frame ids.')
    ap.add_argument('--root', required=True, help='Root folder containing scenario32/ and scenario33/')
    args = ap.parse_args()

    root = Path(args.root)
    mapping = {
        'camera': ('unit1', 'camera_data'),
        'radar': ('unit1', 'radar_data'),
        'lidar': ('unit1', 'lidar_data'),
        'mmwave': ('unit1', 'mmWave_data'),
        'gps': ('unit2', 'GPS_data'),
    }

    for s in ('scenario32', 'scenario33'):
        print(f'\n===== {s} =====')
        id_sets = {}
        for name, (unit, sub) in mapping.items():
            folder = root / s / unit / sub
            print(f'\n[{name}] {folder}')
            if not folder.exists():
                print('  MISSING')
                continue
            sample, all_files = list_files(folder)
            print(f'  count: {len(all_files)}')
            print(f'  extensions: {ext_counts(all_files)}')
            print('  sample:')
            for p in sample:
                print(f'    - {p.name}')
            id_sets[name] = ids(all_files)
            if id_sets[name]:
                sample_ids = sorted(id_sets[name])[:5]
                tail_ids = sorted(id_sets[name])[-5:]
                print(f'  first ids: {sample_ids}')
                print(f'  last ids:  {tail_ids}')
        present = [v for v in id_sets.values() if v]
        if len(present) >= 2:
            common = set.intersection(*present)
            print(f'\ncommon frame ids across present modalities: {len(common)}')
            if common:
                common_sorted = sorted(common)
                print(f'first common ids: {common_sorted[:10]}')
                print(f'last common ids:  {common_sorted[-10:]}')


if __name__ == '__main__':
    main()
