#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    from plyfile import PlyData  # type: ignore
except Exception:  # pragma: no cover
    PlyData = None

ID_PAT = re.compile(r"(\d+)(?=\.[^.]+$)")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Convert raw DeepSense Scenario-32/33 folders into the standardized layout expected by "
            "beamguard_redesign_package_v2, and write the manifest CSV in one pass."
        )
    )
    p.add_argument("--raw_root", type=str, required=True, help="Folder containing scenario32/ and scenario33/")
    p.add_argument("--out_root", type=str, required=True, help="Output standardized folder")
    p.add_argument("--manifest_csv", type=str, required=True, help="Output manifest CSV path")
    p.add_argument("--scenarios", nargs="+", type=int, default=[32, 33])
    p.add_argument("--block_size", type=int, default=200, help="Frames per pseudo-segment block")
    p.add_argument(
        "--guard",
        type=int,
        default=13,
        help="Discard this many frames between blocks to reduce temporal leakage (recommend H+T=13)",
    )
    p.add_argument("--power_dim", type=int, default=64)
    p.add_argument("--lidar_grid", type=int, default=128)
    p.add_argument("--lidar_sample_for_bounds", type=int, default=100)
    p.add_argument("--copy_images", action="store_true", help="Copy .jpg files instead of symlinking")
    p.add_argument("--symlink_radar", action="store_true", help="Symlink raw radar .npy files instead of rewriting standardized copies")
    p.add_argument("--lidar_dtype", type=str, default="float16", choices=["float16", "float32"], help="Storage dtype for precomputed LiDAR BEV rasters")
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete and recreate output scenario folders if they already exist",
    )
    return p.parse_args()


def extract_id(path: Path) -> int:
    m = ID_PAT.search(path.name)
    if not m:
        raise ValueError(f"Could not parse numeric frame id from filename: {path}")
    return int(m.group(1))


def collect_ids(folder: Path) -> Dict[int, Path]:
    mapping: Dict[int, Path] = {}
    for p in folder.iterdir():
        if p.is_file():
            mapping[extract_id(p)] = p
    return mapping


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


SCHEMA = {
    "camera": ("unit1", "camera_data"),
    "radar": ("unit1", "radar_data"),
    "lidar": ("unit1", "lidar_data"),
    "mmwave": ("unit1", "mmWave_data"),
    "gps": ("unit2", "GPS_data"),
}


def scenario_dirs(raw_root: Path, scenario: int) -> Dict[str, Path]:
    base = raw_root / f"scenario{scenario}"
    return {k: base / unit / name for k, (unit, name) in SCHEMA.items()}


def load_gps_latlon(path: Path) -> Tuple[float, float]:
    vals = np.loadtxt(path, dtype=np.float64).reshape(-1)
    if vals.size < 2:
        raise ValueError(f"GPS file {path} does not contain at least two values (lat/lon).")
    lat, lon = float(vals[0]), float(vals[1])
    return lat, lon


def latlon_to_local_xy_m(lat: float, lon: float, lat0: float, lon0: float) -> Tuple[float, float]:
    # Equirectangular approximation is sufficient over a short roadway trajectory.
    meters_per_deg_lat = 110_540.0
    meters_per_deg_lon = 111_320.0 * math.cos(math.radians(lat0))
    x = (lon - lon0) * meters_per_deg_lon
    y = (lat - lat0) * meters_per_deg_lat
    return x, y


def load_power_vector(path: Path, power_dim: int) -> np.ndarray:
    arr = np.loadtxt(path, dtype=np.float32)
    arr = np.asarray(arr)
    if arr.ndim == 2 and arr.shape[1] == 2:
        arr = arr[:, 1]
    arr = arr.reshape(-1).astype(np.float32)
    if arr.size != power_dim:
        raise ValueError(
            f"Expected mmWave power vector of length {power_dim}, got shape {arr.shape} from {path}. "
            "Open the file to verify whether it stores beam powers directly or needs custom parsing."
        )
    return arr


def normalize_radar(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3:
        # Heuristic: CHW already if first dim is small; HWC if last dim is small.
        if arr.shape[0] <= 8:
            return arr
        if arr.shape[-1] <= 8:
            return np.transpose(arr, (2, 0, 1))
        # Fallback: keep first channel-like slice if both ends are large.
        return arr[:1]
    raise ValueError(f"Radar array must have 2 or 3 dims, got {arr.shape}")


def require_plyfile() -> None:
    if PlyData is None:
        raise RuntimeError(
            "The 'plyfile' package is required to convert LiDAR .ply files. Install it with:\n"
            "  python -m pip install plyfile"
        )


def load_ply_xyz(path: Path) -> np.ndarray:
    require_plyfile()
    ply = PlyData.read(str(path))
    vertex = ply["vertex"]
    names = set(vertex.data.dtype.names or [])
    if not {"x", "y", "z"}.issubset(names):
        raise ValueError(f"PLY file {path} is missing x/y/z fields. Found: {sorted(names)}")
    xyz = np.stack([vertex["x"], vertex["y"], vertex["z"]], axis=1).astype(np.float32)
    return xyz


def estimate_lidar_bounds(paths: Sequence[Path], max_files: int = 100) -> Tuple[float, float, float, float]:
    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    for p in list(paths)[: max_files]:
        xyz = load_ply_xyz(p)
        if xyz.size == 0:
            continue
        xs.append(xyz[:, 0])
        ys.append(xyz[:, 1])
    if not xs or not ys:
        raise ValueError("Could not estimate LiDAR bounds: no valid points were loaded.")
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    x_min, x_max = np.percentile(x, [1.0, 99.0]).tolist()
    y_min, y_max = np.percentile(y, [1.0, 99.0]).tolist()
    if x_max <= x_min:
        x_min, x_max = float(x.min()), float(x.max())
    if y_max <= y_min:
        y_min, y_max = float(y.min()), float(y.max())
    return float(x_min), float(x_max), float(y_min), float(y_max)


def lidar_to_bev_density(path: Path, grid: int, bounds: Tuple[float, float, float, float]) -> np.ndarray:
    xyz = load_ply_xyz(path)
    if xyz.size == 0:
        return np.zeros((1, grid, grid), dtype=np.float32)
    x_min, x_max, y_min, y_max = bounds
    x = xyz[:, 0]
    y = xyz[:, 1]
    keep = (x >= x_min) & (x <= x_max) & (y >= y_min) & (y <= y_max)
    x = x[keep]
    y = y[keep]
    bev = np.zeros((grid, grid), dtype=np.float32)
    if x.size == 0:
        return bev[None, ...]
    xi = np.clip(((x - x_min) / (x_max - x_min + 1e-8) * (grid - 1)).astype(np.int32), 0, grid - 1)
    yi = np.clip(((y - y_min) / (y_max - y_min + 1e-8) * (grid - 1)).astype(np.int32), 0, grid - 1)
    for a, b in zip(xi, yi):
        bev[grid - 1 - b, a] += 1.0
    bev = np.log1p(bev)
    if bev.max() > 0:
        bev /= bev.max()
    return bev[None, ...].astype(np.float32)


def link_or_copy_image(src: Path, dst: Path, copy_images: bool) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy_images:
        shutil.copy2(src, dst)
    else:
        os.symlink(src, dst)


def write_numpy(path: Path, arr: np.ndarray, dtype: np.dtype = np.float32) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.asarray(arr, dtype=dtype), allow_pickle=False)


def standardize_scenario(
    raw_root: Path,
    out_root: Path,
    scenario: int,
    block_size: int,
    guard: int,
    power_dim: int,
    lidar_grid: int,
    lidar_sample_for_bounds: int,
    copy_images: bool,
    symlink_radar: bool,
    lidar_dtype: str,
) -> Tuple[List[dict], dict]:
    dirs = scenario_dirs(raw_root, scenario)
    for name, d in dirs.items():
        if not d.exists():
            raise FileNotFoundError(f"Missing expected raw folder for scenario {scenario}: {d}")

    maps = {name: collect_ids(folder) for name, folder in dirs.items()}
    common_ids = sorted(set.intersection(*[set(m.keys()) for m in maps.values()]))
    if not common_ids:
        raise ValueError(f"No synchronized frame ids found for scenario {scenario}")

    # Estimate LiDAR raster bounds from a sample of synchronized frames.
    lidar_sample_paths = [maps["lidar"][fid] for fid in common_ids[:lidar_sample_for_bounds]]
    lidar_bounds = estimate_lidar_bounds(lidar_sample_paths, max_files=lidar_sample_for_bounds)

    scenario_out = out_root / f"scenario{scenario}"
    for sub in ["img", "radar", "lidar", "gps", "power"]:
        ensure_dir(scenario_out / sub)

    rows: List[dict] = []
    manifest_row_count = 0
    kept_ids: List[int] = []
    first_gps = load_gps_latlon(maps["gps"][common_ids[0]])
    lat0, lon0 = first_gps

    start = 0
    block_idx = 0
    while start < len(common_ids):
        block_ids = common_ids[start : start + block_size]
        if len(block_ids) < block_size:
            break
        segment_id = f"block_{block_idx:04d}"
        prev_x, prev_y = None, None

        for local_idx, fid in enumerate(block_ids):
            kept_ids.append(fid)
            stem = f"{local_idx:06d}"

            # Image
            img_src = maps["camera"][fid]
            img_dst = scenario_out / "img" / segment_id / f"{stem}.jpg"
            img_dst.parent.mkdir(parents=True, exist_ok=True)
            link_or_copy_image(img_src, img_dst, copy_images=copy_images)

            # Radar
            radar_dst = scenario_out / "radar" / segment_id / f"{stem}.npy"
            radar_dst.parent.mkdir(parents=True, exist_ok=True)
            if symlink_radar:
                if radar_dst.exists() or radar_dst.is_symlink():
                    radar_dst.unlink()
                os.symlink(maps["radar"][fid], radar_dst)
            else:
                radar_raw = np.load(maps["radar"][fid], allow_pickle=False)
                radar = normalize_radar(radar_raw)
                write_numpy(radar_dst, radar)

            # LiDAR -> BEV density raster
            lidar = lidar_to_bev_density(maps["lidar"][fid], grid=lidar_grid, bounds=lidar_bounds)
            lidar_dst = scenario_out / "lidar" / segment_id / f"{stem}.npy"
            write_numpy(lidar_dst, lidar, dtype=np.float16 if lidar_dtype == "float16" else np.float32)

            # GPS -> [x_m, y_m, dx_m, dy_m]
            lat, lon = load_gps_latlon(maps["gps"][fid])
            x_m, y_m = latlon_to_local_xy_m(lat, lon, lat0=lat0, lon0=lon0)
            if prev_x is None:
                dx_m, dy_m = 0.0, 0.0
            else:
                dx_m, dy_m = x_m - prev_x, y_m - prev_y
            prev_x, prev_y = x_m, y_m
            gps = np.asarray([x_m, y_m, dx_m, dy_m], dtype=np.float32)
            gps_dst = scenario_out / "gps" / segment_id / f"{stem}.npy"
            write_numpy(gps_dst, gps)

            # mmWave power -> length-64 vector
            power = load_power_vector(maps["mmwave"][fid], power_dim=power_dim)
            power_dst = scenario_out / "power" / segment_id / f"{stem}.npy"
            write_numpy(power_dst, power)
            best_beam = int(np.argmax(power))

            rows.append(
                {
                    "scenario": scenario,
                    "segment_id": segment_id,
                    "frame_idx": local_idx,
                    "raw_frame_id": fid,
                    "timestamp_ms": local_idx * 100,
                    "best_beam": best_beam,
                    "image_path": str(img_dst.relative_to(out_root)),
                    "radar_path": str(radar_dst.relative_to(out_root)),
                    "lidar_path": str(lidar_dst.relative_to(out_root)),
                    "gps_path": str(gps_dst.relative_to(out_root)),
                    "power_path": str(power_dst.relative_to(out_root)),
                }
            )
            manifest_row_count += 1

        block_idx += 1
        start += block_size + guard

    report = {
        "scenario": scenario,
        "raw_common_frames": len(common_ids),
        "used_frames": len(kept_ids),
        "num_segments": block_idx,
        "block_size": block_size,
        "guard": guard,
        "lidar_bounds": {
            "x_min": lidar_bounds[0],
            "x_max": lidar_bounds[1],
            "y_min": lidar_bounds[2],
            "y_max": lidar_bounds[3],
        },
        "radar_storage": "symlink" if symlink_radar else "standardized_npy",
        "lidar_storage_dtype": lidar_dtype,
    }
    return rows, report


def main() -> None:
    args = parse_args()
    raw_root = Path(args.raw_root).expanduser().resolve()
    out_root = Path(args.out_root).expanduser().resolve()
    manifest_csv = Path(args.manifest_csv).expanduser().resolve()

    if args.overwrite and out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    manifest_csv.parent.mkdir(parents=True, exist_ok=True)

    all_rows: List[dict] = []
    reports: List[dict] = []
    for scenario in args.scenarios:
        rows, report = standardize_scenario(
            raw_root=raw_root,
            out_root=out_root,
            scenario=int(scenario),
            block_size=args.block_size,
            guard=args.guard,
            power_dim=args.power_dim,
            lidar_grid=args.lidar_grid,
            lidar_sample_for_bounds=args.lidar_sample_for_bounds,
            copy_images=args.copy_images,
            symlink_radar=args.symlink_radar,
            lidar_dtype=args.lidar_dtype,
        )
        all_rows.extend(rows)
        reports.append(report)
        print(json.dumps(report, indent=2))

    manifest = pd.DataFrame(all_rows).sort_values(["scenario", "segment_id", "frame_idx"]).reset_index(drop=True)
    manifest.to_csv(manifest_csv, index=False)
    report_path = manifest_csv.with_suffix(".report.json")
    report_path.write_text(json.dumps(reports, indent=2))
    print(f"Wrote manifest with {len(manifest)} rows to {manifest_csv}")
    print(f"Wrote report to {report_path}")


if __name__ == "__main__":
    main()
