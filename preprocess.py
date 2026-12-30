"""DrivAerML preprocessing.

Data: https://huggingface.co/datasets/neashton/drivaerml (CC BY-SA 4.0)
Adapted from:
https://github.com/Physics-Scaling/GeoPT/blob/main/data_preprocess/DrivAerML_process.py
"""

import argparse
import base64
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


TRAIN_IDS = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
    11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
    21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
    31, 32, 33, 34, 35, 36, 37, 38, 39, 40,
    41, 42, 43, 46, 47, 48, 49, 50, 51, 52,
    54, 55, 56, 57, 58, 59, 61, 62, 63, 65,
    66, 68, 69, 74, 75, 76, 77, 78, 85, 86,
    87, 88, 89, 90, 91, 92, 93, 101, 102, 103,
    104, 44, 134, 135, 136, 137, 138, 139, 140, 141,
    142, 143, 145, 146, 149, 150, 151, 152, 153, 154,
]
TEST_IDS = [
    112, 113, 114, 115, 116, 117, 118, 119, 120, 121,
    122, 123, 124, 125, 127, 128, 129, 130, 131, 132,
]


REPO = "neashton/drivaerml"
ENDPOINT = os.getenv("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
VOLUME_POINTS, SURFACE_POINTS = 60000, 10000


def read_surface(path):
    import pyvista as pv

    mesh = pv.read(path)
    point_data = "pMeanTrim" in mesh.point_data
    points = mesh.points if point_data else mesh.cell_centers().points
    mesh = mesh.compute_normals(point_normals=point_data, cell_normals=not point_data)
    fields = mesh.point_data if point_data else mesh.cell_data
    xyz = np.asarray(points[::10], dtype=np.float64)[:, [0, 2, 1]].copy()
    normals = np.asarray(fields["Normals"][::10])[:, [0, 2, 1]]
    pressure = np.asarray(fields["pMeanTrim"][::10]).reshape(-1)

    floor = float(xyz[:, 1].min())
    scale = 5.0 / float(np.ptp(xyz[:, 0]))
    xyz[:, 1] -= floor
    xyz *= scale
    center = float(xyz[:, 0].mean())
    xyz[:, 0] -= center
    return xyz, normals, pressure, (floor, scale, center)


def read_range(url, start, size):
    import requests

    headers = {"Range": f"bytes={start}-{start + size - 1}"}
    for attempt in range(5):
        try:
            with requests.get(url, headers=headers, stream=True, timeout=120) as response:
                response.raise_for_status()
                if response.status_code != 206 or len(response.content) != size:
                    raise IOError("Incomplete VTU range")
                return response.content
        except OSError:
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def volume_reader(directory, run_id):
    """Read byte ranges across the split VTU without assembling the full mesh."""
    import requests

    name = f"volume_{run_id}.vtu"
    local = directory / name
    if local.is_file():
        def read(start, size):
            with local.open("rb") as stream:
                stream.seek(start)
                return stream.read(size)
        return read

    response = requests.get(f"{ENDPOINT}/api/datasets/{REPO}/tree/main/run_{run_id}", timeout=60)
    response.raise_for_status()
    parts = sorted(
        (item["path"], item["size"]) for item in response.json()
        if Path(item["path"]).name == name or Path(item["path"]).match(f"{name}.*.part")
    )
    if not parts:
        raise FileNotFoundError(name)

    def read(start, size):
        chunks = []
        for path, length in parts:
            if start < length:
                count = min(size, length - start)
                url = f"{ENDPOINT}/datasets/{REPO}/resolve/main/{path}"
                chunks.append(read_range(url, start, count))
                size -= count
                if not size:
                    break
            start = max(0, start - length)
        return b"".join(chunks)
    return read


def volume_arrays(read):
    # DrivAerML stores each array as base64(UInt64 byte count + raw values).
    arrays = {}
    offset = 0
    section = None
    while len(arrays) < 3:
        chunk = read(offset, 16384)
        match = re.search(rb"<DataArray\b[^>]*>\s*", chunk)
        if not match:
            raise ValueError("Missing DrivAerML point arrays")
        for tag in re.findall(rb"<(Points|PointData|Cells|CellData)\b", chunk[:match.start()]):
            section = tag
        attrs = dict(re.findall(rb"""(\w+)=['"]([^'"]*)['"]""", match.group()))
        body = offset + match.end()
        length = int.from_bytes(base64.b64decode(chunk[match.end():match.end()+12])[:8], "little")
        name = attrs.get(b"Name", b"").decode()
        if (section == b"Points" and name == "Points") or (
            section == b"PointData" and name in ("pMeanTrim", "UMeanTrim")
        ):
            channels = int(attrs.get(b"NumberOfComponents", 1))
            arrays[name] = (body, channels, length // (4 * channels))
        offset = body + 4 * ((8 + length + 2) // 3)
    return arrays


def sample_volume(read, transform, run_id):
    arrays = volume_arrays(read)
    floor, scale, center = transform
    total = arrays["Points"][2]
    block = min(32768, total)
    starts = np.unique(np.linspace(0, total - block, 512, dtype=np.int64))
    np.random.default_rng(1000003 + run_id).shuffle(starts)

    def rows(name, start):
        body, channels, _ = arrays[name]
        # Align the byte interval to complete base64 quartets.
        group, skip = divmod(8 + start * channels * 4, 3)
        size = block * channels * 4
        encoded = read(body + 4 * group, 4 * ((skip + size + 2) // 3))
        raw = base64.b64decode(encoded)[skip:skip + size]
        return np.frombuffer(raw, dtype="<f4").reshape(block, channels)

    def load_block(start):
        start = int(start)
        xyz = rows("Points", start)[:, [0, 2, 1]].copy()
        xyz[:, 1] -= floor
        xyz *= scale
        xyz[:, 0] -= center
        fields = np.column_stack((rows("pMeanTrim", start), rows("UMeanTrim", start)))
        mask = (
            (xyz[:, 0] >= -3.0) & (xyz[:, 0] <= 4.2)
            & (xyz[:, 1] >= 0.0) & (xyz[:, 1] <= 2.5)
            & (xyz[:, 2] >= -1.5) & (xyz[:, 2] <= 1.5)
            & np.isfinite(fields).all(axis=1)
        )
        return np.column_stack((xyz[mask], fields[mask]))

    blocks = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i in range(0, len(starts), 64):
            blocks.extend(pool.map(load_block, starts[i:i + 64]))
            if sum(map(len, blocks)) >= VOLUME_POINTS:
                break
    candidates = np.concatenate(blocks)
    idx = np.random.default_rng(run_id).choice(len(candidates), VOLUME_POINTS, replace=False)
    return candidates[idx, :3], candidates[idx, 3:]


def prepare_run(raw_root, run_id):
    from huggingface_hub import hf_hub_download
    from scipy.spatial import cKDTree

    filename = f"run_{run_id}/boundary_{run_id}.vtp"
    boundary = raw_root / filename
    if not boundary.is_file():
        hf_hub_download(REPO, filename, repo_type="dataset", local_dir=raw_root)
    surface, normals, pressure, transform = read_surface(boundary)
    volume, target = sample_volume(volume_reader(boundary.parent, run_id), transform, run_id)
    distance, nearest = cKDTree(surface).query(volume, workers=-1)
    direction = (volume - surface[nearest]) / (distance[:, None] + 1e-8)
    idx = np.random.default_rng(run_id).choice(len(surface), SURFACE_POINTS, replace=False)
    volume_x = np.c_[volume, distance, direction]
    surface_x = np.c_[surface[idx], np.zeros(SURFACE_POINTS), normals[idx]]
    surface_y = np.c_[pressure[idx], np.zeros((SURFACE_POINTS, 3), dtype=np.float32)]
    x = np.vstack((volume_x, surface_x)).astype(np.float32)
    y = np.vstack((target, surface_y)).astype(np.float32)
    return x, y


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, default=Path("raw"))
    parser.add_argument("--output", type=Path, default=Path("processed"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for run_id in TRAIN_IDS + TEST_IDS:
        x_path = args.output / f"x_{run_id}.npy"
        y_path = args.output / f"y_{run_id}.npy"
        if x_path.is_file() and y_path.is_file():
            x, y = np.load(x_path), np.load(y_path)
            if (
                x.shape == (70000, 7) and y.shape == (70000, 4)
                and x.dtype == y.dtype == np.float32
                and (x[VOLUME_POINTS:, 3] == 0).all()
                and np.isfinite(x).all() and np.isfinite(y).all()
            ):
                continue
            raise ValueError(f"Incompatible run {run_id}. Choose a fresh --output directory.")
        print(f"Preparing run {run_id}", flush=True)
        x, y = prepare_run(args.raw_root, run_id)
        for path, array in ((x_path, x), (y_path, y)):
            tmp = path.with_suffix(".tmp.npy")
            np.save(tmp, array)
            tmp.replace(path)


if __name__ == "__main__":
    main()
