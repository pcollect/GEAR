"""Download DrivAerML and prepare x_i.npy / y_i.npy.

Data: https://huggingface.co/datasets/neashton/drivaerml (CC BY-SA 4.0)
Preprocessing adapted from GeoPT:
https://github.com/Physics-Scaling/GeoPT/blob/main/data_preprocess/DrivAerML_process.py
"""

import argparse
import shutil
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


def download_run(raw_root, run_id):
    from huggingface_hub import hf_hub_download

    run_dir = raw_root / f"run_{run_id}"

    def fetch(name):
        path = run_dir / name
        if not path.is_file():
            hf_hub_download(
                repo_id="neashton/drivaerml", repo_type="dataset",
                filename=f"run_{run_id}/{name}", local_dir=raw_root,
            )
        return path

    boundary = fetch(f"boundary_{run_id}.vtp")
    volume = run_dir / f"volume_{run_id}.vtu"
    if not volume.is_file():
        parts = [fetch(f"volume_{run_id}.vtu.{i:02d}.part") for i in range(2)]
        temporary = volume.with_suffix(".vtu.tmp")
        with temporary.open("wb") as destination:
            for part in parts:
                with part.open("rb") as source:
                    shutil.copyfileobj(source, destination, length=64 * 1024 * 1024)
        temporary.replace(volume)
    return boundary, volume


def cell_field(mesh, name):
    if name in mesh.cell_data:
        return np.asarray(mesh.cell_data[name])
    return np.asarray(mesh.point_data_to_cell_data().cell_data[name])


def read_surface(path):
    import pyvista as pv

    mesh = pv.read(path).extract_surface().compute_normals(
        point_normals=False, cell_normals=True, auto_orient_normals=True,
        inplace=False,
    )
    # Part 0 of 20, followed by stride 10.
    points = np.asarray(mesh.cell_centers().points)[::200].copy()
    normals = np.asarray(mesh.cell_data["Normals"])[::200].copy()
    pressure = cell_field(mesh, "pMeanTrim").reshape(-1)[::200, None]
    target = np.concatenate((pressure, np.zeros((len(pressure), 3), dtype=pressure.dtype)), axis=1)
    return points, normals, target


def read_volume(path):
    import pyvista as pv

    mesh = pv.read(path)
    # Part 0 of 400, followed by stride 8.
    points = np.asarray(mesh.cell_centers().points)[::3200].copy()
    pressure = cell_field(mesh, "pMeanTrim").reshape(-1)[::3200, None]
    velocity = cell_field(mesh, "UMeanTrim")[::3200]
    return points, np.concatenate((pressure, velocity), axis=1)


def transform(surface, normals, volume):
    surface = np.asarray(surface, dtype=np.float64)[:, [0, 2, 1]].copy()
    normals = np.asarray(normals, dtype=np.float64)[:, [0, 2, 1]].copy()
    volume = np.asarray(volume, dtype=np.float64)[:, [0, 2, 1]].copy()
    lower, upper = surface.min(axis=0), surface.max(axis=0)
    surface[:, 1] -= lower[1]
    volume[:, 1] -= lower[1]
    scale = 5.0 / (upper[0] - lower[0])
    surface *= scale
    volume *= scale
    center = surface[:, 0].mean()
    surface[:, 0] -= center
    volume[:, 0] -= center
    return surface, normals, volume


def prepare_arrays(surface, normals, surface_target, volume, volume_target):
    from sklearn.neighbors import NearestNeighbors

    surface, normals, volume = transform(surface, normals, volume)
    distance, nearest = NearestNeighbors(n_neighbors=1).fit(surface).kneighbors(volume)
    direction = (volume - surface[nearest[:, 0]]) / (distance + 1e-8)
    volume_features = np.c_[volume, distance, direction]
    mask = (
        (volume[:, 0] >= -3.0) & (volume[:, 0] <= 4.2)
        & (volume[:, 1] >= 0.0) & (volume[:, 1] <= 2.5)
        & (volume[:, 2] >= -1.5) & (volume[:, 2] <= 1.5)
    )
    surface_features = np.c_[surface, np.zeros((len(surface), 1)), normals]
    x = np.concatenate((volume_features[mask], surface_features), axis=0)
    y = np.concatenate((volume_target[mask], surface_target), axis=0)
    return x[-70000:], y[-70000:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", default="raw")
    parser.add_argument("--output", default="processed")
    args = parser.parse_args()
    raw_root, output = Path(args.raw_root), Path(args.output)
    raw_root.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)

    for run_id in TRAIN_IDS + TEST_IDS:
        x_path, y_path = output / f"x_{run_id}.npy", output / f"y_{run_id}.npy"
        if x_path.is_file() and y_path.is_file():
            continue
        print(f"Preparing run {run_id}", flush=True)
        boundary, volume_path = download_run(raw_root, run_id)
        surface, normals, surface_target = read_surface(boundary)
        volume, volume_target = read_volume(volume_path)
        x, y = prepare_arrays(surface, normals, surface_target, volume, volume_target)
        np.save(x_path, x)
        np.save(y_path, y)
        print(f"run {run_id}: x={x.shape}, y={y.shape}", flush=True)


if __name__ == "__main__":
    main()
