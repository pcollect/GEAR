"""Export raw DrivAerML VTP/VTU fields to GeoPT-style NPY parts."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pyvista as pv


def parse_ids(specification: str) -> list[int]:
    result = []
    for item in specification.split(","):
        item = item.strip()
        if "-" in item:
            start, stop = (int(value) for value in item.split("-", 1))
            result.extend(range(start, stop + 1))
        elif item:
            result.append(int(item))
    if not result:
        raise ValueError("at least one run ID is required")
    return result


def cell_field(mesh: pv.DataSet, name: str) -> np.ndarray:
    if name in mesh.cell_data:
        return np.asarray(mesh.cell_data[name])
    if name in mesh.point_data:
        converted = mesh.point_data_to_cell_data(pass_point_data=False)
        return np.asarray(converted.cell_data[name])
    raise KeyError(
        f"field {name!r} not found; cell={list(mesh.cell_data)}, "
        f"point={list(mesh.point_data)}"
    )


def export_surface(
    mesh: pv.DataSet,
    output: Path,
    run_id: int,
    parts: int,
    part_index: int,
    pressure_name: str,
) -> None:
    surface = mesh.extract_surface().compute_normals(
        point_normals=False,
        cell_normals=True,
        auto_orient_normals=True,
        inplace=False,
    )
    centers = np.asarray(surface.cell_centers().points)
    normals = np.asarray(surface.cell_data["Normals"])
    pressure = cell_field(surface, pressure_name).reshape(-1)
    selected = np.arange(part_index, centers.shape[0], parts)
    run_dir = output / f"run_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)
    np.save(run_dir / f"boundary_{run_id}_points_part{part_index}.npy", centers[selected])
    np.save(run_dir / f"boundary_{run_id}_normals_part{part_index}.npy", normals[selected])
    np.save(
        run_dir / f"boundary_{run_id}_pMeanTrim_part{part_index}.npy",
        pressure[selected],
    )


def export_volume(
    mesh: pv.DataSet,
    output: Path,
    run_id: int,
    parts: int,
    part_index: int,
    pressure_name: str,
    velocity_name: str,
) -> None:
    centers = np.asarray(mesh.cell_centers().points)
    pressure = cell_field(mesh, pressure_name).reshape(-1)
    velocity = cell_field(mesh, velocity_name)
    if velocity.ndim != 2 or velocity.shape[1] != 3:
        raise ValueError(f"{velocity_name} must contain three velocity components")
    selected = np.arange(part_index, centers.shape[0], parts)
    run_dir = output / f"run_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)
    np.save(run_dir / f"run_{run_id}_cell_centers_part{part_index}.npy", centers[selected])
    np.save(run_dir / f"run_{run_id}_pMeanTrim_part{part_index}.npy", pressure[selected])
    np.save(run_dir / f"run_{run_id}_UMeanTrim_part{part_index}.npy", velocity[selected])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--run-ids", required=True, help="e.g. 1-5,8")
    parser.add_argument("--surface-parts", type=int, default=20)
    parser.add_argument("--volume-parts", type=int, default=400)
    parser.add_argument("--part-index", type=int, default=0)
    parser.add_argument("--pressure-name", default="pMeanTrim")
    parser.add_argument("--velocity-name", default="UMeanTrim")
    args = parser.parse_args()
    if args.surface_parts <= 0 or args.volume_parts <= 0:
        raise ValueError("part counts must be positive")
    if not 0 <= args.part_index < min(args.surface_parts, args.volume_parts):
        raise ValueError("part-index must be valid for both surface and volume")

    raw_root = Path(args.raw_root)
    output = Path(args.output)
    for run_id in parse_ids(args.run_ids):
        run_dir = raw_root / f"run_{run_id}"
        boundary_path = run_dir / f"boundary_{run_id}.vtp"
        volume_path = run_dir / f"volume_{run_id}.vtu"
        if not boundary_path.is_file() or not volume_path.is_file():
            raise FileNotFoundError(f"missing raw files in {run_dir}")
        print(f"Reading run {run_id} surface")
        export_surface(
            pv.read(boundary_path),
            output / "Surface_data",
            run_id,
            args.surface_parts,
            args.part_index,
            args.pressure_name,
        )
        print(f"Reading run {run_id} volume")
        export_volume(
            pv.read(volume_path),
            output / "Volume_data",
            run_id,
            args.volume_parts,
            args.part_index,
            args.pressure_name,
            args.velocity_name,
        )


if __name__ == "__main__":
    main()

