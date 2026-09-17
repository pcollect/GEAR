"""Download selected raw DrivAerML runs from the official dataset.

Source: https://huggingface.co/datasets/neashton/drivaerml
License: CC BY-SA 4.0. A volume field is about 50 GB per run.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download


REPOSITORY = "neashton/drivaerml"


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


def join_volume_parts(run_dir: Path, run_id: int) -> Path:
    output = run_dir / f"volume_{run_id}.vtu"
    parts = [
        run_dir / f"volume_{run_id}.vtu.00.part",
        run_dir / f"volume_{run_id}.vtu.01.part",
    ]
    if not all(path.is_file() for path in parts):
        raise FileNotFoundError(f"missing volume parts for run {run_id}")
    with output.open("wb") as destination:
        for part in parts:
            with part.open("rb") as source:
                shutil.copyfileobj(source, destination, length=64 * 1024 * 1024)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-ids", required=True, help="e.g. 1-5,8")
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--include-volume",
        action="store_true",
        help="also download the two ~50 GB volume parts for each run",
    )
    parser.add_argument(
        "--join-volume",
        action="store_true",
        help="concatenate downloaded .part files into volume_i.vtu",
    )
    args = parser.parse_args()
    if args.join_volume and not args.include_volume:
        raise ValueError("--join-volume requires --include-volume")

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    for run_id in parse_ids(args.run_ids):
        filenames = [f"run_{run_id}/boundary_{run_id}.vtp"]
        if args.include_volume:
            filenames.extend(
                [
                    f"run_{run_id}/volume_{run_id}.vtu.00.part",
                    f"run_{run_id}/volume_{run_id}.vtu.01.part",
                ]
            )
        for filename in filenames:
            print(f"Downloading {filename}")
            hf_hub_download(
                repo_id=REPOSITORY,
                repo_type="dataset",
                filename=filename,
                local_dir=output,
            )
        if args.join_volume:
            path = join_volume_parts(output / f"run_{run_id}", run_id)
            print(f"Created {path}")


if __name__ == "__main__":
    main()
