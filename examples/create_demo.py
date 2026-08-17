"""Generate a small closed mesh for the end-to-end demo."""

from __future__ import annotations

import argparse
from pathlib import Path

import trimesh


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/demo_case/object.stl"),
        help="Output .stl or .ply path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    mesh = trimesh.creation.icosphere(subdivisions=2, radius=0.8)
    mesh.export(args.output)
    print(
        f"Demo mesh saved to {args.output} "
        f"({len(mesh.vertices)} vertices, {len(mesh.faces)} faces)"
    )


if __name__ == "__main__":
    main()
