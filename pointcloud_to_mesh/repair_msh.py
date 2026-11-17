import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import open3d as o3d

try:
    import pymeshfix
except ImportError:
    pymeshfix = None

from validate_input import InputValidationError, read_input_geometry, validate_mesh


def repair_surface(mesh, *, require_volume=True):
    """Repair a surface in a bounded subprocess and return the validated repaired mesh."""
    validate_mesh(mesh, allow_degenerate=True)
    with tempfile.TemporaryDirectory(prefix="msh_repair_") as temporary:
        root = Path(temporary)
        source, destination = root / "source.ply", root / "repaired.ply"
        if not o3d.io.write_triangle_mesh(str(source), mesh):
            raise InputValidationError("Could not prepare the surface for PyMeshFix repair.")
        # MeshFix uses native code on invalid geometry. A separate process bounds repair time and isolates crashes.
        try:
            result = subprocess.run(
                [
                    sys.executable, str(Path(__file__).resolve()), "--input", str(source),
                    "--output", str(destination), "--msh-type", "volume" if require_volume else "surface",
                ],
                capture_output=True, text=True, timeout=120,
            )
        except subprocess.TimeoutExpired as error:
            raise InputValidationError("PyMeshFix repair exceeded 120 seconds.") from error
        if result.returncode != 0 or not destination.is_file():
            detail = result.stderr.strip() or result.stdout.strip() or f"exit code {result.returncode}"
            raise InputValidationError(f"PyMeshFix repair failed: {detail[-2000:]}")
        repaired = read_input_geometry(destination, input_type="mesh")
        validate_mesh(repaired, require_volume=require_volume)
    print(
        f"PyMeshFix: {len(mesh.vertices)} vertices / {len(mesh.triangles)} triangles -> "
        f"{len(repaired.vertices)} vertices / {len(repaired.triangles)} triangles"
    )
    return repaired


def main():
    parser = argparse.ArgumentParser(description="Repair a triangle surface for MSH conversion using PyMeshFix.")
    parser.add_argument("--input", type=Path, required=True, help="Input PLY/OBJ/STL triangle mesh.")
    parser.add_argument("--output", type=Path, required=True, help="Repaired PLY/OBJ/STL surface for MSH conversion.")
    parser.add_argument("--msh-type", choices=("volume", "surface"), default="volume")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Use separate input and repaired surface paths.")
    if args.output.suffix.lower() not in (".ply", ".obj", ".stl"):
        parser.error("Repair output must be a PLY/OBJ/STL surface; the main program exports MSH.")
    try:
        if pymeshfix is None:
            raise InputValidationError("MSH repair requires pymeshfix. Install the package requirements first.")
        mesh = read_input_geometry(args.input, input_type="mesh")
        validate_mesh(mesh, allow_degenerate=True)
        fixer = pymeshfix.MeshFix(np.asarray(mesh.vertices).copy(), np.asarray(mesh.triangles).copy())
        fixer.repair(remove_smallest_components=False)
        repaired = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(fixer.points), o3d.utility.Vector3iVector(fixer.faces)
        )
        validate_mesh(repaired, require_volume=args.msh_type == "volume")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if not o3d.io.write_triangle_mesh(str(args.output), repaired):
            raise InputValidationError(f"Could not write repaired surface: {args.output}")
    except (ValueError, RuntimeError) as error:
        print(f"[REPAIR FAILED] {error}", file=sys.stderr)
        return 1
    print(f"[REPAIRED] {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
