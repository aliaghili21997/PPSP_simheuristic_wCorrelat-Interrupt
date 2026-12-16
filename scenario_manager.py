"""Read-only shared Stage-1 bank loader, extracted from the validated i6 scenario_manager.
Source: aliaghili21997/i6, validation/proposed-shared-stage1,
scenario_manager.py blob 35ca16d3f42dd405318c434fcd0fd2dfaef67d04.
Generation is intentionally unavailable in the baseline repository.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

SCHEMA = 1
PROJECTS = 10
ITERATIONS = 10000

def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def input_names(projects):
    return [name for j in range(1, projects + 1)
            for name in (f"data_wb{j}.ods", f"riskreg_{j}.ods")] + ["expected_cash_flows.txt"]

def load_stage1_bank(dataset, input_dir, projects=PROJECTS, iterations=ITERATIONS):
    """Read a complete immutable bank. Fail on mismatches; never redraw."""
    root = Path(dataset).expanduser().resolve()
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    labels = [f"P{j:02d}" for j in range(1, projects + 1)]
    if (manifest["schema"] != SCHEMA or manifest["projects"] != projects
            or manifest["iterations"] != iterations or manifest["project_order"] != labels):
        raise ValueError("Incompatible Stage-1 dataset schema, dimensions or project order")
    names = input_names(projects)
    project_files = [f"project_{j:02d}/stage1_draws.npz" for j in range(1, projects + 1)]
    expected_files = set(["README.md", "checksums.txt", "stage1_cost_samples.npy",
                          "stage1_cost_samples.csv", "stage1_summary.csv", *project_files,
                          *(f"input_snapshot/{name}" for name in names)])
    if set(manifest["files"]) != expected_files:
        raise ValueError("Incomplete or unexpected Stage-1 dataset files")
    for name, digest in manifest["files"].items():
        if sha256(root / name) != digest:
            raise ValueError(f"Stage-1 checksum mismatch: {name}")
    for name in names:
        if sha256(Path(input_dir) / name) != manifest["files"][f"input_snapshot/{name}"]:
            raise ValueError(f"Model input differs from dataset: {name}")
    matrix_path = root / "stage1_cost_samples.npy"
    matrix = np.load(matrix_path, allow_pickle=False)
    if matrix.shape != (iterations, projects) or matrix.dtype != np.float64 or not np.isfinite(matrix).all():
        raise ValueError("Invalid shared Stage-1 cost matrix")
    for j, name in enumerate(project_files):
        with np.load(root / name, allow_pickle=False) as data:
            if not np.array_equal(data["project_cost_samples"], matrix[:, j]):
                raise ValueError(f"Project cost trace mismatch: {name}")
    matrix.setflags(write=False)
    return matrix, {"dataset_id": manifest["dataset_id"], "manifest_sha256": sha256(manifest_path),
                    "cost_matrix_sha256": sha256(matrix_path), "shape": list(matrix.shape)}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["verify"])
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--input-dir", type=Path, default=Path("RND_Schedules"))
    args = parser.parse_args()
    _, info = load_stage1_bank(args.dataset, args.input_dir)
    print("Verified shared Stage-1 dataset:", info)
