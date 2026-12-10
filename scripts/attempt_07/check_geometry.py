"""Independently audit measured torso, arm and hand geometry or compare trial archives."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np


SCRIPTS = Path(__file__).resolve().parents[1]
ROOT = SCRIPTS.parent
ARCHIVES = ("trace.npz", "policy_trace.npz", "contacts.npz")
GEOMETRY_FILE = "verification_geometry.json"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_result_path(path):
    path = path.resolve()
    historical_dirs = (ROOT / "data" / f"attempt_{number:02}" for number in range(1, 7))
    if any(path.is_relative_to(directory) for directory in historical_dirs):
        raise ValueError(f"Refusing to write to an earlier experiment: {path}")
    return path


def write_json(path, result):
    path = check_result_path(path)
    content = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".pending", delete=False,
    )
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(content)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def display_path(path):
    path = path.resolve()
    return (path.relative_to(ROOT) if path.is_relative_to(ROOT) else path).as_posix()


def readback(trial, missing_only):
    from geometry_feedback import audit, read_trial

    output = check_result_path(trial / GEOMETRY_FILE)
    digest = sha256(trial / "trace.npz")
    if missing_only and output.is_file():
        existing = read_json(output)
        if (existing.get("feedback_trace_sha256") == digest
                and existing.get("samples") == read_json(trial / "run.json").get("samples")):
            return existing
    trace, run = read_trial(trial)
    map_path = trial / "joint_map.json"
    result = audit(trace, run, read_json(map_path) if map_path.is_file() else None)
    result["feedback_trace_sha256"] = digest
    write_json(output, result)
    return result


def audit_trials(roots, missing_only):
    sys.path.insert(0, str(SCRIPTS / "attempt_06"))
    trials = set()
    for root in roots:
        matches = [path.parent.resolve() for path in root.rglob("run.json")]
        if not matches:
            raise ValueError(f"No run.json records found under {root}")
        trials.update(matches)
    rows = []
    for trial in sorted(trials):
        row = {"trial": display_path(trial)}
        try:
            result = readback(trial, missing_only)
            minima = [phase["unexpected_pair_min"] for phase in result["phase_minimum_clearances"].values()]
            row.update(
                verification=display_path(trial / GEOMETRY_FILE),
                passed=result["passed"],
                samples=result["samples"],
                time_step_s=result["time_step_s"],
                clearance_tolerance_m=result["clearance_tolerance_m"],
                checked_pairs=result["checked_pairs"],
                minimum_unexpected_pair=min(minima, key=lambda item: item["distance_m"]),
                first_failure=result["first_failure"],
                feedback_trace_sha256=result["feedback_trace_sha256"],
            )
        except (BadZipFile, EOFError, KeyError, OSError, ValueError) as error:
            row.update(passed=None, error=str(error))
        rows.append(row)
        print(f'{row["trial"]}: pass={row["passed"]}, {row.get("error", row.get("samples"))}', flush=True)
    return {
        "schema": "attempt07-geometry-v1",
        "trials": len(rows),
        "passed": sum(row["passed"] is True for row in rows),
        "failed": sum(row["passed"] is False for row in rows),
        "errors": sum(row["passed"] is None for row in rows),
        "results": rows,
    }


def compare_array(reference, candidate):
    same_shape = reference.shape == candidate.shape
    result = {
        "reference_shape": reference.shape,
        "candidate_shape": candidate.shape,
        "reference_dtype": str(reference.dtype),
        "candidate_dtype": str(candidate.dtype),
        "equal": same_shape and reference.dtype == candidate.dtype and np.array_equal(reference, candidate),
    }
    if same_shape and not result["equal"]:
        if reference.dtype.kind in "biuf" and candidate.dtype.kind in "biuf":
            difference = np.abs(reference.astype(np.float64) - candidate.astype(np.float64))
            result["maximum_absolute_difference"] = (
                float(difference.max(initial=0)) if np.isfinite(difference).all() else None
            )
        if reference.dtype == candidate.dtype:
            mismatch = np.flatnonzero(np.not_equal(reference, candidate))
            if mismatch.size:
                result["unequal_values"] = int(mismatch.size)
                result["first_unequal_index"] = [
                    int(i) for i in np.unravel_index(mismatch[0], reference.shape)
                ]
    return result


def compare_trials(reference, candidate):
    """Require exact dtype and values for all original arrays. Report extra candidate arrays."""
    archives = {}
    for name in ARCHIVES:
        original_path, candidate_path = reference / name, candidate / name
        with np.load(original_path, allow_pickle=False) as left, np.load(candidate_path, allow_pickle=False) as right:
            original, current = set(left.files), set(right.files)
            fields = {key: compare_array(left[key], right[key]) for key in sorted(original & current)}
        missing = sorted(original - current)
        original_hash, candidate_hash = sha256(original_path), sha256(candidate_path)
        archives[name] = {
            "reference_sha256": original_hash,
            "candidate_sha256": candidate_hash,
            "byte_identical": original_hash == candidate_hash,
            "equal": not missing and all(field["equal"] for field in fields.values()),
            "missing_arrays": missing,
            "added_arrays": sorted(current - original),
            "arrays": fields,
        }
    return {
        "schema": "attempt07-baseline-regression-v1",
        "reference": display_path(reference),
        "candidate": display_path(candidate),
        "equal": all(result["equal"] for result in archives.values()),
        "archives": archives,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser("audit", help="Write one geometry report per trial and a combined summary")
    audit.add_argument("roots", type=Path, nargs="+", help="New trial directories or roots containing new trials")
    audit.add_argument("--output", type=Path, required=True, help="Combined geometry JSON path")
    audit.add_argument("--missing-only", action="store_true", help="Reuse reports with matching trace hash and sample count")
    audit.add_argument("--require-pass", action="store_true", help="Exit 1 if any geometry check fails")
    compare = commands.add_parser("compare", help="Compare unmodified archive arrays with no numeric tolerance")
    compare.add_argument("reference", type=Path)
    compare.add_argument("candidate", type=Path)
    compare.add_argument("--output", type=Path, help="Comparison JSON path; default is stdout")
    args = parser.parse_args()
    try:
        if args.output is not None:
            output = check_result_path(args.output)
            if output.name in {*ARCHIVES, "run.json", "joint_map.json", GEOMETRY_FILE, "acceptance_loaded.json"}:
                parser.error("Use a separate filename for this JSON report")
        if args.command == "audit":
            result = audit_trials(args.roots, args.missing_only)
            write_json(output, result)
            if result["errors"]:
                return 2
            return int(bool(args.require_pass and result["failed"]))
        result = compare_trials(args.reference, args.candidate)
        if args.output is None:
            print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        else:
            write_json(output, result)
        return int(not result["equal"])
    except ImportError as error:
        parser.exit(2, f"{error}. Run the audit with independent OpenUSD on PYTHONPATH and python-fcl in torch.\n")
    except (BadZipFile, EOFError, KeyError, OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
