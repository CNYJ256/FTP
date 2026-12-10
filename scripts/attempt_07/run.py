"""Run experiment-seven development and paired held-out PhysX rollouts."""

import argparse
from functools import partial
from hashlib import file_digest
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1]
ROOT = SCRIPTS.parent
EXPERIMENT_06 = SCRIPTS / "attempt_06"
sys.path.insert(0, str(EXPERIMENT_06))

from loaded_run import TARGET, load_policy, run_trial, simulation_app
from evaluate import DEV_CONDITIONS, HELDOUT_CONDITIONS, evaluate_trial, summarize_pairs
from residual import ACTIONS, RolloutSearch

R29 = ROOT / "data/attempt_06/loaded_transport/clearance_r29/nominal/run.json"
CONTROLLER_FILES = ("loaded_run.py", "task_fsm.py", "upper_body.py", "navigation.py", "policies.py")
SOURCE_FILES = tuple(Path(__file__).with_name(name) for name in ("run.py", "residual.py", "evaluate.py"))
SCREEN_ACTIONS = ("zero", "cutoff_44mm", "cutoff_48mm", "left_combined", "both_backoff", "both_combined", "both_index")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    temporary = path.with_suffix(".json.pending")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def setup_fixture(stage, config, *, condition, action_name, split):
    from pxr import PhysxSchema, UsdPhysics, UsdShade

    box_material = config["grip_contact_material"].copy()
    scale = condition["hand_friction_scale"]
    coefficient_keys = ("static_friction", "dynamic_friction")
    hand_material = {key: box_material[key] * (2.0 * scale - 1.0) for key in coefficient_keys}
    if scale != 1.0:
        # Leave the specimen's floor contact material in place. PhysX averages hand and rod.
        material = UsdShade.Material.Define(stage, "/World/Attempt07HandMaterial")
        physical = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        physical.CreateStaticFrictionAttr(hand_material["static_friction"])
        physical.CreateDynamicFrictionAttr(hand_material["dynamic_friction"])
        physical.CreateRestitutionAttr(box_material["restitution"])
        PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim()).CreateFrictionCombineModeAttr("average")
        hand_material["static_friction"] = physical.GetStaticFrictionAttr().Get()
        hand_material["dynamic_friction"] = physical.GetDynamicFrictionAttr().Get()
        for path in config["hand_collision_shapes"]:
            binding = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(path))
            binding.Bind(material, materialPurpose="physics")
            bound, _ = binding.ComputeBoundMaterial("physics")
            if bound.GetPath() != material.GetPath():
                raise RuntimeError(f"Hand friction material binding did not apply to {path}")
    action = ACTIONS[action_name]
    return {
        "attempt07_condition": condition,
        "attempt07_split": split,
        "attempt07_residual": {
            "name": action_name,
            "index_offset": list(action.index_offset),
            "wrist_offset_m": list(action.wrist_offset_m),
            "advance_limit_m": action.advance_limit_m,
        },
        "attempt07_hand_material": hand_material,
        "attempt07_effective_hand_rod_friction": {
            key: 0.5 * (box_material[key] + hand_material[key]) for key in coefficient_keys
        },
        "attempt07_source_sha256": {path.name: sha(path) for path in SOURCE_FILES},
    }


class Runner:
    def __init__(self, output):
        self.output = output
        self.baseline = read_json(R29)
        self.target = read_json(TARGET)
        self.defaults = self.baseline["inputs"]
        self.release_reference = ROOT / self.defaults["release_reference"]
        if sha(self.release_reference) != self.baseline["release_reference_sha256"]:
            raise ValueError("Release reference differs from archived experiment-six r29")
        self.policy = load_policy("wbc")
        self.weights = {name: sha(path) for name, path in self.policy.weight_paths.items()}
        if self.weights != self.baseline["policy_weight_sha256"]:
            raise ValueError("WBC weights differ from archived experiment-six r29")
        self.controller_sources = {name: sha(EXPERIMENT_06 / name) for name in CONTROLLER_FILES}

    def trial(self, app, split, condition, action_name):
        case_id = condition["case_id"]
        directory = self.output / split / action_name / case_id
        action = ACTIONS[action_name]
        if (directory / "run.json").exists():
            saved = read_json(directory / "run.json")
            same_inputs = (saved["attempt07_condition"] == condition
                           and saved["attempt07_residual"]["name"] == action_name
                           and tuple(saved["inputs"]["release_index_fractions"]) == action.index_fractions
                           and tuple(saved["inputs"]["release_wrist_retreat"]) == action.wrist_retreat_m
                           and saved["inputs"]["release_wrist_advance_limit_m"] == action.advance_limit_m)
            if not same_inputs:
                raise ValueError(f"Archived inputs differ from requested inputs in {directory}")
        else:
            directory.mkdir(parents=True, exist_ok=True)
            if list(directory.iterdir()):
                raise ValueError(f"Incomplete prior run in {directory}; use a fresh output root")
            target = self.target
            if condition["com_y_m"]:
                center = list(target["payload_center_of_mass_xyz_m"])
                center[1] += condition["com_y_m"]
                target = {**target, "payload_center_of_mass_xyz_m": center}
            args = argparse.Namespace(**{
                **self.defaults, "output": directory,
                "release_reference": self.release_reference.relative_to(ROOT),
                "release_index_fractions": action.index_fractions,
                "release_wrist_retreat": action.wrist_retreat_m,
                "release_wrist_advance_limit_m": action.advance_limit_m,
                "heading_deg": condition["heading_deg"],
                "shoulder_offset_deg": condition["shoulder_offset_deg"],
            })
            started = perf_counter()
            run_trial(app, args, self.policy, self.weights, self.controller_sources, target,
                      mass_kg=condition["mass_kg"], setup_fixture=partial(
                          setup_fixture, condition=condition, action_name=action_name, split=split))
            print(f"{split}/{action_name}/{case_id} took {perf_counter() - started:.1f} s", flush=True)
        run = read_json(directory / "run.json")
        expected_com = np.array(self.target["payload_center_of_mass_xyz_m"], dtype=float)
        expected_com[1] += condition["com_y_m"]
        np.testing.assert_allclose(run["payload_com_pose_local"][:3], expected_com, atol=1e-6, rtol=0)
        np.testing.assert_allclose(run["payload_inertia_tensor_local_kg_m2"],
                                   np.diag(run["payload_authored_diagonal_inertia_kg_m2"]), atol=1e-7, rtol=0)
        if not math.isclose(run["mass_kg"], condition["mass_kg"], abs_tol=1e-6):
            raise ValueError(f"PhysX mass differs from request in {directory}")
        result = evaluate_trial(directory, condition)
        write_json(directory / "evaluation.json", result)
        print(f"{case_id} / {action_name}: reward {result['rollout_reward']:.4f}, "
              f"first failure {result['first_failure_phase']}", flush=True)
        return result


def develop(runner, app, action_names):
    cases = {case["case_id"]: case for case in DEV_CONDITIONS}
    nominal = "nominal"
    screen = RolloutSearch([nominal], action_names=action_names)
    while (pair := screen.next_trial()) is not None:
        action, case_id = pair
        result = runner.trial(app, "development", cases[case_id], action)
        screen.observe(action, case_id, result["rollout_reward"])
    write_json(runner.output / "screen.json", screen.summary())

    nominal_returns = screen.summary()["rounds"][-1]["mean_return"]
    winner = max((name for name in action_names if name != "zero"), key=nominal_returns.__getitem__)
    actions = ("zero", winner)
    search = RolloutSearch(tuple(cases), action_names=actions)
    while (pair := search.next_trial()) is not None:
        action, case_id = pair
        result = runner.trial(app, "development", cases[case_id], action)
        search.observe(action, case_id, result["rollout_reward"])
    write_json(runner.output / "selection.json", {
        "nominal_winner": screen.best_action(), "development_winner": search.best_action(),
        "selected_action": winner,
        "action_archive": action_archive(winner),
        "development": search.summary(), "source_sha256": {path.name: sha(path) for path in SOURCE_FILES},
        "heldout_conditions": HELDOUT_CONDITIONS,
    })


def action_archive(action_name):
    action = ACTIONS[action_name]
    return {"index_fractions": list(action.index_fractions), "wrist_retreat_m": list(action.wrist_retreat_m),
            "advance_limit_m": action.advance_limit_m}


def selected_action(output):
    selection = read_json(output / "selection.json")
    action_name = selection["selected_action"]
    if (selection["action_archive"] != action_archive(action_name)
            or selection["heldout_conditions"] != list(HELDOUT_CONDITIONS)):
        raise ValueError("The frozen selection or held-out conditions differ from the current inputs")
    return action_name


def summarize(output):
    candidate = selected_action(output)
    results = {}
    for action in dict.fromkeys(("zero", candidate)):
        results[action] = {}
        for condition in HELDOUT_CONDITIONS:
            case_id = condition["case_id"]
            directory = output / "heldout" / action / case_id
            if (directory / "run.json").exists():
                result = evaluate_trial(directory, condition)
                write_json(directory / "evaluation.json", result)
                results[action][case_id] = result
    verdict = summarize_pairs(results["zero"], results[candidate])
    verdict.update(selected_action=candidate, requested_pairs=len(HELDOUT_CONDITIONS))
    write_json(output / "paired_summary.json", verdict)
    print(json.dumps(verdict, indent=2, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("stage", choices=("regression", "develop", "heldout", "summarize"))
    parser.add_argument("--actions", nargs="+", choices=tuple(ACTIONS), default=SCREEN_ACTIONS)
    args = parser.parse_args()
    if args.stage == "summarize":
        summarize(args.output)
        return
    if args.stage == "develop":
        if (args.output / "selection.json").exists():
            parser.error("Development selection is already frozen under this output root")
        if not any(name != "zero" for name in args.actions):
            parser.error("Development requires at least one nonzero candidate")
    if args.stage == "heldout":
        candidate = selected_action(args.output)
    os.environ["ISAAC_ATTEMPT04_STANDARD_KIT"] = "1"
    runner = Runner(args.output)
    with simulation_app() as app:
        if args.stage == "regression":
            runner.trial(app, "regression", DEV_CONDITIONS[0], "zero")
        elif args.stage == "develop":
            develop(runner, app, tuple(dict.fromkeys(("zero", *args.actions))))
        else:
            for condition in HELDOUT_CONDITIONS:
                for action in dict.fromkeys(("zero", candidate)):
                    runner.trial(app, "heldout", condition, action)


if __name__ == "__main__":
    main()
