"""Write comparable validation results for checkpoints from one RTC experiment."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys


METRICS = ("conditioned_suffix_mae", "conditioned_suffix_rmse", "conditioned_handoff_jump_p95")
RTC_WINDOW_KEYS = ("index", "previous_index", "delay_actions", "scored_suffix_actions")


def ranking_key(candidate):
    closure = candidate["conditioned_j7_closure"]
    return (
        closure["misses"],
        candidate["conditioned_j1_reversal"]["excess_p95"],
        math.inf if closure["absolute_delay_p90_ms"] is None else closure["absolute_delay_p90_ms"],
        math.fsum(candidate["conditioned_suffix_mae"][:6]) / 6,
        candidate["validation_flow_loss"],
        candidate["optimizer_updates"],
    )


def select_candidate(candidates):
    if len(candidates) < 2:
        return {"status": "inconclusive", "reason": "fewer_than_two_checkpoints"}
    if any(candidate["conditioned_j1_reversal"]["windows"] < 10 or
           candidate["conditioned_j7_closure"]["windows"] < 5 for candidate in candidates):
        return {"status": "inconclusive", "reason": "insufficient_recorded_event_coverage"}
    ranked = sorted(candidates, key=ranking_key)
    first = ranked[0]
    closure = first["conditioned_j7_closure"]
    if closure["misses"] == closure["windows"]:
        return {"status": "inconclusive", "reason": "no_checkpoint_completed_a_recorded_closure"}
    return {
        "status": "offline_candidate_selected",
        "optimizer_updates": first["optimizer_updates"],
        "checkpoint": first["checkpoint"],
        "ranked_optimizer_updates": [candidate["optimizer_updates"] for candidate in ranked],
        "priority": ["fewer J7 missed closures", "smaller J1 reversal excess P95",
                     "smaller J7 absolute close timing error P90", "smaller six-axis action MAE",
                     "smaller held-out flow loss", "earlier checkpoint"],
        "scope": "Recorded-camera action replay. Task success and force require physical validation.",
    }


def compare(report_paths: list[Path]) -> dict:
    axes = None
    common_windows = None
    candidates = []
    for path in report_paths:
        report = json.loads(path.read_text(encoding="utf-8"))
        checkpoint = Path(report["checkpoint"])
        manifest = json.loads((checkpoint / "snapshot.json").read_text(encoding="utf-8"))
        rtc = report["training_rtc_metrics"]
        flow = report["validation_flow_matching"]
        names = report["imitation_metrics"]["action_names"]
        windows = {
            "stock": report["imitation_metrics"]["windows"],
            "rtc": [{key: entry[key] for key in RTC_WINDOW_KEYS} for entry in rtc["windows"]],
            "sampling_seed_base": report["imitation_metrics"]["sampling_seed_base"],
            "training_max_delay": rtc["training_max_delay"],
            "valid_suffix_steps": rtc["valid_suffix_steps"],
            "flow_seed_base": flow["seed_base"],
            "flow_draws_per_window": flow["draws_per_window"],
            "flow_windows": [window["index"] for window in flow["windows"]],
            "j1_reversal_windows": rtc["conditioned_j1_reversal"]["windows"],
            "j7_closure_windows": rtc["conditioned_j7_closure"]["windows"],
        }
        if axes is None:
            axes, common_windows = names, windows
        if names != axes or windows != common_windows:
            raise ValueError(f"Candidate used non-comparable held-out windows at {path}")
        result = {key: rtc[key] for key in METRICS}
        if any(len(values) != len(axes) or not all(math.isfinite(value) for value in values)
               for values in result.values()):
            raise ValueError(f"Candidate has incomplete recorded-action metrics at {path}")
        if not math.isfinite(flow["loss"]):
            raise ValueError(f"Candidate has non-finite held-out flow loss at {path}")
        candidates.append({
            "optimizer_updates": manifest["optimizer_updates"],
            "checkpoint": str(checkpoint),
            "validation_report": str(path),
            "validation_flow_loss": flow["loss"],
            "conditioned_j1_reversal": rtc["conditioned_j1_reversal"],
            "conditioned_j7_closure": rtc["conditioned_j7_closure"],
            **result,
        })
    candidates.sort(key=lambda candidate: candidate["optimizer_updates"])
    if len({candidate["optimizer_updates"] for candidate in candidates}) != len(candidates):
        raise ValueError("Repeated optimizer update counts in the candidate reports")
    return {
        "action_names": axes,
        "metric_units": "recorded action units",
        "valid_suffix_steps": common_windows["valid_suffix_steps"],
        "candidates": candidates,
        "selection": select_candidate(candidates),
    }


def write_report(output, report):
    temporary = output.with_suffix(".part")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)
    write_candidate_table(output.with_suffix(".csv"), report)


def write_candidate_table(output: Path, report: dict) -> None:
    ranking = report["selection"].get("ranked_optimizer_updates", [])
    ranks = {step: rank for rank, step in enumerate(ranking, start=1)}
    columns = ["optimizer_updates", "offline_rank", "j7_closure_misses", "j7_closure_windows",
               "j7_signed_close_delay_p50_ms", "j7_absolute_close_delay_p90_ms", "j1_reversal_excess_p95",
               "mean_six_axis_mae", "validation_flow_loss"]
    columns += [f"{name}_{metric}" for metric in ("mae", "rmse", "handoff_jump_p95")
                for name in report["action_names"]]
    temporary = output.with_suffix(".csv.part")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([*columns, "checkpoint", "validation_report"])
        for candidate in report["candidates"]:
            step = candidate["optimizer_updates"]
            closure = candidate["conditioned_j7_closure"]
            writer.writerow([
                step, ranks.get(step), closure["misses"], closure["windows"], closure["signed_delay_p50_ms"],
                closure["absolute_delay_p90_ms"], candidate["conditioned_j1_reversal"]["excess_p95"],
                math.fsum(candidate["conditioned_suffix_mae"][:6]) / 6, candidate["validation_flow_loss"],
                *(value for key in METRICS for value in candidate[key]),
                candidate["checkpoint"], candidate["validation_report"],
            ])
    temporary.replace(output)


def verify_additional_snapshots(output, report, paths):
    settings = output.with_name("additional_validation_updates.json")
    if not settings.is_file():
        return paths, []
    candidates = report["candidates"]
    snapshot_root = Path(candidates[0]["checkpoint"]).parent
    existing = {row["optimizer_updates"] for row in candidates}
    planned = json.loads(settings.read_text(encoding="utf-8"))
    if not isinstance(planned, list) or any(type(step) is not int or step < 1 for step in planned):
        raise ValueError(f"Invalid additional checkpoint steps in {settings}")
    notes = []
    verifier = Path(__file__).with_name("verify_trained_openpi.py")
    for step in sorted(set(planned) - existing):
        checkpoint = snapshot_root / str(step)
        result = output.with_name(f"holdout_{step}.json")
        log_path = output.parent.parent / f"holdout_{output.parent.name}_{step}_verify.log"
        try:
            manifest = json.loads((checkpoint / "snapshot.json").read_text(encoding="utf-8"))
            if manifest["optimizer_updates"] != step:
                raise ValueError(f"Snapshot identity mismatch at {checkpoint}")
            if not result.is_file():
                print(f"Verifying additional same-run snapshot at {step} updates", flush=True)
                with log_path.open("xb") as log:
                    subprocess.run(
                        [sys.executable, str(verifier), str(checkpoint), str(result),
                         "--imitation-metrics-only", "--trained-rtc"],
                        check=True, timeout=900, stdout=log, stderr=subprocess.STDOUT,
                    )
            validated = [*paths, result]
            compare(validated)
            paths = validated
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
            notes.append({"optimizer_updates": step, "status": "failed", "reason": str(exc)})
        else:
            notes.append({"optimizer_updates": step, "status": "verified", "report": str(result)})
    return paths, notes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("reports", type=Path, nargs="*")
    parser.add_argument("--snapshot-plan", type=Path, help="Require all holdout reports from this training plan.")
    args = parser.parse_args()
    planned_updates = None
    if args.snapshot_plan is not None:
        planned_updates = json.loads(args.snapshot_plan.read_text(encoding="utf-8"))["optimizer_updates"]
        if not args.reports:
            args.reports = [args.output.with_name(f"holdout_{step}.json") for step in planned_updates]
        missing = [path.name for path in args.reports if not path.is_file()]
        if missing:
            parser.error(f"Missing planned holdout reports: {', '.join(missing)}")
    if not args.reports:
        parser.error("Provide holdout reports or --snapshot-plan.")
    report = compare(args.reports)
    if planned_updates is not None and sorted(planned_updates) != [row["optimizer_updates"] for row in report["candidates"]]:
        parser.error("The holdout report steps do not match the saved checkpoint plan.")
    paths, additional = verify_additional_snapshots(args.output, report, args.reports)
    if additional:
        report = compare(paths)
        report["additional_same_run_snapshots"] = additional
    if os.environ.get("OPENPI_TRAIN_RTC_SKIP_FULL_REPLAY") == "1":
        report["full_sequence_replay"] = {"status": "not_requested"}
        write_report(args.output, report)
        return
    report["full_sequence_replay"] = {"status": "pending"}
    write_report(args.output, report)
    try:
        from replay_trained_rtc_full import compare_sequence

        report["full_sequence_replay"] = compare_sequence(report, args.output)
    except Exception as exc:
        print(f"Full sequence replay unavailable: {type(exc).__name__}: {exc}", flush=True)
        report["full_sequence_replay"] = {
            "status": "failed",
            "reason": f"{type(exc).__name__}: {exc}",
        }
    write_report(args.output, report)


if __name__ == "__main__":
    main()
