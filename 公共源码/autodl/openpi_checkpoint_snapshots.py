"""Preserve selected immutable OpenPI inference items before Orbax prunes runs."""

from __future__ import annotations

from functools import wraps
import json
import os
from pathlib import Path
import shutil
import tempfile
import time


SNAPSHOT_SAVE_INTERVAL = 1000
GIB = 1024**3


def plan_inference_updates(final_update: int) -> set[int]:
    """Cover the run with up to eight snapshots, including the final one."""
    if final_update < 1:
        raise ValueError("Checkpoint planning requires a positive training update count.")
    interval = SNAPSHOT_SAVE_INTERVAL
    segments = max(1, min(7, final_update // interval))
    updates = {round(index * final_update / (segments * interval)) * interval for index in range(1, segments)}
    updates.add(interval)
    return {step for step in updates if interval <= step <= final_update - interval} | {final_update}


def verify_snapshot_capacity(snapshot_root: Path, checkpoint_root: Path, updates: set[int]) -> None:
    """Budget the π0.5 inference copies and full final checkpoint by volume."""
    demands = ((snapshot_root, len(updates) * 12 * GIB), (checkpoint_root, 31 * GIB))
    volumes = {}
    for root, required in demands:
        parent = root.resolve()
        while not parent.exists():
            parent = parent.parent
        device = parent.stat().st_dev
        _, counted = volumes.get(device, (parent, 0))
        volumes[device] = (parent, counted + required)
    for parent, required in volumes.values():
        free = shutil.disk_usage(parent).free
        budget = (required * 115 + 99) // 100
        if free < budget:
            raise ValueError(f"Checkpoint volume {parent} has {free / GIB:.1f} GiB free; "
                             f"the snapshot plan requires {budget / GIB:.1f} GiB with 15% headroom.")
        print(f"Checkpoint volume {parent}: {free / GIB:.1f} GiB free, "
              f"{budget / GIB:.1f} GiB budgeted.", flush=True)


def write_snapshot_plan(snapshot_root: Path, final_update: int, updates: set[int]) -> None:
    snapshot_root.mkdir(parents=True, exist_ok=True)
    plan = snapshot_root / "snapshot_plan.json"
    data = {"final_update": final_update, "optimizer_updates": sorted(updates)}
    if plan.exists():
        if json.loads(plan.read_text(encoding="utf-8")) != data:
            raise ValueError(f"The existing snapshot plan differs at {plan}.")
        return
    temporary = plan.with_suffix(".part")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(plan)


def save_inference_snapshot(source: Path, destination: Path, step: int) -> None:
    metadata = json.loads((source / "_CHECKPOINT_METADATA").read_text(encoding="utf-8"))
    if not metadata.get("commit_timestamp_nsecs"):
        raise ValueError(f"Uncommitted Orbax checkpoint: {source}")
    files = ("params/_METADATA", "assets/local/pi05_b601rs_train/norm_stats.json")
    if not all((source / name).is_file() for name in files):
        raise ValueError(f"Missing inference parameters or normalization: {source}")

    snapshot_info = {
        "checkpoint_dir": str(source),
        "orbax_step": step,
        "optimizer_updates": step + 1,
        "commit_timestamp_nsecs": metadata["commit_timestamp_nsecs"],
        "inference_items": ["params", "assets"],
    }
    if destination.exists():
        existing_info = json.loads((destination / "snapshot.json").read_text(encoding="utf-8"))
        if existing_info != snapshot_info or not all((destination / name).is_file() for name in files):
            raise FileExistsError(f"Incompatible existing inference snapshot: {destination}")
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{destination.name}.", dir=destination.parent) as stage:
        staged = Path(stage) / "snapshot"
        staged.mkdir()
        # Hardlinks preserve committed files when Orbax prunes the rolling path.
        # A separately provisioned volume instead needs a physical copy.
        copy_file = os.link if source.stat().st_dev == staged.stat().st_dev else shutil.copy2
        for item in ("params", "assets"):
            shutil.copytree(source / item, staged / item, copy_function=copy_file)
        (staged / "snapshot.json").write_text(json.dumps(snapshot_info, indent=2) + "\n", encoding="utf-8")
        staged.rename(destination)
    print(f"Preserved inference snapshot at {destination} after {step + 1} optimizer updates", flush=True)


def save_weights_only_snapshot(destination: Path, state, data_loader, step: int) -> None:
    from openpi.shared import normalize
    from openpi.training import checkpoints

    data = data_loader.data_config()
    if data.norm_stats is None or data.asset_id is None:
        raise ValueError("An inference snapshot requires train normalization and its asset ID.")
    params = state.ema_params if state.ema_params is not None else state.params
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(f"Refusing to replace an existing inference snapshot: {destination}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{destination.name}.", dir=destination.parent) as stage:
        staged = Path(stage) / "snapshot"
        staged.mkdir()
        save_limit_gb = int(os.environ.get("OPENPI_CHECKPOINT_SAVE_CONCURRENT_GB", "6"))
        if save_limit_gb <= 0:
            raise ValueError("OPENPI_CHECKPOINT_SAVE_CONCURRENT_GB must be positive.")
        with checkpoints.ocp.Checkpointer(
            checkpoints.ocp.PyTreeCheckpointHandler(save_concurrent_gb=save_limit_gb)
        ) as checkpointer:
            checkpointer.save(staged / "params", args=checkpoints.ocp.args.PyTreeSave(item={"params": params}))
        normalize.save(staged / "assets" / data.asset_id, data.norm_stats)
        if not all((staged / name).is_file() for name in (
            "params/_METADATA", f"assets/{data.asset_id}/norm_stats.json",
        )):
            raise ValueError(f"Weights-only snapshot is incomplete: {destination}")
        snapshot_info = {
            "checkpoint_dir": str(destination),
            "orbax_step": step,
            "optimizer_updates": step + 1,
            "commit_timestamp_nsecs": time.time_ns(),
            "inference_items": ["params", "assets"],
        }
        (staged / "snapshot.json").write_text(json.dumps(snapshot_info, indent=2) + "\n", encoding="utf-8")
        staged.rename(destination)
    print(f"Preserved inference-only snapshot at {destination} after {step + 1} optimizer updates", flush=True)


def configure_snapshots(root: Path, updates: set[int]) -> None:
    import jax
    from openpi.training import checkpoints

    original_save = checkpoints.save_state
    weights_only_interim = os.environ.get("OPENPI_WEIGHTS_ONLY_INTERIM") == "1"
    weights_only_resume_final = os.environ.get("OPENPI_RESUME_FINAL_WEIGHTS_ONLY") == "1"
    restore_verified = False
    final_update = int(os.environ.get("OPENPI_TRAIN_STEPS", "0")) if weights_only_interim else 0
    raw_local_updates = os.environ.get("OPENPI_EARLY_SNAPSHOT_LOCAL_UPDATES", "")
    local_updates = {int(value) for value in raw_local_updates.split(",")} if raw_local_updates else set()
    raw_local_root = os.environ.get("OPENPI_EARLY_SNAPSHOT_LOCAL_ROOT")
    if local_updates and (not weights_only_interim or not raw_local_root):
        raise ValueError("Local interim snapshots require weights-only mode and a local snapshot root.")
    local_root = Path(raw_local_root) if raw_local_root else root
    if weights_only_interim:
        if final_update <= 0 or final_update not in updates or any(value > final_update for value in updates):
            raise ValueError("Supply OPENPI_TRAIN_STEPS and include that final update in the snapshot list.")
        if not local_updates <= updates - {final_update}:
            raise ValueError("Local interim updates must be requested snapshots before the final update.")
        if jax.process_count() != 1:
            raise ValueError("Weights-only interim snapshots require single-host JAX.")
    if weights_only_resume_final:
        if not weights_only_interim or updates != {final_update} or local_updates:
            raise ValueError("A weights-only continuation requires a single final snapshot.")
        original_restore = checkpoints.restore_state
        expected_updates = int(os.environ["OPENPI_RESUME_EXPECTED_UPDATES"])
        if not 0 < expected_updates < final_update:
            raise ValueError("Expected resume updates must precede the final update.")

        @wraps(original_restore)
        def restore_state(*args, **kwargs):
            nonlocal restore_verified
            state = jax.block_until_ready(original_restore(*args, **kwargs))
            actual_updates = int(state.step)
            if actual_updates != expected_updates:
                raise ValueError(f"Expected {expected_updates} restored updates, got {actual_updates}.")
            restore_verified = True
            print(f"Restored full optimizer and EMA state after {actual_updates} updates", flush=True)
            return state

        checkpoints.restore_state = restore_state

    @wraps(original_save)
    def save_state(checkpoint_manager, state, data_loader, step):
        if weights_only_resume_final and not restore_verified:
            raise RuntimeError("A weights-only continuation must restore its full checkpoint first.")
        update = step + 1
        if weights_only_interim and (update < final_update or weights_only_resume_final):
            if update in updates:
                destination = local_root if update in local_updates else root
                save_weights_only_snapshot(destination / str(update), state, data_loader, step)
            return
        original_save(checkpoint_manager, state, data_loader, step)
        if update not in updates:
            return
        # Every host joins the Orbax barrier. Only the primary creates the snapshot.
        checkpoint_manager.wait_until_finished()
        if jax.process_index() == 0:
            source = Path(checkpoint_manager.directory) / str(step)
            save_inference_snapshot(source, root / str(update), step)

    checkpoints.save_state = save_state
