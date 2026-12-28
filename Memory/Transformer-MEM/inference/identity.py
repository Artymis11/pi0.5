from pathlib import Path
import json,os
from hashlib import file_digest,sha256
BUTTONS_RUN='pi05_b601rs_buttons_20261213_fullfsdp_b32'
BUTTONS_ROOT=Path(os.environ['MEM_ACTION_ROOT'])
BUTTONS_SNAPSHOTS=BUTTONS_ROOT/'inference_snapshots'/BUTTONS_RUN
BUTTONS_STEPS=(8810,)
NORM_STATS=Path('assets/local/pi05_b601rs_train/norm_stats.json')
BUTTONS_NORM_SHA256='6e452d39a42ee2c4dd8690ea6eca4b89e9e6b9e55cbfe0e9c42a06866aac3c33'
BUTTONS_TRAINING_NORM_SHA256='e5bc5edde24ab1adab5403216e878be1b225720023bdee3c93a413933b79e1eb'
def checkpoint_identity(checkpoint, updates, *, buttons=False):
    if not buttons or checkpoint != BUTTONS_SNAPSHOTS / str(updates):
        raise ValueError('Use the verified four-button snapshot.')
    checkpoint_steps, checkpoint_run, norm_sha256 = BUTTONS_STEPS, BUTTONS_RUN, BUTTONS_NORM_SHA256
    if updates not in checkpoint_steps or checkpoint.name != str(updates) or checkpoint.is_symlink():
        raise ValueError("Select a sealed snapshot for the requested optimizer update count.")
    manifest = checkpoint / "snapshot.json"
    required = (manifest, checkpoint / "params/_METADATA", checkpoint / "params/manifest.ocdbt",
                checkpoint / NORM_STATS)
    if any(not path.is_file() or path.is_symlink() or path.stat().st_size == 0 for path in required):
        raise ValueError("The learned RTC snapshot is incomplete.")
    manifest_data = manifest.read_bytes()
    identity = json.loads(manifest_data)
    source = Path(identity.get("checkpoint_dir", ""))
    valid_source = source == Path(os.environ['MEM_RECORDED_CHECKPOINT_ROOT']) / BUTTONS_RUN / str(updates-1)
    if (identity.get("optimizer_updates") != updates or identity.get("orbax_step") != updates - 1
            or type(identity.get("commit_timestamp_nsecs")) is not int or identity["commit_timestamp_nsecs"] <= 0
            or identity.get("inference_items") != ["params", "assets"] or not valid_source):
        raise ValueError("The snapshot manifest does not identify the committed learned RTC run.")

    files = {"snapshot.json": sha256(manifest_data).hexdigest()}
    for item in ("params", "assets"):
        subtree = checkpoint / item
        if not subtree.is_dir() or subtree.is_symlink():
            raise ValueError(f"Missing regular learned RTC snapshot directory: {subtree}.")
        for path in sorted(subtree.rglob("*")):
            if path.is_symlink() or not (path.is_dir() or path.is_file()):
                raise ValueError(f"Unexpected learned RTC snapshot file: {path}.")
            if path.is_file():
                with path.open("rb") as stream:
                    files[path.relative_to(checkpoint).as_posix()] = file_digest(stream, "sha256").hexdigest()
    if files[NORM_STATS.as_posix()] != norm_sha256:
        raise ValueError("The snapshot normalization differs from the frozen training conversion.")
    if buttons:
        training = (BUTTONS_ROOT / "input/norm_stats.json").read_bytes()
        if (sha256(training).hexdigest() != BUTTONS_TRAINING_NORM_SHA256
                or json.loads(training) != json.loads((checkpoint / NORM_STATS).read_bytes())):
            raise ValueError("The four-button checkpoint statistics differ from the frozen training normalization.")
    document = {"schema_version": 1, "checkpoint_run": checkpoint_run, "checkpoint_step": updates, "files": files}
    return sha256(json.dumps(document, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
