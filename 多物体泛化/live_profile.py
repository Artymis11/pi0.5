"""Generate the reviewed four-object arguments. This file does not connect to hardware."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SHARED = ROOT.parent / "公共源码"


def build_arguments(record, transport_config, fixture):
    tag = record["active_prompt"]
    meta = record["service"]
    if tag != "plush" or meta["checkpoint_step"] != 10000 or meta["rtc_implementation"] != "trained":
        raise ValueError("Expected the reviewed four-object plush trial")
    flags = ["--checkpoint-step", str(meta["checkpoint_step"]), "--checkpoint-sha256", meta["checkpoint_sha256"]]
    return {
        "server": ["autodl/serve_openpi_trained_rtc_live.py", *flags, "--four-objects", "--fixture", fixture],
        "client_probe": [
            "scripts/run_pi05_native_sensecraft.py", *flags,
            "--trained-rtc", "--four-objects", tag,
            "--transport", "ssh-png", "--transport-config", transport_config, "--probe-cloud",
        ],
    }


if __name__ == "__main__":
    trial = json.loads((ROOT / "evidence/trial.json").read_bytes())
    commands = build_arguments(trial, "<private-transport-config>", "<paired-warmup-sample>")
    for values in commands.values():
        if not (SHARED / values[0]).is_file():
            raise FileNotFoundError(values[0])
    print(json.dumps(commands, ensure_ascii=False, indent=2))
