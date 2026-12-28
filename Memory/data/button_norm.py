"""Use pinned quantile normalization. Explicit fixed-channel convention for exactly constant J7."""
from buttons import LEGACY as PINNED
import json
import sys
import numpy as np

def normalize(inputs):
    HERE = inputs.parent
    sys.path.insert(0, str(PINNED))
    from compute_pinned_train_norm import load_exact_normalizer

    normalizer = load_exact_normalizer(PINNED / "openpi_sources/normalize.py")
    state_stats, action_stats = normalizer.RunningStats(), normalizer.RunningStats()
    with np.load(inputs, allow_pickle=False) as data:
        for i in range(len(data.files) // 2):
            states, actions = data[f"state_{i}"], data[f"actions_{i}"]
            windows = actions[np.minimum(np.arange(len(actions))[:, None] + np.arange(50), len(actions) - 1)]
            for state, window in zip(states, windows, strict=True):
                state_stats.update(state[None])
                action_stats.update(window)
    plan = json.loads((HERE / "training_plan.json").read_text(encoding="utf-8"))
    if state_stats._count != plan["train_window_starts"] or action_stats._count != 50 * state_stats._count:
        raise ValueError("Unexpected number of rows in normalization")
    stats = {name: run.get_statistics() for name, run in (("state", state_stats), ("actions", action_stats))}
    with np.load(inputs, allow_pickle=False) as data:
        for name, value in stats.items():
            j7 = np.concatenate([data[key][:, 6] for key in data.files if key.startswith(name + "_")])
            if np.ptp(j7) == 0:
                # Keep measured mean/std. Center a constant channel at zero under quantile scaling.
                value.q01[6], value.q99[6] = float(j7[0]) - 0.5, float(j7[0]) + 0.5
                print(f"Constant {name} J7: {j7[0]} deg. Quantile bounds +/-0.5 deg, verify before deployment.")
            elif name == "actions" and np.ptp(j7) <= 0.5 and value.q99[6]-value.q01[6] < 0.01:
                # Almost all targets are zero. Preserve every actual target including the rare 0.4 deg.
                center = float(np.median(j7))
                value.q01[6], value.q99[6] = center - 0.5, center + 0.5
                print(f"Near-constant J7 targets: [{j7.min()}, {j7.max()}], scale {center} +/-0.5 deg")
            elif value.std[6] <= 0:
                raise ValueError(f"Unstable {name} J7 statistics")
    for name, value in stats.items():
        if value.mean.shape != (7,) or not (np.all(value.std[:6] > 0) and all(np.isfinite(a).all() for a in (value.std, value.mean, value.q01, value.q99)) and np.all(value.q99 > value.q01)):
            raise ValueError(f"Invalid seven-axis statistics for {name}")
    (HERE / "norm_stats.json").write_text(normalizer.serialize_json(stats), encoding="utf-8")
    print(f"Normalized {state_stats._count} training starts and {action_stats._count} action vectors")
