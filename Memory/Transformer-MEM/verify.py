"""Read-only verification of the published examples and model identities."""
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'data'))
from pairs import generate, COLORS


def read(name):
    return json.loads((ROOT / name).read_bytes())


def digest(name):
    return sha256((ROOT / name).read_bytes()).hexdigest()


def verify_split(config):
    split = read("evidence/split.json")
    examples = split["examples"]
    assert len(set((x["color"], x["source_episode"]) for x in examples)) == len(examples) == 119
    assert not any(x["color"] == "yellow" and x["source_episode"] == 1 for x in examples)
    for x in examples:
        assert x["frames"] == list(range(x["frames"][3] - 90, x["frames"][3] + 61, 30))
        assert 0 <= x["frames"][0] and x["frames"][-1] < x["length"]
    for part in ("train", "val"):
        rows = [x for x in examples if x["split"] == part]
        counts = Counter(x["color"] for x in rows)
        assert [counts[c] for c in COLORS] == config["collection"]["per_color_" + part]
        assert sum(x["length"] for x in rows) == config["collection"]["frames"][part]
        generated = generate(part, examples)
        row_counts = config["mem_11747"]["generated_examples"][part]
        assert len(generated) == row_counts["fixed"]
        extra = sum(x["feedback_clip"] is not None and sum(x["previous"]) == 0 for x in generated)
        assert len(generated) + extra == row_counts["with_cross_group"]
        assert all(rows[x["motion_episode"]]["color"] == COLORS[x["teacher_intent"]] for x in generated)
        if part == "train":
            assert generated[:5] == read("evidence/teacher_example.json")
    assert math.ceil(config["collection"]["frames"]["train"] * 6 / 32) == 8810
    print("PASS  119 disjoint episodes, 58,726 frames, regenerated event labels")


def verify_identifiers(config):
    meta = read("inference/identity_pair.json")
    assert digest("inference/identity_pair.json") == config["deployment"]["pair_manifest_sha256"]
    assert (ROOT / "inference/client/checkpoint.sha256").read_text().strip() == digest("inference/identity_pair.json")
    assert meta["planner"] == digest("inference/server/source640.json")
    assert meta["actions"] == config["action_8810"]["snapshot_sha256"]
    assert meta["mapping"] == read("inference/local.json")["mapping_sha"]
    assert meta["norm"] == digest("model/norm.json") == digest("inference/server/norm.json")
    assert read("model/norm.json") == read("train/action_8810/norm_stats.json")
    assert digest("train/action_8810/norm_stats.json") == config["action_8810"]["training_norm_sha256"]
    planner = read("inference/server/source640.json")
    assert planner["source"] == config["mem_repair_640"]["original_index_sha256"]
    assert len(planner["tensors"]) == 55
    assert sum(math.prod(t[1]) for t in planner["tensors"]) == config["mem_11747"]["parameter_count"]
    assert read("train/repair_640/source11747.json")["source"] == digest("train/repair_640/master_11747.json")
    for record in read("evidence/source_index.json")["original_files"]:
        name = record["release"]
        assert (ROOT / name).is_file()
        if not record["changed"]:
            assert digest(name) == record["source_sha256"], name
    print("PASS  checkpoint manifests and normalization, no model tensors read")


def verify_outcomes():
    replay = read("evidence/replay_steps.json")
    assert len(replay) == 25 and replay[0]["summary"] == 0
    assert sorted(x["clip"] for x in replay[1:]) == list(range(24))
    for i, x in enumerate(replay[1:], 1):
        prior = replay[i-1]
        expected = (0 if i % 4 == 1 else prior["summary"]) | (8 >> COLORS.index(prior["choice"]))
        assert x["summary"] == x["expected"] == expected
        assert x["old"] == prior["summary"]
        assert COLORS[x["clip"] // 6] == prior["choice"]
        assert math.isclose(sum(x["prob"]), 1.0, abs_tol=1e-6)
    session = read("evidence/real_session.json")
    events = session["decisions"]
    assert [x["raw_summary"] for x in events] == [0, 2, 3, 7, 15, 10, 11, 15]
    assert [x["selected"] for x in events[:4]] == ["yellow", "green", "gray", "pink"]
    assert events[5]["old"] == 15 and events[5]["raw_summary"] != 2
    assert [x["trial"] for x in session["trials"] if x["verified_return"]] == [1, 2, 3, 7, 8, 10, 11]
    assert sum(x["verified_idle_retry"] for x in session["trials"]) == 8
    result = read("evidence/repair_ablation.json")[-1]
    assert [round(120*result[k]["exact_summary"]) for k in ("full", "clear_text", "last_frame")] == [118, 48, 96]
    print("PASS  24 offline updates, 7 physical reaches, 8 idle retries, cross-group error retained")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable checks.")
    config = read("training_config.json")
    verify_split(config)
    verify_identifiers(config)
    verify_outcomes()
