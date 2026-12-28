"""Verify published evidence without hardware, model weights or a GPU."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = ROOT.parent / "Transformer-MEM"
COLORS = {"pink", "gray", "yellow", "green"}


def read(filename):
    return json.loads((ROOT / filename).read_bytes())


def prompt_table():
    tree = ast.parse((ROOT / "inference/openpi_act_bridge.py").read_text("utf-8"))
    node, = (x for x in tree.body if isinstance(x, ast.Assign)
             and getattr(x.targets[0], "id", None) == "BUTTONS_PROMPTS")
    return ast.literal_eval(node.value)


def verify():
    for item in read("inference/source_index.json"):
        path = ROOT / "inference" / item["path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item["published_sha256"]
    action = json.loads((MODEL / "training_config.json").read_bytes())["action_8810"]
    checkpoint = (ROOT / "inference/checkpoint.sha256").read_text().strip()
    assert action["updates"] == 8810 and checkpoint == action["snapshot_sha256"]

    metrics = read("train/memory_result.json")
    assert (metrics["training_episodes"], metrics["heldout_episodes"]) == (95, 24)
    assert metrics["synthetic_orders"] == metrics["correct_last"] == 144
    assert metrics["correct_last_with_only_most_recent"] == 48
    examples = read("train/paired_replay.json")
    assert len(examples) == 12
    for pair in range(6):
        a, b = (x for x in examples if x["pair"] == pair)
        assert a["history"][1:] == b["history"][1:] == ["green", "gray"]
        assert a["history"][0] != b["history"][0]
        for x in (a, b):
            remaining = COLORS.difference(x["history"])
            assert remaining == {x["expected"]} == {x["predicted"]}
            assert remaining == {c for c in COLORS if x["scores"][c] >= .8}
            assert x["scores"]["STOP"] <= .2 and x["after_four"]["STOP"] >= .8
            assert all(x["after_four"][c] <= .2 for c in COLORS)

    prompts = prompt_table()
    assert set(prompts) == COLORS
    session = read("evidence/gru_session.json")
    assert session["physical_switch_contact"] == "not_measured"
    assert len(session["groups"]) == session["group_count"] == 2
    previous = None
    tasks = []
    obs = chunks = verified = complete = 0
    for group in session["groups"]:
        remaining = COLORS.copy()
        assert group["previous_last"] == previous
        for step in group["steps"]:
            assert sorted(remaining - {previous}) == step["candidates"]
            color = step["selected"]
            assert color in step["candidates"]
            assert prompts[color] == step["recorded_prompt"]
            tasks.append(prompts[color])
            assert step["matching_observations"] > 0
            obs += step["matching_observations"]
            chunks += step["predicted_chunks"]
            result = step["gru"]
            if result is None:
                assert len(tasks) == 7 and step["end_reason"] == "operator_finish"
                assert not step["policy_return_verified"] and step["reach"] is None
                continue
            assert step["reach"]["confirmed"] and step["policy_return_verified"]
            assert result["valid"] and set(result["scores"]) == COLORS | {"STOP"}
            scores = result["scores"]
            assert all(0 <= v <= .2 or .8 <= v <= 1 for v in scores.values())
            remaining.remove(color)
            assert remaining == set(result["remaining"]) == {c for c in COLORS if scores[c] >= .8}
            assert (scores["STOP"] >= .8) == result["stop"] == (not remaining)
            previous = color
            verified += 1
        assert group["completed"] == (not remaining)
        complete += int(group["completed"])
    assert len(tasks) == session["started_segments"] == 7
    assert sum(a != b for a, b in zip(tasks, tasks[1:])) == session["prompt_changes"] == 6
    assert verified == session["gru_verified"] == 6
    assert complete == session["complete_groups"] == 1
    assert (obs, chunks) == (1407, 263)
    print("PASS  6 paired histories / 12 last-color predictions, shared 8810-step action model")
    print(f"PASS  {len(tasks)} recorded prompts, {verified} GRU updates, {complete} complete group")
    print(f"PASS  archived segment counts: {obs} observations, {chunks} predicted chunks")


if __name__ == "__main__":
    verify()
