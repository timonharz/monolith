"""Replay the frozen search in a fresh directory, without retraining or altering history."""
import argparse
from pathlib import Path
from prepare_sources import read, ref, save
from analyze_campaign import require, study
from verify_outcome import verify_refs
from measure_v4 import measure
from run_campaign_v2 import main as campaign
from confirm_frontier import main as confirm
from build_outcomes import main as dataset


def main(out, seal_path, replay_path, validate_only=False):
    first, second = read(seal_path), read(replay_path)
    for field in ("orders", "scores", "initial_choices"):
        require(first[field] == second[field], "Frozen policies did not replay")
    require({k: v["input_hashes"] for k, v in first["records"].items()} ==
            {k: v["input_hashes"] for k, v in second["records"].items()}, "Input representation replay differs")
    for value in (first, second):
        verify_refs(value)
        require(value["heldout_performance_values_read"] == value["new_optimizer_updates"] == 0, "Not a frozen source-only seal")
    out.mkdir(parents=True, exist_ok=False)
    save(out / "policy-replay.json", {"status": "passed", "first": ref(seal_path), "second": ref(replay_path),
        "orders_exact": True, "scores_exact": True, "input_hashes_exact": True})
    if validate_only:
        save(out / "validation.json", {"status": "passed", "driver": ref(Path(__file__)),
            "policy_replay": ref(out / "policy-replay.json"), "physical_evaluations": 0, "optimizer_updates": 0})
        print("Frozen inputs validated; zero hardware evaluations or optimizer updates", flush=True)
        return
    (out / "requests").mkdir()
    request = out / "requests/parent.json"
    save(request, {"mask": 0, "sealed_policies": ref(seal_path), "phase": "reproduction common reference"})
    parent = out / "parent/result.json"
    require(measure(0, parent.parent, seal_path, request)["status"] == "qualified", "Parent qualification failed")
    campaign(out, seal_path, parent)
    study_path = out / "analysis/result.json"
    study(study_path.parent, out / "result.json")
    confirmation = out / "confirmation/result.json"
    confirm(confirmation.parent, study_path)
    dataset(out / "dataset", study_path, confirmation)
    save(out / "reproduction.json", {"status": "passed", "driver": ref(Path(__file__)),
        "campaign": ref(out / "result.json"), "study": ref(study_path), "confirmation": ref(confirmation),
        "dataset": ref(out / "dataset/summary.json"), "scope": "Retrospective replay of the original prospective seal; no new generalization experiment."})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "seal", "replay"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--validate-only", action="store_true")
    a = p.parse_args()
    main(a.out.resolve(), a.seal.resolve(), a.replay.resolve(), a.validate_only)
