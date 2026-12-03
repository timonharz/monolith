"""Verify that two completed native MPS runs produce the same held-out decisions."""
import argparse
from pathlib import Path
from build_n4_verified_v18 import checked, read, ref, save


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("first", "second", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    files = [path.resolve() / "result.json" for path in (a.first, a.second)]
    x, y = [read(f) for f in files]
    for k in ("data", "protocol", "quality_gate", "frozen_checkpoints", "graphs", "seed", "objectives", "optimizer_updates"):
        if x[k] != y[k]:
            raise ValueError(f"{k} differs in replay")
    if any(r["device"]["type"] != "mps" or r["status"] != "complete_exploratory_ranking" for r in (x, y)):
        raise ValueError("Both runs must have completed on native MPS")
    diff = 0
    sign_changes = 0
    predictions = 0
    for group, models in x["folds"].items():
        for variant, model in models.items():
            other = y["folds"][group][variant]
            for entry in (model, other):
                checked(entry["checkpoint"])
            for u, v in zip(model["test_predictions"], other["test_predictions"], strict=True):
                if u["pair"] != v["pair"] or u["direction"] != v["direction"]:
                    raise ValueError("Held-out row or objective changed")
                for left, right in zip(u["margin"], v["margin"], strict=True):
                    diff = max(diff, abs(left - right))
                    sign_changes += ((left > 0) - (left < 0)) != ((right > 0) - (right < 0))
                    predictions += 1
    if sign_changes:
        raise ValueError("Replay changed held-out objective decisions")
    result = {"status": "passed", "driver": ref(Path(__file__)), "runs": [ref(f) for f in files],
              "heldout_objective_margins_compared": predictions, "changed_decisions": sign_changes,
              "maximum_absolute_margin_difference": diff, "updates_per_run": x["optimizer_updates"]}
    save(a.out, result)
    print(result["heldout_objective_margins_compared"], "margins", diff, "maximum absolute difference")


if __name__ == "__main__":
    main()
