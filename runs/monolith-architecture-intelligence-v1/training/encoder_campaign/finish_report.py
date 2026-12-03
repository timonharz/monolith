"""Read frozen receipts, plot losses, and compare the UART engineering heuristic.

No optimizer, model selection, or hardware evaluation runs in this report step.
"""
import argparse
import hashlib
import itertools
import math
import os
from collections import Counter
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/monolith-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import ROOT, RUN, TRAIN, HERE, read, ref, save

SEEDS = (11, 23, 37)
COLORS = ("#146b8c", "#c06c24", "#7054a0")


def location(stage, arm, seed):
    version = "v2" if arm == "D" else "v1"
    return TRAIN / f"encoder-{stage}-mps-{version}/{arm}-{seed}"


def audit():
    roots = []
    updates = Counter()
    for stage, arms in (("structural", "CD"), ("ppa", "BCD")):
        for arm, seed in itertools.product(arms, SEEDS):
            path = location(stage, arm, seed)
            result = read(path / "result.json")
            assert result["status"] == "completed" and result["device"] == "mps"
            receipt = result.get("device_receipt", result)
            assert receipt["fallback"] is False and receipt["mps_available"] is True
            blocks = {".".join(k.split(".")[:2]) for k, v in result["attention_ffn_max_changes"].items() if v > 0}
            assert len(blocks) == 6, (path, blocks)
            updates[stage] += result["optimizer_updates"]
            if stage == "ppa":
                assert result["training_complete_graphs"] and not result["heldout_sha3_labels_read"]
            roots.extend((path / "result.json", path / "config.json"))
    assert dict(updates) == {"structural": 6000, "ppa": 9800}
    roots.extend([
        RUN / "dataset/encoder-structural-training-v4/manifest.json",
        RUN / "dataset/encoder-structural-training-v5/manifest.json",
        RUN / "dataset/encoder-ppa-training-v2/manifest.json",
        TRAIN / "encoder-ppa-batches-v1/manifest.json",
        TRAIN / "encoder-decoder-selection-v1/result.json",
        TRAIN / "encoder-backend-preflight-v1/result.json",
        TRAIN / "encoder-dense-preflight-v1/result.json",
        RUN / "search/encoder-trained-policies-v1/sealed.json",
        RUN / "search/encoder-trained-matched-v1/result.json",
        RUN / "search/encoder-training-attribution-v1/result.json",
    ])
    observed, references, archives = {}, {}, []
    old_protocol_sha = "d24b77dd56bdc75efe1567d0c0681be8bea50cd79762eb7fd8c9b1eb8badbf87"

    def sha(path):
        if path not in observed:
            with path.open("rb") as stream:
                observed[path] = hashlib.file_digest(stream, "sha256").hexdigest()
        return observed[path]

    def walk(value):
        if isinstance(value, dict):
            if isinstance(value.get("path"), str) and isinstance(value.get("sha256"), str):
                path = (ROOT / value["path"]).resolve()
                expected = value["sha256"]
                if sha(path) != expected:
                    # Preserve the amended stopping protocol and its exact original
                    # bytes. Do not silently accept arbitrary historical drift.
                    assert path == HERE / "protocol.md" and expected == old_protocol_sha, str(path)
                    archive = HERE / "protocol-before-split-amendment.md"
                    assert sha(archive) == expected
                    if not archives:
                        archives.append({"original_path": value["path"], "content_archive": ref(archive),
                                         "reason": "SERV split amendment before optimization"})
                references[path, expected] = True
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    for path in roots:
        walk(read(path))
    dataset = read(RUN / "dataset/encoder-ppa-training-v2/manifest.json")
    cache = read(TRAIN / "encoder-ppa-batches-v1/manifest.json")
    assert cache["full_graphs"] and not cache["performance_graph_cropping"]
    assert len(cache["graphs"]) == len(dataset["graphs"]) == 98
    for key, graph in dataset["graphs"].items():
        for representation in ("old", "source"):
            assert graph[f"nodes_{representation}"] == cache["graphs"][key][representation]["nodes"]
    train_groups = {e["component"] for e in dataset["examples"] if e["split"] == "train"}
    valid_groups = {e["component"] for e in dataset["examples"] if e["split"] == "validation"}
    assert train_groups.isdisjoint(valid_groups) and valid_groups == {"uart"}
    search = read(RUN / "search/encoder-trained-matched-v1/result.json")
    seal = read(RUN / "search/encoder-trained-policies-v1/sealed.json")
    counts = Counter((r["arm"], r["seed"]) for r in search["ledger"])
    assert len(search["ledger"]) == 120 and len(counts) == 30 and set(counts.values()) == {4}
    for arm, seed in counts:
        rows = sorted((r for r in search["ledger"] if (r["arm"], r["seed"]) == (arm, seed)), key=lambda r: r["raw_slot"])
        assert [r["raw_slot"] for r in rows] == [1, 2, 3, 4]
        for row in rows:
            assert row["raw_slot_charged"] and row["evaluation"]["functional_pass"] and row["evaluation"]["timing_qualified"]
        if arm != "evolutionary":
            assert [r["mask"] for r in rows] == seal["initial_choices"][str(seed)][arm]
        else:
            assert [r["mask"] for r in rows[:2]] == seal["initial_choices"][str(seed)]["evolutionary_initial"]
            for i, row in enumerate(rows):
                assert row["own_prior_results"] == [r["receipt"] for r in rows[:i]]
    return {"status": "passed", "driver": ref(Path(__file__)), "roots": [ref(p) for p in roots],
            "scope": "Hash verification of references embedded in listed receipt roots; no new formal/STA jobs.",
            "unique_pinned_references_checked": len(references), "unique_files_hashed": len(observed),
            "protocol_archive_resolutions": archives, "accepted_optimizer_updates": dict(updates),
            "completed_native_mps_runs": 15, "full_ppa_graphs_checked": 98,
            "raw_slots_checked": 120, "new_training_updates": 0, "new_hardware_evaluations": 0}


def width_comparison():
    path = RUN / "dataset/encoder-ppa-training-v2/manifest.json"
    dataset = read(path)
    examples = {int(e["id"].rsplit("-", 1)[1]): e for e in dataset["examples"] if e["id"].startswith("edit-uart-")}
    assert set(examples) == set(range(4, 24))
    actual = {width: dataset["observations"][ex["candidate"]] for width, ex in examples.items()}
    comparisons = {}
    for arm, seed in itertools.product("BCD", SEEDS):
        path = location("ppa", arm, seed) / "best-validation-predictions.json"
        saved = {r["example"]: r["prediction"] for r in read(path)}
        chosen = min(examples, key=lambda w: (round(saved[examples[w]["id"]][0], 6), w))
        comparisons[f"{arm}-{seed}"] = {"predictions": ref(path), "area_first_choice_width": chosen,
                                       "actual": actual[chosen]}
    pairs = list(itertools.combinations(examples, 2))
    rank = {}
    for target in ("area", "period"):
        scores = []
        for a, b in pairs:
            delta = actual[a][target] - actual[b][target]
            if abs(delta) > 1e-12:
                scores.append(float((a - b) * delta > 0))
        rank[target] = {"pairwise_accuracy": sum(scores) / len(scores), "non_tied_pairs": len(scores)}
    return {"status": "completed_posthoc_validation_diagnostic", "dataset": ref(RUN / "dataset/encoder-ppa-training-v2/manifest.json"),
            "scope": "UART was used for stopping. One area-first proposal per method; all outcomes were already qualified. No fresh search/generalization claim.",
            "minimum_width": {"chosen_width": 4, "actual": actual[4], "pairwise_ranking": rank},
            "best_actual_area_width": min(actual, key=lambda w: actual[w]["area"]),
            "best_actual_period_width": min(actual, key=lambda w: actual[w]["period"]),
            "models": comparisons, "new_hardware_evaluations": 0}


def plots(out):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "semibold", "figure.facecolor": "white"})
    rows = {}
    for stage, arms in (("structural", "CD"), ("ppa", "BCD")):
        fig, axes = plt.subplots(1, len(arms), figsize=(12, 4.1), squeeze=False)
        for ax, arm in zip(axes[0], arms):
            for seed, color in zip(SEEDS, COLORS):
                path = location(stage, arm, seed)
                history = read(path / "history.json")
                result = read(path / "result.json")
                rows[f"{stage}-{arm}-{seed}"] = {"history": ref(path / "history.json"), "values": history}
                x = [r["step"] for r in history]
                y = [r["validation_loss"] for r in history]
                ax.plot(x, y, color=color, label=f"Seed {seed} validation", linewidth=1.7)
                train_rows = [r for r in history if r.get("train" if stage == "structural" else "training")]
                if stage == "structural":
                    train_y = [r["train"]["operation_loss"] + r["train"]["dependency_loss"] for r in train_rows]
                else:
                    train_y = [r["training"]["regression"] + .25 * (r["training"]["feasibility"] + r["training"]["pareto"])
                               for r in train_rows]
                ax.plot([r["step"] for r in train_rows], train_y, color=color, linestyle="--", linewidth=1, alpha=.8)
                selected = next(r for r in history if r["step"] == result["best_step"])
                ax.scatter([selected["step"]], [selected["validation_loss"]], marker="*", s=110, color=color, zorder=5)
            ax.set_title(f"{arm}: " + ({"B": "supervised", "C": "legacy inputs", "D": "source-aware inputs"}[arm]))
            ax.set_xlabel("Optimizer updates")
            ax.set_ylabel("Masked structural loss" if stage == "structural" else "Shared prediction loss")
            ax.grid(alpha=.18)
            ax.legend(frameon=False, fontsize=8)
        title = "Structural pretraining · SERV validation" if stage == "structural" else "PPA fine-tuning · UART validation"
        note = ("Dashed: training objective; stars: selected checkpoints. C and D use different operation vocabularies."
                if stage == "structural" else
                "Dashed: training regression + feasibility + Pareto loss; ranking/imitation excluded for comparison. Stars: selected checkpoints.")
        fig.suptitle(title, fontsize=15, fontweight="semibold")
        fig.text(.5, .015, note, ha="center", fontsize=9)
        fig.tight_layout(rect=(0, .065, 1, .94))
        for extension in ("png", "svg"):
            fig.savefig(out / f"{stage}-losses.{extension}", dpi=180)
        plt.close(fig)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=RUN / "reports/encoder-training-campaign-v1")
    args = parser.parse_args()
    assert not args.out.exists(), "Preserve prior reports; choose a fresh output directory"
    evidence = audit()
    widths = width_comparison()
    args.out.mkdir(parents=True, exist_ok=False)
    histories = plots(args.out)
    save(args.out / "artifact-audit.json", evidence)
    save(args.out / "minimum-width.json", widths)
    save(args.out / "loss-curves.json", {"scope": "Frozen histories; no smoothing or interpolation", "runs": histories})
    print({"audit": evidence["status"], "pinned_references": evidence["unique_pinned_references_checked"],
           "optimizer_updates": evidence["accepted_optimizer_updates"], "output": str(args.out.relative_to(ROOT))})


if __name__ == "__main__":
    main()
