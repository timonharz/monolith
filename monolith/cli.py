"""Command-line workflows for reproducible local Monolith experiments."""
from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path
from typing import Any

from monolith import MODEL_ID, __version__


def _json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _runtime() -> dict:
    import torch
    import numpy
    import networkx
    return {
        "model_id": MODEL_ID, "version": __version__, "python": platform.python_version(),
        "platform": platform.platform(), "torch": torch.__version__,
        "numpy": numpy.__version__, "networkx": networkx.__version__,
        "mps_built": torch.backends.mps.is_built(),
        "mps_available": torch.backends.mps.is_available(),
        "cuda_required": False, "training_dtype": "float32",
        "training_memory_target_gib": [10, 12],
        "memory_target_is_measurement": False,
    }


def _workload(args: argparse.Namespace):
    from monolith.workload import Workload
    return Workload(kind=args.workload, m=args.m, n=args.n, k=args.k,
                    size=args.size, precision=args.precision)


def _budget(args: argparse.Namespace):
    from monolith.workload import ResourceBudget
    return ResourceBudget(max_area=args.max_area, max_nodes=args.max_nodes,
                          offchip_bandwidth=args.offchip_bandwidth)


def smoke_test(args: argparse.Namespace) -> dict:
    """Acceptance test: actual training, exact reload, learned sampling, evaluation."""
    import torch
    from monolith.data import generate_dataset
    from monolith.evaluator import evaluate
    from monolith.graph import validate_graph
    from monolith.learning import load_model, sample_candidates, train_model
    from monolith.reporting import save_architecture_artifacts

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    result: dict = {"status": "running", "seed": args.seed, "runtime": _runtime(),
                    "stages": [], "run_dir": str(run_dir.resolve())}
    stage = "generate_dataset"
    started = time.monotonic()
    try:
        dataset = generate_dataset(args.count, args.seed, run_dir,
                                   max_nodes=args.max_nodes, smoke=True)
        result["dataset"] = dataset
        result["stages"].append(stage)
        stage = "train_real_gradient_updates"
        training = train_model(run_dir, epochs=args.epochs, device=args.device,
                               seed=args.seed, batch_size=args.batch_size,
                               max_nodes=args.max_nodes)
        result["training"] = training
        if not training.get("weights_changed", training.get("weight_delta_l2", 0) > 0):
            raise RuntimeError("Training did not verify a nonzero weight update")
        result["stages"].append(stage)
        stage = "reload_checkpoint"
        checkpoint = run_dir / "checkpoints" / "latest.pt"
        model, saved = load_model(checkpoint, device=args.device)
        state = saved.get("model_state", saved.get("model_state_dict", saved.get("state_dict")))
        if state is None:
            raise RuntimeError("Checkpoint does not contain a model state dictionary")
        if not all(torch.equal(v.detach().cpu(), state[k].detach().cpu())
                   for k, v in model.state_dict().items()):
            raise RuntimeError("Reloaded model differs from saved weights")
        result["checkpoint_reload_exact"] = True
        result["stages"].append(stage)
        stage = "sample_reloaded_model"
        workload, budget = _workload(args), _budget(args)
        proposals = sample_candidates(checkpoint, workload, budget, args.sample_limit,
                                     device=args.device, seed=args.seed + 1,
                                     objective=args.objective)
        result["raw_proposals"] = len(proposals)
        result["stages"].append(stage)
        stage = "evaluate_model_generated_architecture"
        valid, executable, feasible = 0, 0, 0
        candidates, best = [], None
        for index, proposal in enumerate(proposals):
            graph = proposal["architecture"]
            errors = validate_graph(graph, max_nodes=budget.max_nodes)
            if errors:
                candidates.append({"index": index, "architecture": graph.to_dict(),
                                   "structural_errors": errors})
                continue
            valid += 1
            evaluation = evaluate(graph, workload, budget)
            executable += int(evaluation.executable)
            feasible += int(evaluation.feasible)
            candidates.append({"index": index, "architecture": graph.to_dict(),
                               "prediction": proposal["prediction"],
                               "evaluation": evaluation.to_dict()})
            if evaluation.feasible and (best is None or
                getattr(evaluation, args.objective) < getattr(best[1], args.objective)):
                best = graph, evaluation
        target = run_dir / "smoke_candidates.jsonl"
        target.write_text("".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n"
                                  for row in candidates))
        result.update(structurally_valid=valid, executable=executable, feasible=feasible,
                      evaluator_calls=valid, workload=workload.to_dict(), budget=budget.to_dict())
        if best is None:
            raise RuntimeError(f"No feasible learned sample in {len(proposals)} proposals "
                               f"({valid} valid, {executable} executable); no fallback used")
        result["best_evaluation"] = best[1].to_dict()
        result["artifacts"] = save_architecture_artifacts(best[0], run_dir / "smoke_best", "architecture")
        result["stages"].append(stage)
        result["status"] = "passed"
        result["interpretation"] = (
            "This verifies a functioning learning and sampling pipeline. It does not establish "
            "topology novelty, superiority over search, a new computational principle, or manufacturability."
        )
    except Exception as exc:
        result.update(status="failed", failed_stage=stage, error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        result["elapsed_seconds"] = time.monotonic() - started
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        result["process_peak_rss_gib"] = rss / (1024 ** 3 if sys.platform == "darwin" else 1024 ** 2)
        result["memory_measurement_scope"] = "Peak process RSS; not accelerator allocation or training-only memory"
        _json(run_dir / "smoke_summary.json", result)
    return result


def _generate(args: argparse.Namespace) -> dict:
    from monolith.data import load_records
    from monolith.evaluator import evaluate
    from monolith.learning import sample_candidates
    from monolith.reporting import save_architecture_artifacts
    from monolith.graph import GraphIndex, validate_graph
    run_dir = Path(args.run_dir)
    checkpoint = Path(args.checkpoint) if args.checkpoint else run_dir / "checkpoints" / "latest.pt"
    workload, budget = _workload(args), _budget(args)
    proposals = sample_candidates(checkpoint, workload, budget, args.count,
                                 device=args.device, seed=args.seed, objective=args.objective)
    destination = run_dir / "generated"
    destination.mkdir(parents=True, exist_ok=True)
    records = []
    unique = GraphIndex()
    configurations = GraphIndex(attributed=True)
    train_topologies, train_configurations = GraphIndex(), GraphIndex(attributed=True)
    training_path = run_dir / "data" / "dataset.jsonl"
    training = load_records(training_path, split="train") if training_path.exists() else []
    if training:
        from monolith.search import verify_training_reference
        verify_training_reference(checkpoint, training)
    from monolith.graph import Architecture
    for record in training:
        reference = Architecture.from_dict(record["architecture"])
        train_topologies.add(reference)
        train_configurations.add(reference)
    new_topologies, new_configurations = GraphIndex(), GraphIndex(attributed=True)
    feasible = valid = 0
    for i, proposal in enumerate(proposals):
        graph = proposal["architecture"]
        errors = validate_graph(graph, max_nodes=budget.max_nodes)
        evaluation = None
        if not errors:
            valid += 1
            evaluation = evaluate(graph, workload, budget)
            feasible += int(evaluation.feasible)
            unique.add(graph)
            configurations.add(graph)
            if training and not train_topologies.contains(graph):
                new_topologies.add(graph)
            if training and not train_configurations.contains(graph):
                new_configurations.add(graph)
        _json(destination / f"architecture_{i:04d}.json", graph.to_dict())
        records.append({"architecture": graph.to_dict(), "prediction": proposal["prediction"],
                        "structural_errors": errors,
                        "novelty": {"new_topology_relative_to_training":
                                    not train_topologies.contains(graph) if training and not errors else None,
                                    "new_configuration_relative_to_training":
                                    not train_configurations.contains(graph) if training and not errors else None},
                        "evaluation": evaluation.to_dict() if evaluation else None})
    (destination / "candidates.jsonl").write_text("".join(
        json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in records))
    ranked = [(i, row) for i, row in enumerate(records)
              if row["evaluation"] and row["evaluation"]["feasible"]]
    ranked.sort(key=lambda item: item[1]["evaluation"][args.objective])
    for i, _ in ranked[:5]:
        save_architecture_artifacts(proposals[i]["architecture"], destination, f"top_{i:04d}")
    summary = {"raw_proposals": len(proposals), "valid": valid, "invalid": len(proposals) - valid,
               "feasible": feasible, "evaluator_calls": valid,
               "unique_topologies": len(unique),
               "unique_configurations": len(configurations),
               "duplicate_configurations": valid - len(configurations),
               "training_reference_records": len(training),
               "new_topologies_relative_to_training": len(new_topologies) if training else None,
               "new_configurations_relative_to_training": len(new_configurations) if training else None,
               "objective": args.objective, "workload": workload.to_dict(),
               "best": ranked[0][1]["evaluation"] if ranked else None,
               "note": "All proposals are learned samples; final ranking uses the evaluator.",
               "interpretation": "Configuration novelty and typed topology novelty are separate. No baseline improvement is established by this command; no result establishes a new computational principle or a manufacturable chip."}
    _json(destination / "summary.json", summary)
    return summary


def _common(parser: argparse.ArgumentParser, *, smoke: bool = False) -> None:
    parser.add_argument("--run-dir", type=Path, default=Path("runs/monolith-v0/smoke" if smoke else "runs/monolith-v0"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    parser.add_argument("--max-nodes", type=int, default=24)


def _conditions(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--workload", choices=("matmul", "elementwise", "reduction"), default="matmul")
    parser.add_argument("--m", type=int, default=64)
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--k", type=int, default=64)
    parser.add_argument("--size", type=int, default=4096)
    parser.add_argument("--precision", type=int, choices=(8, 16, 32), default=32)
    parser.add_argument("--max-area", type=float, default=10000.)
    parser.add_argument("--offchip-bandwidth", type=float, default=32.)
    parser.add_argument("--objective", choices=("latency", "energy"), default="latency")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Monolith: local generative dataflow architecture research")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser("doctor", help="Report runtime and test requested device")
    _common(doctor)
    smoke = commands.add_parser("smoke-test", help="Run the real end-to-end acceptance experiment")
    _common(smoke, smoke=True)
    _conditions(smoke)
    smoke.add_argument("--count", type=int, default=64)
    smoke.add_argument("--epochs", type=int, default=4)
    smoke.add_argument("--batch-size", type=int, default=32)
    smoke.add_argument("--sample-limit", type=int, default=256)
    data = commands.add_parser("generate-data", help="Generate and evaluate a topology-split local dataset")
    _common(data)
    _conditions(data)
    data.add_argument("--count", type=int, default=10000)
    data.add_argument("--holdout-family", choices=("vector_parallel", "matrix_oriented", "systolic", "reduction", "heterogeneous"))
    data.add_argument("--single-workload", action="store_true", help="Use the specified dimensions instead of the training workload mixture")
    train = commands.add_parser("train", help="Train the graph VAE from scratch or resume its checkpoint")
    _common(train)
    train.add_argument("--epochs", type=int, default=20)
    train.add_argument("--batch-size", type=int, default=32)
    train.add_argument("--hidden", type=int, default=128)
    train.add_argument("--latent", type=int, default=64)
    train.add_argument("--resume", action="store_true")
    for name in ("generate", "discover", "benchmark"):
        sub = commands.add_parser(name)
        _common(sub)
        _conditions(sub)
        sub.add_argument("--checkpoint", type=Path)
        if name == "generate":
            sub.add_argument("--count", type=int, default=50)
        else:
            sub.add_argument("--budget", type=int, default=200, help="Online evaluator calls per method per workload")
        if name == "benchmark":
            sub.add_argument("--single-workload", action="store_true", help="Benchmark only the specified unseen workload dimensions; default is three reserved workloads")
    augment = commands.add_parser("augment-data", help="Append evaluated discovery records to training, preserving heldout topologies")
    _common(augment)
    augment.add_argument("--candidates", type=Path, required=True)
    validation = commands.add_parser("validate-v0", help="Run the resumable v0.1 five-seed research protocol")
    validation.add_argument("--run-dir", type=Path, default=Path("runs/monolith-v0.1"))
    validation.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 37, 41, 53])
    validation.add_argument("--epochs", type=int, default=20)
    validation.add_argument("--count", type=int, default=10000)
    validation.add_argument("--budget", type=int, default=200)
    validation.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    validation.add_argument("--dataset-mode", choices=("regenerated", "fixed"), default="regenerated")
    validation.add_argument("--family", choices=("systolic", "matrix_oriented", "vector_parallel", "reduction", "heterogeneous", "none"), default="systolic")
    validation.add_argument("--extended", action=argparse.BooleanOptionalAction, default=True)
    validation.add_argument("--total-cost", action=argparse.BooleanOptionalAction, default=True)
    validation.add_argument("--diagnostics", action=argparse.BooleanOptionalAction, default=True)
    validation.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    for name in ("inspect-best", "research-report"):
        research = commands.add_parser(name, help="Inspect saved discoveries" if name == "inspect-best" else "Rebuild the local research report from saved evidence")
        research.add_argument("--run-dir", type=Path, default=Path("runs/monolith-v0.1"))
    for name in ("real1-run", "real1-fetch", "real1-extract", "real1-train", "real1-evaluate"):
        real = commands.add_parser(name, help="Authentic RTL, graph learning and independent EDA workflow")
        real.add_argument("--run-dir", type=Path, default=Path("runs/monolith-real-1"))
        real.add_argument("--epochs", type=int, default=20)
        real.add_argument("--seed", type=int, default=11)
        real.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
        real.add_argument("--max-cells", type=int, default=32)
        real.add_argument("--views-per-module", type=int, default=16)
        real.add_argument("--candidate-budget", type=int, default=24, help="Raw proposals per method per selected target")
        real.add_argument("--targets", nargs="+")
        real.add_argument("--designs", nargs="+")
        real.add_argument("--source-dir", type=Path, help="Reuse a verified authentic source manifest directory")
        real.add_argument("--liberty", type=Path, help="Explicit shared technology library for mapped synthesis estimates")
        real.add_argument("--simulation", action=argparse.BooleanOptionalAction, default=True)
        real.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    real_report = commands.add_parser("real1-report", help="Rebuild Real-1 report without training or EDA calls")
    real_report.add_argument("--run-dir", type=Path, default=Path("runs/monolith-real-1"))
    from monolith.architecture_pipeline import add_architecture_commands
    add_architecture_commands(commands)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    os.environ.setdefault("MPLCONFIGDIR", str(Path(args.run_dir).resolve() / ".mplconfig"))
    try:
        if sys.version_info < (3, 11):
            raise RuntimeError("Monolith requires Python 3.11 or newer")
        if args.command in {"real-architectures", "train-architecture", "discover-architecture", "verify-architecture", "benchmark-architecture", "validate-architecture", "architecture-report", "architecture-backend-smoke", "inspect-architecture", "architecture-sensitivity", "architecture-costs"}:
            from monolith.architecture_pipeline import run_architecture_command
            result = run_architecture_command(args)
        elif args.command == "doctor":
            from monolith.learning import resolve_device
            import torch
            device = resolve_device(args.device)
            check = torch.ones(4, device=device).square().sum().item()
            result = _runtime() | {"selected_device": str(device), "tensor_check": check,
                                   "status": "ok", "default_batch_size": 32}
        elif args.command == "smoke-test":
            result = smoke_test(args)
        elif args.command == "generate-data":
            from monolith.data import generate_dataset
            result = generate_dataset(args.count, args.seed, args.run_dir,
                max_nodes=args.max_nodes, holdout_family=args.holdout_family,
                resource_budget=_budget(args),
                workloads=[_workload(args)] if args.single_workload else None)
        elif args.command == "train":
            from monolith.learning import train_model
            result = train_model(args.run_dir, epochs=args.epochs, device=args.device,
                seed=args.seed, batch_size=args.batch_size, resume=args.resume,
                max_nodes=args.max_nodes, hidden=args.hidden, latent=args.latent)
        elif args.command == "generate":
            result = _generate(args)
        elif args.command == "discover":
            from monolith.search import run_search
            from monolith.data import load_records
            path = Path(args.run_dir) / "data" / "dataset.jsonl"
            result = run_search("monolith", _workload(args), _budget(args), args.budget,
                args.run_dir, seed=args.seed, objective=args.objective,
                checkpoint=args.checkpoint or Path(args.run_dir) / "checkpoints" / "latest.pt",
                device=args.device, training_records=load_records(path, split="train"))
        elif args.command == "benchmark":
            from monolith.search import run_benchmark
            result = run_benchmark(args.run_dir, budget=args.budget, seed=args.seed,
                device=args.device, objective=args.objective, resource_budget=_budget(args),
                checkpoint=args.checkpoint,
                workloads=[_workload(args)] if args.single_workload else None)
        elif args.command == "augment-data":
            from monolith.data import append_training_records
            candidates = [json.loads(line) for line in args.candidates.read_text().splitlines() if line.strip()]
            result = append_training_records(args.run_dir, candidates, seed=args.seed)
        elif args.command == "validate-v0":
            from monolith.research import validate_v0
            result = validate_v0(args.run_dir, seeds=args.seeds, epochs=args.epochs,
                count=args.count, budget=args.budget, device=args.device,
                dataset_mode=args.dataset_mode, extended=args.extended,
                family=None if args.family == "none" else args.family,
                total_cost=args.total_cost, diagnostics=args.diagnostics, resume=args.resume)
        elif args.command == "inspect-best":
            from monolith.inspection import inspect_best
            result = inspect_best(args.run_dir, resume=True)
        elif args.command == "real1-report":
            from monolith.real_report import build_real_report
            result = build_real_report(args.run_dir)
        elif args.command.startswith("real1-"):
            from monolith.real_pipeline import run_real1
            stop = {"real1-fetch": "sources", "real1-extract": "extract", "real1-train": "train", "real1-evaluate": "candidates", "real1-run": "report"}[args.command]
            result = run_real1(args.run_dir, epochs=args.epochs, seed=args.seed, device=args.device,
                max_cells=args.max_cells, max_views_per_module=args.views_per_module,
                candidate_budget=args.candidate_budget, targets=args.targets, design_ids=args.designs,
                source_dir=args.source_dir, liberty=args.liberty, stop_after=stop,
                simulation=args.simulation, resume=args.resume)
        else:
            from monolith.research_report import build_research_report
            result = build_research_report(args.run_dir)
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False, default=str))
        return 0
    except (ValueError, RuntimeError, FileNotFoundError, ImportError) as exc:
        print(f"monolith {args.command}: {type(exc).__name__}: {exc}", file=sys.stderr)
        if args.command == "smoke-test":
            print(f"Failure details: {Path(args.run_dir) / 'smoke_summary.json'}", file=sys.stderr)
        return 1
