"""Resumable v0.3 orchestration; authentic training and generated evidence stay separate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .architecture_evaluation import _write


def _read(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else default


def refresh_architecture_index(run_dir, *, campaign_name="default", **updates):
    root = Path(run_dir).resolve()
    from .cli import _runtime
    result = _read(root / "architecture_index.json", {})
    result.update(protocol="monolith-v0.3", run_dir=str(root), environment=_runtime(),
                  campaign_name=campaign_name)
    for field, relative in {
        "sources": "sources/preparation.json", "extraction": "corpus/summary.json",
        "training": "architecture-training/summary.json", "backend_validation": "backend-validation.json",
        "benchmark": f"architecture-benchmarks/{campaign_name}/summary.json",
        "baselines": "architecture-baselines/summary.json",
        "sensitivity": f"architecture-sensitivity/{campaign_name}/summary.json",
        "tool_cost_audit": "audit/tool-costs.json",
    }.items():
        value = _read(root / relative)
        if value is not None:
            result[field] = value
        else:
            result.pop(field, None)
    result.update(updates)
    inspection = _read(root / f"architecture-inspection/{campaign_name}/summary.json")
    if inspection is not None:
        result.setdefault("diagnostics", {})["inspection"] = inspection
    else:
        result.setdefault("diagnostics", {}).pop("inspection", None)
    result["campaign_evidence_status"] = "complete" if result.get("benchmark", {}).get("status") == "complete" else "missing_or_in_progress"
    _write(root / "architecture_index.json", result)
    return result


def prepare_architectures(run_dir, *, allow_download=True, resume=True):
    from .architecture_sources import prepare_architecture_sources
    from .architecture_extraction import extract_architecture_corpus
    prepared = prepare_architecture_sources(run_dir, allow_download=allow_download, resume=resume)
    corpus = extract_architecture_corpus(prepared["preparation_path"], run_dir)
    refresh_architecture_index(run_dir, status="sources_prepared")
    return corpus


def architecture_backend_smoke(run_dir, *, resume=True, timeout=180):
    """Real compiler/verification/mapping/timing gate before scientific training.

    This fixture is not an authentic architecture or a training observation.
    Its cache is bound to backend implementation, RTL, tools and technology.
    """
    from .architecture_graph import build_architecture, matmul_workload
    from .architecture_search import architecture_constraints
    from .architecture_evaluation import evaluate_architecture
    root = Path(run_dir).resolve()
    limits = architecture_constraints(2)
    graph = build_architecture(matmul_workload(2), {
        "chunk_sizes": [[2] for _ in range(4)],
        "unit_counts": {"mul": 0, "mac": 2, "add": 0},
        "bank_counts": {"A": 2, "B": 2, "C": 2, "temp": 2},
    }, constraints=limits)
    evaluation = evaluate_architecture(graph, root / "backend-validation-cache", seed=11,
        samples=8, timeout=timeout, constraints=limits, resume=resume)
    passed = (evaluation["status"] == "complete" and evaluation.get("functional_passed") is True
              and evaluation.get("mapped_resource_budget_passed") is True
              and evaluation.get("metrics", {}).get("timing_usable") is True)
    result = {"status": "pass" if passed else "fail", "evaluation": evaluation,
              "training_eligible": False, "scope": "Backend smoke fixture; not a discovery or training sample."}
    _write(root / "backend-validation.json", result)
    refresh_architecture_index(root)
    if not passed:
        raise RuntimeError("Architecture backend preflight failed; inspect backend-validation.json")
    return result


def train_architectures(run_dir, *, epochs=20, seed=11, device="auto", hidden=96,
                        batch_size=4, resume=True, timeout=180, corpus=None):
    from .architecture_learning import train_architecture_model
    root = Path(run_dir).resolve()
    architecture_backend_smoke(root, resume=resume, timeout=timeout)
    dataset = Path(corpus) if corpus else root / "corpus/architectures.jsonl"
    if not dataset.is_file():
        dataset = Path(prepare_architectures(root, resume=resume)["records_path"])
    result = train_architecture_model(dataset, root, epochs=epochs, seed=seed, device=device,
        hidden=hidden, batch_size=batch_size, resume=resume)
    refresh_architecture_index(root, status="trained")
    return result


def evaluate_architecture_baselines(run_dir, *, matrix_sizes=(2, 4, 8), seed=11,
                                    samples=8, timeout=180, resume=True, constraints=None):
    from .architecture_human_baselines import compile_human_baseline
    from .architecture_evaluation import evaluate_compiled_architecture
    from .architecture_search import architecture_constraints
    root = Path(run_dir).resolve()
    directory = root / "architecture-baselines"
    source_dir = root / "sources/audit-bgordeev"
    if not source_dir.is_dir():
        raise FileNotFoundError("Pinned external reference source missing; run real-architectures --prepare first")
    entries = []
    for size in matrix_sizes:
        for variant in ("sequential", "systolic"):
            artifact = compile_human_baseline(source_dir, size, directory / f"N{size}" / variant, architecture=variant)
            limits = architecture_constraints(size, constraints)
            evaluation = evaluate_compiled_architecture(artifact, size, root / "architecture-evaluations",
                seed=seed, samples=samples, timeout=timeout, resume=resume, constraints=limits)
            entry = {"matrix_size": size, "method": variant, "constraints": limits,
                     "artifact": artifact, "evaluation": evaluation, "training_eligible": False}
            entries.append(entry)
            _write(directory / "progress.json", {"completed": len(entries), "entries": entries})
    result = {"status": "complete", "entries": entries,
              "scope": "Published original RTL plus fully costed protocol adapter; external reference, excluded from training.",
              "cost": {key: sum(row["evaluation"]["cost"][key] for row in entries) for key in entries[0]["evaluation"]["cost"]}}
    _write(directory / "summary.json", result)
    refresh_architecture_index(root)
    return result


def add_architecture_commands(commands):
    descriptions = {
        "real-architectures": "Prepare and audit authentic source hierarchy observations",
        "train-architecture": "Backend preflight then authentic hierarchical graph training",
        "discover-architecture": "Budgeted generated architecture search with independent RTL/EDA",
        "verify-architecture": "Compile and independently verify/evaluate an executable attributed graph",
        "benchmark-architecture": "Run paired search controls and external source baselines",
        "validate-architecture": "Integrated resumable v0.3 validation workflow",
        "architecture-report": "Build the standalone v0.3 report from saved evidence",
        "architecture-backend-smoke": "Native backend gate without architecture-model training",
        "inspect-architecture": "Inspect saved active computations and source/conventional differences",
        "architecture-sensitivity": "Evaluate frozen winners under shared timing-load variations",
        "architecture-costs": "Audit actual saved tool jobs without replaying tools",
    }
    for name, description in descriptions.items():
        parser = commands.add_parser(name, help=description)
        parser.add_argument("--run-dir", type=Path, default=Path("runs/monolith-v0.3"))
        parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
        parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
        parser.add_argument("--seed", type=int, default=11)
        parser.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 37])
        parser.add_argument("--epochs", type=int, default=20)
        parser.add_argument("--hidden", type=int, default=96)
        parser.add_argument("--batch-size", type=int, default=4)
        parser.add_argument("--corpus", type=Path)
        parser.add_argument("--checkpoint", type=Path)
        parser.add_argument("--prepare", action="store_true")
        parser.add_argument("--allow-download", action=argparse.BooleanOptionalAction, default=True)
        parser.add_argument("--workload", choices=("matmul",), default="matmul")
        parser.add_argument("--matrix-size", choices=(2, 4, 8), type=int, default=4)
        parser.add_argument("--matrix-sizes", choices=(2, 4, 8), type=int, nargs="+", default=[2, 4, 8])
        parser.add_argument("--budget", type=int, default=100, help="Raw proposals per method/seed/size; no hidden retries")
        parser.add_argument("--synthesis-budget", type=int, help="Maximum requests that may synthesize; defaults to proposal budget")
        parser.add_argument("--samples", type=int, default=8, help="Random verification transactions in addition to fixed adversarial tests")
        parser.add_argument("--timeout", type=float, default=180)
        parser.add_argument("--method", choices=("random", "evolutionary", "empirical", "untrained", "trained"), default="trained")
        parser.add_argument("--methods", nargs="+", choices=("random", "evolutionary", "empirical", "untrained", "trained"), default=["random", "evolutionary", "empirical", "untrained", "trained"])
        parser.add_argument("--objective", choices=("execution_ns", "area", "cycles"), default="execution_ns")
        parser.add_argument("--campaign", default="default")
        parser.add_argument("--baselines", action=argparse.BooleanOptionalAction, default=True)
        parser.add_argument("--input", type=Path)
        for constraint in ("max-compute-units", "max-register-bits", "max-banks", "max-cycles"):
            parser.add_argument("--" + constraint, type=int)


def run_architecture_command(args):
    from .architecture_search import run_architecture_search, run_architecture_benchmark
    root = args.run_dir
    constraints = {key: getattr(args, key) for key in (
        "max_compute_units", "max_register_bits", "max_banks", "max_cycles") if getattr(args, key) is not None}
    common = dict(seed=args.seed, samples=args.samples, timeout=args.timeout, resume=args.resume)
    if args.command == "real-architectures":
        return prepare_architectures(root, allow_download=args.allow_download, resume=args.resume)
    if args.command == "architecture-backend-smoke":
        return architecture_backend_smoke(root, resume=args.resume, timeout=args.timeout)
    if args.command == "architecture-costs":
        from .architecture_costs import audit_architecture_costs
        result = audit_architecture_costs(root)
        refresh_architecture_index(root, campaign_name=args.campaign)
        return result
    if args.command == "inspect-architecture":
        from .architecture_inspection import inspect_architecture_discoveries
        result = inspect_architecture_discoveries(root, campaign_name=args.campaign)
        refresh_architecture_index(root, campaign_name=args.campaign)
        return result
    if args.command == "architecture-sensitivity":
        from .architecture_sensitivity import run_architecture_sensitivity
        result = run_architecture_sensitivity(root, campaign_name=args.campaign,
            resume=args.resume, timeout=args.timeout)
        refresh_architecture_index(root, campaign_name=args.campaign)
        return result
    if args.command == "verify-architecture":
        from .architecture_evaluation import evaluate_architecture
        if not args.input:
            raise ValueError("verify-architecture requires --input graph.json")
        return evaluate_architecture(args.input, root / "architecture-evaluations", constraints=constraints, **common)
    if args.command in ("train-architecture", "validate-architecture"):
        if args.command == "validate-architecture":
            prepare_architectures(root, allow_download=args.allow_download, resume=args.resume)
        training = train_architectures(root, epochs=args.epochs, seed=args.seed, device=args.device,
            hidden=args.hidden, batch_size=args.batch_size, resume=args.resume, timeout=args.timeout, corpus=args.corpus)
        if args.command == "train-architecture":
            return training
    search = dict(proposal_budget=args.budget, synthesis_budget=args.synthesis_budget,
        constraints=constraints, checkpoint=args.checkpoint, resume=args.resume, samples=args.samples,
        timeout=args.timeout, objective=args.objective, device=args.device, campaign_name=args.campaign)
    if args.command == "discover-architecture":
        result = run_architecture_search(root, method=args.method, matrix_size=args.matrix_size, seed=args.seed, **search)
        refresh_architecture_index(root, status="search_complete", campaign_name=args.campaign)
        return result
    if args.command in ("benchmark-architecture", "validate-architecture"):
        if args.baselines:
            evaluate_architecture_baselines(root, matrix_sizes=args.matrix_sizes, constraints=constraints, **common)
        result = run_architecture_benchmark(root, matrix_sizes=args.matrix_sizes, seeds=args.seeds, methods=args.methods, **search)
        refresh_architecture_index(root, status="benchmark_complete", campaign_name=args.campaign)
    else:
        result = None
    from .architecture_costs import audit_architecture_costs
    from .architecture_report import build_architecture_report
    audit_architecture_costs(root)
    refresh_architecture_index(root, campaign_name=args.campaign)
    report = build_architecture_report(root)
    return {"benchmark": result, "report": report} if result else report
