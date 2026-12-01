"""Inspect saved v0.3 discoveries without generating or evaluating hardware.

Performance eligibility, static-source similarity and active computational
organization are separate evidence. Missing evidence stays unknown.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import copy
import hashlib
import json
import math
from pathlib import Path

import networkx as nx

from .architecture_graph import (algorithmic_fingerprint, algorithmic_signature,
    architecture_fingerprint, architectures_isomorphic, require_valid_architecture,
    _canonical_graph)


INSPECTION_VERSION = "monolith-architecture-inspection-v1"
CONVENTIONAL = {"random", "evolutionary", "empirical"}
SEARCH_METHODS = ("random", "evolutionary", "untrained", "empirical", "trained")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _read(path):
    return json.loads(Path(path).read_text())


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def _resolve(path, root):
    value = Path(path)
    return value if value.is_absolute() else root / value


def _performance(record):
    evaluation = record.get("evaluation") or {}
    metrics, timing = evaluation.get("metrics") or {}, evaluation.get("timing") or {}
    reasons = []
    if evaluation.get("status") != "complete":
        reasons.append("evaluation is not complete")
    for name in ("functional_passed", "synthesized", "mapped_resource_budget_passed"):
        if evaluation.get(name) is not True:
            reasons.append(name + " is not independently recorded as passed")
    if timing.get("measurement_status") != "measured":
        reasons.append("sequential timing is not closed")
    cycles, period, execution = (metrics.get(key) for key in ("latency_cycles", "operating_period_ns", "estimated_execution_time_ns"))
    if not (isinstance(cycles, int) and not isinstance(cycles, bool) and cycles > 0 and
            _finite(period) and period > 0 and _finite(execution) and
            math.isclose(execution, cycles*period, rel_tol=1e-8, abs_tol=1e-8)):
        reasons.append("observed cycles, operating period and execution time are missing or inconsistent")
    return {"eligible": not reasons, "exclusions": reasons,
            "execution_ns": execution if not reasons else None,
            "latency_cycles": cycles, "operating_period_ns": period,
            "mapped_cell_area_library_units": metrics.get("cell_area_library_units"),
            "scope": "Finite functional verification and technology-mapped, pre-layout timing estimates; not silicon measurement."}


def _structural_eligibility(record, validation):
    """Keep functional/mapping evidence separate from electrical closure."""
    evaluation = record.get("evaluation") or {}
    reasons = []
    if evaluation.get("status") != "complete":
        reasons.append("evaluation is not complete")
    for name in ("functional_passed", "synthesized", "mapped_resource_budget_passed"):
        if evaluation.get(name) is not True:
            reasons.append(name + " is not independently recorded as passed")
    cycles = (evaluation.get("metrics") or {}).get("latency_cycles")
    if cycles is not None and (not isinstance(cycles, int) or isinstance(cycles, bool) or cycles < validation["cycles"]):
        reasons.append("observed transaction cycles contradict the validated computation schedule")
    return {"eligible": not reasons, "exclusions": reasons,
            "scope": "Valid symbolic program plus saved functional verification, mapping and resource-budget pass; timing closure is assessed separately."}


def _load_candidates(root, campaign):
    directories = [root / "architecture-benchmarks" / campaign, root / "architecture-search" / campaign]
    records, errors, inputs, configurations = [], [], {}, []
    for directory in directories:
        if not directory.exists():
            continue
        for config_path in sorted(directory.rglob("campaign.json")):
            config = _read(config_path)
            if not config.get("method") or not config.get("workload"):
                continue
            configurations.append(config)
            inputs[str(config_path)] = _sha(config_path)
            proposals = sorted((config_path.parent / "proposals").glob("*.json"))
            for path in proposals:
                inputs[str(path)] = _sha(path)
                try:
                    record = _read(path)
                    if record.get("phase") != "completed" or not record.get("architecture"):
                        continue
                    graph = record["architecture"]
                    if record.get("body_digest"):
                        body = {key: graph[key] for key in ("schema_version", "mode", "workload", "nodes", "edges", "hierarchy", "program")}
                        if _digest(body) != record["body_digest"]:
                            raise ValueError("Saved candidate body checksum differs from its proposal journal")
                    validation = require_valid_architecture(graph)
                    performance = _performance(record)
                    if performance["eligible"] and performance["latency_cycles"] < validation["cycles"]:
                        performance.update(eligible=False, execution_ns=None)
                        performance["exclusions"].append("observed transaction finishes before the explicit computation schedule")
                    record = {**record, "method": record.get("method", config["method"]), "inspection_record_path": str(path),
                              "inspection_config": config, "inspection_validation": validation,
                              "inspection_performance": performance,
                              "inspection_structural_eligibility": _structural_eligibility(record, validation)}
                    records.append(record)
                except (ValueError, KeyError, TypeError) as exc:
                    errors.append({"path": str(path), "error": str(exc)})
    return records, configurations, inputs, errors


def _load_sources(root):
    summary_path = root / "corpus/summary.json"
    result = {"records": [], "external": [], "inputs": {}, "errors": [], "complete": False}
    if not summary_path.is_file():
        result["errors"].append("No saved authentic corpus summary")
        return result
    summary = _read(summary_path)
    result["inputs"][str(summary_path)] = _sha(summary_path)
    path = _resolve(summary["records_path"], root)
    if not path.is_file() or _sha(path) != summary.get("records_sha256"):
        result["errors"].append("Authentic corpus records are missing or have a changed checksum")
        return result
    result["inputs"][str(path)] = _sha(path)
    expected = set(summary.get("independent_training_families", []))
    for record in [json.loads(line) for line in path.read_text().splitlines() if line.strip()]:
        if record.get("split") != "train":
            continue
        provenance = record.get("provenance", {})
        if (provenance.get("family") not in expected or record.get("mode") != "observed" or
            record.get("training_eligible") is not True or provenance.get("authentic_source") is not True or
            provenance.get("augmentation") is not False):
            result["errors"].append("A claimed training observation lacks admitted authentic-source lineage")
            continue
        try:
            require_valid_architecture(record)
            for key in ("source_manifest", "source_preparation"):
                reference = Path(provenance[key + "_path"])
                if _sha(reference) != provenance[key + "_sha256"]:
                    raise ValueError("Source manifest/preparation checksum changed")
                result["inputs"][str(reference)] = _sha(reference)
            hierarchy = Path(provenance["hierarchical_json"])
            if _sha(hierarchy) != provenance["hierarchical_json_sha256"]:
                raise ValueError("Elaborated source hierarchy checksum changed")
            result["inputs"][str(hierarchy)] = _sha(hierarchy)
            result["records"].append(record)
        except (ValueError, KeyError, OSError) as exc:
            result["errors"].append(str(exc))
    for row in summary.get("external_reference_graphs", []):
        path = _resolve(row["path"], root)
        try:
            if _sha(path) != row["sha256"]:
                raise ValueError("External observed graph checksum changed")
            graph = _read(path)
            require_valid_architecture(graph)
            result["external"].append({"metadata": row, "graph": graph})
            result["inputs"][str(path)] = _sha(path)
        except (ValueError, KeyError, OSError) as exc:
            result["errors"].append(str(exc))
    families = {record["provenance"]["family"] for record in result["records"]}
    all_classified = all("unclassified_observed_structure" not in algorithmic_signature(record)["computation_strategies"]
                         for record in result["records"])
    result["complete"] = bool(result["records"] and not result["errors"] and families == expected and all_classified)
    result["independent_training_families"] = sorted(families)
    result["scope"] = "Correlated authentic training observations; source dynamic activity and matrix execution schedules remain unknown."
    return result


def _identity(record):
    config = record.get("inspection_config", {})
    body_digest = record.get("body_digest") or _digest({key: record["architecture"][key]
        for key in ("schema_version", "mode", "workload", "nodes", "edges", "hierarchy", "program")})
    return {"method": record.get("method", config.get("method")), "matrix_size": record["architecture"]["workload"]["size"],
            "search_seed": config.get("seed"), "proposal_seed": record.get("seed"),
            "proposal_index": record.get("proposal_index"), "record_path": record.get("inspection_record_path"),
            "body_digest": body_digest, "performance": record["inspection_performance"],
            "timing_measurement_status": (record.get("evaluation", {}).get("timing") or {}).get("measurement_status")}


def _activity_projection(graph, report):
    retained = {name for name, flags in report["activity"].items() if flags["contributing"]}
    hierarchy = {group["id"]: group for group in graph.get("hierarchy", [])}
    ancestors = set()
    for node in graph["nodes"]:
        if node["id"] in retained:
            parent = node.get("parent")
            while parent is not None:
                ancestors.add(parent)
                parent = hierarchy[parent].get("parent")
    edges = set(map(tuple, report["contributing_edges"]))
    return {"schema_version": "monolith-active-architecture-analysis-v1", "mode": "analysis_only",
            "source_schema_version": graph["schema_version"], "workload": copy.deepcopy(graph["workload"]),
            "nodes": [copy.deepcopy(node) for node in graph["nodes"] if node["id"] in retained],
            "edges": [copy.deepcopy(edge) for edge in graph["edges"] if (edge["src"], edge["dst"], edge["port"]) in edges],
            "hierarchy": [copy.deepcopy(group) for name, group in hierarchy.items() if name in ancestors],
            "program_operations": [{"original_index": index, **copy.deepcopy(graph["program"][index])}
                                   for index in report["contributing_operations"]],
            "omitted_physical_nodes": sorted(set(report["activity"])-retained),
            "scope": "Activity projection for inspection, not an independently executable or repaired architecture. Compile the unchanged full graph."}


def _descriptors(graph, *, report=None):
    if report is not None:
        graph = _activity_projection(graph, report)
    kinds = {node["id"]: node["kind"] for node in graph["nodes"]}
    degrees = Counter()
    for edge in graph.get("edges", []):
        degrees[edge["src"]] += 1
        degrees[edge["dst"]] += 1
    return {"component_kinds": Counter(kinds.values()),
            "typed_transfers": Counter((kinds[edge["src"]], edge["port"], kinds[edge["dst"]]) for edge in graph.get("edges", [])),
            "hierarchy_kinds": Counter(group.get("kind", "group") for group in graph.get("hierarchy", [])),
            "degree_histogram": Counter(degrees.get(name, 0) for name in kinds)}


def structural_distance_surrogate(left, right, *, left_report=None, right_report=None):
    """Weighted distribution distance; deliberately not graph-edit distance."""
    a, b = _descriptors(left, report=left_report), _descriptors(right, report=right_report)
    weights = {"component_kinds": .35, "typed_transfers": .35, "hierarchy_kinds": .15, "degree_histogram": .15}
    components = {}
    for key in weights:
        left_total, right_total = sum(a[key].values()), sum(b[key].values())
        if not left_total and not right_total:
            components[key] = 0.
        elif not left_total or not right_total:
            components[key] = 1.
        else:
            components[key] = .5*sum(abs(a[key].get(item, 0)/left_total-b[key].get(item, 0)/right_total)
                                     for item in set(a[key]) | set(b[key]))
    return {"distance": sum(weights[key]*value for key, value in components.items()), "components": components,
            "weights": weights, "metric": "weighted normalized histogram total-variation surrogate",
            "scope": "Not exact graph-edit distance, functional distance or a novelty proof. Static source abstractions and generated physical graphs have different granularity."}


def _operation_dependencies(graph):
    producers, dependencies, by_cycle = {}, {}, defaultdict(list)
    for index, operation in enumerate(graph["program"]):
        by_cycle[operation["cycle"]].append((index, operation))
    for cycle in sorted(by_cycle):
        updates = {}
        for index, operation in by_cycle[cycle]:
            dependencies[index] = {port: producers.get((reference["bank"], reference["addr"]))
                                  for port in ("a", "b", "c")
                                  if "bank" in (reference := operation.get(port, {}))}
            updates[operation["dst"]["bank"], operation["dst"]["addr"]] = index
        producers.update(updates)
    return dependencies, producers


def _program_facts(graph, report, performance):
    banks = {node["id"]: node for node in graph["nodes"] if node["kind"] == "bank"}
    units = {node["id"]: node for node in graph["nodes"] if node["kind"] != "bank"}
    reads, writes = defaultdict(lambda: defaultdict(set)), defaultdict(Counter)
    requested_reads, unit_cycles, edge_uses = Counter(), defaultdict(set), Counter()
    for operation in graph["program"]:
        cycle = operation["cycle"]
        unit_cycles[operation["unit"]].add(cycle)
        for port in ("a", "b", "c"):
            reference = operation.get(port, {})
            if "bank" in reference:
                reads[reference["bank"]][cycle].add(reference["addr"])
                requested_reads[reference["bank"]] += 1
                edge_uses[reference["bank"], operation["unit"], port] += 1
        writes[operation["dst"]["bank"]][cycle] += 1
        edge_uses[operation["unit"], operation["dst"]["bank"], "write"] += 1
    cycles = report["cycles"]
    memory = []
    for name, bank in banks.items():
        read_services = sum(len(addresses) for addresses in reads[name].values())
        write_services = sum(writes[name].values())
        memory.append({"bank": name, "role": bank["role"], "tensor": bank.get("tensor"), "width": bank["width"],
                       "depth": bank["depth"], "storage_bits": bank["width"]*bank["depth"],
                       "declared_read_ports": bank["read_ports"], "declared_write_ports": bank["write_ports"],
                       "operand_read_requests": requested_reads[name], "distinct_address_read_services": read_services,
                       "broadcast_read_services_saved": requested_reads[name]-read_services,
                       "read_payload_bits": read_services*bank["width"], "write_payload_bits": write_services*bank["width"],
                       "peak_reads_per_cycle": max(map(len, reads[name].values()), default=0),
                       "peak_writes_per_cycle": max(writes[name].values(), default=0),
                       "read_port_saturated_cycles": sum(len(addresses) == bank["read_ports"] for addresses in reads[name].values()),
                       "write_port_saturated_cycles": sum(count == bank["write_ports"] for count in writes[name].values()),
                       "fixed_schedule_read_service_lower_bound": math.ceil(read_services/bank["read_ports"]),
                       "fixed_schedule_write_service_lower_bound": math.ceil(write_services/bank["write_ports"])})
    dependencies, _ = _operation_dependencies(graph)
    depth = {}
    for index in sorted(range(len(graph["program"])), key=lambda i: (graph["program"][i]["cycle"], i)):
        depth[index] = 1+max((depth[parent] for parent in dependencies[index].values() if parent is not None), default=0)
    operations_by_kind = Counter(operation["op"] for operation in graph["program"])
    inventory = Counter(node["kind"] for node in units.values())
    arithmetic_bounds = {kind: math.ceil(count/inventory[kind]) for kind, count in operations_by_kind.items()}
    counts_by_cycle = Counter(operation["cycle"] for operation in graph["program"])
    bottlenecks = [{"kind": "dependency_depth", "cycles": max(depth.values(), default=0)},
                   *[{"kind": f"{kind}_operation_service", "cycles": value} for kind, value in arithmetic_bounds.items()],
                   *[{"kind": "bank_read_service", "bank": row["bank"], "cycles": row["fixed_schedule_read_service_lower_bound"]} for row in memory],
                   *[{"kind": "bank_write_service", "bank": row["bank"], "cycles": row["fixed_schedule_write_service_lower_bound"]} for row in memory]]
    return {"scheduled_cycles": cycles, "observed_transaction_cycles": performance["latency_cycles"],
            "transaction_overhead_cycles": performance["latency_cycles"]-cycles if isinstance(performance["latency_cycles"], int) else None,
            "operations_by_kind": dict(operations_by_kind), "critical_dependency_depth": max(depth.values(), default=0),
            "peak_parallel_operations": max(counts_by_cycle.values(), default=0),
            "average_operations_per_scheduled_cycle": len(graph["program"])/cycles,
            "empty_schedule_cycles": cycles-len(counts_by_cycle), "memory": memory,
            "units": [{"unit": name, "kind": node["kind"], "busy_cycles": len(unit_cycles[name]),
                       "schedule_utilization": len(unit_cycles[name])/cycles, **report["activity"][name]} for name, node in units.items()],
            "transfers": [{**edge, "scheduled_operand_or_write_uses": edge_uses[edge["src"], edge["dst"], edge["port"]]} for edge in graph["edges"]],
            "largest_schedule_bounds": sorted(bottlenecks, key=lambda row: -row["cycles"])[:8],
            "bottleneck_scope": "Exact facts and necessary bounds for this fixed operation trace. Port saturation is not a counterfactual proof of causality; rescheduling could change broadcasts and bounds. Clock-path limits come from saved STA, not this model."}


def _mixed_computation_witness(graph, report):
    dependencies, final_producers = _operation_dependencies(graph)
    active = set(report["contributing_operations"])
    program = graph["program"]
    witnesses = []
    for output, slot in report["tensor_slots"]["C"].items():
        root = final_producers[slot]
        reduction, leaves = set(), []
        def descend(index):
            if index is None or index not in active:
                return
            if program[index]["op"] == "add":
                reduction.add(index)
                descend(dependencies[index].get("a"))
                descend(dependencies[index].get("b"))
            else:
                leaves.append(index)
        descend(root)
        chunks = []
        for leaf in leaves:
            chain, current = [], leaf
            while current is not None and current in active and program[current]["op"] == "mac":
                chain.append(current)
                current = dependencies[current].get("c")
            if chain:
                chain.reverse()
                chunks.append({"terminal_operation": leaf, "operation_indices": chain,
                               "cycles": [program[index]["cycle"] for index in chain],
                               "physical_units": sorted({program[index]["unit"] for index in chain}),
                               "partial_sum_storage": copy.deepcopy(program[leaf]["dst"])})
        if reduction and len(leaves) >= 2 and any(len(chunk["operation_indices"]) >= 2 for chunk in chunks):
            witnesses.append({"output_flat_index": output, "temporal_mac_chunks": chunks,
                              "partial_sum_leaf_operations": leaves, "reduction_operations": sorted(reduction),
                              "reduction_units": sorted({program[index]["unit"] for index in reduction}),
                              "separate_reduction_datapath": all(program[index]["op"] == "add" for index in reduction),
                              "concurrent_chunk_operations": any(set(left["cycles"]) & set(right["cycles"])
                                  for i, left in enumerate(chunks) for right in chunks[i+1:])})
    return witnesses


def _conditions(record):
    evaluation = record.get("evaluation", {})
    directory = evaluation.get("artifacts", {}).get("hardware_directory")
    if not directory:
        return None
    path = Path(directory) / "hardware-specification.json"
    if not path.is_file():
        return None
    specification = _read(path)
    if not specification.get("library_sha256"):
        return None
    return {"library_sha256": specification["library_sha256"], "mapping_options": specification.get("mapping_options", {}),
            "toolchain": specification.get("toolchain"), "constraints": specification.get("constraints", {}),
            "timing_options": evaluation.get("request", {}).get("timing_options", {})}


def _conventional_comparison(record, conventional):
    if conventional is None:
        return {"available": False, "scope": "No eligible conventional generated candidate for this matrix size."}
    left, right = record["architecture"], conventional["architecture"]
    a, b = record["inspection_performance"], conventional["inspection_performance"]
    conditions_a, conditions_b = _conditions(record), _conditions(conventional)
    comparable = conditions_a is not None and conditions_a == conditions_b
    performance_allowed = comparable and a["eligible"] and b["eligible"]
    return {"available": True, "candidate": _identity(conventional), "comparison_conditions_equal": comparable,
            "condition_evidence": {"trained": conditions_a, "conventional": conditions_b},
            "performance_comparison_allowed": performance_allowed,
            "execution_improvement_fraction": (b["execution_ns"]-a["execution_ns"])/b["execution_ns"] if performance_allowed else None,
            "whole_graph_exact_isomorphism": architectures_isomorphic(left, right),
            "active_graph_exact_isomorphism": architectures_isomorphic(left, right, active_only=True),
            "active_structural_distance": structural_distance_surrogate(left, right, left_report=record["inspection_validation"], right_report=conventional["inspection_validation"]),
            "algorithmic_signatures": {"trained": algorithmic_signature(left), "conventional": algorithmic_signature(right)},
            "scope": "Best measured conventional generated candidate, not a human-authored design. Unclosed timing, unverified measurements or differing implementation conditions suppress improvement percentages."}


def _source_comparison(graph, report, source):
    a, b = _canonical_graph(graph, active_only=True), _canonical_graph(source, active_only=False)
    exact = nx.is_isomorphic(a, b,
        node_match=nx.algorithms.isomorphism.categorical_node_match("label", None),
        edge_match=nx.algorithms.isomorphism.categorical_edge_match("label", None))
    generated_counts = Counter(node["kind"] for node in _activity_projection(graph, report)["nodes"])
    observed_counts = Counter(node["kind"] for node in source["nodes"])
    return {"source": {"view_id": source.get("view_id"), "source_group": source.get("source_group"),
                       "provenance": source.get("provenance"), "dynamic_activity": "unknown"},
            "distance": structural_distance_surrogate(graph, source, left_report=report),
            "exact_attributed_static_isomorphism": exact,
            "exact_isomorphism_scope": "Generated contributing static topology versus the full observed source region; not equivalence of programs or proof of source activity.",
            "component_count_comparison": {kind: {"generated_active": generated_counts[kind], "observed_source_present": observed_counts[kind],
                                                    "difference": generated_counts[kind]-observed_counts[kind]}
                                           for kind in sorted(set(generated_counts) | set(observed_counts))},
            "algorithmic_signatures": {"generated": algorithmic_signature(graph), "observed": algorithmic_signature(source)},
            "dimension_and_precision_changes_are_not_discoveries": True,
            "scope": "Counts and distances include abstraction and workload-size differences. They do not independently establish architectural novelty."}


def _load_external_baselines(root):
    """Bind baseline evidence without hashing the index that embeds this report."""
    summary_path = root / "architecture-baselines" / "summary.json"
    index_path = root / "architecture_index.json"
    artifact_hashes, context_hashes = {}, {}
    if summary_path.is_file():
        value = _read(summary_path)
        artifact_hashes[str(summary_path)] = _sha(summary_path)
    elif index_path.is_file():
        value = _read(index_path).get("baselines", [])
        # Index refreshes write the inspection back into this same file. Only
        # the actual baseline context is an input, so bind that JSON value.
        context_hashes[str(index_path) + "#/baselines"] = _digest(value)
        if isinstance(value, str):
            path = _resolve(value, root)
            value = _read(path)
            if path.resolve() == index_path.resolve():
                raise ValueError("An index baseline reference cannot point back to the mutable index")
            artifact_hashes[str(path)] = _sha(path)
    else:
        value = []
    if isinstance(value, dict):
        value = value.get("entries", value.get("records", value.get("results", value.get("baselines", []))))
    return value if isinstance(value, list) else [], artifact_hashes, context_hashes


def _external_metadata(root, sources, size, baselines=None):
    references = [{"source_graph": row["metadata"], "provenance": row["graph"].get("provenance"),
                   "observed_algorithmic_signature": algorithmic_signature(row["graph"]),
                   "dynamic_activity": "unknown", "execution_graph": None}
                  for row in sources.get("external", [])]
    if baselines is None:
        baselines, _, _ = _load_external_baselines(root)
    baseline_records = [copy.deepcopy(record) for record in baselines
                        if record.get("matrix_size", record.get("size")) == size]
    return {"observed_external_sources": references, "saved_external_baseline_metadata": baseline_records,
            "scope": "Original source metadata and separately recorded adapter evaluations only. No reference execution graph is invented and no source is silently retargeted."}


def _meaningful_difference(record, sources, class_keys, observed_classes):
    graph, report = record["architecture"], record["inspection_validation"]
    witnesses = _mixed_computation_witness(graph, report)
    unseen = algorithmic_fingerprint(graph) not in class_keys if sources["complete"] else None
    supported = bool(record["inspection_structural_eligibility"]["eligible"] and sources["complete"] and unseen and witnesses)
    return {"status": "supported_relative_to_audited_training_sources" if supported else "unknown",
        "strategy_class_absent_from_audited_train_sources": unseen,
        "explicit_program_witnesses": witnesses, "source_strategy_signatures": observed_classes,
        "inactive_components_excluded": True, "parameter_only_difference_excluded": supported,
        "interpretation": ("The contributing generated program combines multi-cycle temporal MAC chunks with separately instantiated partial-sum reduction, a combination absent from the audited static training strategy classes."
            if supported else "A new hash, component count or unseen coarse class alone does not establish a meaningful active organizational difference."),
        "timing_closed_and_performance_eligible": record["inspection_performance"]["eligible"],
        "promising_discovery_verdict": "not_established",
        "limits": "Relative to the small audited training corpus, not globally novel. Source activity and full execution schedules are unknown. Symbolic schedule evidence is not a source-to-generated RTL equivalence proof. Structural evidence alone establishes neither usable speed nor a promising discovery."}


def _structural_census(candidates, sizes, destination):
    records = []
    for record in candidates:
        if record.get("method") != "trained" or not record["inspection_structural_eligibility"]["eligible"]:
            continue
        identity = _identity(record)
        records.append({"candidate": identity, "structural_eligibility": record["inspection_structural_eligibility"],
                        "timing_closed": identity["timing_measurement_status"] == "measured",
                        "competitive_eligible": record["inspection_performance"]["eligible"],
                        "meaningful_active_difference": record["inspection_meaningful"]})

    def counts(rows):
        witnessed = [row for row in rows if row["meaningful_active_difference"]["status"].startswith("supported")]
        return {"verified_mapped_trained_candidates": len(rows),
                "timing_closed_candidates": sum(row["timing_closed"] for row in rows),
                "timing_unclosed_or_unknown_candidates": sum(not row["timing_closed"] for row in rows),
                "competitive_eligible_candidates": sum(row["competitive_eligible"] for row in rows),
                "witnessed_candidates": len(witnessed),
                "witnessed_timing_closed_candidates": sum(row["timing_closed"] for row in witnessed),
                "witnessed_timing_unclosed_or_unknown_candidates": sum(not row["timing_closed"] for row in witnessed),
                "witnessed_competitive_eligible_candidates": sum(row["competitive_eligible"] for row in witnessed),
                "witnessed_distinct_candidate_bodies": len({row["candidate"]["body_digest"] or row["candidate"]["record_path"] for row in witnessed})}

    path = destination / "structural-candidate-analysis.json"
    summary = {**counts(records),
               "by_matrix_size": [{"matrix_size": size, **counts([row for row in records if row["candidate"]["matrix_size"] == size])}
                                  for size in sizes], "candidate_analysis_path": str(path),
               "counting_unit": "Saved trained proposal records; distinct candidate bodies are additionally counted using journal body digests, or the same digest calculated from the saved graph when absent.",
               "scope": "All valid, functionally verified, mapped and resource-admissible trained candidates, regardless of electrical closure. Unclosed candidates are structural evidence only, never speed-ranked or called promising discoveries."}
    _write(path, {**summary, "candidates": records})
    return summary


def _method_structural_census(candidates, sizes, destination, source_audit_complete):
    """Apply one implemented-structure gate and witness rule to all controls."""
    records = []
    for record in candidates:
        if record.get("method") not in SEARCH_METHODS or not record["inspection_structural_eligibility"]["eligible"]:
            continue
        identity = _identity(record)
        records.append({"candidate": identity, "structural_eligibility": record["inspection_structural_eligibility"],
                        "timing_closed": identity["timing_measurement_status"] == "measured",
                        "competitive_eligible": record["inspection_performance"]["eligible"],
                        "meaningful_active_difference": record["inspection_meaningful"]})

    def counts(rows, valid_records):
        witnessed = [row for row in rows if row["meaningful_active_difference"]["status"].startswith("supported")]
        closed = [row for row in rows if row["timing_closed"]]
        witnessed_closed = [row for row in witnessed if row["timing_closed"]]
        distinct = lambda group: len({row["candidate"]["body_digest"] for row in group})
        return {"status": "available" if rows else "unavailable_no_verified_mapped_records",
                "valid_saved_candidate_records": len(valid_records),
                "excluded_valid_candidate_records": len(valid_records)-len(rows),
                "verified_mapped_candidates": len(rows), "distinct_candidate_bodies": distinct(rows),
                "timing_closed_candidates": len(closed), "timing_closed_distinct_candidate_bodies": distinct(closed),
                "timing_unclosed_or_unknown_candidates": len(rows)-len(closed),
                "competitive_eligible_candidates": sum(row["competitive_eligible"] for row in rows),
                "mixed_program_witness_candidates": sum(bool(row["meaningful_active_difference"]["explicit_program_witnesses"]) for row in rows),
                "witnessed_candidates": len(witnessed), "witnessed_distinct_candidate_bodies": distinct(witnessed),
                "witnessed_timing_closed_candidates": len(witnessed_closed),
                "witnessed_timing_closed_distinct_candidate_bodies": distinct(witnessed_closed),
                "witnessed_timing_unclosed_or_unknown_candidates": len(witnessed)-len(witnessed_closed),
                "witnessed_competitive_eligible_candidates": sum(row["competitive_eligible"] for row in witnessed)}

    methods = []
    for method in SEARCH_METHODS:
        selected = [row for row in records if row["candidate"]["method"] == method]
        valid = [record for record in candidates if record.get("method") == method]
        methods.append({"method": method, **counts(selected, valid),
            "by_matrix_size": [{"matrix_size": size,
                **counts([row for row in selected if row["candidate"]["matrix_size"] == size],
                         [record for record in valid if record["architecture"]["workload"]["size"] == size])} for size in sizes]})
    path = destination / "method-structural-candidate-analysis.json"
    summary = {"methods": methods, "source_class_audit_complete": source_audit_complete,
               "candidate_analysis_path": str(path),
               "witness_definition": "witnessed_* requires an exact contributing temporal-MAC-chunk to separate-reduction program witness AND a strategy class absent from the completely audited training sources. mixed_program_witness_candidates counts the program witness alone, without claiming source absence.",
               "counting_unit": "Verified, mapped and resource-admissible saved proposal records. Distinct bodies use canonical saved graph-content digests, not graph-isomorphism classes. Invalid graphs, failed/incomplete verification, synthesis failures and failed mapped-resource checks are excluded.",
               "scope": "The same structural test is applied to all five methods using their shared construction grammar. Source-relative combinations in controls prevent attributing the existence of such combinations uniquely to learning. Counts alone do not establish a learning effect, speed advantage or promising discovery; unavailable method/size categories remain explicit."}
    _write(path, {**summary, "candidates": records})
    return summary


def inspect_architecture_discoveries(run_dir, campaign_name="main"):
    root = Path(run_dir).resolve()
    if not campaign_name or Path(campaign_name).name != campaign_name or campaign_name in {".", ".."}:
        raise ValueError("Campaign name must be a single directory component")
    destination = root / "architecture-inspection" / campaign_name
    candidates, configurations, input_hashes, errors = _load_candidates(root, campaign_name)
    sources = _load_sources(root)
    input_hashes.update(sources["inputs"])
    baseline_records, baseline_hashes, context_hashes = _load_external_baselines(root)
    input_hashes.update(baseline_hashes)
    for record in candidates:
        hardware = record.get("evaluation", {}).get("artifacts", {}).get("hardware_directory")
        settings = Path(hardware) / "hardware-specification.json" if hardware else None
        if settings is not None and settings.is_file():
            input_hashes[str(settings)] = _sha(settings)
    class_keys = {algorithmic_fingerprint(graph) for graph in sources["records"]}
    observed_classes = [algorithmic_signature(graph) for graph in sources["records"]]
    for record in candidates:
        if record.get("method") in SEARCH_METHODS:
            record["inspection_meaningful"] = _meaningful_difference(record, sources, class_keys, observed_classes)
    eligible = [record for record in candidates if record["inspection_performance"]["eligible"]]
    sizes = sorted({config["workload"]["size"] for config in configurations})
    structural_analysis = _structural_census(candidates, sizes, destination)
    method_structural_analysis = _method_structural_census(candidates, sizes, destination, sources["complete"])
    winners, structural_examples, missing = [], [], []
    for size in sizes:
        trained = [record for record in eligible if record.get("method") == "trained" and record["architecture"]["workload"]["size"] == size]
        baseline = [record for record in eligible if record.get("method") in CONVENTIONAL and record["architecture"]["workload"]["size"] == size]
        best_conventional = min(baseline, key=lambda row: row["inspection_performance"]["execution_ns"]) if baseline else None
        unseen = [record for record in trained if algorithmic_fingerprint(record["architecture"]) not in class_keys] if sources["complete"] else []
        selections = [("strongest_trained", trained), ("strongest_trained_unseen_strategy", unseen)]
        if not trained:
            structural = [record for record in candidates if record.get("method") == "trained" and
                          record["architecture"]["workload"]["size"] == size and record["inspection_structural_eligibility"]["eligible"]]
            selections.append(("structural_example", structural))
        for category, pool in selections:
            structural_only = category == "structural_example"
            if not pool:
                missing.append({"matrix_size": size, "selection": category,
                                "reason": "No independently verified, mapped structural candidate" if structural_only else
                                    "No eligible candidate" if category == "strongest_trained" else
                                    "No eligible unseen strategy class, or audited source-class coverage is incomplete"})
                continue
            record = min(pool, key=lambda row: (row["inspection_performance"]["latency_cycles"] or math.inf,
                                                row["inspection_record_path"])) if structural_only else min(pool, key=lambda row: (row["inspection_performance"]["execution_ns"],
                                                row["inspection_performance"].get("mapped_cell_area_library_units") or math.inf,
                                                row.get("proposal_index", 0)))
            graph, report = record["architecture"], record["inspection_validation"]
            output = destination / f"N{size}" / category
            full_path, active_path = output / "full-architecture.json", output / "active-architecture.json"
            _write(full_path, graph)
            _write(active_path, _activity_projection(graph, report))
            ranked_sources = sorted(((structural_distance_surrogate(graph, source, left_report=report)["distance"], source)
                                     for source in sources["records"]), key=lambda row: (row[0], row[1].get("view_id", "")))
            comparisons = [_source_comparison(graph, report, source) for _, source in ranked_sources[:3]]
            source_path = output / "nearest-observed-source.json"
            if ranked_sources:
                _write(source_path, ranked_sources[0][1])
            meaningful = record["inspection_meaningful"]
            conventional = _conventional_comparison(record, best_conventional)
            conventional_path = output / "strongest-conventional-architecture.json"
            if best_conventional:
                _write(conventional_path, best_conventional["architecture"])
            inspection = {"inspection_version": INSPECTION_VERSION, "matrix_size": size, "selection": category,
                "selection_kind": "structural_example" if structural_only else "competitive_winner",
                "candidate": _identity(record), "validation": report, "algorithmic_signature": algorithmic_signature(graph),
                "whole_graph_fingerprint": architecture_fingerprint(graph), "active_graph_fingerprint": architecture_fingerprint(graph, active_only=True),
                "meaningful_active_difference": meaningful, "program_and_resource_facts": _program_facts(graph, report, record["inspection_performance"]),
                "nearest_training_sources": comparisons, "strongest_conventional_comparison": conventional,
                "external_references": _external_metadata(root, sources, size, baseline_records),
                "saved_timing_evidence": record["evaluation"].get("timing"),
                "structural_eligibility": record["inspection_structural_eligibility"],
                "artifacts": {"full_architecture": str(full_path), "active_analysis_projection": str(active_path),
                              "nearest_observed_source": str(source_path) if ranked_sources else None,
                              "strongest_conventional_architecture": str(conventional_path) if best_conventional else None},
                "cost": {"new_eda_calls": 0, "new_training_updates": 0},
                "selection_scope": ("Structural example only: lowest recorded transaction cycle count among verified mapped trained candidates for a size without a competitive winner; missing cycle counts sort last. Not fastest execution: electrical closure or consistent performance evidence is absent, and no promising-discovery verdict is assigned."
                    if structural_only else "Best eligible saved result across search seeds; this is a descriptive inspection, not an unbiased multi-seed advantage estimate.")}
            inspection_path = output / "inspection.json"
            _write(inspection_path, inspection)
            (structural_examples if structural_only else winners).append({"matrix_size": size, "selection": category,
                            "selection_kind": inspection["selection_kind"], "selection_scope": inspection["selection_scope"],
                            "candidate": _identity(record),
                            "inspection_path": str(inspection_path), "artifacts": inspection["artifacts"],
                            "meaningful_active_difference": meaningful})
    supported = [winner for winner in winners if winner["meaningful_active_difference"]["status"].startswith("supported")]
    unique_supported = {winner["candidate"].get("body_digest") or winner["candidate"]["record_path"] for winner in supported}
    summary = {"inspection_version": INSPECTION_VERSION, "campaign_name": campaign_name,
               "status": "complete" if candidates and not errors and sources["complete"] else "partial",
               "input_artifact_sha256": input_hashes, "input_json_context_sha256": context_hashes,
               "saved_candidates": len(candidates), "eligible_candidates": len(eligible),
               "training_source_observations": len(sources["records"]),
               "independent_training_families": sources.get("independent_training_families", []),
               "source_class_audit_complete": sources["complete"], "winners": winners,
               "structural_examples": structural_examples, "structural_analysis": structural_analysis,
               "method_structural_analysis": method_structural_analysis,
               "unavailable_selections": missing,
               "candidate_read_errors": errors, "source_errors": sources["errors"],
               "meaningful_active_novelty": {"status": "supported_relative_to_audited_training_sources" if supported else "unknown",
                   "witnessed_winner_count": len(unique_supported), "witnessed_selection_count": len(supported),
                   "interpretation": "Distinct candidate bodies with witnessed selected active computational combinations only; no claim of a globally new principle or learned search advantage."},
               "cost": {"new_eda_calls": 0, "new_training_updates": 0},
               "scope": "Read-only saved-evidence inspection. Structural histogram distance is a surrogate, source activity is unknown, and raw topology uniqueness is not discovery."}
    _write(destination / "summary.json", summary)
    return summary
