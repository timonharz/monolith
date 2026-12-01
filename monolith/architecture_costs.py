"""Read-only reconstruction of retained v0.3 tool costs.

Only canonical per-job records are charged. Aggregate evaluations, reports and
cache-hit copies are evidence references, not additional executions. This module
does not import or invoke an EDA backend and never changes retained job evidence.
"""
from __future__ import annotations

from collections import Counter
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import tempfile
import time


COST_AUDIT_VERSION = "monolith-v03-tool-cost-audit-v2"
CATEGORIES = (
    "authentic_source_preparation", "backend_engineering_preflight",
    "search_online_cache", "external_reference_evaluation", "sensitivity",
    "unattributed",
)
_COUNTS = (
    "tool_jobs", "synthesis_jobs", "failed_tool_jobs", "timed_out_tool_jobs",
    "confirmed_tool_subprocess_invocations", "tool_jobs_with_unknown_invocations",
    "build_jobs", "recorded_build_subprocess_steps", "failed_build_jobs",
    "open_tool_reservations", "logged_unconfirmed_launch_attempts",
    "jobs_with_unknown_elapsed_seconds", "known_tool_job_elapsed_wall_seconds",
    "known_build_elapsed_wall_seconds", "confirmed_recorded_subprocesses",
    "known_elapsed_wall_seconds_sum",
)


def _number(value):
    return (float(value) if isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value >= 0 else None)


def _count(value):
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     default=str).encode()).hexdigest()


def _inside(path: Path, root: Path) -> bool:
    return path.is_relative_to(root)


def _read(path: Path, problems: list[dict]):
    """Treat missing, partial and concurrently replaced JSON as an audit gap."""
    try:
        before = path.stat()
        payload = path.read_bytes()
        after = path.stat()
        value = json.loads(payload)
    except (OSError, ValueError, UnicodeError) as error:
        problems.append({"path": str(path), "issue": "unreadable_or_partial_record",
                         "error": f"{type(error).__name__}: {error}"})
        return None
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        problems.append({"path": str(path), "issue": "record_changed_during_read"})
    return value


def _log_attempts(directory: Path, problems: list[dict]) -> int | None:
    path = directory / "tool.log"
    if not path.is_file():
        return None
    try:
        with path.open(errors="replace") as stream:
            return sum(line.startswith("COMMAND ") for line in stream)
    except OSError as error:
        problems.append({"path": str(path), "issue": "unreadable_command_log", "error": str(error)})
        return None


def _category(directory: Path, root: Path, metadata: dict[Path, dict]) -> tuple[str, str]:
    parts = directory.relative_to(root).parts
    lower = [part.lower() for part in parts]
    if any("sensitivity" in part for part in lower):
        return "sensitivity", "directory explicitly identifies a sensitivity experiment"
    if any(part.startswith(("source-probe", "source-prep")) or part in ("sources", "elaborations") for part in lower):
        return "authentic_source_preparation", "upstream-source preparation/probe directory; not a statement of training admission"
    if any(part.startswith(("backend-", "compiler-smoke", "compiler-structural", "timing-probe", "preflight", "verification-probe")) for part in lower):
        return "backend_engineering_preflight", "backend, compiler, verification or timing development directory"
    if any(part in ("architecture-baselines", "external-references", "external-reference-evaluations") for part in lower):
        return "external_reference_evaluation", "explicit external-reference/baseline directory"
    for ancestor in (directory, *directory.parents):
        if not _inside(ancestor, root):
            break
        specification = metadata.get(ancestor)
        if specification and isinstance(specification.get("input"), dict):
            source = specification["input"]
            if "files" in source and "graph" not in source:
                return "external_reference_evaluation", "hardware-specification input is externally supplied RTL files, not a generated architecture graph"
    if any(part in ("evaluation-cache", "architecture-search", "architecture-benchmarks") for part in lower):
        return "search_online_cache", "shared online search cache or canonical campaign directory"
    return "unattributed", "retained execution has no unambiguous source/preflight/search/reference attribution"


def _base(directory: Path, root: Path, metadata: dict, evidence: Path, job_id: str, kind: str) -> dict:
    category, basis = _category(directory, root, metadata)
    return {"run_dir": str(directory), "relative_run_dir": str(directory.relative_to(root)),
            "job_id": job_id, "kind": kind, "category": category,
            "attribution_basis": basis, "evidence": str(evidence)}


def _sensitivity_receipts(paths: list[Path], root: Path, problems: list[dict]) -> tuple[dict, dict]:
    """Index positive *leaf-job* receipts, never a saved default or cache copy.

    Sensitivity deliberately runs in the original physical cache. Its case
    journal is the stage evidence; canonical job results establish physical cost.
    Aggregate new-call totals cannot identify which shared-cache job was new.
    """
    claims, cases, ambiguities = {}, {}, []
    receipt_count = 0

    def leaves(value):
        if isinstance(value, dict):
            if (isinstance(value.get("specification"), dict) and value.get("run_dir")
                    and (value.get("input_digest") or value.get("job_id"))):
                yield value
                return
            for key, child in value.items():
                if key not in ("specification", "artifact_hashes", "output_sha256"):
                    yield from leaves(child)
        elif isinstance(value, list):
            for child in value:
                yield from leaves(child)

    def consume(record, evidence, *, ledger=False):
        nonlocal receipt_count
        request_id = record.get("request_id")
        cost = record.get("cost") if isinstance(record.get("cost"), dict) else {}
        new_total = _count(cost.get("new_tool_invocations"))
        evaluation = record.get("evaluation") if isinstance(record.get("evaluation"), dict) else {}
        if not ledger and record.get("evaluation_requested") is not True:
            return
        if not ledger and record.get("phase") != "complete":
            ambiguities.append({"evidence": evidence, "request_id": request_id,
                                "issue": "sensitivity_case_has_no_completed_receipt"})
            return
        if record.get("new_call_attribution_may_be_lower_bound") or record.get("actual_call_cost_unknown"):
            ambiguities.append({"evidence": evidence, "request_id": request_id,
                                "issue": "interrupted_sensitivity_new_call_attribution_may_be_incomplete"})
        if (record.get("reused") is True or evaluation.get("reused") is True
                or new_total == 0 or record.get("status") == "saved_default"):
            return
        payload = record.get("stage_receipts", evaluation)
        positive = 0
        for leaf in leaves(payload):
            new = _count(leaf.get("new_tool_invocations", leaf.get("new_tool_calls")))
            if not new or leaf.get("reused") is True:
                continue
            directory = Path(leaf["run_dir"]).resolve()
            if not _inside(directory, root):
                ambiguities.append({"evidence": evidence, "request_id": request_id,
                                    "issue": "sensitivity_receipt_references_job_outside_run",
                                    "run_dir": str(directory)})
                continue
            identity = str(leaf.get("input_digest") or leaf["job_id"])
            key = (str(directory), identity)
            receipt = {"evidence": evidence, "request_id": request_id,
                       "new_tool_invocations": new, "recorded_tool_invocations":
                       _count(leaf.get("tool_invocations", leaf.get("tool_calls")))}
            bucket = claims.setdefault(key, [])
            if receipt not in bucket:
                bucket.append(receipt)
            positive += new
            receipt_count += 1
        if new_total is not None and new_total > positive:
            ambiguities.append({"evidence": evidence, "request_id": request_id,
                                "issue": "new_calls_without_identifiable_positive_leaf_receipts",
                                "reported_new_tool_invocations": new_total,
                                "identified_positive_leaf_invocations": positive})

    sensitivity_paths = [path for path in paths if "architecture-sensitivity" in path.relative_to(root).parts]
    for path in sensitivity_paths:
        if path.name == "ledger.jsonl":
            continue
        value = _read(path, problems)
        if not isinstance(value, dict) or not value.get("request_id"):
            continue
        cases[value["request_id"]] = str(path)
        consume(value, str(path))
    for path in sensitivity_paths:
        if path.name != "ledger.jsonl":
            continue
        try:
            lines = path.read_text().splitlines()
        except (OSError, UnicodeError) as error:
            problems.append({"path": str(path), "issue": "unreadable_sensitivity_ledger", "error": str(error)})
            continue
        for index, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except ValueError:
                problems.append({"path": str(path), "line": index, "issue": "partial_sensitivity_ledger_record"})
                continue
            if not isinstance(event, dict) or event.get("event") != "sensitivity_completed":
                continue
            # Current ledgers carry aggregate counts, while case journals have
            # leaf references. Explicit future ledger stage receipts also work.
            if event.get("request_id") in cases and not event.get("stage_receipts"):
                continue
            consume(event, f"{path}:{index}", ledger=True)
    return claims, {"case_records": len(cases), "positive_leaf_receipts": receipt_count,
                    "distinct_claimed_job_identities": len(claims), "ambiguities": ambiguities}


def _attribute_sensitivity(jobs: list[dict], claims: dict, report: dict) -> None:
    matched = set()
    for job in jobs:
        key = (job["run_dir"], job["job_id"])
        receipts = claims.get(key, [])
        if not receipts or job["record_type"] != "tool_job":
            continue
        matched.add(key)
        calls = job["subprocess_invocations"]
        if calls is None or not all(receipt["new_tool_invocations"] == calls and
                                  receipt["recorded_tool_invocations"] in (None, calls) for receipt in receipts):
            report["ambiguities"].append({"run_dir": job["run_dir"], "job_id": job["job_id"],
                "issue": "sensitivity_receipt_does_not_establish_whole_canonical_job_cost",
                "canonical_invocations": calls, "receipts": receipts})
            continue
        job["original_category"] = job["category"]
        job["category"] = "sensitivity"
        job["attribution_basis"] = "saved sensitivity phase receipt reports actual new invocations matching this canonical job; shared-cache location does not determine experiment stage"
        job["stage_receipts"] = receipts
    for key in claims.keys() - matched:
        report["ambiguities"].append({"run_dir": key[0], "job_id": key[1],
            "issue": "sensitivity_receipt_has_no_matching_canonical_completed_job",
            "receipts": claims[key]})
    report["attributed_tool_jobs"] = sum(bool(job.get("stage_receipts")) for job in jobs)
    report["attributed_tool_invocations"] = sum(job["subprocess_invocations"] for job in jobs if job.get("stage_receipts"))
    report["complete_for_available_receipts"] = not report["ambiguities"]
    report["fallback"] = "Without a positive per-job sensitivity receipt, directory/hardware-source attribution remains provisional. Aggregate totals, cached/default evaluations and timing options alone do not establish which experiment launched a shared-cache job."


def _atomic_write(path: Path, contents: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(contents)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def audit_architecture_costs(run_dir, write: bool = True) -> dict:
    """Audit one run tree; write only ``audit/tool-costs.json`` and ``.csv``.

    Counts are a non-atomic snapshot of retained evidence, never an estimate of
    unlogged work. ``elapsed_seconds`` is summed once per actual job/build. It
    is elapsed wall duration around tools, not CPU time or campaign makespan.
    Incomplete reservations may be active or interrupted; logged COMMAND lines
    precede Popen, so they establish attempted launches only.
    """
    started = time.monotonic()
    root = Path(run_dir).resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)
    problems, ignored, jobs = [], [], []
    # Take one filename inventory and exclude our own output as well as git.
    paths = []
    for current, directories, files in os.walk(root, followlinks=False):
        directory = Path(current)
        directories[:] = sorted(name for name in directories if name != ".git"
                                and not (directory == root and name == "audit"))
        for name in sorted(files):
            if (name in ("result.json", "reservation.json", "request.json", "evaluation.json",
                         "hardware-specification.json", "build.json", "failed-build.json")
                    or (directory.name == "proposals" and name.endswith(".json"))
                    or ("architecture-sensitivity" in directory.relative_to(root).parts
                        and (name == "ledger.jsonl" or (name.startswith("load-") and name.endswith(".json"))))):
                path = directory / name
                if _inside(path.resolve(), root):
                    paths.append(path)
                else:
                    ignored.append({"path": str(path), "reason": "symlink_outside_audited_run"})
    paths.sort()
    metadata = {}
    for path in paths:
        if path.name == "hardware-specification.json":
            value = _read(path, problems)
            if isinstance(value, dict):
                metadata[path.parent.resolve()] = value
    sensitivity_claims, stage_attribution = _sensitivity_receipts(paths, root, problems)
    seen = set()
    completed_directories = set()
    result_paths = [path for path in paths if path.name == "result.json"]
    for path in result_paths:
        value = _read(path, problems)
        if not isinstance(value, dict):
            continue
        specification = value.get("specification")
        canonical_job = (isinstance(specification, dict)
                         and bool(value.get("input_digest") or value.get("job_id"))
                         and ("tool_invocations" in value or "tool_calls" in value))
        recorded_command = (isinstance(value.get("command"), (list, str))
                            and "returncode" in value and not isinstance(specification, dict))
        if not canonical_job and not recorded_command:
            ignored.append({"path": str(path), "reason": "aggregate_or_nonjob_result",
                            "protocol": value.get("protocol")})
            continue
        directory = Path(value.get("run_dir", path.parent)).resolve()
        if not _inside(directory, root):
            ignored.append({"path": str(path), "reason": "reference_to_job_outside_audited_run",
                            "referenced_run_dir": str(directory)})
            continue
        if path.parent.resolve() != directory:
            ignored.append({"path": str(path), "reason": "copied_job_reference_not_canonical",
                            "canonical_result": str(directory / "result.json")})
            if not (directory / "result.json").is_file():
                problems.append({"path": str(path), "issue": "referenced_canonical_result_missing"})
            continue
        job_id = value.get("input_digest") or value.get("job_id") or _digest(value.get("command"))
        key = (str(directory), str(job_id), "tool_job")
        if key in seen:
            continue
        seen.add(key)
        completed_directories.add(directory)
        kind = specification.get("kind", "unknown") if isinstance(specification, dict) else "recorded_source_command"
        row = _base(directory, root, metadata, path, str(job_id), kind)
        invocations = _count(value.get("tool_invocations", value.get("tool_calls"))) if canonical_job else 1
        attempts = _log_attempts(directory, problems)
        if canonical_job and attempts is not None and invocations is not None and attempts != invocations:
            problems.append({"path": str(path), "issue": "recorded_count_disagrees_with_log",
                             "recorded_invocations": invocations, "logged_launch_attempts": attempts})
        elapsed = _number(value.get("elapsed_seconds"))
        status = value.get("status", "unknown")
        timed_out = bool(value.get("timed_out")) or status == "timeout"
        row.update(record_type="tool_job", status=status, timed_out=timed_out,
                   subprocess_invocations=invocations, logged_launch_attempts=attempts,
                   elapsed_wall_seconds=elapsed, elapsed_source="elapsed_seconds" if elapsed is not None else None,
                   synthesis_job=kind in ("synthesis", "architecture_synthesis"),
                   uncertainty=([] if invocations is not None else ["subprocess count not recorded"])
                               + ([] if elapsed is not None else ["job elapsed duration not recorded"]),
                   counting_basis="canonical retained execution; reused/new-call copies are not charged again")
        jobs.append(row)

    # Source build scripts are not EDA synthesis jobs. Count only command records
    # carrying outcomes, not planned shell commands or embedded build summaries.
    for path in paths:
        if path.name not in ("build.json", "failed-build.json"):
            continue
        value = _read(path, problems)
        if not isinstance(value, dict) or not isinstance(value.get("commands"), list):
            continue
        directory = Path(value.get("run_dir") or (Path(value["rtl_path"]).parent if value.get("rtl_path")
                                                  else path.parent)).resolve()
        if not _inside(directory, root) or directory != path.parent.resolve():
            ignored.append({"path": str(path), "reason": "copied_or_external_build_reference_not_canonical",
                            "referenced_run_dir": str(directory)})
            continue
        records = [record for record in value["commands"] if isinstance(record, dict)
                   and ("argv" in record or "command" in record) and "returncode" in record]
        if not records:
            ignored.append({"path": str(path), "reason": "build_has_no_recorded_command_outcomes"})
            continue
        status = value.get("status", "failed" if path.name == "failed-build.json" else "unknown")
        identity = _digest({"input_identity": value.get("input_identity"), "commands": records, "status": status})
        key = (str(directory), identity, "build_job")
        if key in seen:
            continue
        seen.add(key)
        elapsed = _number(value.get("elapsed_seconds"))
        elapsed_source = "elapsed_seconds" if elapsed is not None else None
        if elapsed is None and all(_number(record.get("elapsed_seconds")) is not None for record in records):
            elapsed = sum(_number(record["elapsed_seconds"]) for record in records)
            elapsed_source = "sum_of_recorded_command_elapsed_seconds"
        row = _base(directory, root, metadata, path, identity, "source_build_script")
        row.update(record_type="build_job", status=status, timed_out=status == "timeout",
                   subprocess_invocations=len(records), elapsed_wall_seconds=elapsed,
                   elapsed_source=elapsed_source, logged_launch_attempts=None, synthesis_job=False,
                   uncertainty=(["build elapsed duration not recorded"] if elapsed is None else [])
                               + ["subprocesses spawned internally by build scripts are uninstrumented"],
                   counting_basis="recorded completed wrapper command outcomes only; not planned steps")
        declared = _count(value.get("preprocessor_invocations"))
        if declared is not None and declared != len(records):
            problems.append({"path": str(path), "issue": "build_count_disagrees_with_recorded_commands",
                             "declared": declared, "recorded_commands": len(records)})
        jobs.append(row)

    for path in paths:
        if path.name != "reservation.json":
            continue
        directory = path.parent.resolve()
        if directory in completed_directories:
            ignored.append({"path": str(path), "reason": "reservation_already_resolved_by_canonical_result"})
            continue
        value = _read(path, problems)
        if not isinstance(value, dict) or not value.get("input_digest") or not isinstance(value.get("specification"), dict):
            continue
        # The result can appear after the initial filename inventory. Prefer it
        # on the next audit, and explicitly mark this snapshot as incomplete.
        if (directory / "result.json").is_file():
            problems.append({"path": str(path), "issue": "result_appeared_during_audit"})
        identity = str(value["input_digest"])
        key = (str(directory), identity, "open_reservation")
        if key in seen:
            continue
        seen.add(key)
        row = _base(directory, root, metadata, path, identity, value["specification"].get("kind", "unknown"))
        row.update(record_type="open_reservation", status="incomplete_or_active", timed_out=None,
                   subprocess_invocations=None, elapsed_wall_seconds=None, elapsed_source=None,
                   logged_launch_attempts=_log_attempts(directory, problems), synthesis_job=False,
                   reserved_synthesis_job=value["specification"].get("kind") in ("synthesis", "architecture_synthesis"),
                   uncertainty=["may be active or interrupted; no completed result establishes outcome or total cost",
                                "COMMAND log entries precede process launch and are attempted-launch evidence only"],
                   counting_basis="unresolved reservation; not charged as a confirmed subprocess or completed synthesis job")
        jobs.append(row)

    # Backend cache requests and search opportunities are distinct accounting
    # layers. Neither is a physical subprocess count, and they are never added.
    backend_requests, search_requests = {}, {}
    for path in paths:
        if path.name == "request.json":
            value = _read(path, problems)
            if not isinstance(value, dict) or "body_id" not in value:
                continue
            directory = path.parent.resolve()
            evaluation = _read(directory / "evaluation.json", problems) if (directory / "evaluation.json").is_file() else None
            backend_requests[str(directory)] = {"request_dir": str(directory), "hardware_id": value["body_id"],
                "request_id": directory.name, "category": _category(directory, root, metadata)[0],
                "status": evaluation.get("status", "unknown") if isinstance(evaluation, dict) else "incomplete_or_active"}
        elif path.parent.name == "proposals":
            value = _read(path, problems)
            if not isinstance(value, dict) or value.get("evaluation_requested") is not True:
                continue
            identity = str(value.get("evaluation_request_id", value.get("proposal_index", path.stem)))
            key = str(path.parent.parent.resolve()) + ":" + identity
            search_requests[key] = {"proposal_path": str(path), "request_id": identity,
                "completed": value.get("phase") == "completed", "phase": value.get("phase"),
                "backend_evaluation_id": (value.get("evaluation") or {}).get("evaluation_id")}

    _attribute_sensitivity(jobs, sensitivity_claims, stage_attribution)
    categories = {name: {key: 0 for key in _COUNTS} for name in CATEGORIES}
    for job in jobs:
        totals = categories[job["category"]]
        record_type, elapsed = job["record_type"], job["elapsed_wall_seconds"]
        if record_type == "tool_job":
            totals["tool_jobs"] += 1
            totals["synthesis_jobs"] += int(job["synthesis_job"])
            totals["timed_out_tool_jobs"] += int(job["timed_out"])
            totals["failed_tool_jobs"] += int(job["status"] == "failed")
            totals["confirmed_tool_subprocess_invocations"] += job["subprocess_invocations"] or 0
            totals["tool_jobs_with_unknown_invocations"] += int(job["subprocess_invocations"] is None)
            totals["known_tool_job_elapsed_wall_seconds"] += elapsed or 0
        elif record_type == "build_job":
            totals["build_jobs"] += 1
            totals["recorded_build_subprocess_steps"] += job["subprocess_invocations"]
            totals["failed_build_jobs"] += int(job["status"] in ("failed", "timeout"))
            totals["known_build_elapsed_wall_seconds"] += elapsed or 0
        else:
            totals["open_tool_reservations"] += 1
            totals["logged_unconfirmed_launch_attempts"] += job["logged_launch_attempts"] or 0
        totals["jobs_with_unknown_elapsed_seconds"] += int(elapsed is None)
        if record_type != "open_reservation":
            totals["confirmed_recorded_subprocesses"] += job["subprocess_invocations"] or 0
            totals["known_elapsed_wall_seconds_sum"] += elapsed or 0
    total = {key: sum(category[key] for category in categories.values()) for key in _COUNTS}
    request_counts = {
        "search_request_slots": len(search_requests),
        "completed_search_request_slots": sum(record["completed"] for record in search_requests.values()),
        "open_search_request_slots": sum(not record["completed"] for record in search_requests.values()),
        "unique_backend_request_records": len(backend_requests),
        "open_backend_request_records": sum(record["status"] == "incomplete_or_active" for record in backend_requests.values()),
        "backend_request_statuses": dict(Counter(record["status"] for record in backend_requests.values())),
        "interpretation": "Search request slots include repeated cache hits; backend request records are unique cache entries. These counts overlap and must not be added to each other or to subprocess counts.",
    }
    result = {
        "audit_version": COST_AUDIT_VERSION, "run_dir": str(root), "totals": total,
        "categories": categories, "jobs": sorted(jobs, key=lambda row: (row["run_dir"], row["record_type"])),
        "evaluation_requests": request_counts,
        "backend_requests": list(backend_requests.values()), "search_requests": list(search_requests.values()),
        "ignored_records": ignored, "read_problems": problems,
        "sensitivity_stage_attribution": stage_attribution,
        "snapshot": {"atomic": False, "candidate_record_paths": len(paths),
                     "audit_elapsed_seconds": time.monotonic() - started,
                     "safe_to_rerun": True,
                     "incomplete": bool(problems or total["open_tool_reservations"] or request_counts["open_backend_request_records"] or request_counts["open_search_request_slots"])},
        "definitions": {
            "tool_job": "One canonical result at its actual run directory, identified by directory plus input/job digest. Same digest in separate actual run directories is separate work.",
            "subprocess": "A directly recorded tool or build-wrapper invocation. Yosys/ABC children and subprocesses spawned internally by scripts are not separately instrumented.",
            "synthesis_job": "One completed, failed or timed-out canonical job whose specification.kind is synthesis or architecture_synthesis; not every verification/timing subprocess or evaluation request.",
            "known_elapsed_wall_seconds_sum": "Sum of recorded per-job elapsed wall durations, including failures/timeouts and wrapper overhead. Concurrent durations may overlap. This is neither total campaign wall duration nor CPU seconds.",
            "reservation": "An incomplete retained job, possibly still active. Outcome, completed subprocess count and elapsed duration are unknown; logged COMMAND lines show launch attempts only.",
            "source_preparation": "All retained upstream-source elaboration and preparation attempts, including rejected/excluded sources; this bucket does not certify authentic-training admission.",
            "sensitivity": "New leaf-job receipts in canonical sensitivity cases/ledgers override shared-cache location only when they match the canonical job count. Reused synthesis/verification/default evidence retains original attribution. Missing receipts leave explicit uncertainty. An empty bucket means no attributable retained evidence, not free future work.",
        },
        "unmeasured_effort": [
            "Unrecorded downloads, source discovery, manual source preparation and failed/overwritten build attempts.",
            "Toolchain installation/builds, version discovery probes, and internal child processes unless independently recorded in this run tree.",
            "Engineering, testing and model training effort are outside this EDA-tool ledger; no zero-cost claim is made.",
            "CPU time, machine energy and whole-campaign wall duration are not measured by these job records.",
            "Files outside the requested run tree and repeated embedded summaries are not charged to this run.",
        ],
        "new_tool_invocations_by_audit": 0,
        "artifacts": {"json": str(root / "audit/tool-costs.json"), "csv": str(root / "audit/tool-costs.csv")},
    }
    if write:
        columns = ("record_type", "category", "relative_run_dir", "job_id", "kind", "status", "synthesis_job",
                   "subprocess_invocations", "logged_launch_attempts", "elapsed_wall_seconds", "elapsed_source",
                   "counting_basis", "evidence", "original_category", "stage_receipts", "uncertainty")
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in result["jobs"]:
            writer.writerow({**row, "uncertainty": "; ".join(row["uncertainty"]),
                             "stage_receipts": json.dumps(row.get("stage_receipts", []), sort_keys=True)})
        _atomic_write(root / "audit/tool-costs.csv", stream.getvalue())
        _atomic_write(root / "audit/tool-costs.json", json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return result
