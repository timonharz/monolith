"""Fill only the unevaluated members of the two frozen menus and audit the complete census."""
import argparse
import json
import sys
import time
from pathlib import Path

from audit import read, require, validate_case
from edits import DOMAIN as CRC_DOMAIN, HERE, checked, key, ref, save
from physical import evaluate as evaluate_crc

RUN = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "uart-source-comparison"))
sys.path.insert(0, str(RUN / "training"))
from audit_search import check_campaign
from build_verified_search_outcomes import candidate_graph, load_replayed, metrics
from evaluate_width import emit, evaluate as evaluate_uart
from search_widths import DOMAIN as UART_DOMAIN


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--selected", type=Path, required=True, help="Audited export of the original prospective outcomes")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    out = a.out.resolve()
    selected_file = a.selected.resolve() / "summary.json"
    selected = read(selected_file)
    require(selected["status"] == "verified" and selected["allowed_for_current_benchmark_training"] is False,
            "The sealed prospective dataset is required")
    previous = {r["id"]: r for r in map(json.loads, checked(selected["outcomes"]).read_text().splitlines())}
    pairs = {r["functional_task_group"]: r for r in map(json.loads, checked(selected["authentic_dataset"]).read_text().splitlines())}
    out.mkdir(parents=True, exist_ok=False)
    (out / "evaluations").mkdir()
    (out / "graphs").mkdir()
    report = {"driver": ref(Path(__file__)), "protocol": ref(HERE / "post-search-protocol.md"),
              "selected_dataset": ref(selected_file), "families": {}, "evaluations_charged_to_original_search": 0}
    save(out / "intake.json", report)
    start = time.monotonic()
    new = 0
    for family, domain in (("uart", UART_DOMAIN), ("crc", CRC_DOMAIN)):
        uart = family == "uart"
        _, campaign, frozen = load_replayed(checked(selected["families"][family]["original_and_replay"]))
        scored = read(checked(frozen["transformer_and_shared_graphs" if uart else "scores"]))
        ids = campaign["evaluated_widths" if uart else "evaluations"]
        if uart:
            baseline = read(checked(frozen["parent"]))["designs"]["lite"]
            base_points = [(24, baseline["metrics"]["area"], baseline["metrics"]["operating_period_ns"])]
            reference = next(c for c in pairs["uart_transmit_fixed_8n1"]["candidates"] if "lite" in c["candidate_id"])
        else:
            certs = read(checked(frozen["source_preflight"]))["candidates"]
            baseline = read(checked(frozen["incumbent_receipt"]))["candidates"]["LOOP"]
            parent_timing = read(checked(baseline["timing"]))
            base_points = campaign["incumbents"]
            reference = pairs["crc32_iso_hdlc_byte_stream"]["candidates"][0]
        cases = {}
        for choice in domain:
            name = str(choice) if uart else key(choice)
            id_ = family + "-" + name
            observed = name in ids
            obj = scored["candidates"][name]
            if observed:
                require(previous[id_]["physical_receipt"] == ids[name], "Primary export differs from the ledger")
                receipt = ids[name]
                case = read(checked(receipt))
                graph = previous[id_]["graph"]
                checked(graph)
            else:
                folder = out / "evaluations" / id_
                case = (evaluate_uart(folder, emit(choice), obj, baseline) if uart else
                        evaluate_crc(folder, choice, obj, certs[name], parent_timing))
                receipt = ref(folder / "result.json")
                sources = [case["source"], case["wrapper"]] if uart else case["sources"]
                graph = candidate_graph(case, obj, sources, reference, out / "graphs" / (id_ + ".json"))
                new += 1
                print("post-search", id_, case["status"], flush=True)
            validated = check_campaign(case, baseline) if uart else validate_case(case, parent_timing["constraints"])
            cases[name] = {"program": case["program"], "physical_receipt": receipt, "graph": graph,
                           "collected": "prospective_search" if observed else "post_search_census",
                           "status": case["status"], "metrics": metrics(case, uart) if validated is not None else None,
                           "runtime_seconds": case["elapsed_seconds"], "training_eligible": False}
        report["families"][family] = {"domain_size": len(domain), "incumbents": base_points, "cases": cases,
                                      "source_repository": reference["repository"], "source_commit": reference["source_commit"],
                                      "source_manifest": reference["source_manifest"], "technology": reference["technology"],
                                      "upstream_contract_sha256": reference["functional_contract_sha256"]}
    require(len(previous) + new == sum(f["domain_size"] for f in report["families"].values()), "Menu coverage mismatch")
    report.update(status="complete", elapsed_seconds=round(time.monotonic()-start, 3), new_hardware_evaluations=new)
    save(out / "result.json", report)
    print(new, "additional hardware evaluations, zero charged to the sealed searches")


if __name__ == "__main__":
    main()
