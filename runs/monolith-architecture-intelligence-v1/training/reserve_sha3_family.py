"""Pin independent SHA3 RTL without measuring it or adding it to training."""
import argparse
import json
import subprocess
from pathlib import Path
from build_n4_verified_v18 import read,ref,save

HERE=Path(__file__).resolve().parent;RUN=HERE.parent


def main(out):
    upstream=RUN/"source-expansion/heldout-freecores-sha3-v1/upstream"
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=upstream,text=True).strip()
    status=subprocess.check_output(["git","status","--porcelain"],cwd=upstream,text=True)
    if status:
        raise ValueError("Held-out source checkout changed")
    artifacts=[RUN/"dataset/manifest.json",RUN/"dataset/source-architecture/manifest.json",
        RUN/"dataset/verified-architecture-comparisons-v22/comparisons.jsonl",
        RUN/"dataset/verified-architecture-comparisons-v22/quality-audit.json",
        RUN/"dataset/verified-generated-search-outcomes-v2/outcomes.jsonl",
        RUN/"training/stage-a-pilot/summary.json",RUN/"training/source-architecture-conditioned-pilot/summary.json",
        RUN/"training/typed-edit-decoder-pilot/summary.json",
        RUN.parent/"monolith-v0.3/corpus/architectures.jsonl"]
    aliases=("freecores/sha3","homer hsing","homer.hsing","keccak","sha3")
    for path in artifacts:
        if any(s in path.read_text().lower() for s in aliases):
            raise ValueError(f"Prior source-family overlap in {path}")
    notice=(upstream/"NOTICE").read_text()
    if "Homer Hsing" not in notice or "Apache" not in notice:
        raise ValueError("Source attribution/license is missing")
    sources=[ref(p) for p in sorted(upstream.rglob("*.v"))]
    out.mkdir(parents=True,exist_ok=False)
    save(out/"reservation.json",{"status":"reserved_source_only","driver":ref(Path(__file__)),
        "repository":"https://github.com/freecores/sha3","project":"https://opencores.org/projects/sha3",
        "commit":commit,"author_group":"homer_hsing","license_spdx":"Apache-2.0",
        "license":ref(upstream/"LICENSE"),"notice":ref(upstream/"NOTICE"),"source_files":sources,
        "ancestry_audits":[ref(p) for p in artifacts],"searched_aliases":list(aliases),
        "structural_pretraining_overlap":False,"performance_training_overlap":False,
        "hardware_measurements":0,"training_eligible":False,"proposal_policy_sealed":False,
        "scope":"Independent source family reserved before the development ranking study; final search is not yet qualified."})
    print("Reserved FreeCores SHA3",commit,"source files",len(sources),"hardware measurements 0",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True);a=p.parse_args();main(a.out.resolve())
