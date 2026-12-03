"""Pre-optimization split amendment after observing actual family counts."""
from pathlib import Path
from common import RUN, HERE, checked, read, ref, save
source = RUN / "dataset/encoder-structural-training-v4/manifest.json"
out = RUN / "dataset/encoder-structural-training-v5"
value = read(source)
assert value["input_records"] == value["unique_records"] == 360
for r in value["records"]:
    r["split"] = "validation" if any(a["family"] == "serv" for a in r["aliases"]) else "train"
value.update(derived_from=ref(source), driver=ref(Path(__file__)), protocol=ref(HERE / "protocol.md"),
    by_split={"train": 288, "validation": 72},
    split_policy="SERV structural validation (72 correlated views, one source family); UART and SHA3 absent. Historical checkpoint ancestry disclosed.")
assert sum(r["split"] == "train" for r in value["records"]) == 288
out.mkdir(parents=True, exist_ok=False)
save(out / "manifest.json", value)
