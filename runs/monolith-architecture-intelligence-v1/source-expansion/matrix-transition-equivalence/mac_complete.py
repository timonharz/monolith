#!/usr/bin/env python3
"""Keep selector bypass paths consistent with the previously proved partial-product cut."""

import argparse
import json
import re
import shutil
from pathlib import Path

from mac_partition import property_hdl
from run import digest, save, solve


def consistent_inputs(hdl):
    decls=[]
    for axis in "ab":
        rid,cid=("i","k") if axis=="a" else ("k","j")
        for row in range(4):
            name=f"q_{axis}{row}"
            hdl,n=re.subn(r"input \[31:0\] "+name+r"\b","input [31:0] free_"+name,hdl)
            assert n==1
            chunks=[]
            for col in range(4):
                select=f"((q_{rid}_idx == 2'd{row}) && (q_{cid}_idx == 2'd{col}))"
                chunks.append(f"({select} ? {axis}_op : free_{name}[{8*(3-col)}+:8])")
            decls.append("wire [31:0] "+name+"={"+",".join(chunks)+"};")
    return hdl.replace("gate actual_map(", "\n".join(decls)+"\ngate actual_map(")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--partition",type=Path,required=True)
    p.add_argument("--models",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    evidence=json.loads((a.partition/"result.json").read_text())
    assert evidence["cases"]["all_taps"]["status"]==evidence["cases"]["other_fields"]["status"]=="proved"
    for file in ("gate.json","gold.json"):
        shutil.copyfile(a.partition/"arithmetic"/file,out/file)
    m=json.loads((out/"gate.json").read_text())["modules"]["gate"]
    matches=json.loads((a.partition/"proposed_cuts.json").read_text())
    result={"driver_sha256":digest(Path(__file__)), "partition_sha256":digest(a.partition/"result.json"),
            "cut_map_sha256":digest(out/"gate.json"),"cases":{}}
    for nibble in range(16):
        name=f"a_high_{nibble:02x}"
        h=consistent_inputs(property_hdl(m,matches,False,nibble))
        r=solve(out,name,h,35)
        result["cases"][name]={"status":r["status"],"receipt_sha256":digest(out/name/"result.json")}
        save(out/"result.json",result)
        if r["status"]!="proved": return


if __name__=="__main__":
    main()
