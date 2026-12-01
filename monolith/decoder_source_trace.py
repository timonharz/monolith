"""Probe unchanged RTL behind a selected authentic training observation.

The testbench is verification scaffolding. It is never a training record or
an executable substitute for the decoder's candidate. Selection happens before
calling this module; the probe cannot choose a more convenient neighbour.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path
import re

from .datapath_trace import _freeze, witness
from .real_eda import simulate_iverilog


PINS = {
    "nvdla_cmac": "1a65f1f5b48268accaa47c95f95c2601918be095",
    "voldemoriarty_matmul": "98c598fd343725207f82c72c3a7496a886b650f9",
}
RTL_HASHES = {
    "nvdla_cmac": "f6af88ea20dc4b98776d5afea892f415bf5cce8f690aaf53e2d933061da37c51",
    "voldemoriarty_matmul": "417df0f5d4697b0b29a6ae41918ae13ee041ad8be82de9230d2beaf7697b713b",
}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _probes(before, after):
    columns = ["edge"] + list(before) + list(after)
    def sample(label, expression):
        control = "valid" in label or label.removesuffix("_before").removesuffix("_after") in {"en", "clr", "sr", "sr_regNextWhen"}
        return f"{'$unsigned' if control else '$signed'}({expression})"
    declarations = "\n".join(f"integer snap_{i};" for i in range(len(before)))
    capture = "\n".join(f"snap_{i}={sample(label, expr)};" for i, (label, expr) in enumerate(before.items()))
    values = ["edge_index"] + [f"snap_{i}" for i in range(len(before))]
    values += [sample(label, expr) for label, expr in after.items()]
    display = '$display("SRCTRACE,' + ','.join('%0d' for _ in values) + '",' + ','.join(values) + ');'
    return columns, declarations, capture, display


def _nvdla_tb():
    before = {f"product_{i}_before": f"dut.mout_{i}" for i in range(8)}
    before.update(sum_before="dut.sum_out", input_valid_before="valid", output_valid_before="result_valid")
    before.update({f"d{i}_before": f"dut.sum_out_d0_d{i}" for i in range(1, 4)})
    after = {f"d{i}_after": f"dut.sum_out_d0_d{i}" for i in range(1, 4)}
    after.update({f"d{i}_valid_after": f"dut.pp_pvld_d0_d{i}" for i in range(1, 4)})
    after.update(output_valid_after="result_valid", output_after="result")
    columns, declarations, capture, display = _probes(before, after)
    tb = f'''`timescale 1ns/1ps
module training_source_witness_tb;
reg clk=0; always #5 clk=~clk;
reg [63:0] a=0,b=0; reg [7:0] valid=0;
wire [18:0] result; wire result_valid;
NV_NVDLA_CMAC_CORE_mac dut(.nvdla_core_clk(clk),.nvdla_wg_clk(clk),
 .nvdla_core_rstn(1'b1),.cfg_is_wg(1'b0),.cfg_reg_en(1'b0),
 .dat_actv_data(a),.dat_actv_nz(8'h0f),.dat_actv_pvld(valid),
 .wt_actv_data(b),.wt_actv_nz(8'h0f),.wt_actv_pvld(valid),
 .mac_out_data(result),.mac_out_pvld(result_valid));
integer edge_index=0, sent=0, checked=0; reg monitor=0;
{declarations}
initial begin
 $dumpfile("source_witness.vcd"); $dumpvars(0,training_source_witness_tb);
 // Original CMAC valid/data pipelines have no reset. Flush invalid cycles.
 repeat(4) @(negedge clk);
 monitor=1;
 for(sent=0;sent<16;sent=sent+1) begin
  a=(sent<4) ? 64'h0000000004030201 : 0;
  b=(sent%4==0) ? 64'h0000000008070605 : 0;
  valid=8'h0f; @(negedge clk);
 end
 valid=0; repeat(5) @(negedge clk);
 $fatal(1,"SOURCE_WITNESS_TIMEOUT");
end
always @(posedge clk) if(monitor) begin
 {capture}
 #1;
 {display}
 if(result_valid===1'b1) begin
  if($signed(result)!==(checked==0 ? 70 : 0)) $fatal(1,"SOURCE_WITNESS_MISMATCH");
  checked=checked+1;
  if(checked==16) begin $display("SOURCE_WITNESS_PASS"); $finish; end
 end
 edge_index=edge_index+1;
end
initial begin #100000; $fatal(1,"SOURCE_WITNESS_TIMEOUT"); end
endmodule
'''
    return tb, columns, before, after


def _vold_tb():
    prefix = "dut.pe_1_.macs_0_0_mac_impl_"
    before = {name+"_before": prefix+name for name in ("en", "a", "b", "ar", "br", "mr", "adder", "or", "clr", "sr", "sr_regNextWhen")}
    before.update(product_before="dut.pe_1_._zz_84_", output_valid_before="streamR_valid",
                  output_decoded_before="unswap32(streamR_payload)")
    after = {name+"_after": prefix+name for name in ("ar", "br", "mr", "adder", "or")}
    after.update(result_storage_after="dut.resultStream_results_0", output_valid_after="streamR_valid",
                 output_decoded_after="unswap32(streamR_payload)")
    columns, declarations, capture, display = _probes(before, after)
    tb = f'''`timescale 1ns/1ps
module training_source_witness_tb;
reg clk=0; always #5 clk=~clk;
reg reset=1,streamA_valid=0,streamB_valid=0,streamR_ready=1;
reg [15:0] streamA_payload=0,streamB_payload=0;
wire streamA_ready,streamB_ready,streamR_valid;
wire [31:0] streamR_payload;
PeStream dut(.*);
// This checked-in upstream top is native 5x5, unsigned16->32, byte-swapped IO.
// Zero pad the positive 4x4 witness; do not regenerate or modify the source.
function [15:0] swap16(input [15:0] value); swap16={{value[7:0],value[15:8]}}; endfunction
function [31:0] unswap32(input [31:0] value);
 unswap32={{value[7:0],value[15:8],value[23:16],value[31:24]}};
endfunction
reg [15:0] aa[0:24],bb[0:24];
integer sent_a=0,sent_b=0,checked=0,edge_index=0,i;
reg monitor=0,seen_valid; reg [31:0] seen_output;
{declarations}
initial begin
 $dumpfile("source_witness.vcd"); $dumpvars(0,training_source_witness_tb);
 for(i=0;i<25;i=i+1) begin aa[i]=0;bb[i]=0;end
 aa[0]=1;aa[1]=2;aa[2]=3;aa[3]=4;
 bb[0]=5;bb[5]=6;bb[10]=7;bb[15]=8;
 repeat(3) @(negedge clk);
 reset=0; monitor=1;
 while(sent_a<25 || sent_b<25) begin
  streamA_valid=sent_a<25; streamB_valid=sent_b<25;
  streamA_payload=(sent_a<25) ? swap16(aa[sent_a]) : 0;
  streamB_payload=(sent_b<25) ? swap16(bb[sent_b]) : 0;
  @(posedge clk);
  if(streamA_valid && streamA_ready) sent_a=sent_a+1;
  if(streamB_valid && streamB_ready) sent_b=sent_b+1;
  @(negedge clk);
 end
 streamA_valid=0;streamB_valid=0;
end
always @(posedge clk) if(monitor) begin
 {capture}
 seen_valid=streamR_valid;seen_output=unswap32(streamR_payload);
 #1;
 {display}
 if(seen_valid===1'b1) begin
  if(seen_output!==(checked==0 ? 70 : 0)) $fatal(1,"SOURCE_WITNESS_MISMATCH");
  checked=checked+1;
  if(checked==25) begin $display("SOURCE_WITNESS_PASS"); $finish; end
 end
 edge_index=edge_index+1;
 if(edge_index>=256) $fatal(1,"SOURCE_WITNESS_TIMEOUT");
end
initial begin #100000; $fatal(1,"SOURCE_WITNESS_TIMEOUT"); end
endmodule
'''
    return tb, columns, before, after


def run_training_source_witness(record, directory):
    """Execute the selected observation's original source and retain all evidence.

    Caller must establish membership in the checkpoint training set and choose
    the nearest observation using its frozen metric before invoking this.
    """
    provenance = record["provenance"]
    family = provenance["family"]
    if (record.get("mode") != "observed" or record.get("split") != "train"
            or not record.get("training_eligible") or provenance.get("authentic_source") is not True
            or provenance.get("augmentation") is not False or record.get("program")):
        raise ValueError("Source witness requires an admitted authentic training observation")
    if family not in PINS or provenance.get("source_commit") != PINS[family]:
        raise ValueError("No source probe audited for this exact source pin")
    for key in ("source_manifest", "source_preparation"):
        if _sha(provenance[key+"_path"]) != provenance[key+"_sha256"]:
            raise ValueError(f"Changed source identity: {key}")
    for item in provenance["source_files"]:
        if _sha(item["path"]) != item["sha256"]:
            raise ValueError(f"Changed original source: {item['path']}")
    if _sha(provenance["hierarchical_json"]) != provenance["hierarchical_json_sha256"]:
        raise ValueError("Changed source elaboration behind training observation")
    if family == "nvdla_cmac":
        original = next(Path(item["path"]) for item in provenance["source_files"]
                        if item["relative_path"] == "vmod/nvdla/cmac/NV_NVDLA_CMAC_CORE_mac.v")
        source_root = original.parents[3]
        rtl = source_root / "derived/nv_small_cmac/NV_NVDLA_CMAC_CORE_mac.v"
        build_path = rtl.with_name("build.json")
        build = json.loads(build_path.read_text())
        if _sha(rtl) != build["output_sha256"][rtl.name]:
            raise ValueError("Changed original NVDLA generator output")
        tb, columns, before, after = _nvdla_tb()
        native = {"module": "NV_NVDLA_CMAC_CORE_mac", "configuration": "nv_small, USE_DESIGNWARE=0",
                  "input_width": 8, "signed": True, "result_width": 19,
                  "native_lanes": 8, "active_lanes": 4, "checked_outputs": 16,
                  "adaptation": "Testbench schedules 16 dots, pads unused four lanes with zero; source unchanged."}
    else:
        rtl = next(Path(item["path"]) for item in provenance["source_files"] if item["relative_path"] == "PeStream.v")
        tb, columns, before, after = _vold_tb()
        native = {"module": "PeStream", "input_width": 16, "signed": False, "result_width": 32,
                  "native_matrix_size": 5, "checked_outputs": 25,
                  "adaptation": "Positive 4x4 witness zero-padded to original native 5x5; TB encodes/decodes original byte-swapped ports.",
                  "limitation": "Positive-domain organizational witness only; not an original signed-INT8 4x4 correctness claim."}
    if _sha(rtl) != RTL_HASHES[family]:
        raise ValueError("Source RTL differs from the exact version audited for these probes")
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    saved_rtl = directory / "original_source.v"
    _freeze(saved_rtl, rtl.read_text())
    _freeze(directory / "witness_tb.sv", tb)
    _freeze(directory / "inputs.json", json.dumps(witness(), indent=2, sort_keys=True)+"\n")
    identity = {"selected_observation_id": record.get("observation_id", record.get("view_id")),
                "selected_source_group": record.get("source_group"), "source_commit": PINS[family],
                "family": family, "original_rtl_path": str(rtl), "original_rtl_sha256": _sha(rtl),
                "copied_rtl_sha256": _sha(saved_rtl), "training_provenance": provenance,
                "native_contract": native, "bench_sha256": _sha(directory / "witness_tb.sv")}
    _freeze(directory / "source_identity.json", json.dumps(identity, indent=2, sort_keys=True)+"\n")
    simulation = simulate_iverilog([saved_rtl, directory/"witness_tb.sv"], "training_source_witness_tb",
        directory/"simulation", expected_marker="SOURCE_WITNESS_PASS", timeout=60)
    runtime = Path(simulation["log_path"]).read_text().rsplit("COMMAND ", 1)[-1].partition("\n")[2]
    raw = [line.removeprefix("SRCTRACE,").split(",") for line in runtime.splitlines() if line.startswith("SRCTRACE,")]
    rows = [{key: int(value) if re.fullmatch(r"-?\d+", value) else value for key,value in zip(columns,row)} for row in raw]
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=columns)
    writer.writeheader(); writer.writerows(rows)
    (directory/"trace.csv").write_text(out.getvalue())
    if family == "nvdla_cmac":
        relevant = [row for row in rows if row["product_0_before"] == 5 or any(row[f"d{i}_after"] == 70 for i in range(1,4))]
        organization = "Four active products are added combinationally in sum_out; the complete 70 crosses three 19-bit pipeline registers. No recurrent partial accumulator."
        trace_validated = (any([row[f"product_{i}_before"] for i in range(8)] == [5,12,21,32,0,0,0,0]
                              and row["sum_before"] == 70 for row in rows)
                           and all(any(row[f"d{i}_after"] == 70 for row in rows) for i in range(1,4)))
        published = next((row["output_after"] for row in rows if row["output_valid_after"] == 1), None)
        partial_sum_location = None
    else:
        relevant = [row for row in rows if row["en_before"] == 1 and row["mr_before"] in (5,12,21,32)]
        organization = "One physical local MAC adds mr to feedback or and writes adder on enabled edges; ar/br and mr are input/product pipeline registers. The completed result is later captured in resultStream_results_0."
        trace_validated = ([(row["or_before"],row["mr_before"],row["adder_after"]) for row in relevant]
                           == [(0,5,5),(5,12,17),(17,21,38),(38,32,70)]
                           and any(row["result_storage_after"] == 70 for row in rows))
        published = next((row["output_decoded_before"] for row in rows if row["output_valid_before"] == 1), None)
        partial_sum_location = "dut.pe_1_.macs_0_0_mac_impl_adder"
    result = {"status": "pass" if simulation["simulation_passed"] and trace_validated else "failed", "simulation": simulation,
              "selected_observation_id": identity["selected_observation_id"], "family": family,
              "native_contract": native, "source_identity": str(directory/"source_identity.json"),
              "csv": str(directory/"trace.csv"), "rows": rows, "relevant_observed_rows": relevant,
              "probe_bindings": {"before": before, "after": after}, "organization": organization,
              "expected_output": 70, "observed_output": published, "expected_products": [5,12,21,32],
              "trace_validated": trace_validated, "partial_sum_register": partial_sum_location,
              "scope": "Finite execution of unchanged source; testbench observations do not fill unknown source schedules in the training graph.",
              "sampling": "before values sampled immediately before clock NBA; after values sampled 1 ns later; edges start at first stimulus cycle.",
              "formal_proof": False}
    (directory/"result.json").write_text(json.dumps(result, indent=2, sort_keys=True)+"\n")
    return result
