"""Independent mathematical round oracle and clocked native/final-map simulations."""
import argparse
import hashlib
import random
from pathlib import Path
from prepare_sources import EDA,checked,execute,read,ref,save,RUN

MASK=(1<<64)-1
RC=(0x0000000000000001,0x0000000000008082,0x800000000000808a,0x8000000080008000,
    0x000000000000808b,0x0000000080000001,0x8000000080008081,0x8000000000008009,
    0x000000000000008a,0x0000000000000088,0x0000000080008009,0x000000008000000a,
    0x000000008000808b,0x800000000000008b,0x8000000000008089,0x8000000000008003,
    0x8000000000008002,0x8000000000000080,0x000000000000800a,0x800000008000000a,
    0x8000000080008081,0x8000000000008080,0x0000000080000001,0x8000000080008008)


def rot(x,n):return ((x<<n)|(x>>(64-n if n else 64)))&MASK


def round_oracle(state,rc):
    a=[[state>>(64*(24-(5*y+x)))&MASK for y in range(5)] for x in range(5)]
    parity=[a[x][0]^a[x][1]^a[x][2]^a[x][3]^a[x][4] for x in range(5)]
    correction=[parity[(x-1)%5]^rot(parity[(x+1)%5],1) for x in range(5)]
    theta=[[a[x][y]^correction[x] for y in range(5)] for x in range(5)]
    offsets=[[0]*5 for _ in range(5)];x,y=1,0
    for t in range(24):offsets[x][y]=((t+1)*(t+2)//2)%64;x,y=y,(2*x+3*y)%5
    b=[[0]*5 for _ in range(5)]
    for x in range(5):
        for y in range(5):b[y][(2*x+3*y)%5]=rot(theta[x][y],offsets[x][y])
    c=[[b[x][y]^((~b[(x+1)%5][y])&b[(x+2)%5][y]) for y in range(5)] for x in range(5)]
    c[0][0]^=rc&0x800000008000808b
    return sum((c[x][y]&MASK)<<(64*(24-(5*y+x))) for x in range(5) for y in range(5))


def check_oracle():
    checks=[]
    for message in [b"",b"Monolith real hardware",bytes(range(100))]:
        padded=message+b"\x06"+b"\0"*(134-len(message))+b"\x80"
        state=sum(int.from_bytes(padded[8*i:8*(i+1)],"little")<<(64*(24-i)) for i in range(17))
        for rc in RC:state=round_oracle(state,rc)
        digest=b"".join(((state>>(64*(24-i)))&MASK).to_bytes(8,"little") for i in range(4))
        expected=hashlib.sha3_256(message).digest()
        if digest!=expected:raise ValueError("Independent Keccak oracle failed SHA3-256 cross-check")
        checks.append({"message_sha256":hashlib.sha256(message).hexdigest(),"sha3_256":digest.hex()})
    return checks


def vectors(out):
    out.mkdir(parents=True,exist_ok=False);checks=check_oracle();rng=random.Random(20261208);words=[];accepted=0;consecutive=0;previous=False
    resets={0,1,17,18,63,127,128,255}
    for i in range(256):
        rst=int(i in resets);valid=int(i%5!=0);state=rng.getrandbits(1600);rc=rng.getrandbits(64)
        expected=round_oracle(state,rc);words.append((rst<<3265)|(valid<<3264)|(state<<1664)|(rc<<1600)|expected)
        accept=bool(valid and not rst);accepted+=accept;consecutive+=bool(previous and accept);previous=accept
    target=out/"vectors.hex";target.write_text("".join(f"{word:0817x}\n" for word in words))
    result={"status":"oracle_crosschecked","driver":ref(Path(__file__)),"vectors":ref(target),"cycles":256,"accepted":accepted,
            "consecutive_accepted_pairs":consecutive,"reset_cycles":sorted(resets),"sha3_crosschecks":checks,
            "scope":"Arbitrary one-round transactions using the upstream seven-bit round-constant interface."}
    save(out/"result.json",result);return result


def parse_simulation(log,exit_code):
    if "_COUNTEREXAMPLE" in log:
        return "counterexample"
    if exit_code==0 and "PASSED 256 cycles accepted=198" in log and "REJECTED" not in log:
        return "passed"
    return "unresolved"


def simulate(folder,files,vector_file,physical_binary=None,mutant=False):
    folder.mkdir(parents=True,exist_ok=False)
    if physical_binary:
        script=folder/"export.ys"
        script.write_text(f'read_json "{physical_binary}"\nwrite_verilog -noattr simulation.v\n')
        job=execute([EDA/"yosys","-s",script.name],folder,"export.log",30)
        if job["exit_code"]:raise ValueError("Physical simulation model export failed")
        files=[folder/"simulation.v"]
    tb=folder/"tb.sv"
    checked_data="(state_out ^ (out_valid ? 1600'd1 : 1600'd0))" if mutant else "state_out"
    tb.write_text(f"""module tb;
reg clk=0,rst=1,in_valid=0;reg [1599:0] state_in=0;reg [63:0] round_const=0;
wire in_ready,out_valid;wire [1599:0] state_out;reg [3265:0] vectors[0:255];integer i,accepted=0,failures=0;
sha3_round_pipeline dut(.clk(clk),.rst(rst),.in_valid(in_valid),.state_in(state_in),.round_const(round_const),
 .in_ready(in_ready),.out_valid(out_valid),.state_out(state_out));
initial begin
 $readmemh("{vector_file}",vectors);
 for(i=0;i<256;i=i+1) begin
  clk=0;rst=vectors[i][3265];in_valid=vectors[i][3264];state_in=vectors[i][3263:1664];round_const=vectors[i][1663:1600];
  #5;clk=1;#1;
  if(in_ready!==!rst || out_valid!==(in_valid&&!rst)) begin failures=failures+1;if(failures==1) $display("HANDSHAKE_COUNTEREXAMPLE %0d",i);end
  if({checked_data}!==vectors[i][1599:0]) begin failures=failures+1;if(failures==1) $display("ROUND_COUNTEREXAMPLE %0d",i);end
  if(out_valid) accepted=accepted+1;
  #4;clk=0;
 end
 if(failures==0 && accepted==198) $display("PASSED 256 cycles accepted=%0d",accepted);
 else $display("REJECTED failures=%0d accepted=%0d",failures,accepted);
 $finish;
end
endmodule
""")
    if physical_binary:
        job=execute([EDA/"verilator","--binary","--timing","--top-module","tb","-Wno-fatal","-j","4",
            "--Mdir",(folder/"obj_dir").resolve(),*files,tb],folder,"build.log",180)
        executable=(folder/"obj_dir/Vtb").resolve()
        command=[executable]
        backend="verilator"
    else:
        job=execute([EDA/"iverilog","-g2012","-s","tb","-o","simulation.vvp",*files,tb],folder,"build.log",60)
        command=[EDA/"vvp","simulation.vvp"]
        backend="icarus"
    if job["exit_code"]:raise ValueError("Simulation compile failed")
    run=execute(command,folder,"simulation.log",30);log=(folder/"simulation.log").read_text()
    status=parse_simulation(log,run["exit_code"])
    result={"status":status,"driver":ref(Path(__file__)),"build":job,"run":run,"testbench":ref(tb),
        "sources":[ref(p) for p in files],"physical_binary":ref(physical_binary) if physical_binary else None,
        "vectors":ref(vector_file),"mutant":mutant,"mutation_active_only_when_valid":mutant,"backend":backend,"cycles":256}
    save(folder/"result.json",result)
    if status!=("counterexample" if mutant else "passed"):raise ValueError("Independent round simulation failed")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True);a=p.parse_args();vectors(a.out.resolve())
