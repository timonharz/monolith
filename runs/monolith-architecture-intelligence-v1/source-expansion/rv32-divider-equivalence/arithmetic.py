"""Prove the arithmetic that composes the checked 32-bit hardware digit transitions."""
import argparse
import re
from pathlib import Path
from models import EDA, HERE, checked, execute, read, ref, save


def integer_cases():
    declare = "\n".join(f"(declare-const {n} Int)" for n in ("A","B","R","T","Q","P","M","U","V","S"))
    cases = {}
    for e in (0, 1):
        trial = "(>= R T)" if e else "(< R T)"
        rem = "(- R T)" if e else "R"
        premise = f"(and (> B 0) (> M 0) (= T (* B M)) (<= 0 R) (< R (* 2 T)) {trial})"
        # PicoRV32 accumulates already-weighted quotient bits. CVA6 appends a digit to its prefix.
        pico = f"(= (+ (* B Q) R) (+ (* B (+ Q (* {e} M))) {rem}))"
        cva = f"(= (+ (* 2 T P) R) (+ (* T (+ (* 2 P) {e})) {rem}))"
        cases[f"digit_{e}_conserves_both_forms"] = (f"(and {premise} (not (and {pico} {cva} (<= 0 {rem}) (< {rem} T))))", "unsat")
    cases["pico_initial_bound"] = ("(and (<= 0 A) (< A 4294967296) (> B 0) (<= B 4294967295) "
        "(not (and (< A (* 2 2147483648 B)) (< (* 2147483648 B) 9223372036854775808))))", "unsat")
    # Two distinct quotient/remainder pairs cannot both satisfy the defining Euclidean constraints.
    cases["quotient_uniqueness"] = ("(and (> B 0) (<= 0 R) (< R B) (<= 0 S) (< S B) "
        "(>= U 0) (>= V 0) (= (+ (* B U) R) (+ (* B V) S)) (or (distinct U V) (distinct R S)))", "unsat")
    cases["bad_subtraction_counterexample"] = ("(and (> T 0) (>= R T) (< R (* 2 T)) (not (= R (+ T R))))", "sat")
    for k in range(32):
        m = 1 << k
        prefix_limit = 1 << (31-k)
        next_statement = f"(= (* 2 {m//2} B) (* {m} B))" if k else "(= (* 1 B) B)"
        cases[f"digit_{k:02d}_schedule_and_word_width"] = (f"(and (> B 0) (<= B 4294967295) (<= 0 P) (< P {prefix_limit}) "
                 f"(not (and {next_statement} (< (+ (* 2 P) 1) 4294967296) (< (+ (* 2 {m} P) {m}) 4294967296))))", "unsat")
    return "QF_NIA", declare, cases


def word_cases():
    decl = """
(declare-const a (_ BitVec 32)) (declare-const b (_ BitVec 32)) (declare-const q (_ BitVec 32))
(declare-const r (_ BitVec 32)) (declare-const signed_op Bool) (declare-const is_rem Bool)
(define-fun na () Bool (and signed_op (= ((_ extract 31 31) a) #b1)))
(define-fun nb () Bool (and signed_op (= ((_ extract 31 31) b) #b1)))
(define-fun zero () Bool (= b #x00000000))
(define-fun minus1 () Bool (and nb (= b #xffffffff)))
(define-fun ma () (_ BitVec 32) (ite na (bvneg a) a))
(define-fun code ((v (_ BitVec 32)) (s Bool)) (_ BitVec 32) (ite s (bvneg v) v))
(define-fun cov ((v (_ BitVec 32)) (p (_ BitVec 32))) (_ BitVec 32)
  (code (ite is_rem (ite minus1 #x00000000 (code v nb)) (ite zero #xffffffff (ite minus1 (code v nb) p)))
        (ite zero (and is_rem na) (ite minus1 na (xor na nb)))))
(define-fun pico ((v (_ BitVec 32)) (p (_ BitVec 32))) (_ BitVec 32)
  (code (ite is_rem v p) (ite is_rem na (and (xor na nb) (not zero)))))
(define-fun answer ((v (_ BitVec 32)) (p (_ BitVec 32))) (_ BitVec 32)
  (ite is_rem (code v na) (code p (xor na nb))))
"""
    cases = {"ordinary_signed_result": ("(and (not zero) (not minus1) (or (distinct (cov r q) (answer r q)) "
                                        "(distinct (pico r q) (answer r q))))", "unsat"),
             "zero_divisor": ("(and zero (let ((gold (ite is_rem a #xffffffff))) "
                              "(or (distinct (cov ma #x00000000) gold) (distinct (pico ma #xffffffff) gold))))", "unsat"),
             "negative_one_including_overflow": ("(and minus1 (let ((gold (ite is_rem #x00000000 (bvneg a)))) "
                         "(or (distinct (cov ma #x00000000) gold) (distinct (pico #x00000000 ma) gold))))", "unsat"),
             "smaller_dividend_early_exit": ("(and (not zero) (not minus1) "
                              "(distinct (cov ma #x00000000) (ite is_rem a #x00000000)))", "unsat"),
             "wrong_sign_counterexample": ("(and signed_op na (not nb) (not zero) (not is_rem) "
                              "(distinct (answer r q) q))", "sat")}
    for k in range(32):
        m = 1 << k
        lo = f"#x{m-1:08x}"
        bit = f"#x{m:08x}"
        prev = f"#x{2*m-1:08x}"
        cases[f"pico_weight_{k:02d}"] = (f"(and (= (bvand q {prev}) #x00000000) (not (and "
              f"(= (bvand q {bit}) #x00000000) (= (bvor q {bit}) (bvadd q {bit})) "
              f"(bvuge (bvadd q {bit}) q) (= (bvand (bvor q {bit}) {lo}) #x00000000) (= (bvand q {lo}) #x00000000))))", "unsat")
    return "QF_BV", decl, cases


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    steps = a.steps.resolve() / "result.json"
    if read(steps)["status"] != "passed":
        raise ValueError("Hardware digit obligations are incomplete")
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    result = {"driver": ref(Path(__file__)), "hardware_steps": ref(steps), "groups": {}}
    for group, (logic, decl, cases) in (("naturals",integer_cases()),("word_signs_and_masks",word_cases())):
        path = out / (group+".smt2")
        query = [f"(set-logic {logic})", decl]
        for name,(violation, expected) in cases.items():
            query += [f'(echo "{name}")', "(push 1)", f"(assert {violation})", "(check-sat)", "(pop 1)"]
        path.write_text("\n".join(query) + "\n(exit)\n")
        record = {"query": ref(path), "expected": {n:s for n,(_,s) in cases.items()}, "solvers": {}}
        for tool in ("z3", "cvc5"):
            flags = ["-T:30"] if tool == "z3" else ["--incremental","--tlimit-per=4000"]
            sol = execute([EDA / tool, *flags, path.name], out, group+"-"+tool+".log", 40)
            lines = (out / sol["log"]).read_text().splitlines()
            observations = {}
            for i,line in enumerate(lines[:-1]):
                label = line.strip('" ')
                if label in cases and re.fullmatch("sat|unsat|unknown",lines[i+1]):
                    observations[label] = lines[i+1]
            record["solvers"][tool] = {"job": sol, "log": ref(out / sol["log"]), "observed": observations,
                                      "passed": sol["status"]=="finished" and observations==record["expected"]}
        result["groups"][group] = record
    result["status"] = "passed" if all(s["passed"] for g in result["groups"].values() for s in g["solvers"].values()) else "unresolved"
    save(out / "result.json", result)
    print(result["status"], {k: len(v["expected"]) for k,v in result["groups"].items()})


if __name__ == "__main__":
    main()
