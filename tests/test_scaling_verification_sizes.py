"""Odd matrix dimensions exercise indexing; these are verifier-only fixtures."""
import importlib.util
from pathlib import Path
import pytest
from monolith.architecture_verification import independent_reference, stimulus_cases


@pytest.mark.parametrize("n",[1,3,5,7])
def test_odd_directed_vectors_are_complete_and_identity_is_exact(n):
    cases=stimulus_cases(n,11,2)
    assert len(cases)==10
    assert all(len(r[k])==n*n for r in cases for k in ("a","b","expected"))
    left=next(r for r in cases if r["name"]=="left_identity")
    right=next(r for r in cases if r["name"]=="right_identity")
    assert left["expected"]==left["b"] and right["expected"]==right["a"]
    assert independent_reference([-128]*(n*n),[-128]*(n*n),n)==[n*16384]*(n*n)


def test_even_stimulus_compatibility_with_frozen_verifier():
    path=Path(__file__).resolve().parents[1]/"runs/monolith-scaling-2x2/preparation/verifier-before-odd-size.py"
    if not path.exists():pytest.skip("Original verifier snapshot absent")
    # Resolve the original relative import as a module within monolith.
    spec=importlib.util.spec_from_file_location("monolith._scaling_old_verifier",path)
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    for n in (2,4,8):
        assert stimulus_cases(n,42,128)==old.stimulus_cases(n,42,128)


@pytest.mark.parametrize("n",[0,9,True,3.0])
def test_verifier_size_is_bounded_and_integral(n):
    with pytest.raises(ValueError):stimulus_cases(n)


@pytest.mark.parametrize("n",[3,5])
def test_odd_native_protocol_and_wrong_output_control(tmp_path,n):
    from monolith.real_eda import discover_toolchain
    from monolith.architecture_verification import verify_rtl
    if not discover_toolchain()["available"]:pytest.skip("Local native toolchain unavailable")
    path=Path(__file__).with_name("test_architecture_verification.py")
    spec=importlib.util.spec_from_file_location("_scaling_verifier_fixture",path)
    fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)
    for defect,expected in ((None,"pass"),("wrong_output","fail")):
        root=tmp_path/(defect or "correct");root.mkdir()
        rtl=fixture.fixture_rtl(root/"fixture.sv",size=n,defect=defect)
        result=verify_rtl([rtl],"verification_fixture",n,root/"native",samples=2,timeout=30)
        assert result["status"]==expected
        if expected=="pass":assert set(result["metrics"]["latency_cycles"])=={3}
