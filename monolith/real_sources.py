"""Pinned, provenance-preserving acquisition of authentic hardware source.

This module copies upstream bytes; it does not elaborate, modify, augment, or
generate RTL. Module tops are observations from four parent designs, not four
dozen independent architectures. EDA measurements belong in separate artifacts.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import tempfile
from typing import Callable
import urllib.request


MANIFEST_VERSION = "monolith-authentic-sources-v1"
PROJECTS = {
    "ibex": {"repo": "lowRISC/ibex", "commit": "f4515520c0045bb8ef1e72d46ed82499a6ac5f18",
             "license": "Apache-2.0", "license_paths": ["LICENSE", "NOTICE", "CREDITS.md"],
             "description": "Ibex RISC-V processor: selected original RTL blocks"},
    "picorv32": {"repo": "YosysHQ/picorv32", "commit": "ef203c2b0a3fb793280f5114941416c425c5b461",
                 "license": "ISC", "license_paths": ["COPYING"],
                 "description": "PicoRV32 processor, memory interfaces and arithmetic coprocessors"},
    "serv": {"repo": "olofk/serv", "commit": "f200eb2ed7b69ac1c6b8eddd47654522aeee5ce8",
             "license": "ISC", "license_paths": ["LICENSE"],
             "description": "SERV bit-serial RISC-V processor and its module hierarchy"},
    "aes": {"repo": "secworks/aes", "commit": "80dc4718e1dcbbdb4b0dd1bdb393d8f7b98981dc",
            "license": "BSD-2-Clause", "license_paths": ["LICENSE"],
            "description": "Iterative AES cryptographic accelerator and original testbenches"},
}

IBEX_TOPS = (
    "ibex_alu", "ibex_branch_predict", "ibex_compressed_decoder", "ibex_counter",
    "ibex_decoder", "ibex_fetch_fifo", "ibex_load_store_unit", "ibex_multdiv_fast",
    "ibex_multdiv_slow", "ibex_pmp", "ibex_register_file_ff", "ibex_register_file_fpga",
)
PICO_TOPS = ("picorv32", "picorv32_axi", "picorv32_axi_adapter", "picorv32_wb",
              "picorv32_pcpi_mul", "picorv32_pcpi_fast_mul", "picorv32_pcpi_div")
SERV_TOPS = ("serv_rf_top", "serv_top", "serv_alu", "serv_aligner", "serv_bufreg",
             "serv_bufreg2", "serv_compdec", "serv_csr", "serv_ctrl", "serv_decode",
             "serv_immdec", "serv_mem_if", "serv_rf_if", "serv_rf_ram", "serv_state")
AES_TOPS = ("aes", "aes_core", "aes_encipher_block", "aes_decipher_block",
            "aes_key_mem", "aes_sbox", "aes_inv_sbox")


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _blob_hash(data: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def _relative(path: str) -> PurePosixPath:
    value = PurePosixPath(path)
    if value.is_absolute() or not value.parts or ".." in value.parts or "\\" in path:
        raise ValueError(f"Source path must remain inside its project: {path!r}")
    return value


def _destination(root: Path, path: str) -> Path:
    value = root / _relative(path)
    resolved_root = root.resolve()
    if not value.resolve().is_relative_to(resolved_root):
        raise ValueError(f"Source path escapes its project through a symlink: {path!r}")
    return value


def _fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "Monolith-Real1-source-acquisition"})
    with urllib.request.urlopen(request, timeout=45) as response:
        data = response.read(4 * 1024 * 1024 + 1)
    if len(data) > 4 * 1024 * 1024:
        raise ValueError("Selected source file exceeds the 4 MiB acquisition limit")
    return data


def _acquire_file(root: Path, path: str, url: str, expected_blob: str, *,
                  allow_download: bool, fetch: Callable[[str], bytes] = _fetch) -> dict:
    destination = _destination(root, path)
    if destination.exists():
        data = destination.read_bytes()
        if _blob_hash(data) != expected_blob:
            raise ValueError(f"Existing source differs from pinned upstream bytes: {destination}")
    else:
        if not allow_download:
            raise FileNotFoundError(f"Pinned source is missing; acquisition requires network access: {destination}")
        data = fetch(url)
        if _blob_hash(data) != expected_blob:
            raise ValueError(f"Downloaded source does not match its pinned Git blob: {url}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=destination.parent,
                                         prefix=destination.name + ".", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(destination)
    return {"path": str(destination.resolve()), "relative_path": path,
            "sha256": hashlib.sha256(data).hexdigest(), "git_blob_sha1": expected_blob,
            "source_url": url, "bytes": len(data)}


def _designs(project: str, source: dict, files: dict[str, dict]) -> list[dict]:
    root = Path(source["source_root"])
    if project == "ibex":
        groups = [(top, ["rtl/ibex_pkg.sv", "rtl/ibex_cheriot_pkg.sv", f"rtl/{top}.sv"])
                  for top in IBEX_TOPS]
        includes = [root / "vendor/lowrisc_ip/ip/prim/rtl",
                    root / "vendor/lowrisc_ip/dv/sv/dv_utils"]
        dependencies = [row for name, row in files.items() if name.startswith("vendor/")]
    elif project == "picorv32":
        groups = [(top, ["picorv32.v"]) for top in PICO_TOPS]
        includes, dependencies = [], []
    elif project == "serv":
        paths = sorted(name for name in files if name.startswith("rtl/") and name.endswith(".v"))
        groups = [(top, paths) for top in SERV_TOPS]
        includes, dependencies = [], []
    elif project == "aes":
        paths = sorted(name for name in files if name.startswith("src/rtl/") and name.endswith(".v"))
        groups = [(top, paths) for top in AES_TOPS]
        includes, dependencies = [], []
    else:
        raise ValueError(project)
    designs = []
    for top, paths in groups:
        parameters = {}
        origin = "upstream default module parameters; no source augmentation"
        if top == "serv_rf_ram":
            # The leaf's placeholder width=0 is not a legal standalone RAM.
            # Use its actual instantiation in default serv_rf_top, not a sweep.
            parameters = {"width": 2, "csr_regs": 4}
            origin = ("upstream rtl/serv_rf_top.v default instance rf_ram: "
                      "RF_WIDTH=W*2=2, CSR_REGS=WITH_CSR*4=4; no source augmentation")
        provenance = {k: source[k] for k in ("source_id", "parent_design", "family", "split_group",
                       "repo_url", "repository_url", "commit", "license", "license_spdx",
                       "license_files", "source_root", "authenticity", "authentic_source",
                       "augmentation", "quality_tier", "evidence_tier")}
        designs.append({**provenance, "design_id": f"{project}__{top}", "top": top,
                        "source_files": [files[path] for path in paths],
                        "files": [files[path]["path"] for path in paths],
                        "dependency_files": dependencies,
                        "include_dirs": [str(p.resolve()) for p in includes],
                        "defines": ["SYNTHESIS=1"], "parameters": parameters,
                        "configuration_origin": origin,
                        "observation_unit": "module elaboration from a shared parent design",
                        "elaboration_status": "not_evaluated"})
    return designs


def source_catalog() -> dict:
    """Return independent copies of immutable source selections and identities."""
    return json.loads(json.dumps({key: {**value, "files": PINNED_FILES[key]}
                                  for key, value in PROJECTS.items()}))


def acquire_sources(run_dir: str | Path, source_ids: list[str] | None = None,
                    *, allow_download: bool = True) -> dict:
    """Acquire selected pinned sources beneath ``run_dir/sources``; resume safely.

    Bytes must match their immutable upstream Git blobs. Changed existing files
    are errors, never silently overwritten. The persistent manifest is stable
    across successful resumes; no source-to-performance labels are fabricated.
    """
    run_root = Path(run_dir).resolve()
    directory = run_root / "sources"
    if not directory.resolve().is_relative_to(run_root):
        raise ValueError("Source directory escapes run directory through a symlink")
    directory.mkdir(parents=True, exist_ok=True)
    selected = list(PROJECTS) if source_ids is None else list(source_ids)
    if not selected or len(selected) != len(set(selected)) or any(key not in PROJECTS for key in selected):
        raise ValueError("Select unique source IDs from " + ", ".join(PROJECTS))
    specification = {"version": MANIFEST_VERSION, "selected_sources": selected,
                     "catalog_sha256": _digest({key: source_catalog()[key] for key in selected})}
    destination = directory / "manifest.json"
    previous = json.loads(destination.read_text()) if destination.exists() else None
    if previous and previous.get("specification") != specification:
        raise ValueError("Existing source manifest has a different selection or revision; use another run directory")
    sources, designs = [], []
    for key in selected:
        info = PROJECTS[key]
        root = directory / key
        if not root.resolve().is_relative_to(directory.resolve()):
            raise ValueError(f"Source project escapes run directory through a symlink: {root}")
        files = {}
        for path, blob in PINNED_FILES[key].items():
            url = f"https://raw.githubusercontent.com/{info['repo']}/{info['commit']}/{path}"
            files[path] = _acquire_file(root, path, url, blob, allow_download=allow_download)
        source = {"source_id": key, "parent_design": key, "family": key, "split_group": key,
                  "repo_url": f"https://github.com/{info['repo']}",
                  "repository_url": f"https://github.com/{info['repo']}", "commit": info["commit"],
                  "license": info["license"], "license_spdx": info["license"],
                  "license_files": [files[p] for p in info["license_paths"]],
                  "source_root": str(root), "source_files": list(files.values()),
                  "description": info["description"],
                  "authenticity": "authentic_upstream_rtl", "authentic_source": True,
                  "augmentation": False, "quality_tier": "authentic_rtl", "evidence_tier": "authentic_rtl"}
        sources.append(source)
        designs.extend(_designs(key, source, files))
    result = {"specification": specification, "status": "acquired", "sources": sources,
              "designs": designs, "source_count": len(sources), "module_top_count": len(designs),
              "independent_parent_design_count": len(sources),
              "total_source_bytes": sum(f["bytes"] for s in sources for f in s["source_files"]),
              "manifest_path": str(destination), "measurement_labels": [],
              "interpretation": "Original upstream source only. Multiple tops, gates, and later graph windows are correlated observations from their parent design, not independent architecture examples. Tool elaboration, verification and measurement are separate evidence tiers."}
    if previous:
        if previous != result:
            raise ValueError("Source manifest metadata changed despite matching source revision; preserve the original manifest")
        return previous
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temporary.replace(destination)
    return result


# Immutable Git object IDs obtained from the pinned upstream repository trees.
# Kept in the Python package so installed CLI acquisition does not need a
# mutable branch lookup, a separate asset install, or a dataset service.
PINNED_FILES = {'aes': {'LICENSE': 'ed7986d51b755db3e6bc11d89ddcb58cf8e79a01',
         'README.md': 'b9441912329367b790e7b364dae2405fe5ab1fb9',
         'src/rtl/aes.v': 'a2a744ce9d90564e299557075953f1a27f5c906b',
         'src/rtl/aes_core.v': '030ffc24ba3062538eb6eddfa3da7c6aa59af716',
         'src/rtl/aes_decipher_block.v': '1e6745cb958d12314b2ceed1f58fe6b6c3a8600f',
         'src/rtl/aes_encipher_block.v': 'da24c1c5b943edd03b61fc8cbdd93bf9ef06458d',
         'src/rtl/aes_inv_sbox.v': 'c8a1ccc2788cc4f2bb1e23e00dd88d868fe852ad',
         'src/rtl/aes_key_mem.v': 'a6f684dbb4174697d997dca3983676218dcd4e00',
         'src/rtl/aes_sbox.v': '21bdecdfae52a85fd2eb9524277bc6305ca0fa11',
         'src/tb/tb_aes.v': 'ca562c44ecfb36899b268be0ba7f5d37f023f647',
         'src/tb/tb_aes_core.v': 'eb3c73e3555d18ec8fea76bf57f6c4c8a4767a2c',
         'src/tb/tb_aes_decipher_block.v': '577279dee11b97a9a89ebcc4c62dbff51f4f40eb',
         'src/tb/tb_aes_encipher_block.v': '82835e12a3ac11c5a6aeb0021c4764c855e27783',
         'src/tb/tb_aes_key_mem.v': '72a2e2ec0d2d1cfbb4a08630684f8772ff66248a'},
 'ibex': {'CREDITS.md': '4d0fbfb65fba59f48fc53e1b1aa28d25e768f3bf',
          'LICENSE': 'd645695673349e3947e8e5ae42332d0ac3164cd7',
          'NOTICE': '4e85a0b9e2fa359c30731ba175ac0b883d60664c',
          'README.md': '2789095c213bc87020820f8352d9b9bfbf848b6f',
          'rtl/ibex_alu.sv': '635506cad77967f273f497691bbbf34a5651da28',
          'rtl/ibex_branch_predict.sv': '87f838366b90d22ef2cdfbfe5177b3a1474487cc',
          'rtl/ibex_cheriot_ex.sv': 'ab5d1cb46f0553af6ffbefc67031debec3e029e7',
          'rtl/ibex_cheriot_pkg.sv': 'ca9bbff7067e5dfa0d900fb8b774b7236acb7f85',
          'rtl/ibex_compressed_decoder.sv': 'a06b4229b1cfd34b591fc12b6b7bcf6c92992291',
          'rtl/ibex_controller.sv': 'b9bd92349cf0ccfcd940f04d23d0bb82d556f944',
          'rtl/ibex_core.sv': '04aac9d0afe499745b67b1a61e75a4934e21c5ed',
          'rtl/ibex_counter.sv': '83b31dee0e62416571d677c68dc28d00f7b5db4a',
          'rtl/ibex_cs_registers.sv': 'b0322dc2df958f02ea9109212a2383b6ac2a4805',
          'rtl/ibex_csr.sv': '309a325f8b0bfd0bcf5e9ed219c4a2da24182b77',
          'rtl/ibex_decoder.sv': 'e4c817711644030eb797a9c8830602be79e74232',
          'rtl/ibex_dummy_instr.sv': '57026e92ad805207dd6336bca0eb2c8c0938d4f0',
          'rtl/ibex_ex_block.sv': 'e954fcff0d5e5a828532ad597717cb620a9e1ce3',
          'rtl/ibex_fetch_fifo.sv': '0fcf36cfef6246eef513af631a328221697439a6',
          'rtl/ibex_icache.sv': 'f0c439fcc7f4714584bf3a37b6ff248b6cc2ab03',
          'rtl/ibex_id_stage.sv': 'e685bfe97aafa2ac1d005deb42ba15cafa691eae',
          'rtl/ibex_if_stage.sv': '1da4c222f1c64beed3df331ece5b3bd9929e2734',
          'rtl/ibex_load_store_unit.sv': '19ef7b6774fb308845734b9c4801969c70d0f0bb',
          'rtl/ibex_lockstep.sv': '4bfd2cfb63247a1238e27954649b32ab52cc2f8a',
          'rtl/ibex_multdiv_fast.sv': '7f7f04636655f1f78461254f135dd71e22b3a0e8',
          'rtl/ibex_multdiv_slow.sv': '7f5c33259a5c2bf1ba40b8004ce7bb800fdd0630',
          'rtl/ibex_pkg.sv': '5fa205fa9c431f684df4064f3fb10e5a7ae9684f',
          'rtl/ibex_pmp.sv': '8b9b08d3eb6d54a1bf3cab246382acbbfd035cd4',
          'rtl/ibex_prefetch_buffer.sv': '716f9d2a6fc4efca091f1183aacbac3c8beabf28',
          'rtl/ibex_register_file_ff.sv': 'e283e5c7b9526df50ed0606f13e99914c2f19e3b',
          'rtl/ibex_register_file_fpga.sv': 'bdf3afc04f1b985a0bb64f229b700fd7cb43ee56',
          'rtl/ibex_register_file_latch.sv': '918e156fa53458d2b5ea1d68c1146aaf91bffefc',
          'rtl/ibex_top.sv': 'a1d9b4388836ffba5dae36f91caa56966179f319',
          'rtl/ibex_top_tracing.sv': 'df76cba86f6fbf41380959facd6e0c222a57c670',
          'rtl/ibex_tracer.sv': '998b78c250946ce9ae52aa4a157e69b9da30a953',
          'rtl/ibex_tracer_pkg.sv': 'e4069e21b79bb6dea7f117123074f9e8a7e6fda7',
          'rtl/ibex_trvk.sv': 'dcec4b28286f3d9618bdc28e76bb0bc4b3cd9473',
          'rtl/ibex_wb_stage.sv': '02add4fdba7efdfc2bf48d0178d3f8c4b2f3c65f',
          'vendor/lowrisc_ip/dv/sv/dv_utils/dv_fcov_macros.svh': 'eaae3937f24d776043051b918707029c8f493537',
          'vendor/lowrisc_ip/ip/prim/rtl/prim_assert.sv': '43030af17f400a136090f11b3320ccdf4decab93',
          'vendor/lowrisc_ip/ip/prim/rtl/prim_assert_dummy_macros.svh': 'c4421093b987a8b4ede7c79b9503eb3f906492d4',
          'vendor/lowrisc_ip/ip/prim/rtl/prim_assert_sec_cm.svh': '0bf68441763f55e254edf6895d72420a8fe81195',
          'vendor/lowrisc_ip/ip/prim/rtl/prim_assert_standard_macros.svh': '61847c534ec527163b9ae77240925d5ca0c6f965',
          'vendor/lowrisc_ip/ip/prim/rtl/prim_assert_yosys_macros.svh': '48a0473d7804b6796b3eb32edb9e0306abe10917',
          'vendor/lowrisc_ip/ip/prim/rtl/prim_flop_macros.sv': 'ce59bb29d45ea4045ac524466a36de21793a0678'},
 'picorv32': {'COPYING': '3027e19c5c1145f5c9f655efaf12e3ab157b6701',
              'README.md': 'e0adc3a1561244c35d81c3ed45751aef7753fbe2',
              'picorv32.v': 'cc45fa998f1857b06a856ea59b931f6c37e06b34',
              'testbench_ez.v': '55c9c695bec5541bf9ff750323205278021e8d93'},
 'serv': {'LICENSE': '8572ea025a826ea952e317ea505e2c76f18ec221',
          'README.md': '05b54be39c956e2510f6808faa9f5f2407749095',
          'rtl/serv_aligner.v': '27aefa4146b9c9847c0df673e40aac4755eca8fd',
          'rtl/serv_alu.v': '5dad42ef288470b6496e688406ae390b84548bef',
          'rtl/serv_bufreg.v': 'dde66f428d89af8600f2a2425d866bf764aec447',
          'rtl/serv_bufreg2.v': '527a08dbe80346d4f48b8df92dd311024e42dec5',
          'rtl/serv_compdec.v': '380461a568ba9826541d4b0353efd46516a048bb',
          'rtl/serv_csr.v': 'e3100e7dd6e9cfd7057e2c99c80e066388239d7a',
          'rtl/serv_ctrl.v': '9a14711b44f560273ce1f0bb4692504365b65b2c',
          'rtl/serv_debug.v': '1d5ac68fa5b69a63e0356ddacba476d81fd210c4',
          'rtl/serv_decode.v': '5a9c34cdb8cbbf49c87b58c20c1a197828291a0f',
          'rtl/serv_immdec.v': 'e31cbb3f771bfac1dedeb0a29266179034785cba',
          'rtl/serv_mem_if.v': '52c092384f06450ba636d4893bf5db95043e3435',
          'rtl/serv_rf_if.v': 'ee291d5d2ec914b230903b63b5a68f83f1c26c63',
          'rtl/serv_rf_ram.v': '27053b7d492613645511d8fff3342ac12eab05ec',
          'rtl/serv_rf_ram_if.v': '9efaec41fe55930476f20a39481d57f59e95aee6',
          'rtl/serv_rf_top.v': 'e0144eef3a8d48814ce423433781e20f26601b7f',
          'rtl/serv_state.v': 'acb30147272dfa71a5371f7a22ac246674947472',
          'rtl/serv_synth_wrapper.v': '97991c7b479976f7a51c1c9fceb2e4bb880956f1',
          'rtl/serv_top.v': '95e7b1cbc3f1e3eefca1eeb588ea9746cd0d8086'}}
