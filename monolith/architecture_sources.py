"""Authentic v0.3 accelerator sources and bounded, traceable elaborations.

No generated architecture examples, rewritten RTL, synthetic schedules or
performance labels are admitted here. Upstream hardware generators may be
elaborated at a documented configuration; their source lineage is retained.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from .real_eda import elaborate_rtl
from .real_sources import _acquire_file, _digest

VERSION = "monolith-architecture-sources-v1"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def _freeze(path: Path, data: dict) -> None:
    if path.exists():
        if json.loads(path.read_text()) != data:
            raise ValueError(f"Pinned architecture source metadata changed: {path}; use a separate run directory")
    else:
        _write(path, data)


def _freeze_preparation(path: Path, data: dict) -> None:
    """Keep source provenance immutable while returning fresh cost receipts.

    Completed tool artifacts retain their original scientific inputs/outputs.
    Only invocation accounting and cache-hit flags may differ on a resume.
    """
    transient = {"reused", "new_tool_invocations", "new_tool_calls", "new_preprocessor_invocations"}
    def stable(value):
        if isinstance(value, dict):
            return {key: stable(item) for key, item in value.items() if key not in transient}
        if isinstance(value, list):
            return [stable(item) for item in value]
        return value
    if path.exists():
        if stable(json.loads(path.read_text())) != stable(data):
            raise ValueError("Canonical architecture preparation changed; preserve it and use a separate run directory")
    else:
        _write(path, data)


def architecture_source_catalog() -> dict:
    """Return a detached copy of pinned source and admission definitions."""
    return json.loads(json.dumps(CATALOG))


def acquire_architecture_sources(run_dir, *, allow_download=True) -> dict:
    root = Path(run_dir).resolve()
    directory = root / "sources"
    if not directory.resolve().is_relative_to(root):
        raise ValueError("Source directory escapes run directory")
    directory.mkdir(parents=True, exist_ok=True)
    records = []
    for source_id, entry in CATALOG.items():
        source_root = directory / entry["directory"]
        if not source_root.resolve().is_relative_to(directory):
            raise ValueError("Source project escapes run directory")
        files = []
        for name, blob in entry["files"].items():
            url = f"https://raw.githubusercontent.com/{entry['repository']}/{entry['commit']}/{name}"
            files.append(_acquire_file(source_root, name, url, blob, allow_download=allow_download))
        records.append({"source_id": source_id, "parent_design": source_id, "family": source_id,
                        "split_group": source_id, "repository_url": "https://github.com/" + entry["repository"],
                        "repo_url": "https://github.com/" + entry["repository"], "commit": entry["commit"],
                        "license_spdx": entry["license"], "license": entry["license"],
                        "license_files": [f for f in files if f["relative_path"] in entry["license_paths"]],
                        "source_root": str(source_root), "source_files": files,
                        "authentic_source": True, "augmentation": False, "ai_generated_by_monolith": False,
                        "training_eligible": entry["training_eligible"],
                        "training_admitted": entry["training_eligible"],
                        "admission_reason": entry["admission_reason"],
                        "quality_tier": "authentic_upstream_bytes",
                        "authorship_evidence": entry["authorship_evidence"],
                        "scope": entry["scope"], "source_measurement_labels": []})
    manifest = {"version": VERSION, "catalog_sha256": _digest(CATALOG), "sources": records,
                "independent_source_families": len(records),
                "training_admitted_families": sum(s["training_eligible"] for s in records),
                "external_reference_families": sum(not s["training_eligible"] for s in records),
                "original_file_count": sum(len(s["source_files"]) for s in records),
                "original_bytes": sum(f["bytes"] for s in records for f in s["source_files"]),
                "measurement_labels": [], "split_policy": "All modules, configurations and derived artifacts inherit one source-family split group; no random module-level splitting.",
                "manifest_path": str(directory / "manifest.json")}
    _freeze(directory / "manifest.json", manifest)
    return manifest


def _build_nvdla(source: dict, *, resume=True) -> dict:
    """Run the original small NVDLA code generators; never edit original RTL."""
    root = Path(source["source_root"])
    output = root / "derived" / "nv_small_cmac"
    identity = {"version": VERSION, "source_commit": source["commit"],
                "source_sha256": {f["relative_path"]: f["sha256"] for f in source["source_files"]},
                "upstream_configuration": "spec/defs/nv_small.spec", "USE_DESIGNWARE": 0,
                "python_version": sys.version, "clang": shutil.which("clang"), "perl": shutil.which("perl")}
    if not identity["clang"] or not identity["perl"]:
        raise RuntimeError("NVDLA's bounded original preprocessing requires local clang and perl")
    destination = output / "build.json"
    if destination.exists() and resume:
        saved = json.loads(destination.read_text())
        if saved["input_identity"] != identity:
            raise ValueError("NVDLA build inputs changed; preserve the old run and use another directory")
        for name, digest in saved["output_sha256"].items():
            if not (output / name).is_file() or _sha(output / name) != digest:
                raise ValueError("NVDLA derived build artifact changed")
        return {**saved, "new_preprocessor_invocations": 0, "reused": True}
    output.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise ValueError("Refusing to overwrite an existing NVDLA build; use resume or another directory")
    # Restore executable mode of an unchanged upstream executable. vcp calls it
    # by path; byte hashes remain identical to the pinned repository blob.
    (root / "tools/bin/pre_vcp").chmod(0o755)
    shim = output / "compat-bin/chmod"
    shim.parent.mkdir(exist_ok=True)
    shim.write_text("#!" + sys.executable + "\nimport os,sys,stat,subprocess\n"
                    "if len(sys.argv)==3 and sys.argv[1].startswith('--reference='):\n"
                    " os.chmod(sys.argv[2],stat.S_IMODE(os.stat(sys.argv[1].split('=',1)[1]).st_mode))\n"
                    "else:\n sys.exit(subprocess.call(['/bin/chmod']+sys.argv[1:]))\n")
    shim.chmod(0o755)
    environment = dict(os.environ)
    environment["PATH"] = str(shim.parent) + os.pathsep + environment.get("PATH", "")
    commands = [
        [identity["clang"], "-E", "-x", "c", "-undef", "-nostdinc", "-P", "-C",
         str(root / "spec/defs/nv_small.spec"), "-o", str(output / "project.def")],
        [sys.executable, str(root / "tools/bin/defgen"), "-i", str(output / "project.def"),
         "-o", str(output / "project.h"), "-b", "c"],
        [identity["perl"], str(root / "tools/bin/vcp"), "-i", str(root / "vmod/nvdla/cmac/NV_NVDLA_CMAC_CORE_mac.v"),
         "-o", str(output / "cmac.preprocessed.v"), "-imacros", str(output / "project.h"),
         "-inc", str(root / "vmod/nvdla/cmac"), "-cpp", identity["clang"] + " -E -x c -"],
        [identity["perl"], "-I" + str(root / "vmod/plugins"), "-Meperl", str(root / "tools/bin/eperl"),
         "-o", str(output / "NV_NVDLA_CMAC_CORE_mac.v"), str(output / "cmac.preprocessed.v")],
    ]
    # Upstream Perl tools interpolate known local paths into shell pipelines.
    # Reject unsupported locations rather than silently rewriting their code.
    if any(c in str(root) for c in " \t\n\r'\"`$;&|<>\\"):
        raise ValueError("Original NVDLA preprocessing requires a simple path without shell metacharacters")
    records = []
    start = time.monotonic()
    for index, command in enumerate(commands):
        job = subprocess.run(command, capture_output=True, text=True, timeout=60, env=environment)
        records.append({"argv": command, "returncode": job.returncode,
                        "stdout": job.stdout, "stderr": job.stderr})
        if job.returncode:
            _write(output / "failed-build.json", {"input_identity": identity, "commands": records})
            raise RuntimeError(f"Original NVDLA preprocessing failed at step {index + 1}; see {output}")
        if index == 1:
            with (output / "project.h").open("a") as stream:
                stream.write("\n#define USE_DESIGNWARE 0\n")
    names = ["project.def", "project.h", "cmac.preprocessed.v", "NV_NVDLA_CMAC_CORE_mac.v", "compat-bin/chmod"]
    result = {"input_identity": identity, "status": "complete", "commands": records,
              "elapsed_seconds": time.monotonic() - start, "preprocessor_invocations": 4,
              "new_preprocessor_invocations": 4, "reused": False,
              "output_sha256": {name: _sha(output / name) for name in names},
              "rtl_path": str(output / "NV_NVDLA_CMAC_CORE_mac.v"),
              "provenance_class": "original_human_hardware_generator_elaboration",
              "architecture_augmentation": False, "ai_generated": False,
              "portability": "Modern clang preprocessing instead of Apple's traditional cpp; local chmod --reference compatibility shim. Original RTL/generator bytes unchanged."}
    _write(destination, result)
    return result


def _hierarchy_facts(path: str, top: str) -> dict:
    raw = json.loads(Path(path).read_text())
    modules = raw["modules"]
    rows = []
    for name, module in modules.items():
        cells = module.get("cells", {})
        rows.append({"module": name, "cell_types": dict(Counter(c["type"] for c in cells.values())),
                     "children": [{"instance": n, "module": c["type"]} for n, c in cells.items() if c["type"] in modules],
                     "ports": {n: {"direction": p["direction"], "width": len(p["bits"])}
                               for n, p in module.get("ports", {}).items()}})
    return {"top": top, "module_count": len(rows), "modules": rows,
            "interpretation": "Exact elaborated module/port/cell structure. No invented cycle schedule or claimed matmul functionality."}


def prepare_architecture_sources(run_dir, *, allow_download=True, elaborate=True, resume=True) -> dict:
    """Acquire three admitted and two reference families; elaborate selected modules."""
    manifest = acquire_architecture_sources(run_dir, allow_download=allow_download)
    if not elaborate:
        return {**manifest, "status": "sources_acquired", "designs": []}
    sources = {s["source_id"]: s for s in manifest["sources"]}
    build = _build_nvdla(sources["nvdla_cmac"], resume=resume)
    designs = []
    definitions = [
        ("tms_systolic", "systolicArray", ["rtl/pe.sv", "rtl/systolicArray.sv"], {"N": 4}, "slang"),
        ("voldemoriarty_matmul", "PeStream", ["PeStream.v"], {}, "slang"),
        ("nvdla_cmac", "NV_NVDLA_CMAC_CORE_mac", [build["rtl_path"]], {}, "slang"),
        ("alexforencich_dsp", "dsp_mult", ["rtl/dsp_mult.v"], {}, "slang"),
        ("alexforencich_dsp", "dsp_iq_mult", ["rtl/dsp_iq_mult.v"], {}, "slang"),
    ]
    for source_id, top, relative_files, parameters, frontend in definitions:
        source = sources[source_id]
        root = Path(source["source_root"])
        files = [str(root / name) if not Path(name).is_absolute() else name for name in relative_files]
        design_id = source_id + "__" + top
        output = Path(run_dir).resolve() / "sources" / "elaboration" / design_id
        job = elaborate_rtl(files, top, output, parameters=parameters, defines=["SYNTHESIS=1"], frontend=frontend, resume=resume)
        row = {"design_id": design_id, "source_id": source_id, "family": source_id,
               "parent_design": source_id, "split_group": source_id, "top": top,
               "files": files, "parameters": parameters, "frontend": frontend,
               "authentic_source": True, "augmentation": False, "ai_generated_by_monolith": False,
               "elaborated": job["status"] == "complete", "training_eligible": source["training_eligible"],
               "training_admitted": job["status"] == "complete" and source["training_eligible"],
               "quality_tier": "authentic_upstream_elaboration" if source["training_eligible"] else "external_reference_elaboration",
               "admission_reason": source["admission_reason"], "source_commit": source["commit"],
               "source_files": source["source_files"], "license_spdx": source["license_spdx"],
               "source_repository": source["repository_url"], "elaboration": job,
               "hierarchical_json": job["hierarchical_json"], "labels": {},
               "configuration_origin": "Original upstream defaults; NVDLA uses documented nv_small with DESIGNWARE disabled",
               "observation_unit": "Source module hierarchy; correlated modules do not create independent source families"}
        if row["elaborated"]:
            row["architecture_facts"] = _hierarchy_facts(job["hierarchical_json"], top)
        designs.append(row)
    result = {**manifest, "status": "complete" if all(d["elaborated"] for d in designs) else "partial",
              "designs": designs, "elaborated_designs": sum(d["elaborated"] for d in designs),
              "elaborated_source_families": len({d["family"] for d in designs if d["elaborated"]}),
              "elaborated_training_families": len({d["family"] for d in designs if d["training_admitted"]}),
              "upstream_generator_build": build,
              "new_tool_invocations": sum(d["elaboration"]["new_tool_invocations"] for d in designs),
              "total_elaboration_tool_invocations": sum(d["elaboration"]["tool_invocations"] for d in designs),
              "preparation_path": str(Path(run_dir).resolve() / "sources" / "preparation.json"),
              "fixed_research_split": {"train": ["nvdla_cmac", "voldemoriarty_matmul"], "validation": [], "test": ["alexforencich_dsp"]},
              "limitations": ["Only three independently sourced pretraining-eligible families: two train and one heldout; no validation family or heldout model selection.",
                              "TMS and Bgordeev are retained external references, excluded from pretraining because human architectural authorship is not independently attested under the initial conservative policy. This is not an accusation of AI generation.",
                              "Unsigned systolic and streaming sources are not unchanged signed8 matmul baselines.",
                              "Gemmini was inspected but not elaborated; it is excluded from training.",
                              "Original CIC and unfinished Anthony array failures are retained; no RTL repairs or ignored initial state enter training."]}
    _freeze_preparation(Path(result["preparation_path"]), result)
    return result


# Immutable Git blob catalog is defined below; no mutable-branch download occurs.
CATALOG = {'alexforencich_dsp': {'admission_reason': 'Pre-2022 documented original hardware source lineage; no '
                                           'architecture mutations or model-generated source examples.',
                       'authorship_evidence': 'Alex Forencich source family pinned to2018-06-20 commit; '
                                              'AUTHORS, originalRTL, MIT license and original MyHDL tests '
                                              'retained',
                       'commit': '67c3ed7be5dc88c375780257caa0fffdd27a63dd',
                       'directory': 'dsp',
                       'files': {'AUTHORS': '7dab2b3a51633a1dd67fd71ceb1c637931f27b85',
                                 'COPYING': '32d84fb630a25116fda70b3c26adfb93bf00dcd0',
                                 'README': '42061c01a1c70097d1e4579f29a5adf40abdec95',
                                 'README.md': 'be2bfe90564fd6df0c94baf2fa0374862354246d',
                                 'rtl/cic_decimator.v': '48ac532313e8ff44dc74dd45d1dd2a11988ef42e',
                                 'rtl/cic_interpolator.v': '51705b12fbb79f6fda3e4ae55ebb12bfbbd3874b',
                                 'rtl/dsp_iq_mult.v': 'f2ac9021c85d202426a3cffe127bb4f437d7c862',
                                 'rtl/dsp_mult.v': '3232b2c7b1abf95575b34dfe661377cb005027d0',
                                 'tb/test_cic_decimator.py': 'f93f9da4224fe12e318243673f74aab2aab543fd',
                                 'tb/test_cic_decimator.v': 'e09cc272947468845def4fb6c6f313e409e3f74b',
                                 'tb/test_cic_interpolator.py': '735fe3484a2a283d8de145cf5b0d847b8707fe68',
                                 'tb/test_cic_interpolator.v': 'f14a50799908a2a6448899114ad42c2bc0460bea',
                                 'tb/test_dsp_iq_mult.py': 'bd7e6a26e7ce51f411664a9f7dfc8e3a8a7cb415',
                                 'tb/test_dsp_iq_mult.v': '6fb344c4e4af2388bb9a6abba56a650b01efffcf',
                                 'tb/test_dsp_mult.py': 'ddadb26873029ed63e38535f80cc86d62dddc0d9',
                                 'tb/test_dsp_mult.v': '99caa849a7441af85c765b5876239c3658f1249b'},
                       'license': 'MIT',
                       'license_paths': ['COPYING'],
                       'repository': 'alexforencich/verilog-dsp',
                       'scope': 'Original signed16 multiplier pipelines; unsupported CIC sources retained '
                                'but excluded from trainable elaborations',
                       'training_eligible': True},
 'bgordeev_int8_matmul': {'admission_reason': 'Excluded from pretraining under conservative initial policy; '
                                              'retained independently tested external reference with no '
                                              'accusation of AI generation.',
                          'authorship_evidence': 'Public July2026 named-author source history, original RTL '
                                                 'and passing original tests; human architectural authorship '
                                                 'not independently attested',
                          'commit': '2c157ccab1daa885d7b173046803f3239d2fb53a',
                          'directory': 'audit-bgordeev',
                          'files': {'LICENSE': '5344726d3e078efa1d4075282c44776e12f37126',
                                    'README.md': 'b4f4c32ab961788f8fc57c7a9a49f8b6ad6db9e6',
                                    'docs/architecture.md': 'e4ae1b4cfbece565e126d1210e1e95f37f4763c1',
                                    'docs/design_choices.md': 'd4ba74880b395f420b419a404b87840474e49862',
                                    'docs/fsm.md': '59c26a772e8f7630ac45554fbec2dad5daef7fdd',
                                    'docs/hardware_validation.md': '19e9534d94efe103b00f4c4cd0a8401b0f7e3449',
                                    'docs/int8_quantization.md': '0514e6319a5e9cfcc57904e708319b5bfe7ce51e',
                                    'docs/project_summary.md': '92166b5b98d6a2419d3db6cabd3439e39ab61d7b',
                                    'rtl/hw_top.sv': '03712b0492743a0cb29bff1478375b171193e18a',
                                    'rtl/matmul_controller.sv': '6a66884f1a8c09fb5f4c6767400f3b6cd98548d8',
                                    'rtl/matmul_pkg.sv': '2b59d6cc00e9d420a88bbb54f077cc8efcdc9218',
                                    'rtl/matmul_top.sv': '8e4a9adbe99db3de50525fa116f93fa965a7b8e2',
                                    'rtl/pe_mac.sv': '2f61bcf39d0c8962831209fc7d4f78454b611efc',
                                    'rtl/sequential_matmul.sv': '0f2f689f30804f1ce117f27e2555b5af23a952b8',
                                    'rtl/systolic_array.sv': 'caaf77f3ed676ca0fb5d40e1e80057fdbf462abc',
                                    'rtl/systolic_pe.sv': '40017e7ba42c9b55a7f8702ebb0660ddca4f7b26',
                                    'scripts/fixed_point_notes.py': '52658ec1f7a8ab7139aa41c7dfd24b99146c24bd',
                                    'scripts/generate_vectors.py': '07ae9989f97eeb7b9daf8909da14559f77f8774c',
                                    'scripts/verify_results.py': 'cfb88da05b0711b1836c1b6513f75eeba5ea732a',
                                    'tb/tb_hw_top.sv': '119fc52817204a88983c796277552ef1b585a6f6',
                                    'tb/tb_matmul_top.sv': 'f3b9cbea380668b3b9a5a1630266a292b3e47fa1',
                                    'tb/tb_sequential_matmul.sv': 'abd37c512d26adf326c2aff1322195a33c222ca4',
                                    'tb/tb_systolic_array.sv': 'f7924dcf96a502f1709ae640b6b2bad39ce67926',
                                    'vectors/A_matrix.hex': 'aceeaa16d2f99f468b54f68909be3affbe8a8c0f',
                                    'vectors/B_matrix.hex': 'ba68f4384fa8173d7d2bceb8190075630e60c700',
                                    'vectors/C_expected.hex': '406e5c11df86232cde09f2af560632fbf1b12eec',
                                    'vectors/C_hw_out.hex': '1b364aaf3c87a7593aab78ac43bcd8e7d40e7959'},
                          'license': 'MIT',
                          'license_paths': ['LICENSE'],
                          'repository': 'bgordeev/int8-systolic-matmul-fpga',
                          'scope': 'Original signed8×8→32 sequential and systolic matrix multiplication; '
                                   'external reference only',
                          'training_eligible': False},
 'nvdla_cmac': {'admission_reason': 'Pre-2022 documented original hardware source lineage; no architecture '
                                    'mutations or model-generated source examples.',
                'authorship_evidence': 'NVIDIA2016–2017 hardware source and original parameter elaboration '
                                       'scripts; NVDLA Open Hardware License retained',
                'commit': '1a65f1f5b48268accaa47c95f95c2601918be095',
                'directory': 'nvdla',
                'files': {'LICENSE': 'f4422e60bfcf3cf051f6d2e1a247941bd7d462e4',
                          'Makefile': 'dd67513c2c86160012d896f1a0eb1f32c607988c',
                          'README.md': 'ca78770d7bdaf1c3b61ef79e2121040dd525f8e8',
                          'spec/defs/Makefile': '47f00ba5d7000a16b011899264f255d38bf66cae',
                          'spec/defs/README.md': 'a5f4ea6267ec0bb66ee9545dde2adb5fb602c331',
                          'spec/defs/nv_small.spec': 'b72e6bdf097657a2b5c12d8dbc29a56908a1e7eb',
                          'spec/defs/projects.spec': 'e660c368b1367dc18225d7e2f34c58307c502f1f',
                          'tools/bin/defgen': '1c338dc5b501a1b27958a85e9a26c4faac8fdb34',
                          'tools/bin/eperl': '8027070a04a6c3f430f36ca5fa37e116297684f4',
                          'tools/bin/pre_vcp': '5142fcf1a26e687101ca9d24a0378f45bb69ce08',
                          'tools/bin/tmake': '6b6135d921b08cf8baa1089d38d23bd9e0da5a1d',
                          'tools/bin/vcp': '111e8ee7b87bb4100a67642b7db57deb5df0c07d',
                          'tools/make/common.make': 'ade4faebf37e80afec64364de3878d5c5058774f',
                          'vmod/nvdla/cmac/Makefile': '0f2849f4a4b36a8eff7b6c5bfa22faaf5fa761bf',
                          'vmod/nvdla/cmac/NV_NVDLA_CMAC.h': 'd1684bf665434e6d517186e177bce15c6183f9c8',
                          'vmod/nvdla/cmac/NV_NVDLA_CMAC_CORE_mac.v': 'ee66c46711f4b9e0b9ac973fe3e83ff576bc98f9',
                          'vmod/nvdla/cmac/NV_NVDLA_CMAC_core.v': '8e48d620a0ff6033b95725f1bc684522bcb7600f',
                          'vmod/plugins/EperlUtil.pm': 'd2e128123bd7b52f96fdaf75cbe80125622ddac3',
                          'vmod/plugins/assert.pm': 'fcb0d2ca3418da637ea4c4a13d925e48498c643a',
                          'vmod/plugins/eperl.pm': '45bec760399689e066f29cdc285ad03e262a6a1b',
                          'vmod/plugins/example': 'dfb1b91fcf245860c62334784bbfe5e613db274c',
                          'vmod/plugins/fifo.pm': '637c191d037f2276adbf365aa1b869b325039ee4',
                          'vmod/plugins/flop.pm': 'f88545514ca6c1a02f06f66aaf7a68c2bf898730',
                          'vmod/plugins/pipe.pm': 'c8f4ff3e5082cd44fe250c096ec1804abd02f955',
                          'vmod/plugins/ram.pm': 'e0e0d517f2de13153b0e30e80b94f4522d277ee1',
                          'vmod/plugins/retime.pm': 'e2ae1f9dd4e9c98a0c8e6f602eab21b933d9d120'},
                'license': 'LicenseRef-NVIDIA-Open-NVDLA-1.0',
                'license_paths': ['LICENSE'],
                'repository': 'nvdla/hw',
                'scope': 'Documented nv_small signed8×8 eight-lane dot-product reduction with19-bit sum '
                         'and3-stage pipeline; not standalone matmul',
                'training_eligible': True},
 'tms_systolic': {'admission_reason': 'Public2023–2026 named-author source; human architectural authorship '
                                      'is not independently attested under the conservative initial '
                                      'admission policy. External reference only, not an accusation of AI '
                                      'generation.',
                  'authorship_evidence': 'Public named-author multi-commit2023–2026 source history and '
                                         'original tests retained; human architectural authorship not '
                                         'independently attested',
                  'commit': 'd2eac0638b61c5f8bf4062bc636e774c61a38d8c',
                  'directory': 'audit-tms',
                  'files': {'LICENSE': 'b7a886b4e6e6ee20f7d1466cd89d974bc0a1179b',
                            'README.md': '9d153c2be13c127335376ffaad4b08bf60b31cfc',
                            'rtl/pe.sv': 'c96b6cc928ff2a2f2aab9a5062b2575544fdd251',
                            'rtl/systolicArray.sv': 'e5de6caf28c8dd26eaef6d0c80f80da1dd3edb0d',
                            'rtl/topSystolicArray.sv': 'bec581b49e08728ed65dddb6dc0b95e028fae22b',
                            'tb/Makefile': 'c3f8766b69b741792b9b03dea7efd4e95bdc10eb',
                            'tb/tb_topSystolicArray.cpp': 'f4a28090b028dc78f9b05825fe8ac5aaab1de6d0'},
                  'license': 'MIT',
                  'license_paths': ['LICENSE'],
                  'repository': 'tms4517/2D-Systolic-Array-Multiplier',
                  'scope': 'Unsigned8→32 output-stationary systolic array, per-PE accumulators and '
                           'forwarding registers',
                  'training_eligible': False},
 'voldemoriarty_matmul': {'admission_reason': 'Pre-2022 documented original hardware source lineage; no '
                                              'architecture mutations or model-generated source examples.',
                          'authorship_evidence': 'Original2020 human SpinalHDL sources, checked-in generated '
                                                 'RTL, original tests and FPGA project documentation '
                                                 'retained',
                          'commit': '98c598fd343725207f82c72c3a7496a886b650f9',
                          'directory': 'audit-voldemoriarty',
                          'files': {'LICENSE': '93f319458c040a4af718523df5e1cb5823741434',
                                    'PeStream.v': '187e0625cc1d23c4caedc459b1807743597eb74a',
                                    'Readme.md': '5a0bf0561cbf77e9e8bf9921f058702c84ec552e',
                                    'build.sbt': 'bfe63bacdff9520ce636e85fcbf289864d10cb94',
                                    'src/main/scala/fifo/Fifo.scala': 'dd0c106e0184b1bec3df2456e73aea22436f1297',
                                    'src/main/scala/gen/PeStreamGen.scala': 'b42fab33b2146317261d14edda94200082d62ca2',
                                    'src/main/scala/mac/Mac.scala': 'ea9d84a73c655b7d578d163b8033d2e0dda9205f',
                                    'src/main/scala/mac/MacCfg.scala': 'c2c4dd43d14740687691e13d9230137f5e305767',
                                    'src/main/scala/mac/MacImpl.scala': '986033fffa5044ee76a04d86fed013e96fe389cf',
                                    'src/main/scala/pe/Pe.scala': 'c5de312d44ea49c6c702fad4e113214a46c757ca',
                                    'src/main/scala/pe/PeCfg.scala': '6790237761387fea2d5e2f6f2c0409605977f04d',
                                    'src/main/scala/pe/PeMM.scala': '52b44bd5732c3c816aef6f5b2275a45959a9f828',
                                    'src/main/scala/pe/PeStream.scala': '4cb22314d3b3475a1eaa6c6d16afda24c7137411',
                                    'src/test/scala/FifoTest.scala': 'e32b1d9c2badcfc2b78bbe4feba047f1c4f2e0c4',
                                    'src/test/scala/PeStreamTest.scala': '4c86f93929d0f8a7c38f2b86f63a462ac9473ada',
                                    'src/test/scala/PeTest.scala': 'ec893ef249bfef17da9b1e228c8cf32ec4c1950f'},
                          'license': 'MIT',
                          'license_paths': ['LICENSE'],
                          'repository': 'voldemoriarty/Matmul',
                          'scope': 'Unsigned16→32 5x5 streamed matrix MAC array with50 local operand FIFOs',
                          'training_eligible': True}}
