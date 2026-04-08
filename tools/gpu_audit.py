#!/usr/bin/env python3
"""GPU offline toolchain probe and first-pass audit helpers.

This tool intentionally has no third-party Python dependencies. It can run on a
machine without NVIDIA/AMD/Intel GPUs, as long as the corresponding offline
compiler tools are installed.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


BACKEND_TOOLS: dict[str, list[str]] = {
    "cuda": [
        "nvidia-smi",
        "nvcc",
        "ptxas",
        "cuobjdump",
        "nvdisasm",
        "nvlink",
        "nvprune",
        "cu++filt",
        "compute-sanitizer",
        "tileiras",
    ],
    "rocm": [
        "rocminfo",
        "rocm_agent_enumerator",
        "hipcc",
        "amdclang++",
        "clang++",
        "offload-arch",
        "amdgpu-offload-arch",
        "llvm-objdump",
        "llvm-readobj",
        "llvm-readelf",
        "llvm-nm",
        "roc-objdump",
    ],
    "intel_sycl": [
        "icpx",
        "dpcpp",
        "sycl-ls",
        "ocloc",
        "zeinfo",
        "clinfo",
        "spirv-val",
        "spirv-dis",
        "spirv-opt",
        "spirv-cfg",
        "llvm-spirv",
        "llvm-dis",
        "clang-offload-bundler",
        "sycl-post-link",
    ],
}

VERSION_ARGS: dict[str, list[str]] = {
    "nvcc": ["--version"],
    "nvidia-smi": ["--version"],
    "ptxas": ["--version"],
    "cuobjdump": ["--version"],
    "nvdisasm": ["--version"],
    "nvlink": ["--version"],
    "nvprune": ["--version"],
    "cu++filt": ["--version"],
    "compute-sanitizer": ["--version"],
    "tileiras": ["--version"],
    "hipcc": ["--version"],
    "rocminfo": ["--version"],
    "rocm_agent_enumerator": [],
    "amdclang++": ["--version"],
    "clang++": ["--version"],
    "offload-arch": ["--version"],
    "amdgpu-offload-arch": ["--version"],
    "llvm-objdump": ["--version"],
    "llvm-readobj": ["--version"],
    "llvm-readelf": ["--version"],
    "llvm-nm": ["--version"],
    "roc-objdump": ["--version"],
    "icpx": ["--version"],
    "dpcpp": ["--version"],
    "sycl-ls": ["--help"],
    "ocloc": ["--help"],
    "zeinfo": ["--help"],
    "clinfo": ["--version"],
    "spirv-val": ["--version"],
    "spirv-dis": ["--version"],
    "spirv-opt": ["--version"],
    "spirv-cfg": ["--version"],
    "llvm-spirv": ["--version"],
    "llvm-dis": ["--version"],
    "clang-offload-bundler": ["--version"],
    "sycl-post-link": ["--version"],
}


def executable_path(path: str | Path) -> str | None:
    candidate = Path(path)
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)
    return None


def first_executable(paths: list[str | Path]) -> str | None:
    for path in paths:
        resolved = executable_path(path)
        if resolved:
            return resolved
    return None


def resolve_tool_path(backend: str, name: str) -> str | None:
    cuda_home = Path(os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or "/usr/local/cuda-13.2")
    rocm_path = Path(os.environ.get("ROCM_PATH") or os.environ.get("HIP_PATH") or "/opt/rocm-7.2.1")
    rocm_llvm_bin = Path(os.environ.get("HIP_CLANG_PATH") or rocm_path / "lib" / "llvm" / "bin")
    oneapi_root = Path(
        os.environ.get("ONEAPI_ROOT")
        or os.environ.get("INTEL_ONEAPI_2025_3_3_ROOT")
        or "/opt/intel/oneapi"
    )
    intel_compiler_bin = oneapi_root / "compiler" / "2025.3" / "bin"
    intel_compiler_tool_bin = intel_compiler_bin / "compiler"
    intel_ocloc_bin = Path(
        os.environ.get("INTEL_GPU_OCLOC_BIN")
        or oneapi_root / "vtune" / "2025.8" / "bin64" / "gma" / "GTPin" / "Profilers" / "ocloc" / "Bin" / "intel64"
    )
    spirv_tools_bin = Path(os.environ.get("SPIRV_TOOLS_HOME") or Path.home() / ".local" / "opt" / "spirv-tools") / "bin"

    candidates: list[Path] = []
    if backend == "cuda":
        candidates.append(cuda_home / "bin" / name)
    elif backend == "rocm":
        if name in {"hipcc", "amdclang++", "offload-arch", "amdgpu-offload-arch", "roc-objdump", "rocminfo", "rocm_agent_enumerator"}:
            candidates.append(rocm_path / "bin" / name)
        if name in {
            "amdclang++",
            "clang++",
            "clang-offload-bundler",
            "offload-arch",
            "amdgpu-offload-arch",
            "llvm-objdump",
            "llvm-readobj",
            "llvm-readelf",
            "llvm-nm",
        }:
            candidates.append(rocm_llvm_bin / name)
    elif backend == "intel_sycl":
        if name in {"icpx", "dpcpp", "sycl-ls"}:
            candidates.append(intel_compiler_bin / name)
            candidates.append(oneapi_root / "2025.3" / "bin" / name)
        if name in {"llvm-spirv", "clang-offload-bundler", "sycl-post-link", "llvm-dis"}:
            candidates.append(intel_compiler_tool_bin / name)
        if name == "ocloc":
            candidates.append(intel_ocloc_bin / name)
        if name in {"spirv-val", "spirv-dis", "spirv-opt", "spirv-cfg"}:
            candidates.append(spirv_tools_bin / name)

    return first_executable(candidates) or shutil.which(name)

CUDA_SM_80_PLUS = [
    "sm_80",
    "sm_86",
    "sm_87",
    "sm_88",
    "sm_89",
    "sm_90",
    "sm_90a",
    "sm_100",
    "sm_100f",
    "sm_100a",
    "sm_103",
    "sm_103f",
    "sm_103a",
    "sm_110",
    "sm_110f",
    "sm_110a",
    "sm_120",
    "sm_120f",
    "sm_120a",
    "sm_121",
    "sm_121f",
    "sm_121a",
]

ROCM_GFX_CATALOG = [
    "gfx700",
    "gfx701",
    "gfx702",
    "gfx703",
    "gfx704",
    "gfx705",
    "gfx801",
    "gfx802",
    "gfx803",
    "gfx805",
    "gfx810",
    "gfx900",
    "gfx902",
    "gfx904",
    "gfx906",
    "gfx908",
    "gfx909",
    "gfx90a",
    "gfx90c",
    "gfx940",
    "gfx941",
    "gfx942",
    "gfx950",
    "gfx1010",
    "gfx1011",
    "gfx1012",
    "gfx1013",
    "gfx1030",
    "gfx1031",
    "gfx1032",
    "gfx1033",
    "gfx1034",
    "gfx1035",
    "gfx1036",
    "gfx1100",
    "gfx1101",
    "gfx1102",
    "gfx1103",
    "gfx1150",
    "gfx1151",
    "gfx1200",
    "gfx1201",
]

INTEL_GPU_CATALOG = [
    "spir64",
    "spir64_gen",
    "spir64_x86_64",
    "intel_gpu_cri",
    "intel_gpu_35_11_0",
    "intel_gpu_nvl_p",
    "intel_gpu_35_10_0",
    "intel_gpu_nvl_u",
    "intel_gpu_nvl_h",
    "intel_gpu_30_5_0",
    "intel_gpu_nvl_s",
    "intel_gpu_nvl_hx",
    "intel_gpu_nvl_ul",
    "intel_gpu_30_4_0",
    "intel_gpu_wcl",
    "intel_gpu_30_3_0",
    "intel_gpu_ptl_u",
    "intel_gpu_30_1_1",
    "intel_gpu_ptl_h",
    "intel_gpu_30_0_4",
    "intel_gpu_lnl_m",
    "intel_gpu_20_4_4",
    "intel_gpu_bmg_g31",
    "intel_gpu_20_2_0",
    "intel_gpu_bmg_g21",
    "intel_gpu_20_1_4",
    "intel_gpu_arl_h",
    "intel_gpu_12_74_4",
    "intel_gpu_mtl_h",
    "intel_gpu_12_71_4",
    "intel_gpu_mtl_u",
    "intel_gpu_mtl_s",
    "intel_gpu_arl_u",
    "intel_gpu_arl_s",
    "intel_gpu_12_70_4",
    "intel_gpu_pvc_vg",
    "intel_gpu_12_61_7",
    "intel_gpu_pvc",
    "intel_gpu_12_60_7",
    "intel_gpu_acm_g12",
    "intel_gpu_dg2_g12",
    "intel_gpu_12_57_0",
    "intel_gpu_acm_g11",
    "intel_gpu_dg2_g11",
    "intel_gpu_12_56_5",
    "intel_gpu_acm_g10",
    "intel_gpu_dg2_g10",
    "intel_gpu_12_55_8",
    "intel_gpu_dg1",
    "intel_gpu_12_10_0",
    "intel_gpu_adl_n",
    "intel_gpu_adl_p",
    "intel_gpu_rpl_s",
    "intel_gpu_adl_s",
    "intel_gpu_rkl",
    "intel_gpu_tgllp",
    "intel_gpu_tgl",
    "intel_gpu_12_0_0",
    "intel_gpu_jsl",
    "intel_gpu_ehl",
    "intel_gpu_icllp",
    "intel_gpu_icl",
    "intel_gpu_11_0_0",
    "intel_gpu_cml",
    "intel_gpu_9_7_0",
    "intel_gpu_aml",
    "intel_gpu_9_6_0",
    "intel_gpu_whl",
    "intel_gpu_9_5_0",
    "intel_gpu_glk",
    "intel_gpu_9_4_0",
    "intel_gpu_bxt",
    "intel_gpu_apl",
    "intel_gpu_9_3_0",
    "intel_gpu_cfl",
    "intel_gpu_9_2_9",
    "intel_gpu_kbl",
    "intel_gpu_9_1_9",
    "intel_gpu_skl",
    "intel_gpu_9_0_9",
    "intel_gpu_bdw",
    "intel_gpu_8_0_0",
]

INTEL_OCLOC_DEVICE_MAP = {
    "intel_gpu_bdw": "bdw",
    "intel_gpu_skl": "skl",
    "intel_gpu_kbl": "kbl",
    "intel_gpu_cfl": "cfl",
    "intel_gpu_apl": "apl",
    "intel_gpu_bxt": "bxt",
    "intel_gpu_glk": "glk",
    "intel_gpu_whl": "whl",
    "intel_gpu_aml": "aml",
    "intel_gpu_cml": "cml",
    "intel_gpu_icl": "icllp",
    "intel_gpu_icllp": "icllp",
    "intel_gpu_ehl": "ehl",
    "intel_gpu_jsl": "jsl",
    "intel_gpu_tgl": "tgllp",
    "intel_gpu_tgllp": "tgllp",
    "intel_gpu_rkl": "rkl",
    "intel_gpu_adl_s": "adl-s",
    "intel_gpu_adl_p": "adl-p",
    "intel_gpu_adl_n": "adl-n",
    "intel_gpu_rpl_s": "adl-s",
    "intel_gpu_dg1": "dg1",
    "intel_gpu_acm_g10": "acm-g10",
    "intel_gpu_acm_g11": "acm-g11",
    "intel_gpu_acm_g12": "acm-g12",
    "intel_gpu_dg2_g10": "dg2-g10",
    "intel_gpu_dg2_g11": "dg2-g11",
    "intel_gpu_dg2_g12": "dg2-g12",
    "intel_gpu_pvc": "pvc",
    "intel_gpu_pvc_vg": "pvc",
    "intel_gpu_mtl_s": "mtl-s",
    "intel_gpu_mtl_u": "mtl-m",
    "intel_gpu_mtl_h": "mtl-p",
}

INTEL_OCLOC_ID_ACRONYMS = sorted(
    set(INTEL_OCLOC_DEVICE_MAP.values())
    | {
        "arl-h",
        "arl-s",
        "arl-u",
        "bmg-g21",
        "bmg-g31",
        "cri",
        "lnl-m",
        "nvl-h",
        "nvl-hx",
        "nvl-p",
        "nvl-s",
        "nvl-u",
        "nvl-ul",
        "ptl-h",
        "ptl-u",
        "wcl",
    }
)

TARGET_SETS: dict[str, list[tuple[str, str]]] = {
    "cuda-sm80-plus": [("cuda", arch) for arch in CUDA_SM_80_PLUS],
    "rocm-gfx-all": [("rocm", arch) for arch in ROCM_GFX_CATALOG],
    "intel-all": [("intel_sycl", arch) for arch in INTEL_GPU_CATALOG],
    "representative": [
        ("cuda", "sm_90"),
        ("cuda", "sm_100"),
        ("cuda", "sm_120"),
        ("rocm", "gfx90a"),
        ("rocm", "gfx942"),
        ("rocm", "gfx950"),
        ("rocm", "gfx1200"),
        ("intel_sycl", "spir64_gen"),
        ("intel_sycl", "intel_gpu_bmg_g21"),
        ("intel_sycl", "intel_gpu_ptl_h"),
    ],
}
TARGET_SETS["full"] = (
    TARGET_SETS["cuda-sm80-plus"] + TARGET_SETS["rocm-gfx-all"] + TARGET_SETS["intel-all"]
)
DEFAULT_TARGET_SET = "full"

DEFAULT_CONFIG_PATH = "gpu-audit.yaml"

BUILTIN_AUDIT_CONFIG: dict[str, Any] = {
    "audit": {
        "assumed_block_threads": 256,
        "min_estimated_occupancy": 0.5,
        "high_resource_pressure_ratio": 0.8,
    },
    "hardware_profiles": {
        "cuda": {
            "default": {
                "profile_source": "builtin_generic_cuda_sm80_plus",
                "warp_size": 32,
                "max_threads_per_sm": 2048,
                "max_blocks_per_sm": 32,
                "max_warps_per_sm": 64,
                "registers_per_sm": 65536,
                "shared_memory_per_sm": 102400,
            }
        },
        "rocm": {
            "default": {
                "profile_source": "builtin_generic_amdgpu",
                "max_waves_per_cu": 40,
                "lds_bytes_per_cu": 65536,
                "max_vgpr_per_thread": 256,
                "max_sgpr_per_wave": 128,
            }
        },
        "intel_sycl": {
            "default": {
                "profile_source": "builtin_generic_intel_gpu",
                "max_grf_per_thread": 256,
                "max_threads_per_eu": 8,
            }
        },
    },
}


@dataclass
class CommandResult:
    cmd: list[str]
    returncode: int | None
    stdout: str
    stderr: str
    duration_seconds: float
    timed_out: bool = False
    error: str | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "cmd": self.cmd,
            "command": shlex.join(self.cmd),
            "returncode": self.returncode,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "duration_seconds": round(self.duration_seconds, 3),
            "timed_out": self.timed_out,
            "error": self.error,
        }


def prepend_env_path(env: dict[str, str], key: str, paths: list[Path]) -> None:
    existing = [item for item in env.get(key, "").split(":") if item]
    prefix = [str(path) for path in paths if path.exists()]
    merged: list[str] = []
    for item in prefix + existing:
        if item not in merged:
            merged.append(item)
    if merged:
        env[key] = ":".join(merged)


def command_env(cmd: list[str], env: dict[str, str] | None = None) -> dict[str, str]:
    final_env = (env or os.environ).copy()
    if not cmd:
        return final_env

    exe = Path(cmd[0])
    oneapi_root = Path(final_env.get("ONEAPI_ROOT") or "/opt/intel/oneapi")
    if exe.name in {"sycl-ls", "zeinfo", "clinfo"}:
        prepend_env_path(
            final_env,
            "LD_LIBRARY_PATH",
            [
                oneapi_root / "2025.3" / "lib",
                oneapi_root / "umf" / "1.0" / "lib",
                oneapi_root / "compiler" / "2025.3" / "lib",
                oneapi_root / "compiler" / "2025.3" / "opt" / "compiler" / "lib",
            ],
        )
    if exe.name != "ocloc":
        return final_env

    ocloc_dir = exe.resolve().parent
    env_iga_lib = final_env.get("INTEL_GPU_IGA_LIB")
    iga_dirs = [
        ocloc_dir,
        *( [Path(env_iga_lib)] if env_iga_lib else [] ),
        oneapi_root / "debugger" / "2025.3" / "opt" / "debugger" / "lib",
        oneapi_root / "2025.3" / "opt" / "debugger" / "lib",
    ]
    prepend_env_path(final_env, "LD_LIBRARY_PATH", iga_dirs)

    # This VTune-bundled ocloc ships libigc.so but some paths try to dlopen
    # libigc.so.1. Preloading the local libigc keeps compile/disasm offline.
    libigc = ocloc_dir / "libigc.so"
    if libigc.exists():
        existing_preload = [item for item in final_env.get("LD_PRELOAD", "").split() if item]
        if str(libigc) not in existing_preload:
            final_env["LD_PRELOAD"] = " ".join([str(libigc), *existing_preload])
    return final_env


def run_command(
    cmd: list[str],
    *,
    timeout: int,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> CommandResult:
    start = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            env=command_env(cmd, env),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
        )
        duration = time.monotonic() - start
        return CommandResult(
            cmd=cmd,
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            duration_seconds=duration,
        )
    except subprocess.TimeoutExpired as exc:
        duration = time.monotonic() - start
        return CommandResult(
            cmd=cmd,
            returncode=None,
            stdout=exc.stdout or "",
            stderr=exc.stderr or "",
            duration_seconds=duration,
            timed_out=True,
            error=f"timed out after {timeout}s",
        )
    except OSError as exc:
        duration = time.monotonic() - start
        return CommandResult(
            cmd=cmd,
            returncode=None,
            stdout="",
            stderr="",
            duration_seconds=duration,
            error=str(exc),
        )


def first_nonempty_line(text: str) -> str | None:
    preferred_patterns = [
        r"^Cuda compilation tools, release ",
        r"^Intel\(R\) oneAPI ",
        r"^HIP version:\s+\S",
        r"^AMD clang version ",
        r"^SPIRV-Tools ",
        r"^NVIDIA \(R\) ",
        r"^LLVM version ",
    ]
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for pattern in preferred_patterns:
        for line in lines:
            if re.search(pattern, line):
                return line
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return None


def probe_tool(backend: str, name: str, timeout: int) -> dict[str, Any]:
    path = resolve_tool_path(backend, name)
    if not path:
        return {"status": "missing", "path": None}

    args = VERSION_ARGS.get(name, ["--version"])
    result = run_command([path, *args], timeout=timeout)
    raw = (result.stdout + "\n" + result.stderr).strip()
    return {
        "status": "present",
        "path": path,
        "version_summary": first_nonempty_line(raw),
        "version_probe": result.to_json(),
    }


def collect_tool_probe(timeout: int) -> dict[str, Any]:
    tool_cache: dict[tuple[str, str], dict[str, Any]] = {}
    backend_probe: dict[str, Any] = {}

    for backend, tools in BACKEND_TOOLS.items():
        backend_tools: dict[str, Any] = {}
        missing: list[str] = []
        present: list[str] = []
        for tool in tools:
            cache_key = (backend, tool)
            if cache_key not in tool_cache:
                tool_cache[cache_key] = probe_tool(backend, tool, timeout)
            backend_tools[tool] = tool_cache[cache_key]
            if tool_cache[cache_key]["status"] == "present":
                present.append(tool)
            else:
                missing.append(tool)
        backend_probe[backend] = {
            "status": "present" if present else "missing",
            "present_tools": present,
            "missing_tools": missing,
            "tools": backend_tools,
        }

    return backend_probe


def parse_targets(raw_targets: str | None, target_set: str) -> list[tuple[str, str]]:
    if not raw_targets:
        try:
            return TARGET_SETS[target_set]
        except KeyError as exc:
            raise SystemExit(
                f"unknown target set {target_set!r}; expected one of {sorted(TARGET_SETS)}"
            ) from exc

    targets: list[tuple[str, str]] = []
    for item in raw_targets.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise SystemExit(f"target must use backend:arch format: {item}")
        backend, arch = item.split(":", 1)
        backend = backend.strip()
        arch = arch.strip()
        if backend not in BACKEND_TOOLS:
            raise SystemExit(f"unknown backend {backend!r}; expected one of {sorted(BACKEND_TOOLS)}")
        if not arch:
            raise SystemExit(f"empty arch in target {item!r}")
        targets.append((backend, arch))
    return targets


def parse_arch_list(text: str, pattern: str) -> list[str]:
    return sorted(set(re.findall(pattern, text)))


def cuda_declared_support(arch: str, gpu_codes: list[str]) -> tuple[bool, str]:
    if arch in gpu_codes:
        return True, "direct"

    match = re.fullmatch(r"(sm_\d+)[a-z]", arch)
    if match and match.group(1) in gpu_codes:
        return True, "base_arch_listed_variant_requires_smoke"

    return False, "not_listed"


def cuda_declared_arch_support(timeout: int) -> dict[str, Any]:
    nvcc = resolve_tool_path("cuda", "nvcc")
    if not nvcc:
        return {"status": "skipped", "reason": "missing nvcc"}

    code_result = run_command([nvcc, "--list-gpu-code"], timeout=timeout)
    arch_result = run_command([nvcc, "--list-gpu-arch"], timeout=timeout)
    gpu_codes = parse_arch_list(code_result.stdout + "\n" + code_result.stderr, r"\bsm_\d+[a-z]?\b")
    virtual_arches = parse_arch_list(
        arch_result.stdout + "\n" + arch_result.stderr,
        r"\bcompute_\d+[a-z]?\b",
    )
    return {
        "status": "ok" if code_result.returncode == 0 else "error",
        "gpu_codes": gpu_codes,
        "virtual_arches": virtual_arches,
        "list_gpu_code": code_result.to_json(),
        "list_gpu_arch": arch_result.to_json(),
    }


def write_text(path: Path, data: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data, encoding="utf-8")


def cuda_smoke_compile(arch: str, run_dir: Path, timeout: int) -> dict[str, Any]:
    nvcc = resolve_tool_path("cuda", "nvcc")
    if not nvcc:
        return {"status": "skipped", "reason": "missing nvcc"}

    work_dir = run_dir / "smoke" / f"cuda-{arch}"
    work_dir.mkdir(parents=True, exist_ok=True)
    src = work_dir / "probe.cu"
    out = work_dir / f"probe.{arch}.cubin"
    write_text(
        src,
        """
extern "C" __global__ void gpu_audit_probe(float *data) {
  int i = threadIdx.x + blockIdx.x * blockDim.x;
  data[i] = data[i] + 1.0f;
}
""".lstrip(),
    )
    result = run_command(
        [
            nvcc,
            "-std=c++17",
            "--cubin",
            f"-arch={arch}",
            "-Xptxas=-v,-warn-spills,-warn-lmem-usage",
            "-o",
            out.name,
            src.name,
        ],
        timeout=timeout,
        cwd=work_dir,
    )
    write_text(work_dir / "compile.stdout.txt", result.stdout)
    write_text(work_dir / "compile.stderr.txt", result.stderr)
    return {
        "status": "supported" if result.returncode == 0 else "unsupported",
        "artifact": str(out.relative_to(run_dir)) if out.exists() else None,
        "stdout": str((work_dir / "compile.stdout.txt").relative_to(run_dir)),
        "stderr": str((work_dir / "compile.stderr.txt").relative_to(run_dir)),
        "compile": result.to_json(),
    }


def rocm_smoke_compile(arch: str, run_dir: Path, timeout: int) -> dict[str, Any]:
    amdclang = resolve_tool_path("rocm", "amdclang++")
    hipcc = resolve_tool_path("rocm", "hipcc")
    if not amdclang and not hipcc:
        return {"status": "skipped", "reason": "missing amdclang++/hipcc"}

    work_dir = run_dir / "smoke" / f"rocm-{arch}"
    work_dir.mkdir(parents=True, exist_ok=True)
    src = work_dir / "probe.hip"
    out = work_dir / f"probe.{arch}.o"
    if amdclang:
        write_text(
            src,
            """
extern "C" __attribute__((global)) void gpu_audit_probe(float *data) {
  data[0] = data[0] + 1.0f;
}
""".lstrip(),
        )
        cmd = [
            amdclang,
            "-x",
            "hip",
            "--cuda-device-only",
            "-c",
            f"--offload-arch={arch}",
            "-nogpuinc",
            "-nogpulib",
            "-o",
            out.name,
            src.name,
        ]
        compiler = "amdclang++"
    else:
        write_text(
            src,
            """
#include <hip/hip_runtime.h>

extern "C" __global__ void gpu_audit_probe(float *data) {
  int i = threadIdx.x + blockIdx.x * blockDim.x;
  data[i] = data[i] + 1.0f;
}
""".lstrip(),
        )
        cmd = [hipcc, "-O2", "-c", f"--offload-arch={arch}", "-o", out.name, src.name]
        compiler = "hipcc"

    result = run_command(cmd, timeout=timeout, cwd=work_dir)
    write_text(work_dir / "compile.stdout.txt", result.stdout)
    write_text(work_dir / "compile.stderr.txt", result.stderr)
    return {
        "status": "supported" if result.returncode == 0 else "unsupported",
        "compiler": compiler,
        "artifact": str(out.relative_to(run_dir)) if out.exists() else None,
        "stdout": str((work_dir / "compile.stdout.txt").relative_to(run_dir)),
        "stderr": str((work_dir / "compile.stderr.txt").relative_to(run_dir)),
        "compile": result.to_json(),
    }


def intel_sycl_smoke_compile(arch: str, run_dir: Path, timeout: int) -> dict[str, Any]:
    compiler = resolve_tool_path("intel_sycl", "icpx") or resolve_tool_path("intel_sycl", "dpcpp")
    if not compiler:
        return {"status": "skipped", "reason": "missing icpx/dpcpp"}

    work_dir = run_dir / "smoke" / f"intel_sycl-{arch}"
    work_dir.mkdir(parents=True, exist_ok=True)
    src = work_dir / "probe.cpp"
    out = work_dir / f"probe.{arch}.spv"
    write_text(
        src,
        """
#include <sycl/sycl.hpp>

void gpu_audit_probe(float *data, sycl::queue &q) {
  q.parallel_for(sycl::range<1>(64), [=](sycl::id<1> i) {
    data[i] = data[i] + 1.0f;
  });
}
""".lstrip(),
    )

    target_triple = arch if arch in {"spir64", "spir64_gen", "spir64_x86_64"} else "spir64_gen"
    cmd = [
        compiler,
        "-fsycl",
        "-fsycl-device-only",
        f"-fsycl-targets={target_triple}",
        f"-Xspirv-translator={target_triple}",
        "-spirv-ext=-SPV_INTEL_memory_access_aliasing",
        "-fsycl-device-obj=spirv",
        "-o",
        out.name,
        src.name,
    ]
    if arch.startswith("intel_gpu_"):
        cmd[4:4] = ["-Xsycl-target-backend=spir64_gen", f"-device {arch}"]

    result = run_command(cmd, timeout=timeout, cwd=work_dir)
    write_text(work_dir / "compile.stdout.txt", result.stdout)
    write_text(work_dir / "compile.stderr.txt", result.stderr)
    return {
        "status": "supported" if result.returncode == 0 else "unsupported",
        "artifact": str(out.relative_to(run_dir)) if out.exists() else None,
        "stdout": str((work_dir / "compile.stdout.txt").relative_to(run_dir)),
        "stderr": str((work_dir / "compile.stderr.txt").relative_to(run_dir)),
        "compile": result.to_json(),
    }


def probe_targets(
    targets: list[tuple[str, str]],
    *,
    run_dir: Path,
    timeout: int,
    smoke: bool,
) -> dict[str, Any]:
    results: dict[str, Any] = {"targets": []}
    cuda_declared = cuda_declared_arch_support(timeout)
    results["cuda_declared_arches"] = cuda_declared

    for backend, arch in targets:
        item: dict[str, Any] = {"backend": backend, "arch": arch}
        if backend == "cuda":
            declared = cuda_declared.get("gpu_codes", [])
            support, mode = cuda_declared_support(arch, declared)
            item["declared_support"] = support
            item["declared_support_mode"] = mode
            item["declared_support_source"] = "nvcc --list-gpu-code"
            if smoke:
                item["smoke"] = cuda_smoke_compile(arch, run_dir, timeout)
        elif backend == "rocm":
            item["declared_support"] = None
            item["declared_support_source"] = "smoke_compile_only"
            if smoke:
                item["smoke"] = rocm_smoke_compile(arch, run_dir, timeout)
        elif backend == "intel_sycl":
            item["declared_support"] = None
            item["declared_support_source"] = "smoke_compile_only"
            if smoke:
                item["smoke"] = intel_sycl_smoke_compile(arch, run_dir, timeout)
        results["targets"].append(item)

    return results


def parse_ptxas_verbose(text: str) -> dict[str, Any]:
    kernels: dict[str, dict[str, Any]] = {}
    current = "<unknown>"
    for line in text.splitlines():
        entry_match = re.search(r"Compiling entry function '([^']+)'", line)
        if entry_match:
            current = entry_match.group(1)
            kernels.setdefault(current, {})

        used_match = re.search(r"Used\s+(\d+)\s+registers", line)
        if used_match:
            kernels.setdefault(current, {})["registers_per_thread"] = int(used_match.group(1))

        stack_match = re.search(r"(\d+)\s+bytes\s+stack\s+frame", line)
        if stack_match:
            kernels.setdefault(current, {})["stack_frame_bytes"] = int(stack_match.group(1))

        spill_store_match = re.search(r"(\d+)\s+bytes\s+spill\s+stores", line)
        if spill_store_match:
            kernels.setdefault(current, {})["spill_stores_bytes"] = int(spill_store_match.group(1))

        spill_load_match = re.search(r"(\d+)\s+bytes\s+spill\s+loads", line)
        if spill_load_match:
            kernels.setdefault(current, {})["spill_loads_bytes"] = int(spill_load_match.group(1))

    return {"kernels": kernels}


def audit_ptxas_log(
    log_path: Path,
    *,
    max_registers: int | None,
    max_spill_bytes: int | None,
) -> dict[str, Any]:
    text = log_path.read_text(encoding="utf-8", errors="replace")
    parsed = parse_ptxas_verbose(text)
    findings: list[dict[str, Any]] = []

    for entrypoint, data in parsed["kernels"].items():
        registers = data.get("registers_per_thread")
        if max_registers is not None and registers is not None and registers > max_registers:
            findings.append(
                {
                    "rule_id": "cuda.ptxas.registers.over_budget",
                    "severity": "fail",
                    "confidence": "exact",
                    "entrypoint": entrypoint,
                    "message": f"ptxas used {registers} registers, budget is {max_registers}.",
                    "evidence": data,
                }
            )

        spill_total = data.get("spill_stores_bytes", 0) + data.get("spill_loads_bytes", 0)
        if max_spill_bytes is not None and spill_total > max_spill_bytes:
            findings.append(
                {
                    "rule_id": "cuda.ptxas.spill.over_budget",
                    "severity": "fail",
                    "confidence": "exact",
                    "entrypoint": entrypoint,
                    "message": f"ptxas reported {spill_total} spill bytes, budget is {max_spill_bytes}.",
                    "evidence": data,
                }
            )

    status = "fail" if any(f["severity"] == "fail" for f in findings) else "ok"
    return {"status": status, "parsed": parsed, "findings": findings}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def relpath(path: Path, base: Path) -> str:
    try:
        return str(path.relative_to(base))
    except ValueError:
        return str(path)


def add_artifact(artifacts: list[dict[str, Any]], *, kind: str, path: Path, run_dir: Path) -> None:
    if not path.exists():
        return
    artifacts.append(
        {
            "kind": kind,
            "path": relpath(path, run_dir),
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }
    )


def add_artifacts_under(
    artifacts: list[dict[str, Any]],
    *,
    kind_prefix: str,
    directory: Path,
    run_dir: Path,
) -> None:
    if not directory.exists():
        return
    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.name.lstrip(".") or path.name
        add_artifact(artifacts, kind=f"{kind_prefix}.{suffix}", path=path, run_dir=run_dir)


def make_finding(
    *,
    rule_id: str,
    severity: str,
    confidence: str,
    backend: str,
    arch: str,
    message: str,
    evidence: dict[str, Any] | None = None,
    suggested_next_step: str | None = None,
    entrypoint: str | None = None,
) -> dict[str, Any]:
    finding: dict[str, Any] = {
        "rule_id": rule_id,
        "severity": severity,
        "confidence": confidence,
        "backend": backend,
        "arch": arch,
        "message": message,
        "evidence": evidence or {},
    }
    if suggested_next_step:
        finding["suggested_next_step"] = suggested_next_step
    if entrypoint:
        finding["entrypoint"] = entrypoint
    return finding


def deep_merge_dicts(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge_dicts(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def parse_config_scalar(raw: str) -> Any:
    value = raw.strip()
    if not value:
        return ""
    if value[0:1] in {"'", '"'} and value[-1:] == value[0]:
        return value[1:-1]
    lowered = value.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if lowered in {"null", "none", "~"}:
        return None
    try:
        return int(value, 0)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def split_yaml_key_value(stripped: str) -> tuple[str, str] | None:
    quote: str | None = None
    for index, char in enumerate(stripped):
        if char in {"'", '"'}:
            if quote == char:
                quote = None
            elif quote is None:
                quote = char
            continue
        if char == ":" and quote is None:
            return stripped[:index], stripped[index + 1 :]
    return None


def parse_simple_yaml_mapping(text: str) -> dict[str, Any]:
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()
        if stripped.startswith("- "):
            raise ValueError(f"line {lineno}: lists are not supported by the built-in config parser")
        split = split_yaml_key_value(stripped)
        if not split:
            raise ValueError(f"line {lineno}: expected key: value")
        key, value = split
        key = key.strip().strip("'\"")
        value = value.strip()
        if not key:
            raise ValueError(f"line {lineno}: empty key")
        while stack and indent <= stack[-1][0]:
            stack.pop()
        if not stack:
            raise ValueError(f"line {lineno}: invalid indentation")
        parent = stack[-1][1]
        if value == "":
            child: dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = parse_config_scalar(value)
    return root


def load_audit_config(path: str | None) -> dict[str, Any]:
    config = copy.deepcopy(BUILTIN_AUDIT_CONFIG)
    metadata: dict[str, Any] = {
        "path": path or None,
        "source": "builtin",
        "loaded": False,
    }
    if not path:
        config["_metadata"] = metadata
        return config

    config_path = Path(path)
    if not config_path.exists():
        metadata["source"] = "builtin_missing_file"
        config["_metadata"] = metadata
        return config

    text = config_path.read_text(encoding="utf-8")
    try:
        loaded = json.loads(text)
        parser = "json"
    except json.JSONDecodeError:
        loaded = parse_simple_yaml_mapping(text)
        parser = "simple_yaml"
    if not isinstance(loaded, dict):
        raise SystemExit(f"audit config must be a mapping: {config_path}")

    config = deep_merge_dicts(config, loaded)
    metadata.update(
        {
            "path": str(config_path),
            "source": parser,
            "loaded": True,
            "sha256": sha256_file(config_path),
        }
    )
    config["_metadata"] = metadata
    return config


def config_audit_value(config: dict[str, Any], key: str, default: Any) -> Any:
    audit = config.get("audit")
    if isinstance(audit, dict) and key in audit:
        return audit[key]
    return default


def config_int(config: dict[str, Any], key: str, default: int) -> int:
    value = config_audit_value(config, key, default)
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def config_float(config: dict[str, Any], key: str, default: float) -> float:
    value = config_audit_value(config, key, default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def target_override(config: dict[str, Any], backend: str, arch: str) -> dict[str, Any]:
    overrides = config.get("target_overrides")
    if not isinstance(overrides, dict):
        return {}
    key = f"{backend}:{arch}"
    value = overrides.get(key)
    return value if isinstance(value, dict) else {}


def effective_audit_value(config: dict[str, Any], backend: str, arch: str, key: str, default: Any) -> Any:
    overrides = target_override(config, backend, arch)
    if key in overrides:
        return overrides[key]
    return config_audit_value(config, key, default)


def effective_int(config: dict[str, Any], backend: str, arch: str, key: str, default: int) -> int:
    value = effective_audit_value(config, backend, arch, key, default)
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def effective_float(config: dict[str, Any], backend: str, arch: str, key: str, default: float) -> float:
    value = effective_audit_value(config, backend, arch, key, default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def hardware_profile(config: dict[str, Any], backend: str, arch: str) -> dict[str, Any]:
    profiles = config.get("hardware_profiles")
    if not isinstance(profiles, dict):
        return {}
    backend_profiles = profiles.get(backend)
    if not isinstance(backend_profiles, dict):
        return {}
    profile: dict[str, Any] = {}
    default_profile = backend_profiles.get("default")
    if isinstance(default_profile, dict):
        profile = copy.deepcopy(default_profile)
    arch_profile = backend_profiles.get(arch)
    if isinstance(arch_profile, dict):
        profile = deep_merge_dicts(profile, arch_profile)
    return profile


def numeric_profile_value(profile: dict[str, Any], key: str, default: int | float) -> int | float:
    value = profile.get(key, default)
    try:
        if isinstance(default, int):
            return int(value)
        return float(value)
    except (TypeError, ValueError):
        return default


def first_finding(findings: list[dict[str, Any]], rule_id: str) -> dict[str, Any] | None:
    for finding in findings:
        if finding.get("rule_id") == rule_id:
            return finding
    return None


def all_findings(findings: list[dict[str, Any]], rule_id: str) -> list[dict[str, Any]]:
    return [finding for finding in findings if finding.get("rule_id") == rule_id]


def rounded(value: float | int | None, digits: int = 3) -> float | int | None:
    if value is None:
        return None
    if isinstance(value, int):
        return value
    return round(value, digits)


def ratio(numerator: int | float | None, denominator: int | float | None) -> float | None:
    if numerator is None or denominator in (None, 0):
        return None
    return float(numerator) / float(denominator)


def cuda_compute_capability(arch: str) -> str | None:
    match = re.fullmatch(r"sm_(\d+)([a-z]*)", arch)
    if not match:
        return None
    digits, suffix = match.groups()
    if len(digits) == 2:
        major, minor = digits[0], digits[1]
    else:
        major, minor = digits[:-1], digits[-1]
    return f"{int(major)}.{minor}{suffix}"


def largest_cuda_function_resource(findings: list[dict[str, Any]]) -> dict[str, Any] | None:
    resource_finding = first_finding(findings, "cuda.cuobjdump.resources.summary")
    if not resource_finding:
        return None
    functions = resource_finding.get("evidence", {}).get("functions")
    if not isinstance(functions, dict) or not functions:
        return None
    return max(
        (data for data in functions.values() if isinstance(data, dict)),
        key=lambda data: int(data.get("shared", 0)) + int(data.get("local", 0)) + int(data.get("reg", 0)),
        default=None,
    )


def cuda_resource_saturation_findings(
    arch: str,
    findings: list[dict[str, Any]],
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    backend = "cuda"
    ptxas_summaries = all_findings(findings, "cuda.ptxas.resources.summary")
    if not ptxas_summaries:
        return [
            make_finding(
                rule_id="cuda.resource.occupancy.estimated_missing",
                severity="skipped",
                confidence="exact",
                backend=backend,
                arch=arch,
                message="Cannot estimate CUDA resource saturation without ptxas resource data.",
            )
        ]

    profile = hardware_profile(config, backend, arch)
    block_threads = effective_int(config, backend, arch, "assumed_block_threads", 256)
    min_occupancy = effective_float(config, backend, arch, "min_estimated_occupancy", 0.5)
    warp_size = int(numeric_profile_value(profile, "warp_size", 32))
    max_threads_per_sm = int(numeric_profile_value(profile, "max_threads_per_sm", 2048))
    max_blocks_per_sm = int(numeric_profile_value(profile, "max_blocks_per_sm", 32))
    max_warps_per_sm = int(numeric_profile_value(profile, "max_warps_per_sm", 64))
    registers_per_sm = int(numeric_profile_value(profile, "registers_per_sm", 65536))
    shared_memory_per_sm = int(numeric_profile_value(profile, "shared_memory_per_sm", 102400))
    cuobjdump_resources = largest_cuda_function_resource(findings) or {}

    results: list[dict[str, Any]] = []
    for ptxas in ptxas_summaries:
        data = ptxas.get("evidence", {})
        registers_per_thread = data.get("registers_per_thread")
        if not isinstance(registers_per_thread, int):
            continue
        shared_bytes = int(cuobjdump_resources.get("shared", 0) or 0)
        local_bytes = int(cuobjdump_resources.get("local", 0) or 0)
        stack_frame_bytes = int(data.get("stack_frame_bytes", 0) or 0)
        spill_bytes = int(data.get("spill_stores_bytes", 0) or 0) + int(data.get("spill_loads_bytes", 0) or 0)
        warps_per_block = max(1, math.ceil(block_threads / max(1, warp_size)))
        regs_per_block = registers_per_thread * block_threads
        blocks_by_registers = registers_per_sm // regs_per_block if regs_per_block > 0 else max_blocks_per_sm
        blocks_by_shared = shared_memory_per_sm // shared_bytes if shared_bytes > 0 else max_blocks_per_sm
        blocks_by_threads = max_threads_per_sm // block_threads if block_threads > 0 else max_blocks_per_sm
        blocks_by_warps = max_warps_per_sm // warps_per_block if warps_per_block > 0 else max_blocks_per_sm
        limits = {
            "max_blocks": max_blocks_per_sm,
            "registers": blocks_by_registers,
            "shared_memory": blocks_by_shared,
            "threads": blocks_by_threads,
            "warps": blocks_by_warps,
        }
        active_blocks = max(0, min(limits.values()))
        active_warps = active_blocks * warps_per_block
        occupancy = min(1.0, active_warps / max_warps_per_sm) if max_warps_per_sm else None
        limiting_resources = [name for name, value in limits.items() if value == active_blocks]
        severity = "warn" if occupancy is not None and occupancy < min_occupancy else "info"
        results.append(
            make_finding(
                rule_id=(
                    "cuda.resource.occupancy.estimated_low"
                    if severity == "warn"
                    else "cuda.resource.occupancy.estimated_summary"
                ),
                severity=severity,
                confidence="heuristic",
                backend=backend,
                arch=arch,
                entrypoint=ptxas.get("entrypoint"),
                message=(
                    f"Estimated CUDA occupancy is {rounded(occupancy)} using {block_threads} assumed threads per block; "
                    f"limiting resources: {', '.join(limiting_resources)}."
                ),
                evidence={
                    "compute_capability": cuda_compute_capability(arch),
                    "profile": profile,
                    "assumed_block_threads": block_threads,
                    "registers_per_thread": registers_per_thread,
                    "shared_bytes_per_block": shared_bytes,
                    "local_bytes": local_bytes,
                    "stack_frame_bytes": stack_frame_bytes,
                    "spill_bytes": spill_bytes,
                    "warps_per_block": warps_per_block,
                    "limits_active_blocks": limits,
                    "active_blocks_per_sm": active_blocks,
                    "active_warps_per_sm": active_warps,
                    "estimated_occupancy": rounded(occupancy),
                    "min_estimated_occupancy": min_occupancy,
                    "limiting_resources": limiting_resources,
                },
                suggested_next_step=(
                    "Tune block size, register pressure, shared memory use, or launch bounds for the target GPU profile."
                    if severity == "warn"
                    else None
                ),
            )
        )
    return results


def rocm_resource_saturation_findings(
    arch: str,
    findings: list[dict[str, Any]],
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    backend = "rocm"
    metadata_finding = first_finding(findings, "rocm.metadata.resources.summary")
    if not metadata_finding:
        return [
            make_finding(
                rule_id="rocm.resource.occupancy.estimated_missing",
                severity="skipped",
                confidence="exact",
                backend=backend,
                arch=arch,
                message="Cannot estimate ROCm resource saturation without code object metadata.",
            )
        ]
    metadata = metadata_finding.get("evidence", {})
    profile = hardware_profile(config, backend, arch)
    block_threads = effective_int(config, backend, arch, "assumed_block_threads", 256)
    min_occupancy = effective_float(config, backend, arch, "min_estimated_occupancy", 0.5)
    high_pressure = effective_float(config, backend, arch, "high_resource_pressure_ratio", 0.8)
    max_waves_per_cu = int(numeric_profile_value(profile, "max_waves_per_cu", 40))
    lds_bytes_per_cu = int(numeric_profile_value(profile, "lds_bytes_per_cu", 65536))
    max_vgpr_per_thread = int(numeric_profile_value(profile, "max_vgpr_per_thread", 256))
    max_sgpr_per_wave = int(numeric_profile_value(profile, "max_sgpr_per_wave", 128))
    wavefront_size = int(metadata.get("wavefront_size", 64) or 64)
    waves_per_workgroup = max(1, math.ceil(block_threads / max(1, wavefront_size)))
    lds_bytes = metadata.get("group_segment_fixed_size")
    vgpr_count = metadata.get("vgpr_count")
    sgpr_count = metadata.get("sgpr_count")
    agpr_count = metadata.get("agpr_count")
    private_bytes = metadata.get("private_segment_fixed_size")
    blocks_by_lds = lds_bytes_per_cu // int(lds_bytes) if isinstance(lds_bytes, int) and lds_bytes > 0 else max_waves_per_cu // waves_per_workgroup
    estimated_waves = min(max_waves_per_cu, max(0, blocks_by_lds) * waves_per_workgroup)
    wave_occupancy = estimated_waves / max_waves_per_cu if max_waves_per_cu else None
    vgpr_pressure = ratio(vgpr_count if isinstance(vgpr_count, int) else None, max_vgpr_per_thread)
    sgpr_pressure = ratio(sgpr_count if isinstance(sgpr_count, int) else None, max_sgpr_per_wave)
    lds_pressure = ratio(lds_bytes if isinstance(lds_bytes, int) else None, lds_bytes_per_cu)
    pressure_values = {
        "vgpr": vgpr_pressure,
        "sgpr": sgpr_pressure,
        "lds": lds_pressure,
    }
    high_pressure_resources = [
        name for name, value in pressure_values.items() if value is not None and value >= high_pressure
    ]
    low_occupancy = wave_occupancy is not None and wave_occupancy < min_occupancy
    severity = "warn" if high_pressure_resources or low_occupancy else "info"
    return [
        make_finding(
            rule_id=(
                "rocm.resource.pressure.estimated_high"
                if severity == "warn"
                else "rocm.resource.pressure.estimated_summary"
            ),
            severity=severity,
            confidence="heuristic",
            backend=backend,
            arch=arch,
            entrypoint=metadata_finding.get("entrypoint"),
            message=(
                f"Estimated ROCm wave occupancy is {rounded(wave_occupancy)} using {block_threads} assumed workgroup threads; "
                f"high-pressure resources: {', '.join(high_pressure_resources) or 'none'}."
            ),
            evidence={
                "profile": profile,
                "assumed_workgroup_threads": block_threads,
                "wavefront_size": wavefront_size,
                "waves_per_workgroup": waves_per_workgroup,
                "estimated_waves_per_cu": estimated_waves,
                "estimated_wave_occupancy": rounded(wave_occupancy),
                "min_estimated_occupancy": min_occupancy,
                "high_resource_pressure_ratio": high_pressure,
                "vgpr_count": vgpr_count,
                "sgpr_count": sgpr_count,
                "agpr_count": agpr_count,
                "lds_bytes": lds_bytes,
                "private_segment_bytes": private_bytes,
                "pressure": {key: rounded(value) for key, value in pressure_values.items()},
                "high_pressure_resources": high_pressure_resources,
            },
            suggested_next_step=(
                "Check target-specific VGPR/SGPR/LDS occupancy limits and consider launch/workgroup or live-range tuning."
                if severity == "warn"
                else None
            ),
        )
    ]


def intel_resource_saturation_findings(
    arch: str,
    findings: list[dict[str, Any]],
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    backend = "intel_sycl"
    summary = first_finding(findings, "intel.ocloc.disasm.summary")
    if not summary:
        return [
            make_finding(
                rule_id="intel.resource.native_metadata.missing",
                severity="skipped",
                confidence="exact",
                backend=backend,
                arch=arch,
                message="Cannot estimate Intel GRF/EU resource pressure without ocloc native binary metadata.",
            )
        ]
    ze_info = summary.get("evidence", {}).get("ze_info")
    if not isinstance(ze_info, dict) or not ze_info.get("kernels"):
        return [
            make_finding(
                rule_id="intel.resource.ze_info.missing",
                severity="skipped",
                confidence="exact",
                backend=backend,
                arch=arch,
                message="ocloc disassembly did not include .ze_info kernel metadata.",
            )
        ]
    profile = hardware_profile(config, backend, arch)
    high_pressure = effective_float(config, backend, arch, "high_resource_pressure_ratio", 0.8)
    min_occupancy = effective_float(config, backend, arch, "min_estimated_occupancy", 0.5)
    max_grf_per_thread = int(numeric_profile_value(profile, "max_grf_per_thread", 256))
    max_threads_per_eu = int(numeric_profile_value(profile, "max_threads_per_eu", 8))
    results: list[dict[str, Any]] = []
    for kernel in ze_info.get("kernels", []):
        if not isinstance(kernel, dict):
            continue
        grf_count = kernel.get("grf_count")
        eu_thread_count = kernel.get("eu_thread_count")
        simd_size = kernel.get("simd_size")
        grf_pressure = ratio(grf_count if isinstance(grf_count, int) else None, max_grf_per_thread)
        eu_thread_ratio = ratio(eu_thread_count if isinstance(eu_thread_count, int) else None, max_threads_per_eu)
        severity = (
            "warn"
            if (grf_pressure is not None and grf_pressure >= high_pressure)
            or (eu_thread_ratio is not None and eu_thread_ratio < min_occupancy)
            else "info"
        )
        results.append(
            make_finding(
                rule_id=(
                    "intel.resource.pressure.estimated_high"
                    if severity == "warn"
                    else "intel.resource.pressure.estimated_summary"
                ),
                severity=severity,
                confidence="strong",
                backend=backend,
                arch=arch,
                entrypoint=str(kernel.get("name")) if kernel.get("name") else None,
                message=(
                    f"Intel native metadata reports GRF pressure {rounded(grf_pressure)} "
                    f"and EU thread ratio {rounded(eu_thread_ratio)}."
                ),
                evidence={
                    "profile": profile,
                    "kernel": kernel,
                    "grf_pressure": rounded(grf_pressure),
                    "eu_thread_ratio": rounded(eu_thread_ratio),
                    "simd_size": simd_size,
                    "high_resource_pressure_ratio": high_pressure,
                    "min_estimated_occupancy": min_occupancy,
                },
                suggested_next_step=(
                    "Inspect GRF pressure, SIMD width selection, and backend register allocation for this Intel device target."
                    if severity == "warn"
                    else None
                ),
            )
        )
    return results


def compute_mix_findings(backend: str, arch: str, findings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if backend == "cuda":
        json_summary = first_finding(findings, "cuda.nvdisasm.json.summary")
        sass_summary = first_finding(findings, "cuda.sass.instruction.summary")
        opcodes = json_summary.get("evidence", {}).get("opcodes", {}) if json_summary else {}
        counts = sass_summary.get("evidence", {}).get("counts", {}) if sass_summary else {}
        compute_ops = 0
        tensor_ops = 0
        if isinstance(opcodes, dict):
            for opcode, count in opcodes.items():
                if re.search(r"(?:FADD|FMUL|FFMA|IMAD|MUFU|MMA|HMMA|WGMMA|DPA)", str(opcode), re.IGNORECASE):
                    compute_ops += int(count)
                if re.search(r"(?:MMA|HMMA|WGMMA)", str(opcode), re.IGNORECASE):
                    tensor_ops += int(count)
        memory_ops = 0
        if isinstance(counts, dict):
            memory_ops = sum(int(counts.get(name, 0) or 0) for name in ("global_load", "global_store", "shared_load", "shared_store", "atomic_or_reduction"))
        return [
            make_finding(
                rule_id="cuda.compute.instruction_mix.summary",
                severity="info",
                confidence="heuristic",
                backend=backend,
                arch=arch,
                message="CUDA compute/memory instruction mix estimated from SASS summaries.",
                evidence={
                    "compute_ops": compute_ops,
                    "tensor_ops": tensor_ops,
                    "memory_ops": memory_ops,
                    "memory_to_compute_ratio": rounded(ratio(memory_ops, compute_ops)),
                    "source_rules": ["cuda.nvdisasm.json.summary", "cuda.sass.instruction.summary"],
                },
            )
        ]

    if backend == "rocm":
        isa_summary = first_finding(findings, "rocm.isa.instruction.summary")
        counts = isa_summary.get("evidence", {}).get("counts", {}) if isa_summary else {}
        if not isinstance(counts, dict):
            counts = {}
        compute_ops = int(counts.get("valu", 0) or 0) + int(counts.get("salu", 0) or 0)
        tensor_ops = int(counts.get("mfma_or_wmma", 0) or 0)
        memory_ops = sum(
            int(counts.get(name, 0) or 0)
            for name in ("flat_load", "flat_store", "global_load", "global_store", "buffer_load", "buffer_store", "ds", "scalar_memory", "atomic")
        )
        return [
            make_finding(
                rule_id="rocm.compute.instruction_mix.summary",
                severity="info",
                confidence="heuristic",
                backend=backend,
                arch=arch,
                message="ROCm compute/memory instruction mix estimated from AMDGPU ISA categories.",
                evidence={
                    "compute_ops": compute_ops,
                    "tensor_ops": tensor_ops,
                    "memory_ops": memory_ops,
                    "memory_to_compute_ratio": rounded(ratio(memory_ops, compute_ops)),
                    "source_rules": ["rocm.isa.instruction.summary"],
                },
            )
        ]

    if backend == "intel_sycl":
        ocloc_summary = first_finding(findings, "intel.ocloc.disasm.summary")
        if ocloc_summary:
            asm_files = ocloc_summary.get("evidence", {}).get("asm_files", {})
            if isinstance(asm_files, dict):
                aggregate = {"send": 0, "math": 0, "barrier_or_sync": 0, "branch_or_jump": 0}
                for metrics in asm_files.values():
                    if not isinstance(metrics, dict):
                        continue
                    for key in aggregate:
                        aggregate[key] += int(metrics.get(key, 0) or 0)
                return [
                    make_finding(
                        rule_id="intel.compute.instruction_mix.summary",
                        severity="info",
                        confidence="heuristic",
                        backend=backend,
                        arch=arch,
                        message="Intel compute/message instruction mix estimated from ocloc assembly dump.",
                        evidence={
                            "compute_ops": aggregate["math"],
                            "memory_message_ops": aggregate["send"],
                            "memory_to_compute_ratio": rounded(ratio(aggregate["send"], aggregate["math"])),
                            "barrier_or_sync": aggregate["barrier_or_sync"],
                            "branch_or_jump": aggregate["branch_or_jump"],
                            "source_rules": ["intel.ocloc.disasm.summary"],
                        },
                    )
                ]
        llvm_summary = first_finding(findings, "intel.llvm-ir.summary")
        metrics = llvm_summary.get("evidence", {}) if llvm_summary else {}
        memory_ops = int(metrics.get("loads", 0) or 0) + int(metrics.get("stores", 0) or 0)
        compute_ops = int(metrics.get("calls", 0) or 0) + int(metrics.get("fast_math_flags", 0) or 0)
        return [
            make_finding(
                rule_id="intel.compute.ir_mix.summary",
                severity="info",
                confidence="heuristic",
                backend=backend,
                arch=arch,
                message="Intel compute/memory mix estimated from reverse-translated LLVM IR because native ocloc ISA was unavailable.",
                evidence={
                    "memory_ops": memory_ops,
                    "compute_proxy_ops": compute_ops,
                    "memory_to_compute_proxy_ratio": rounded(ratio(memory_ops, compute_ops)),
                    "source_rules": ["intel.llvm-ir.summary"],
                },
            )
        ]

    return []


def resource_and_compute_findings(
    backend: str,
    arch: str,
    findings: list[dict[str, Any]],
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    if backend == "cuda":
        return cuda_resource_saturation_findings(arch, findings, config) + compute_mix_findings(backend, arch, findings)
    if backend == "rocm":
        return rocm_resource_saturation_findings(arch, findings, config) + compute_mix_findings(backend, arch, findings)
    if backend == "intel_sycl":
        return intel_resource_saturation_findings(arch, findings, config) + compute_mix_findings(backend, arch, findings)
    return []


def count_patterns(text: str, patterns: dict[str, str]) -> dict[str, int]:
    return {name: len(re.findall(pattern, text, flags=re.IGNORECASE | re.MULTILINE)) for name, pattern in patterns.items()}


def first_error_line(text: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped[:500]
    return ""


def is_intel_memory_access_aliasing_validator_issue(text: str) -> bool:
    return "requires a type" in text and "NoAliasINTELMask" in text


def parse_cuda_resource_usage(text: str) -> dict[str, Any]:
    resources: dict[str, Any] = {"common": {}, "functions": {}}
    current: dict[str, int] | None = None
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped == "Common:":
            current = resources["common"]
            continue
        function_match = re.match(r"Function\s+([^:]+):", stripped)
        if function_match:
            current = {}
            resources["functions"][function_match.group(1)] = current
            continue
        if current is None:
            continue
        for key, value in re.findall(r"([A-Z][A-Z0-9_\[\]]*):(\d+)", stripped):
            current[key.lower()] = int(value)
    return resources


def find_nvdisasm_functions(node: Any) -> list[dict[str, Any]]:
    functions: list[dict[str, Any]] = []
    if isinstance(node, dict):
        if "function-name" in node:
            functions.append(node)
        for value in node.values():
            functions.extend(find_nvdisasm_functions(value))
    elif isinstance(node, list):
        for value in node:
            functions.extend(find_nvdisasm_functions(value))
    return functions


def parse_nvdisasm_json_summary(text: str) -> dict[str, Any]:
    parsed = json.loads(text)
    functions = find_nvdisasm_functions(parsed)
    opcode_counts: dict[str, int] = {}
    instruction_count = 0
    for function in functions:
        instructions = function.get("sass-instructions") or []
        instruction_count += len(instructions)
        for instruction in instructions:
            opcode = str(instruction.get("opcode", "")).split(".", 1)[0]
            if opcode:
                opcode_counts[opcode] = opcode_counts.get(opcode, 0) + 1
    return {
        "function_count": len(functions),
        "instruction_count": instruction_count,
        "opcodes": dict(sorted(opcode_counts.items())),
    }


def parse_dot_graph_metrics(text: str) -> dict[str, int]:
    node_count = 0
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(("digraph", "subgraph", "node ", "}", "legend_")):
            continue
        if "->" in stripped:
            continue
        if re.search(r"\]\s*;?$", stripped) and "[label=" in stripped:
            node_count += 1
    label_count = len(re.findall(r"\[label=", text)) - len(re.findall(r"legend_\w+\s+\[label=", text))
    return {"nodes": max(node_count, label_count), "edges": len(re.findall(r"->", text))}


def parse_elf_section_metrics(text: str) -> dict[str, Any]:
    metrics: dict[str, Any] = {"sections": {}, "symbols": {}}
    machine = re.search(r"Machine:\s+([^\n]+)", text)
    flags = re.search(r"Flags:\s+([^\n]+)", text)
    if machine:
        metrics["machine"] = machine.group(1).strip()
    if flags:
        metrics["flags"] = flags.group(1).strip()
    for line in text.splitlines():
        section = re.search(r"\[\s*\d+\]\s+(\S+)\s+\S+\s+[0-9A-Fa-f]+\s+[0-9A-Fa-f]+\s+([0-9A-Fa-f]+)", line)
        if section:
            metrics["sections"][section.group(1)] = int(section.group(2), 16)
    for line in text.splitlines():
        symbol = re.search(r"\s+\d+:\s+([0-9A-Fa-f]+)\s+(\d+)\s+(\S+)\s+\S+\s+\S+\s+\S+\s+(.+)$", line)
        if symbol:
            metrics["symbols"][symbol.group(4).strip()] = {
                "value": int(symbol.group(1), 16),
                "size": int(symbol.group(2)),
                "type": symbol.group(3),
            }
    return metrics


def parse_rocm_nm_resources(text: str) -> dict[str, Any]:
    resources: dict[str, Any] = {}
    for line in text.splitlines():
        match = re.match(r"([0-9A-Fa-f]+)\s+([0-9A-Fa-f]+)\s+\S\s+(.+)$", line.strip())
        if not match:
            continue
        name = match.group(3).strip()
        if name.endswith((".num_vgpr", ".num_agpr", ".numbered_sgpr", ".private_seg_size")) or ".uses_" in name:
            resources[name] = {"value": int(match.group(1), 16), "size": int(match.group(2), 16)}
    return resources


def parse_spirv_dis_metrics(text: str) -> dict[str, Any]:
    id_bound = re.search(r";\s*Bound:\s+(\d+)", text)
    capabilities = sorted(set(re.findall(r"\bOpCapability\s+(\S+)", text)))
    extensions = sorted(set(re.findall(r"\bOpExtension\s+\"([^\"]+)\"", text)))
    entry_points = re.findall(r"\bOpEntryPoint\s+\S+\s+%\S+\s+\"([^\"]+)\"", text)
    return {
        "id_bound": int(id_bound.group(1)) if id_bound else None,
        "capabilities": capabilities,
        "extensions": extensions,
        "entry_points": entry_points,
        "entry_point_count": len(entry_points),
    }


def parse_llvm_spirv_report(text: str) -> dict[str, Any]:
    report: dict[str, Any] = {}
    version = re.search(r"Version:\s+([^\n]+)", text)
    memory_model = re.search(r"Memory model:\s+([^\n]+)", text)
    addressing_model = re.search(r"Addressing model:\s+([^\n]+)", text)
    if version:
        report["version"] = version.group(1).strip()
    if memory_model:
        report["memory_model"] = memory_model.group(1).strip()
    if addressing_model:
        report["addressing_model"] = addressing_model.group(1).strip()
    report["capabilities"] = re.findall(r"Capability:\s+([^\n]+)", text)
    report["extensions"] = re.findall(r"Extension:\s+([^\n]+)", text)
    return report


def parse_llvm_ir_metrics(text: str) -> dict[str, int]:
    return {
        "spir_kernel_definitions": len(re.findall(r"^define\s+spir_kernel\b", text, flags=re.MULTILINE)),
        "loads": len(re.findall(r"\bload\b", text)),
        "stores": len(re.findall(r"\bstore\b", text)),
        "getelementptr": len(re.findall(r"\bgetelementptr\b", text)),
        "branches": len(re.findall(r"\bbr\b", text)),
        "calls": len(re.findall(r"\bcall\b", text)),
        "atomics": len(re.findall(r"\b(?:atomicrmw|cmpxchg)\b", text)),
        "fast_math_flags": len(re.findall(r"\b(?:reassoc|nsz|arcp|contract|afn|fast)\b", text)),
    }


def parse_intel_ze_info(text: str) -> dict[str, Any]:
    kernels: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for line in text.splitlines():
        if re.match(r"^kernels_misc_info:", line):
            break
        name_match = re.match(r"\s+- name:\s+(.+)$", line)
        if name_match:
            current = {"name": name_match.group(1).strip()}
            kernels.append(current)
            continue
        if current is None:
            continue
        for field in ("grf_count", "simd_size", "eu_thread_count", "inline_data_payload_size"):
            match = re.match(rf"\s+{field}:\s+(\d+)", line)
            if match:
                current[field] = int(match.group(1))
    return {"kernel_count": len(kernels), "kernels": kernels}


def parse_intel_asm_metrics(text: str) -> dict[str, int]:
    return count_patterns(
        text,
        {
            "send": r"\bsend(?:\.[a-z0-9]+)?\b",
            "ugm_send": r"\bsend\.ugm\b",
            "dc_send": r"\bsend\.dc[0-9]\b",
            "gateway_send": r"\bsend\.gtwy\b",
            "barrier_or_sync": r"\b(?:barrier|sync\.)",
            "branch_or_jump": r"\b(?:jmpi|goto|join|if|else|endif)\b",
            "math": r"\b(?:mad|mul|add|add3|mach)\b",
            "illegal": r"\billegal\b",
        },
    )


def intel_arch_to_ocloc_device(arch: str) -> str | None:
    return INTEL_OCLOC_DEVICE_MAP.get(arch)


def write_command_artifacts(
    result: CommandResult,
    *,
    stdout_path: Path,
    stderr_path: Path,
    artifacts: list[dict[str, Any]],
    kind: str,
    run_dir: Path,
) -> None:
    write_text(stdout_path, result.stdout)
    write_text(stderr_path, result.stderr)
    add_artifact(artifacts, kind=f"{kind}.stdout", path=stdout_path, run_dir=run_dir)
    add_artifact(artifacts, kind=f"{kind}.stderr", path=stderr_path, run_dir=run_dir)


def audit_cuda_artifact(
    target: dict[str, Any],
    *,
    run_dir: Path,
    audit_dir: Path,
    timeout: int,
    max_registers: int | None,
    max_spill_bytes: int | None,
    max_stack_frame_bytes: int | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    backend = "cuda"
    arch = target["arch"]
    findings: list[dict[str, Any]] = []
    artifacts: list[dict[str, Any]] = []
    smoke = target.get("smoke") or {}
    artifact_rel = smoke.get("artifact")
    stderr_rel = smoke.get("stderr")

    if stderr_rel:
        log_path = run_dir / stderr_rel
        if log_path.exists():
            parsed = parse_ptxas_verbose(log_path.read_text(encoding="utf-8", errors="replace"))
            add_artifact(artifacts, kind="cuda.ptxas.stderr", path=log_path, run_dir=run_dir)
            for entrypoint, data in parsed["kernels"].items():
                findings.append(
                    make_finding(
                        rule_id="cuda.ptxas.resources.summary",
                        severity="info",
                        confidence="exact",
                        backend=backend,
                        arch=arch,
                        entrypoint=entrypoint,
                        message=(
                            f"ptxas resources: {data.get('registers_per_thread', 'unknown')} registers, "
                            f"{data.get('spill_stores_bytes', 0)} spill store bytes, "
                            f"{data.get('spill_loads_bytes', 0)} spill load bytes."
                        ),
                        evidence={"artifact": stderr_rel, **data},
                    )
                )

                registers = data.get("registers_per_thread")
                if max_registers is not None and registers is not None and registers > max_registers:
                    findings.append(
                        make_finding(
                            rule_id="cuda.ptxas.registers.over_budget",
                            severity="fail",
                            confidence="exact",
                            backend=backend,
                            arch=arch,
                            entrypoint=entrypoint,
                            message=f"ptxas used {registers} registers, budget is {max_registers}.",
                            evidence={"artifact": stderr_rel, **data},
                            suggested_next_step="Reduce live ranges, split the kernel, or set a target-specific register budget.",
                        )
                    )

                spill_total = data.get("spill_stores_bytes", 0) + data.get("spill_loads_bytes", 0)
                if max_spill_bytes is not None and spill_total > max_spill_bytes:
                    findings.append(
                        make_finding(
                            rule_id="cuda.ptxas.spill.over_budget",
                            severity="fail",
                            confidence="exact",
                            backend=backend,
                            arch=arch,
                            entrypoint=entrypoint,
                            message=f"ptxas reported {spill_total} spill bytes, budget is {max_spill_bytes}.",
                            evidence={"artifact": stderr_rel, **data},
                            suggested_next_step="Inspect register pressure and local-memory use before accepting the kernel.",
                        )
                    )

                stack_frame = data.get("stack_frame_bytes")
                if (
                    max_stack_frame_bytes is not None
                    and stack_frame is not None
                    and stack_frame > max_stack_frame_bytes
                ):
                    findings.append(
                        make_finding(
                            rule_id="cuda.ptxas.stack_frame.over_budget",
                            severity="fail",
                            confidence="exact",
                            backend=backend,
                            arch=arch,
                            entrypoint=entrypoint,
                            message=f"ptxas reported {stack_frame} stack-frame bytes, budget is {max_stack_frame_bytes}.",
                            evidence={"artifact": stderr_rel, **data},
                            suggested_next_step="Check large local arrays, by-value aggregates, and inlining decisions.",
                        )
                    )

    if not artifact_rel:
        findings.append(
            make_finding(
                rule_id="cuda.artifact.cubin.missing",
                severity="fail",
                confidence="exact",
                backend=backend,
                arch=arch,
                message="CUDA smoke target did not record a cubin artifact.",
            )
        )
        return findings, artifacts

    cubin = run_dir / artifact_rel
    add_artifact(artifacts, kind="cuda.cubin", path=cubin, run_dir=run_dir)
    if not cubin.exists():
        findings.append(
            make_finding(
                rule_id="cuda.artifact.cubin.not_found",
                severity="fail",
                confidence="exact",
                backend=backend,
                arch=arch,
                message=f"CUDA cubin artifact not found: {artifact_rel}",
                evidence={"artifact": artifact_rel},
            )
        )
        return findings, artifacts

    nvdisasm = resolve_tool_path("cuda", "nvdisasm")
    cuobjdump = resolve_tool_path("cuda", "cuobjdump")
    cuda_tools = {
        "nvdisasm": (nvdisasm, [nvdisasm or "", str(cubin)]),
        "nvdisasm.json": (nvdisasm, [nvdisasm or "", "--emit-json", str(cubin)]),
        "nvdisasm.code": (
            nvdisasm,
            [nvdisasm or "", "--print-code", "--print-instruction-encoding", str(cubin)],
        ),
        "nvdisasm.lifetimes": (
            nvdisasm,
            [nvdisasm or "", "--print-life-ranges", "--life-range-mode", "count", str(cubin)],
        ),
        "nvdisasm.cfg": (
            nvdisasm,
            [nvdisasm or "", "--output-control-flow-graph-with-basic-blocks", str(cubin)],
        ),
        "cuobjdump.elf": (cuobjdump, [cuobjdump or "", "--dump-elf", str(cubin)]),
        "cuobjdump.symbols": (cuobjdump, [cuobjdump or "", "--dump-elf-symbols", str(cubin)]),
        "cuobjdump.resources": (cuobjdump, [cuobjdump or "", "--dump-resource-usage", str(cubin)]),
        "cuobjdump.sass": (cuobjdump, [cuobjdump or "", "--dump-sass", str(cubin)]),
    }
    for name, (tool, cmd) in cuda_tools.items():
        if not tool:
            findings.append(
                make_finding(
                    rule_id=f"cuda.extract.{name}.missing_tool",
                    severity="skipped",
                    confidence="exact",
                    backend=backend,
                    arch=arch,
                    message=f"Missing CUDA extraction tool for {name}.",
                )
            )
            continue
        result = run_command(cmd, timeout=timeout)
        stdout_path = audit_dir / f"{name}.txt"
        stderr_path = audit_dir / f"{name}.stderr.txt"
        write_command_artifacts(result, stdout_path=stdout_path, stderr_path=stderr_path, artifacts=artifacts, kind=f"cuda.{name}", run_dir=run_dir)
        if result.returncode != 0:
            findings.append(
                make_finding(
                    rule_id=f"cuda.extract.{name}.failed",
                    severity="fail",
                    confidence="exact",
                    backend=backend,
                    arch=arch,
                    message=f"{name} failed: {first_error_line(result.stderr or result.stdout)}",
                    evidence={"command": result.to_json()},
                    suggested_next_step="Check whether the artifact is a valid cubin for the requested architecture.",
                )
            )
        elif name == "nvdisasm":
            counts = count_patterns(
                result.stdout,
                {
                    "global_load": r"\bLDG(?:\.|\b)",
                    "global_store": r"\bSTG(?:\.|\b)",
                    "shared_load": r"\b(?:LDS|LDSM)(?:\.|\b)",
                    "shared_store": r"\bSTS(?:\.|\b)",
                    "atomic_or_reduction": r"\b(?:ATOM|RED)(?:\.|\b)",
                    "barrier_or_membar": r"\b(?:BAR|MEMBAR)(?:\.|\b)",
                    "async_copy": r"\bCP\.ASYNC\b",
                    "tensor": r"\b(?:WGMMA|HMMA|MMA|LDSM)\b",
                },
            )
            findings.append(
                make_finding(
                    rule_id="cuda.sass.instruction.summary",
                    severity="info",
                    confidence="strong",
                    backend=backend,
                    arch=arch,
                    message="CUDA SASS instruction category summary extracted from nvdisasm.",
                    evidence={"artifact": relpath(stdout_path, run_dir), "counts": counts},
                )
            )
        elif name == "nvdisasm.json":
            try:
                summary = parse_nvdisasm_json_summary(result.stdout)
                findings.append(
                    make_finding(
                        rule_id="cuda.nvdisasm.json.summary",
                        severity="info",
                        confidence="exact",
                        backend=backend,
                        arch=arch,
                        message="CUDA SASS JSON summary extracted from nvdisasm.",
                        evidence={"artifact": relpath(stdout_path, run_dir), **summary},
                    )
                )
            except json.JSONDecodeError as exc:
                findings.append(
                    make_finding(
                        rule_id="cuda.nvdisasm.json.parse_failed",
                        severity="warn",
                        confidence="exact",
                        backend=backend,
                        arch=arch,
                        message=f"nvdisasm JSON output could not be parsed: {exc}",
                        evidence={"artifact": relpath(stdout_path, run_dir)},
                    )
                )
        elif name == "nvdisasm.cfg":
            metrics = parse_dot_graph_metrics(result.stdout)
            findings.append(
                make_finding(
                    rule_id="cuda.nvdisasm.cfg.summary",
                    severity="info",
                    confidence="strong",
                    backend=backend,
                    arch=arch,
                    message="CUDA control-flow graph summary extracted from nvdisasm DOT output.",
                    evidence={"artifact": relpath(stdout_path, run_dir), **metrics},
                )
            )
        elif name == "nvdisasm.lifetimes":
            findings.append(
                make_finding(
                    rule_id="cuda.nvdisasm.lifetimes.summary",
                    severity="info",
                    confidence="strong",
                    backend=backend,
                    arch=arch,
                    message="CUDA register lifetime output captured from nvdisasm.",
                    evidence={
                        "artifact": relpath(stdout_path, run_dir),
                        "line_count": len(result.stdout.splitlines()),
                    },
                )
            )
        elif name == "cuobjdump.resources":
            resources = parse_cuda_resource_usage(result.stdout)
            findings.append(
                make_finding(
                    rule_id="cuda.cuobjdump.resources.summary",
                    severity="info",
                    confidence="exact",
                    backend=backend,
                    arch=arch,
                    message="CUDA resource usage summary extracted from cuobjdump.",
                    evidence={"artifact": relpath(stdout_path, run_dir), **resources},
                )
            )
        elif name == "cuobjdump.symbols":
            findings.append(
                make_finding(
                    rule_id="cuda.cuobjdump.symbols.summary",
                    severity="info",
                    confidence="strong",
                    backend=backend,
                    arch=arch,
                    message="CUDA ELF symbol summary extracted from cuobjdump.",
                    evidence={
                        "artifact": relpath(stdout_path, run_dir),
                        "entry_functions": len(re.findall(r"\bSTO_ENTRY\b", result.stdout)),
                        "objects": len(re.findall(r"\bSTT_OBJECT\b", result.stdout)),
                    },
                )
            )

    return findings, artifacts


def parse_rocm_metadata(text: str) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    field_map = {
        "name": r"\.name:\s+([A-Za-z_.$][\w.$]*)",
        "symbol": r"\.symbol:\s+([A-Za-z_.$][\w.$]*)",
        "agpr_count": r"\.agpr_count:\s+(\d+)",
        "vgpr_count": r"\.vgpr_count:\s+(\d+)",
        "sgpr_count": r"\.sgpr_count:\s+(\d+)",
        "vgpr_spill_count": r"\.vgpr_spill_count:\s+(\d+)",
        "sgpr_spill_count": r"\.sgpr_spill_count:\s+(\d+)",
        "group_segment_fixed_size": r"\.group_segment_fixed_size:\s+(\d+)",
        "private_segment_fixed_size": r"\.private_segment_fixed_size:\s+(\d+)",
        "kernarg_segment_size": r"\.kernarg_segment_size:\s+(\d+)",
        "wavefront_size": r"\.wavefront_size:\s+(\d+)",
        "target": r"amdhsa\.target:\s+([^\n]+)",
    }
    for field, pattern in field_map.items():
        match = re.search(pattern, text)
        if not match:
            continue
        value: str | int = match.group(1).strip()
        if field not in {"name", "symbol", "target"}:
            value = int(value)
        metadata[field] = value
    return metadata


def audit_rocm_artifact(
    target: dict[str, Any],
    *,
    run_dir: Path,
    audit_dir: Path,
    timeout: int,
    max_vgpr: int | None,
    max_sgpr: int | None,
    max_agpr: int | None,
    max_lds_bytes: int | None,
    max_private_segment_bytes: int | None,
    max_spill_count: int | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    backend = "rocm"
    arch = target["arch"]
    findings: list[dict[str, Any]] = []
    artifacts: list[dict[str, Any]] = []
    smoke = target.get("smoke") or {}
    artifact_rel = smoke.get("artifact")
    if not artifact_rel:
        findings.append(
            make_finding(
                rule_id="rocm.artifact.code_object.missing",
                severity="fail",
                confidence="exact",
                backend=backend,
                arch=arch,
                message="ROCm smoke target did not record a code object artifact.",
            )
        )
        return findings, artifacts

    bundled = run_dir / artifact_rel
    add_artifact(artifacts, kind="rocm.bundle", path=bundled, run_dir=run_dir)
    if not bundled.exists():
        findings.append(
            make_finding(
                rule_id="rocm.artifact.code_object.not_found",
                severity="fail",
                confidence="exact",
                backend=backend,
                arch=arch,
                message=f"ROCm artifact not found: {artifact_rel}",
                evidence={"artifact": artifact_rel},
            )
        )
        return findings, artifacts

    code_object = audit_dir / "device.hsaco"
    host_object = audit_dir / "host.o"
    bundler = resolve_tool_path("rocm", "clang-offload-bundler") or resolve_tool_path("intel_sycl", "clang-offload-bundler")
    if bundler:
        unbundle = run_command(
            [
                bundler,
                "-unbundle",
                "-type=o",
                f"-targets=host-x86_64-unknown-linux-gnu,hipv4-amdgcn-amd-amdhsa--{arch}",
                f"-input={bundled}",
                f"-output={host_object}",
                f"-output={code_object}",
            ],
            timeout=timeout,
        )
        write_command_artifacts(
            unbundle,
            stdout_path=audit_dir / "clang-offload-bundler.stdout.txt",
            stderr_path=audit_dir / "clang-offload-bundler.stderr.txt",
            artifacts=artifacts,
            kind="rocm.unbundle",
            run_dir=run_dir,
        )
        add_artifact(artifacts, kind="rocm.hsaco", path=code_object, run_dir=run_dir)
        if unbundle.returncode != 0:
            findings.append(
                make_finding(
                    rule_id="rocm.bundle.unbundle.failed",
                    severity="fail",
                    confidence="exact",
                    backend=backend,
                    arch=arch,
                    message=f"Failed to unbundle ROCm code object: {first_error_line(unbundle.stderr or unbundle.stdout)}",
                    evidence={"command": unbundle.to_json(), "artifact": artifact_rel},
                    suggested_next_step="Check the offload bundle target id and clang-offload-bundler version.",
                )
            )
            code_object = bundled
    else:
        findings.append(
            make_finding(
                rule_id="rocm.bundle.unbundle.missing_tool",
                severity="skipped",
                confidence="exact",
                backend=backend,
                arch=arch,
                message="Missing clang-offload-bundler; trying artifact as a direct code object.",
            )
        )
        code_object = bundled

    readobj = resolve_tool_path("rocm", "llvm-readobj")
    readelf = resolve_tool_path("rocm", "llvm-readelf")
    objdump = resolve_tool_path("rocm", "llvm-objdump")
    llvm_nm = resolve_tool_path("rocm", "llvm-nm")
    metadata_text = ""
    if readobj:
        result = run_command([readobj, "--file-headers", "--notes", "--sections", "--symbols", str(code_object)], timeout=timeout)
        stdout_path = audit_dir / "llvm-readobj.txt"
        stderr_path = audit_dir / "llvm-readobj.stderr.txt"
        write_command_artifacts(result, stdout_path=stdout_path, stderr_path=stderr_path, artifacts=artifacts, kind="rocm.llvm-readobj", run_dir=run_dir)
        if result.returncode != 0:
            findings.append(
                make_finding(
                    rule_id="rocm.metadata.extract.failed",
                    severity="fail",
                    confidence="exact",
                    backend=backend,
                    arch=arch,
                    message=f"llvm-readobj failed: {first_error_line(result.stderr or result.stdout)}",
                    evidence={"command": result.to_json(), "artifact": relpath(code_object, run_dir)},
                )
            )
        else:
            metadata_text = result.stdout
    else:
        findings.append(
            make_finding(
                rule_id="rocm.metadata.extract.missing_tool",
                severity="skipped",
                confidence="exact",
                backend=backend,
                arch=arch,
                message="Missing llvm-readobj.",
            )
        )

    if readelf:
        result = run_command([readelf, "--file-header", "--sections", "--symbols", "--notes", str(code_object)], timeout=timeout)
        stdout_path = audit_dir / "llvm-readelf.txt"
        stderr_path = audit_dir / "llvm-readelf.stderr.txt"
        write_command_artifacts(result, stdout_path=stdout_path, stderr_path=stderr_path, artifacts=artifacts, kind="rocm.llvm-readelf", run_dir=run_dir)
        if result.returncode != 0:
            findings.append(
                make_finding(
                    rule_id="rocm.elf.readelf.failed",
                    severity="fail",
                    confidence="exact",
                    backend=backend,
                    arch=arch,
                    message=f"llvm-readelf failed: {first_error_line(result.stderr or result.stdout)}",
                    evidence={"command": result.to_json(), "artifact": relpath(code_object, run_dir)},
                )
            )
        else:
            metrics = parse_elf_section_metrics(result.stdout)
            findings.append(
                make_finding(
                    rule_id="rocm.elf.sections.summary",
                    severity="info",
                    confidence="exact",
                    backend=backend,
                    arch=arch,
                    message="ROCm ELF section and symbol summary extracted from llvm-readelf.",
                    evidence={"artifact": relpath(stdout_path, run_dir), **metrics},
                )
            )
    else:
        findings.append(
            make_finding(
                rule_id="rocm.elf.readelf.missing_tool",
                severity="skipped",
                confidence="exact",
                backend=backend,
                arch=arch,
                message="Missing llvm-readelf.",
            )
        )

    if llvm_nm:
        result = run_command([llvm_nm, "--print-size", "--size-sort", str(code_object)], timeout=timeout)
        stdout_path = audit_dir / "llvm-nm.txt"
        stderr_path = audit_dir / "llvm-nm.stderr.txt"
        write_command_artifacts(result, stdout_path=stdout_path, stderr_path=stderr_path, artifacts=artifacts, kind="rocm.llvm-nm", run_dir=run_dir)
        if result.returncode != 0:
            findings.append(
                make_finding(
                    rule_id="rocm.symbols.nm.failed",
                    severity="fail",
                    confidence="exact",
                    backend=backend,
                    arch=arch,
                    message=f"llvm-nm failed: {first_error_line(result.stderr or result.stdout)}",
                    evidence={"command": result.to_json(), "artifact": relpath(code_object, run_dir)},
                )
            )
        else:
            resources = parse_rocm_nm_resources(result.stdout)
            findings.append(
                make_finding(
                    rule_id="rocm.symbols.nm.resources.summary",
                    severity="info",
                    confidence="strong",
                    backend=backend,
                    arch=arch,
                    message="ROCm kernel resource symbols extracted from llvm-nm.",
                    evidence={"artifact": relpath(stdout_path, run_dir), "resources": resources},
                )
            )
    else:
        findings.append(
            make_finding(
                rule_id="rocm.symbols.nm.missing_tool",
                severity="skipped",
                confidence="exact",
                backend=backend,
                arch=arch,
                message="Missing llvm-nm.",
            )
        )

    if metadata_text:
        metadata = parse_rocm_metadata(metadata_text)
        findings.append(
            make_finding(
                rule_id="rocm.metadata.resources.summary",
                severity="info",
                confidence="exact",
                backend=backend,
                arch=arch,
                entrypoint=str(metadata.get("name")) if metadata.get("name") else None,
                message="ROCm code object metadata resource summary extracted.",
                evidence={"artifact": relpath(audit_dir / "llvm-readobj.txt", run_dir), **metadata},
            )
        )
        budgets = [
            ("vgpr_count", max_vgpr, "rocm.metadata.vgpr.over_budget", "VGPR"),
            ("sgpr_count", max_sgpr, "rocm.metadata.sgpr.over_budget", "SGPR"),
            ("agpr_count", max_agpr, "rocm.metadata.agpr.over_budget", "AGPR"),
            ("group_segment_fixed_size", max_lds_bytes, "rocm.metadata.lds.over_budget", "LDS bytes"),
            (
                "private_segment_fixed_size",
                max_private_segment_bytes,
                "rocm.metadata.private_segment.over_budget",
                "private segment bytes",
            ),
        ]
        for field, budget, rule_id, label in budgets:
            value = metadata.get(field)
            if budget is not None and isinstance(value, int) and value > budget:
                findings.append(
                    make_finding(
                        rule_id=rule_id,
                        severity="fail",
                        confidence="exact",
                        backend=backend,
                        arch=arch,
                        entrypoint=str(metadata.get("name")) if metadata.get("name") else None,
                        message=f"ROCm metadata reported {value} {label}, budget is {budget}.",
                        evidence=metadata,
                    )
                )
        if max_spill_count is not None:
            for field in ("vgpr_spill_count", "sgpr_spill_count"):
                value = metadata.get(field)
                if isinstance(value, int) and value > max_spill_count:
                    findings.append(
                        make_finding(
                            rule_id=f"rocm.metadata.{field}.over_budget",
                            severity="fail",
                            confidence="exact",
                            backend=backend,
                            arch=arch,
                            entrypoint=str(metadata.get("name")) if metadata.get("name") else None,
                            message=f"ROCm metadata reported {field}={value}, budget is {max_spill_count}.",
                            evidence=metadata,
                            suggested_next_step="Inspect scratch/spill pressure and target-specific occupancy.",
                        )
                    )

    if objdump:
        section_result = run_command([objdump, "--section-headers", "--syms", str(code_object)], timeout=timeout)
        section_stdout_path = audit_dir / "llvm-objdump.sections.txt"
        section_stderr_path = audit_dir / "llvm-objdump.sections.stderr.txt"
        write_command_artifacts(
            section_result,
            stdout_path=section_stdout_path,
            stderr_path=section_stderr_path,
            artifacts=artifacts,
            kind="rocm.llvm-objdump.sections",
            run_dir=run_dir,
        )
        if section_result.returncode == 0:
            findings.append(
                make_finding(
                    rule_id="rocm.objdump.sections.summary",
                    severity="info",
                    confidence="strong",
                    backend=backend,
                    arch=arch,
                    message="ROCm section and symbol summary extracted from llvm-objdump.",
                    evidence={
                        "artifact": relpath(section_stdout_path, run_dir),
                        "text_sections": len(re.findall(r"\sTEXT\b", section_result.stdout)),
                        "symbols": len(re.findall(r"^[0-9A-Fa-f]{16}\s", section_result.stdout, flags=re.MULTILINE)),
                    },
                )
            )
        else:
            findings.append(
                make_finding(
                    rule_id="rocm.objdump.sections.failed",
                    severity="fail",
                    confidence="exact",
                    backend=backend,
                    arch=arch,
                    message=f"llvm-objdump section extraction failed: {first_error_line(section_result.stderr or section_result.stdout)}",
                    evidence={"command": section_result.to_json(), "artifact": relpath(code_object, run_dir)},
                )
            )

        mcpu = arch.split(":", 1)[0]
        result = run_command([objdump, "--disassemble", f"--mcpu={mcpu}", str(code_object)], timeout=timeout)
        stdout_path = audit_dir / "llvm-objdump.isa.txt"
        stderr_path = audit_dir / "llvm-objdump.stderr.txt"
        write_command_artifacts(result, stdout_path=stdout_path, stderr_path=stderr_path, artifacts=artifacts, kind="rocm.llvm-objdump", run_dir=run_dir)
        if result.returncode != 0:
            message = first_error_line(result.stderr or result.stdout)
            unsupported_disasm = "disassembly not yet supported for subtarget" in (result.stderr + result.stdout)
            findings.append(
                make_finding(
                    rule_id="rocm.isa.extract.unsupported_arch" if unsupported_disasm else "rocm.isa.extract.failed",
                    severity="skipped" if unsupported_disasm else "fail",
                    confidence="exact",
                    backend=backend,
                    arch=arch,
                    message=f"llvm-objdump failed: {message}",
                    evidence={"command": result.to_json(), "artifact": relpath(code_object, run_dir)},
                    suggested_next_step=(
                        "Keep metadata audit for this target, or add a compatible legacy AMDGPU disassembler."
                        if unsupported_disasm
                        else "Check whether the unbundled artifact is a valid AMDGPU code object for this architecture."
                    ),
                )
            )
        else:
            counts = count_patterns(
                result.stdout,
                {
                    "flat_load": r"\bflat_load",
                    "flat_store": r"\bflat_store",
                    "global_load": r"\bglobal_load",
                    "global_store": r"\bglobal_store",
                    "buffer_load": r"\bbuffer_load",
                    "buffer_store": r"\bbuffer_store",
                    "ds": r"\bds_",
                    "scalar_memory": r"\bs_(?:load|store)",
                    "salu": r"\bs_[a-z]",
                    "valu": r"\bv_[a-z]",
                    "mfma_or_wmma": r"\bv_(?:mfma|wmma)",
                    "s_waitcnt": r"\bs_waitcnt\b",
                    "s_barrier": r"\bs_barrier\b",
                    "atomic": r"\batomic",
                },
            )
            findings.append(
                make_finding(
                    rule_id="rocm.isa.instruction.summary",
                    severity="info",
                    confidence="strong",
                    backend=backend,
                    arch=arch,
                    message="ROCm ISA instruction category summary extracted from llvm-objdump.",
                    evidence={"artifact": relpath(stdout_path, run_dir), "counts": counts},
                )
            )
    else:
        findings.append(
            make_finding(
                rule_id="rocm.isa.extract.missing_tool",
                severity="skipped",
                confidence="exact",
                backend=backend,
                arch=arch,
                message="Missing llvm-objdump.",
            )
        )

    return findings, artifacts


def audit_intel_spirv_artifact(
    target: dict[str, Any],
    *,
    run_dir: Path,
    audit_dir: Path,
    timeout: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    backend = "intel_sycl"
    arch = target["arch"]
    findings: list[dict[str, Any]] = []
    artifacts: list[dict[str, Any]] = []
    smoke = target.get("smoke") or {}
    artifact_rel = smoke.get("artifact")
    if not artifact_rel:
        findings.append(
            make_finding(
                rule_id="intel.spirv.artifact.missing",
                severity="fail",
                confidence="exact",
                backend=backend,
                arch=arch,
                message="Intel SYCL smoke target did not record a SPIR-V artifact.",
            )
        )
        return findings, artifacts

    spv = run_dir / artifact_rel
    add_artifact(artifacts, kind="intel.spirv", path=spv, run_dir=run_dir)
    if not spv.exists():
        findings.append(
            make_finding(
                rule_id="intel.spirv.artifact.not_found",
                severity="fail",
                confidence="exact",
                backend=backend,
                arch=arch,
                message=f"Intel SPIR-V artifact not found: {artifact_rel}",
                evidence={"artifact": artifact_rel},
            )
        )
        return findings, artifacts

    validator_failed = False
    validator = resolve_tool_path("intel_sycl", "spirv-val")
    if validator:
        result = run_command([validator, "--target-env", "spv1.4", str(spv)], timeout=timeout)
        stdout_path = audit_dir / "spirv-val.stdout.txt"
        stderr_path = audit_dir / "spirv-val.stderr.txt"
        write_command_artifacts(result, stdout_path=stdout_path, stderr_path=stderr_path, artifacts=artifacts, kind="intel.spirv-val", run_dir=run_dir)
        if result.returncode != 0:
            validator_failed = True
            issue_text = result.stdout + result.stderr
            memory_aliasing_compat = is_intel_memory_access_aliasing_validator_issue(issue_text)
            findings.append(
                make_finding(
                    rule_id=(
                        "intel.spirv.validator.memory_access_aliasing_compat"
                        if memory_aliasing_compat
                        else "intel.spirv.validator.error"
                    ),
                    severity="warn" if memory_aliasing_compat else "fail",
                    confidence="exact",
                    backend=backend,
                    arch=arch,
                    message=(
                        "spirv-val rejected Intel MemoryAccessAliasingINTEL metadata; Intel llvm-spirv/ocloc may still accept this artifact."
                        if memory_aliasing_compat
                        else f"spirv-val failed: {first_error_line(result.stdout or result.stderr)}"
                    ),
                    evidence={
                        "artifact": artifact_rel,
                        "command": result.to_json(),
                        "classification": (
                            "intel_memory_access_aliasing_spirv_tools_compat"
                            if memory_aliasing_compat
                            else "generic_validator_error"
                        ),
                    },
                    suggested_next_step=(
                        "For validator-clean smoke artifacts, compile with -Xspirv-translator=<target> -spirv-ext=-SPV_INTEL_memory_access_aliasing."
                        if memory_aliasing_compat
                        else "Check SPIR-V target environment, Intel extension support, and compiler SPIR-V emission flags."
                    ),
                )
            )
        else:
            findings.append(
                make_finding(
                    rule_id="intel.spirv.validator.ok",
                    severity="info",
                    confidence="exact",
                    backend=backend,
                    arch=arch,
                    message="spirv-val accepted the SPIR-V artifact.",
                    evidence={"artifact": artifact_rel},
                )
            )
    else:
        findings.append(
            make_finding(
                rule_id="intel.spirv.validator.missing_tool",
                severity="skipped",
                confidence="exact",
                backend=backend,
                arch=arch,
                message="Missing spirv-val.",
            )
        )

    disassembler = resolve_tool_path("intel_sycl", "spirv-dis")
    if disassembler:
        result = run_command([disassembler, str(spv)], timeout=timeout)
        stdout_path = audit_dir / "spirv-dis.txt"
        stderr_path = audit_dir / "spirv-dis.stderr.txt"
        write_command_artifacts(result, stdout_path=stdout_path, stderr_path=stderr_path, artifacts=artifacts, kind="intel.spirv-dis", run_dir=run_dir)
        if result.returncode != 0:
            findings.append(
                make_finding(
                    rule_id="intel.spirv.disassemble.failed",
                    severity="fail",
                    confidence="exact",
                    backend=backend,
                    arch=arch,
                    message=f"spirv-dis failed: {first_error_line(result.stderr or result.stdout)}",
                    evidence={"artifact": artifact_rel, "command": result.to_json()},
                )
            )
        else:
            counts = count_patterns(
                result.stdout,
                {
                    "entry_point": r"\bOpEntryPoint\b",
                    "load": r"\bOpLoad\b",
                    "store": r"\bOpStore\b",
                    "access_chain": r"\bOp(?:InBounds)?(?:Ptr)?AccessChain\b",
                    "atomic": r"\bOpAtomic\w+",
                    "control_barrier": r"\bOpControlBarrier\b",
                    "memory_barrier": r"\bOpMemoryBarrier\b",
                    "fast_math_intel": r"\bFPFastMathMode\b",
                },
            )
            metrics = parse_spirv_dis_metrics(result.stdout)
            findings.append(
                make_finding(
                    rule_id="intel.spirv.instruction.summary",
                    severity="info",
                    confidence="strong",
                    backend=backend,
                    arch=arch,
                    message="SPIR-V instruction category summary extracted from spirv-dis.",
                    evidence={"artifact": relpath(stdout_path, run_dir), "counts": counts, **metrics},
                )
            )
    else:
        findings.append(
            make_finding(
                rule_id="intel.spirv.disassemble.missing_tool",
                severity="skipped",
                confidence="exact",
                backend=backend,
                arch=arch,
                message="Missing spirv-dis.",
            )
        )

    spirv_opt = resolve_tool_path("intel_sycl", "spirv-opt")
    if spirv_opt:
        optimized = audit_dir / "spirv-opt.normalized.spv"
        result = run_command(
            [spirv_opt, "--target-env=spv1.4", "--validate-after-all", str(spv), "-o", str(optimized)],
            timeout=timeout,
        )
        stdout_path = audit_dir / "spirv-opt.stdout.txt"
        stderr_path = audit_dir / "spirv-opt.stderr.txt"
        write_command_artifacts(result, stdout_path=stdout_path, stderr_path=stderr_path, artifacts=artifacts, kind="intel.spirv-opt", run_dir=run_dir)
        add_artifact(artifacts, kind="intel.spirv-opt.normalized", path=optimized, run_dir=run_dir)
        if result.returncode != 0:
            findings.append(
                make_finding(
                    rule_id="intel.spirv.opt.validate.failed",
                    severity="warn" if validator_failed else "fail",
                    confidence="exact",
                    backend=backend,
                    arch=arch,
                    message=f"spirv-opt validation pass failed: {first_error_line(result.stderr or result.stdout)}",
                    evidence={"artifact": artifact_rel, "command": result.to_json()},
                    suggested_next_step="Correlate with spirv-val; if llvm-spirv accepts the module, this may be a SPIRV-Tools Intel-extension mismatch.",
                )
            )
        else:
            findings.append(
                make_finding(
                    rule_id="intel.spirv.opt.validate.ok",
                    severity="info",
                    confidence="exact",
                    backend=backend,
                    arch=arch,
                    message="spirv-opt validation and normalization completed.",
                    evidence={"artifact": relpath(optimized, run_dir)},
                )
            )
    else:
        findings.append(
            make_finding(
                rule_id="intel.spirv.opt.missing_tool",
                severity="skipped",
                confidence="exact",
                backend=backend,
                arch=arch,
                message="Missing spirv-opt.",
            )
        )

    spirv_cfg = resolve_tool_path("intel_sycl", "spirv-cfg")
    if spirv_cfg:
        cfg_path = audit_dir / "spirv-cfg.dot"
        result = run_command([spirv_cfg, "-o", str(cfg_path), str(spv)], timeout=timeout)
        stdout_path = audit_dir / "spirv-cfg.stdout.txt"
        stderr_path = audit_dir / "spirv-cfg.stderr.txt"
        write_command_artifacts(result, stdout_path=stdout_path, stderr_path=stderr_path, artifacts=artifacts, kind="intel.spirv-cfg", run_dir=run_dir)
        add_artifact(artifacts, kind="intel.spirv-cfg.dot", path=cfg_path, run_dir=run_dir)
        if result.returncode != 0:
            findings.append(
                make_finding(
                    rule_id="intel.spirv.cfg.failed",
                    severity="fail",
                    confidence="exact",
                    backend=backend,
                    arch=arch,
                    message=f"spirv-cfg failed: {first_error_line(result.stderr or result.stdout)}",
                    evidence={"artifact": artifact_rel, "command": result.to_json()},
                )
            )
        elif cfg_path.exists():
            metrics = parse_dot_graph_metrics(cfg_path.read_text(encoding="utf-8", errors="replace"))
            findings.append(
                make_finding(
                    rule_id="intel.spirv.cfg.summary",
                    severity="info",
                    confidence="strong",
                    backend=backend,
                    arch=arch,
                    message="SPIR-V control-flow graph summary extracted from spirv-cfg.",
                    evidence={"artifact": relpath(cfg_path, run_dir), **metrics},
                )
            )
    else:
        findings.append(
            make_finding(
                rule_id="intel.spirv.cfg.missing_tool",
                severity="skipped",
                confidence="exact",
                backend=backend,
                arch=arch,
                message="Missing spirv-cfg.",
            )
        )

    llvm_spirv = resolve_tool_path("intel_sycl", "llvm-spirv")
    if llvm_spirv:
        report_result = run_command([llvm_spirv, "--spirv-print-report", str(spv), "-o", str(audit_dir / "llvm-spirv.report.out")], timeout=timeout)
        report_stdout_path = audit_dir / "llvm-spirv.report.txt"
        report_stderr_path = audit_dir / "llvm-spirv.report.stderr.txt"
        write_command_artifacts(report_result, stdout_path=report_stdout_path, stderr_path=report_stderr_path, artifacts=artifacts, kind="intel.llvm-spirv.report", run_dir=run_dir)
        if report_result.returncode == 0:
            findings.append(
                make_finding(
                    rule_id="intel.llvm-spirv.report.summary",
                    severity="info",
                    confidence="exact",
                    backend=backend,
                    arch=arch,
                    message="SPIR-V module report extracted from llvm-spirv.",
                    evidence={"artifact": relpath(report_stdout_path, run_dir), **parse_llvm_spirv_report(report_result.stdout)},
                )
            )
        else:
            findings.append(
                make_finding(
                    rule_id="intel.llvm-spirv.report.failed",
                    severity="warn",
                    confidence="exact",
                    backend=backend,
                    arch=arch,
                    message=f"llvm-spirv --spirv-print-report failed: {first_error_line(report_result.stderr or report_result.stdout)}",
                    evidence={"command": report_result.to_json(), "artifact": artifact_rel},
                )
            )

        text_path = audit_dir / "llvm-spirv.text.txt"
        text_result = run_command([llvm_spirv, "--to-text", str(spv), "-o", str(text_path)], timeout=timeout)
        text_stdout_path = audit_dir / "llvm-spirv.to-text.stdout.txt"
        text_stderr_path = audit_dir / "llvm-spirv.to-text.stderr.txt"
        write_command_artifacts(text_result, stdout_path=text_stdout_path, stderr_path=text_stderr_path, artifacts=artifacts, kind="intel.llvm-spirv.to-text", run_dir=run_dir)
        add_artifact(artifacts, kind="intel.llvm-spirv.text", path=text_path, run_dir=run_dir)
        if text_result.returncode != 0:
            findings.append(
                make_finding(
                    rule_id="intel.llvm-spirv.to_text.failed",
                    severity="warn",
                    confidence="exact",
                    backend=backend,
                    arch=arch,
                    message=f"llvm-spirv --to-text failed: {first_error_line(text_result.stderr or text_result.stdout)}",
                    evidence={"command": text_result.to_json(), "artifact": artifact_rel},
                )
            )

        reverse_bc = audit_dir / "llvm-spirv.reverse.bc"
        reverse_result = run_command([llvm_spirv, "-r", str(spv), "-o", str(reverse_bc)], timeout=timeout)
        reverse_stdout_path = audit_dir / "llvm-spirv.reverse.stdout.txt"
        reverse_stderr_path = audit_dir / "llvm-spirv.reverse.stderr.txt"
        write_command_artifacts(reverse_result, stdout_path=reverse_stdout_path, stderr_path=reverse_stderr_path, artifacts=artifacts, kind="intel.llvm-spirv.reverse", run_dir=run_dir)
        add_artifact(artifacts, kind="intel.llvm-spirv.reverse.bc", path=reverse_bc, run_dir=run_dir)
        if reverse_result.returncode != 0:
            findings.append(
                make_finding(
                    rule_id="intel.llvm-spirv.reverse.failed",
                    severity="fail",
                    confidence="exact",
                    backend=backend,
                    arch=arch,
                    message=f"llvm-spirv reverse translation failed: {first_error_line(reverse_result.stderr or reverse_result.stdout)}",
                    evidence={"command": reverse_result.to_json(), "artifact": artifact_rel},
                )
            )
        else:
            llvm_dis = resolve_tool_path("intel_sycl", "llvm-dis")
            if llvm_dis:
                llvm_ir = audit_dir / "llvm-spirv.reverse.ll"
                dis_result = run_command([llvm_dis, str(reverse_bc), "-o", str(llvm_ir)], timeout=timeout)
                dis_stdout_path = audit_dir / "llvm-dis.stdout.txt"
                dis_stderr_path = audit_dir / "llvm-dis.stderr.txt"
                write_command_artifacts(dis_result, stdout_path=dis_stdout_path, stderr_path=dis_stderr_path, artifacts=artifacts, kind="intel.llvm-dis", run_dir=run_dir)
                add_artifact(artifacts, kind="intel.llvm-dis.ll", path=llvm_ir, run_dir=run_dir)
                if dis_result.returncode == 0 and llvm_ir.exists():
                    metrics = parse_llvm_ir_metrics(llvm_ir.read_text(encoding="utf-8", errors="replace"))
                    findings.append(
                        make_finding(
                            rule_id="intel.llvm-ir.summary",
                            severity="info",
                            confidence="strong",
                            backend=backend,
                            arch=arch,
                            message="LLVM IR memory/control summary extracted after llvm-spirv reverse translation.",
                            evidence={"artifact": relpath(llvm_ir, run_dir), **metrics},
                        )
                    )
                else:
                    findings.append(
                        make_finding(
                            rule_id="intel.llvm-dis.failed",
                            severity="warn",
                            confidence="exact",
                            backend=backend,
                            arch=arch,
                            message=f"llvm-dis failed: {first_error_line(dis_result.stderr or dis_result.stdout)}",
                            evidence={"command": dis_result.to_json(), "artifact": relpath(reverse_bc, run_dir)},
                        )
                    )
            else:
                findings.append(
                    make_finding(
                        rule_id="intel.llvm-dis.missing_tool",
                        severity="skipped",
                        confidence="exact",
                        backend=backend,
                        arch=arch,
                        message="Missing llvm-dis for reverse-translated LLVM bitcode.",
                    )
                )
    else:
        findings.append(
            make_finding(
                rule_id="intel.llvm-spirv.missing_tool",
                severity="skipped",
                confidence="exact",
                backend=backend,
                arch=arch,
                message="Missing llvm-spirv.",
            )
        )

    ocloc = resolve_tool_path("intel_sycl", "ocloc")
    ocloc_device = intel_arch_to_ocloc_device(arch)
    if not ocloc_device:
        findings.append(
            make_finding(
                rule_id="intel.ocloc.device_mapping.missing",
                severity="skipped",
                confidence="exact",
                backend=backend,
                arch=arch,
                message="No ocloc device mapping for this Intel target; keeping SPIR-V/LLVM audit only.",
            )
        )
    elif not ocloc:
        findings.append(
            make_finding(
                rule_id="intel.ocloc.missing_tool",
                severity="skipped",
                confidence="exact",
                backend=backend,
                arch=arch,
                message="Missing ocloc.",
            )
        )
    else:
        ocloc_dir = audit_dir / "ocloc"
        ocloc_dir.mkdir(parents=True, exist_ok=True)
        ocloc_bin = ocloc_dir / "probe.bin"
        compile_result = run_command(
            [
                ocloc,
                "compile",
                "-spirv_input",
                "-file",
                str(spv),
                "-device",
                ocloc_device,
                "-out_dir",
                str(ocloc_dir),
                "-output",
                "probe",
                "-output_no_suffix",
            ],
            timeout=timeout,
        )
        compile_stdout_path = audit_dir / "ocloc.compile.stdout.txt"
        compile_stderr_path = audit_dir / "ocloc.compile.stderr.txt"
        write_command_artifacts(compile_result, stdout_path=compile_stdout_path, stderr_path=compile_stderr_path, artifacts=artifacts, kind="intel.ocloc.compile", run_dir=run_dir)
        add_artifact(artifacts, kind="intel.ocloc.bin", path=ocloc_bin, run_dir=run_dir)
        if compile_result.returncode != 0:
            findings.append(
                make_finding(
                    rule_id="intel.ocloc.compile.failed",
                    severity="warn",
                    confidence="exact",
                    backend=backend,
                    arch=arch,
                    message=f"ocloc compile failed for device {ocloc_device}: {first_error_line(compile_result.stderr or compile_result.stdout)}",
                    evidence={"command": compile_result.to_json(), "artifact": artifact_rel, "ocloc_device": ocloc_device},
                )
            )
        else:
            validate_result = run_command([ocloc, "validate", "-file", str(ocloc_bin)], timeout=timeout)
            validate_stdout_path = audit_dir / "ocloc.validate.stdout.txt"
            validate_stderr_path = audit_dir / "ocloc.validate.stderr.txt"
            write_command_artifacts(validate_result, stdout_path=validate_stdout_path, stderr_path=validate_stderr_path, artifacts=artifacts, kind="intel.ocloc.validate", run_dir=run_dir)
            validate_text = validate_result.stdout + validate_result.stderr
            validate_not_applicable = "Input is not a Zebin file" in validate_text
            findings.append(
                make_finding(
                    rule_id=(
                        "intel.ocloc.validate.summary"
                        if validate_result.returncode == 0
                        else "intel.ocloc.validate.unsupported_format"
                        if validate_not_applicable
                        else "intel.ocloc.validate.failed"
                    ),
                    severity="info" if validate_result.returncode == 0 else "skipped" if validate_not_applicable else "warn",
                    confidence="exact",
                    backend=backend,
                    arch=arch,
                    message=(
                        "ocloc validated the Intel device binary."
                        if validate_result.returncode == 0
                        else "ocloc validate only supports Zebin here; disassembly still ran for the legacy patch-token binary."
                        if validate_not_applicable
                        else f"ocloc validate failed: {first_error_line(validate_result.stderr or validate_result.stdout)}"
                    ),
                    evidence={
                        "artifact": relpath(ocloc_bin, run_dir),
                        "ocloc_device": ocloc_device,
                        "binary_is_valid": "Binary is VALID" in validate_result.stdout,
                        "kernel_count": len(re.findall(r"Kernel #", validate_result.stdout)),
                    },
                )
            )

            dump_dir = ocloc_dir / "dump"
            disasm_result = run_command(
                [ocloc, "disasm", "-file", str(ocloc_bin), "-dump", str(dump_dir), "-device", ocloc_device],
                timeout=timeout,
            )
            disasm_stdout_path = audit_dir / "ocloc.disasm.stdout.txt"
            disasm_stderr_path = audit_dir / "ocloc.disasm.stderr.txt"
            write_command_artifacts(disasm_result, stdout_path=disasm_stdout_path, stderr_path=disasm_stderr_path, artifacts=artifacts, kind="intel.ocloc.disasm", run_dir=run_dir)
            add_artifacts_under(artifacts, kind_prefix="intel.ocloc.dump", directory=dump_dir, run_dir=run_dir)
            if disasm_result.returncode != 0:
                findings.append(
                    make_finding(
                        rule_id="intel.ocloc.disasm.failed",
                        severity="warn",
                        confidence="exact",
                        backend=backend,
                        arch=arch,
                        message=f"ocloc disasm failed: {first_error_line(disasm_result.stderr or disasm_result.stdout)}",
                        evidence={"command": disasm_result.to_json(), "artifact": relpath(ocloc_bin, run_dir), "ocloc_device": ocloc_device},
                    )
                )
            else:
                ze_info = dump_dir / ".ze_info"
                asm_metrics: dict[str, dict[str, int]] = {}
                for asm_path in sorted(dump_dir.glob("*.asm")) + sorted(dump_dir.glob(".*.asm")):
                    asm_metrics[asm_path.name] = parse_intel_asm_metrics(asm_path.read_text(encoding="utf-8", errors="replace"))
                evidence: dict[str, Any] = {
                    "ocloc_device": ocloc_device,
                    "dump_dir": relpath(dump_dir, run_dir),
                    "asm_files": asm_metrics,
                }
                if ze_info.exists():
                    evidence["ze_info"] = parse_intel_ze_info(ze_info.read_text(encoding="utf-8", errors="replace"))
                    evidence["ze_info_artifact"] = relpath(ze_info, run_dir)
                findings.append(
                    make_finding(
                        rule_id="intel.ocloc.disasm.summary",
                        severity="info",
                        confidence="strong",
                        backend=backend,
                        arch=arch,
                        message="Intel native device binary metadata and ISA dump extracted with ocloc.",
                        evidence=evidence,
                    )
                )

    return findings, artifacts


def audit_probe_run(args: argparse.Namespace) -> dict[str, Any]:
    run_dir = Path(args.run_dir)
    targets_path = run_dir / "probe" / "targets.json"
    if not targets_path.exists():
        raise SystemExit(f"missing probe targets: {targets_path}")
    target_probe = json.loads(targets_path.read_text(encoding="utf-8"))
    audit_config = load_audit_config(args.config)
    findings: list[dict[str, Any]] = []
    artifacts: list[dict[str, Any]] = []

    for target in target_probe.get("targets", []):
        backend = target["backend"]
        arch = target["arch"]
        smoke = target.get("smoke") or {}
        smoke_status = smoke.get("status")
        audit_dir = run_dir / "audit" / f"{backend}-{arch}"
        audit_dir.mkdir(parents=True, exist_ok=True)

        if smoke_status != "supported":
            findings.append(
                make_finding(
                    rule_id="common.target.smoke.not_supported",
                    severity="skipped",
                    confidence="exact",
                    backend=backend,
                    arch=arch,
                    message=f"Skipping artifact audit because smoke status is {smoke_status!r}.",
                    evidence={"smoke": smoke},
                )
            )
            continue

        if backend == "cuda":
            next_findings, next_artifacts = audit_cuda_artifact(
                target,
                run_dir=run_dir,
                audit_dir=audit_dir,
                timeout=args.timeout,
                max_registers=args.max_registers,
                max_spill_bytes=args.max_spill_bytes,
                max_stack_frame_bytes=args.max_stack_frame_bytes,
            )
        elif backend == "rocm":
            next_findings, next_artifacts = audit_rocm_artifact(
                target,
                run_dir=run_dir,
                audit_dir=audit_dir,
                timeout=args.timeout,
                max_vgpr=args.max_vgpr,
                max_sgpr=args.max_sgpr,
                max_agpr=args.max_agpr,
                max_lds_bytes=args.max_lds_bytes,
                max_private_segment_bytes=args.max_private_segment_bytes,
                max_spill_count=args.max_rocm_spill_count,
            )
        elif backend == "intel_sycl":
            next_findings, next_artifacts = audit_intel_spirv_artifact(
                target,
                run_dir=run_dir,
                audit_dir=audit_dir,
                timeout=args.timeout,
            )
        else:
            next_findings = [
                make_finding(
                    rule_id="common.backend.unknown",
                    severity="skipped",
                    confidence="exact",
                    backend=backend,
                    arch=arch,
                    message=f"Unknown backend {backend!r}.",
                )
            ]
            next_artifacts = []
        next_findings.extend(resource_and_compute_findings(backend, arch, next_findings, audit_config))
        findings.extend(next_findings)
        artifacts.extend(next_artifacts)

    summary: dict[str, int] = {severity: 0 for severity in ["fail", "warn", "info", "skipped"]}
    for finding in findings:
        severity = finding.get("severity", "info")
        summary[severity] = summary.get(severity, 0) + 1
    status = "fail" if summary.get("fail", 0) else "warn" if summary.get("warn", 0) else "ok"
    return {
        "schema_version": 1,
        "status": status,
        "run_dir": str(run_dir),
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "budgets": {
            "max_registers": args.max_registers,
            "max_spill_bytes": args.max_spill_bytes,
            "max_stack_frame_bytes": args.max_stack_frame_bytes,
            "max_vgpr": args.max_vgpr,
            "max_sgpr": args.max_sgpr,
            "max_agpr": args.max_agpr,
            "max_lds_bytes": args.max_lds_bytes,
            "max_private_segment_bytes": args.max_private_segment_bytes,
            "max_rocm_spill_count": args.max_rocm_spill_count,
        },
        "audit_config": {
            "metadata": audit_config.get("_metadata", {}),
            "audit": audit_config.get("audit", {}),
            "hardware_profiles": audit_config.get("hardware_profiles", {}),
            "target_overrides": audit_config.get("target_overrides", {}),
        },
        "summary": summary,
        "findings": findings,
        "artifacts": artifacts,
    }


def markdown_audit_report(report: dict[str, Any]) -> str:
    lines = [
        "# GPU Audit Static Report",
        "",
        f"Run directory: `{report['run_dir']}`",
        f"Status: `{report['status']}`",
        "",
        "## Summary",
        "",
        "| Severity | Count |",
        "| --- | --- |",
    ]
    for severity in ["fail", "warn", "info", "skipped"]:
        lines.append(f"| `{severity}` | {report['summary'].get(severity, 0)} |")

    config_meta = report.get("audit_config", {}).get("metadata", {})
    lines.extend(
        [
            "",
            "## Config",
            "",
            f"Source: `{config_meta.get('source', 'unknown')}`",
            f"Path: `{config_meta.get('path') or '-'}`",
        ]
    )
    if config_meta.get("sha256"):
        lines.append(f"SHA256: `{config_meta['sha256']}`")

    lines.extend(
        [
            "",
            "## Findings",
            "",
            "| Severity | Rule | Backend | Arch | Message |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for finding in report["findings"]:
        message = str(finding.get("message", "")).replace("|", "\\|")
        if len(message) > 180:
            message = message[:177] + "..."
        lines.append(
            f"| `{finding.get('severity')}` | `{finding.get('rule_id')}` | "
            f"`{finding.get('backend')}` | `{finding.get('arch')}` | {message} |"
        )

    lines.extend(
        [
            "",
            "## Artifacts",
            "",
            "| Kind | Path | Bytes |",
            "| --- | --- | --- |",
        ]
    )
    for artifact in report["artifacts"]:
        lines.append(f"| `{artifact['kind']}` | `{artifact['path']}` | {artifact['bytes']} |")

    return "\n".join(lines) + "\n"


def make_run_dir(base_dir: Path, run_id: str | None) -> Path:
    if not run_id:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_id = f"{stamp}-{secrets.token_hex(3)}"
    run_dir = base_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def markdown_probe_report(tool_probe: dict[str, Any], target_probe: dict[str, Any], run_dir: Path) -> str:
    lines = [
        "# GPU Audit Probe Report",
        "",
        f"Run directory: `{run_dir}`",
        "",
        "## Tools",
        "",
        "| Backend | Status | Present | Missing |",
        "| --- | --- | --- | --- |",
    ]
    for backend, data in tool_probe.items():
        present = ", ".join(data["present_tools"]) or "-"
        missing = ", ".join(data["missing_tools"]) or "-"
        lines.append(f"| `{backend}` | `{data['status']}` | {present} | {missing} |")

    lines.extend(
        [
            "",
            "## Targets",
            "",
            "| Backend | Arch | Declared support | Smoke status |",
            "| --- | --- | --- | --- |",
        ]
    )
    for target in target_probe["targets"]:
        smoke = target.get("smoke", {})
        smoke_status = smoke.get("status", "not_run")
        declared = target.get("declared_support")
        mode = target.get("declared_support_mode")
        declared_text = f"{declared}/{mode}" if mode else str(declared)
        lines.append(
            f"| `{target['backend']}` | `{target['arch']}` | "
            f"`{declared_text}` | `{smoke_status}` |"
        )

    return "\n".join(lines) + "\n"


def strip_ansi(text: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


def parse_memory_mib(text: str | None) -> int | None:
    if not text:
        return None
    match = re.search(r"(\d+)", text.replace(",", ""))
    if not match:
        return None
    return int(match.group(1))


def cuda_arch_from_compute_capability(compute_capability: str | None) -> str | None:
    if not compute_capability:
        return None
    match = re.match(r"(\d+)\.(\d+)", compute_capability.strip())
    if not match:
        return None
    return f"sm_{match.group(1)}{match.group(2)}"


def parse_nvidia_smi_csv(text: str) -> list[dict[str, Any]]:
    devices: list[dict[str, Any]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("Field "):
            continue
        columns = [column.strip() for column in line.split(",")]
        if len(columns) < 5:
            continue
        name, uuid, pci_bus_id, compute_capability, memory_total_mib = columns[:5]
        arch = cuda_arch_from_compute_capability(compute_capability)
        devices.append(
            {
                "name": name,
                "uuid": uuid,
                "pci_bus_id": pci_bus_id,
                "compute_capability": compute_capability,
                "arch": arch,
                "memory_total_mib": parse_memory_mib(memory_total_mib),
                "profile_source": "nvidia-smi.query",
            }
        )
    return devices


def xml_text(node: ET.Element, path: str) -> str | None:
    found = node.find(path)
    if found is None or found.text is None:
        return None
    return found.text.strip()


def parse_nvidia_smi_xml(text: str) -> dict[str, Any]:
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        return {"driver_version": None, "cuda_driver_version": None, "gpus": []}
    gpus: list[dict[str, Any]] = []
    for gpu in root.findall("gpu"):
        gpus.append(
            {
                "id": gpu.get("id"),
                "name": xml_text(gpu, "product_name"),
                "product_brand": xml_text(gpu, "product_brand"),
                "product_architecture": xml_text(gpu, "product_architecture"),
                "uuid": xml_text(gpu, "uuid"),
                "minor_number": xml_text(gpu, "minor_number"),
                "fb_memory_total": xml_text(gpu, "fb_memory_usage/total"),
                "bar1_memory_total": xml_text(gpu, "bar1_memory_usage/total"),
                "compute_mode": xml_text(gpu, "compute_mode"),
            }
        )
    return {
        "driver_version": xml_text(root, "driver_version"),
        "cuda_driver_version": xml_text(root, "cuda_version"),
        "attached_gpus": xml_text(root, "attached_gpus"),
        "gpus": gpus,
    }


def parse_rocm_agents(text: str) -> list[dict[str, Any]]:
    agents: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for raw_line in strip_ansi(text).splitlines():
        line = raw_line.rstrip()
        if re.match(r"\s*Agent\s+\d+", line):
            if current:
                agents.append(current)
            current = {"raw_header": line.strip()}
            continue
        if current is None or ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip().lower().replace(" ", "_").replace("-", "_")
        value = value.strip()
        if not key:
            continue
        number_match = re.fullmatch(r"(\d+)", value)
        current[key] = int(number_match.group(1)) if number_match else value
    if current:
        agents.append(current)
    return [
        agent
        for agent in agents
        if str(agent.get("name", "")).startswith("gfx") or str(agent.get("device_type", "")).lower() == "gpu"
    ]


def parse_rocm_agent_enumerator(text: str) -> list[str]:
    return sorted({line.strip() for line in strip_ansi(text).splitlines() if line.strip().startswith("gfx")})


def parse_sycl_ls_devices(text: str) -> list[dict[str, Any]]:
    devices: list[dict[str, Any]] = []
    for line in strip_ansi(text).splitlines():
        match = re.match(r"((?:\[[^\]]+\])+)\s+(.+)$", line.strip())
        if not match:
            continue
        selectors = re.findall(r"\[([^\]]+)\]", match.group(1))
        name = match.group(2)
        selector = selectors[0] if selectors else ""
        parts = selector.split(":")
        devices.append(
            {
                "selector": selector,
                "selectors": selectors,
                "backend": parts[0] if len(parts) > 0 else None,
                "device_type": parts[1] if len(parts) > 1 else None,
                "index": parts[2] if len(parts) > 2 else None,
                "name": name.strip(),
                "profile_source": "sycl-ls",
            }
        )
    return devices


def parse_generic_device_blocks(text: str) -> list[dict[str, Any]]:
    devices: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for raw_line in strip_ansi(text).splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if re.match(r"(?:Device|GPU)\s+#?\d+", line, flags=re.IGNORECASE):
            if current:
                devices.append(current)
            current = {"raw_header": line}
            continue
        if current is None:
            continue
        match = re.match(r"([^:]+):\s+(.+)$", line)
        if match:
            key = match.group(1).strip().lower().replace(" ", "_").replace("-", "_")
            value = match.group(2).strip()
            number_match = re.fullmatch(r"(\d+)", value)
            current[key] = int(number_match.group(1)) if number_match else value
    if current:
        devices.append(current)
    return devices


def command_query(
    *,
    backend: str,
    name: str,
    cmd: list[str],
    timeout: int,
    out_path: Path,
    artifacts: list[dict[str, Any]],
    run_dir: Path,
) -> dict[str, Any]:
    tool = resolve_tool_path(backend, name) or shutil.which(name)
    if not tool:
        return {"status": "missing_tool", "tool": name, "path": None}
    result = run_command([tool, *cmd], timeout=timeout)
    write_text(out_path, result.stdout + result.stderr)
    add_artifact(artifacts, kind=f"hardware.{backend}.{name}", path=out_path, run_dir=run_dir)
    return {
        "status": "ok" if result.returncode == 0 else "error",
        "tool": name,
        "path": tool,
        "artifact": relpath(out_path, run_dir),
        "command": result.to_json(),
    }


def build_profile_fragment(devices: dict[str, Any], ocloc_ids: dict[str, Any]) -> dict[str, Any]:
    profiles: dict[str, Any] = {"cuda": {}, "rocm": {}, "intel_sycl": {}}

    for device in devices.get("cuda", []):
        arch = device.get("arch")
        if not arch:
            continue
        profiles["cuda"][arch] = {
            "profile_source": "hardware-probe.nvidia-smi",
            "name": device.get("name"),
            "compute_capability": device.get("compute_capability"),
            "memory_total_mib": device.get("memory_total_mib"),
            "pci_bus_id": device.get("pci_bus_id"),
            "uuid": device.get("uuid"),
            "warp_size": 32,
        }

    for agent in devices.get("rocm", []):
        arch = str(agent.get("name") or "")
        if not arch.startswith("gfx"):
            continue
        profile: dict[str, Any] = {
            "profile_source": "hardware-probe.rocminfo",
            "marketing_name": agent.get("marketing_name"),
        }
        for source_key, dest_key in [
            ("compute_unit", "compute_units"),
            ("compute_units", "compute_units"),
            ("wavefront_size", "wavefront_size"),
            ("max_waves_per_cu", "max_waves_per_cu"),
            ("lds_size", "lds_size"),
            ("local_memory_size", "local_memory_size"),
        ]:
            if source_key in agent:
                profile[dest_key] = agent[source_key]
        profiles["rocm"][arch] = profile

    for device in devices.get("intel_sycl", []):
        selector = device.get("selector")
        if not selector or device.get("device_type") not in {"gpu", "acc", "accelerator"}:
            continue
        key = str(selector).replace(":", "_")
        profiles["intel_sycl"][key] = {
            "profile_source": device.get("profile_source", "hardware-probe.intel"),
            "selector": selector,
            "name": device.get("name"),
            "device_type": device.get("device_type"),
        }

    for acronym, data in ocloc_ids.items():
        if data.get("status") != "ok":
            continue
        profiles["intel_sycl"][f"ocloc_{acronym.replace('-', '_')}"] = {
            "profile_source": "hardware-probe.ocloc.ids",
            "ocloc_acronym": acronym,
            "matching_versions": data.get("matching_versions", []),
        }

    return {"hardware_profiles": profiles}


def format_yaml_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, list):
        return "[" + ", ".join(format_yaml_scalar(item) for item in value) + "]"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    text = str(value)
    if re.fullmatch(r"[A-Za-z0-9_./:+-]+", text):
        return text
    return json.dumps(text, ensure_ascii=False)


def simple_yaml_dump(data: Any, indent: int = 0) -> str:
    lines: list[str] = []
    prefix = " " * indent
    if isinstance(data, dict):
        for key, value in data.items():
            key_text = str(key) if re.fullmatch(r"[A-Za-z0-9_.+-]+", str(key)) else json.dumps(str(key), ensure_ascii=False)
            if isinstance(value, dict):
                lines.append(f"{prefix}{key_text}:")
                lines.append(simple_yaml_dump(value, indent + 2))
            else:
                lines.append(f"{prefix}{key_text}: {format_yaml_scalar(value)}")
    else:
        lines.append(f"{prefix}{format_yaml_scalar(data)}")
    return "\n".join(line for line in lines if line != "") + ("\n" if indent == 0 else "")


def collect_hardware_probe(run_dir: Path, timeout: int) -> dict[str, Any]:
    hardware_dir = run_dir / "hardware"
    hardware_dir.mkdir(parents=True, exist_ok=True)
    artifacts: list[dict[str, Any]] = []
    queries: dict[str, Any] = {}
    devices: dict[str, Any] = {"cuda": [], "rocm": [], "intel_sycl": [], "intel_level_zero": [], "opencl": []}

    queries["nvidia_smi_query"] = command_query(
        backend="cuda",
        name="nvidia-smi",
        cmd=["--query-gpu=name,uuid,pci.bus_id,compute_cap,memory.total", "--format=csv,noheader,nounits"],
        timeout=timeout,
        out_path=hardware_dir / "nvidia-smi.query.csv",
        artifacts=artifacts,
        run_dir=run_dir,
    )
    nvidia_query_path = hardware_dir / "nvidia-smi.query.csv"
    if queries["nvidia_smi_query"]["status"] == "ok" and nvidia_query_path.exists():
        devices["cuda"].extend(parse_nvidia_smi_csv(nvidia_query_path.read_text(encoding="utf-8", errors="replace")))

    queries["nvidia_smi_xml"] = command_query(
        backend="cuda",
        name="nvidia-smi",
        cmd=["-q", "-x"],
        timeout=timeout,
        out_path=hardware_dir / "nvidia-smi.query.xml",
        artifacts=artifacts,
        run_dir=run_dir,
    )
    nvidia_xml_path = hardware_dir / "nvidia-smi.query.xml"
    if queries["nvidia_smi_xml"]["status"] == "ok" and nvidia_xml_path.exists():
        queries["nvidia_smi_xml"]["parsed"] = parse_nvidia_smi_xml(nvidia_xml_path.read_text(encoding="utf-8", errors="replace"))

    queries["rocminfo"] = command_query(
        backend="rocm",
        name="rocminfo",
        cmd=[],
        timeout=timeout,
        out_path=hardware_dir / "rocminfo.txt",
        artifacts=artifacts,
        run_dir=run_dir,
    )
    rocminfo_path = hardware_dir / "rocminfo.txt"
    if queries["rocminfo"]["status"] == "ok" and rocminfo_path.exists():
        devices["rocm"].extend(parse_rocm_agents(rocminfo_path.read_text(encoding="utf-8", errors="replace")))

    queries["rocm_agent_enumerator"] = command_query(
        backend="rocm",
        name="rocm_agent_enumerator",
        cmd=[],
        timeout=timeout,
        out_path=hardware_dir / "rocm_agent_enumerator.txt",
        artifacts=artifacts,
        run_dir=run_dir,
    )
    enumerator_path = hardware_dir / "rocm_agent_enumerator.txt"
    if queries["rocm_agent_enumerator"]["status"] == "ok" and enumerator_path.exists():
        queries["rocm_agent_enumerator"]["agents"] = parse_rocm_agent_enumerator(
            enumerator_path.read_text(encoding="utf-8", errors="replace")
        )

    queries["sycl_ls"] = command_query(
        backend="intel_sycl",
        name="sycl-ls",
        cmd=["--verbose", "--ignore-device-selectors"],
        timeout=timeout,
        out_path=hardware_dir / "sycl-ls.verbose.txt",
        artifacts=artifacts,
        run_dir=run_dir,
    )
    sycl_ls_path = hardware_dir / "sycl-ls.verbose.txt"
    if queries["sycl_ls"]["status"] == "ok" and sycl_ls_path.exists():
        sycl_devices = parse_sycl_ls_devices(sycl_ls_path.read_text(encoding="utf-8", errors="replace"))
        queries["sycl_ls"]["parsed_devices"] = sycl_devices
        devices["intel_sycl"].extend(
            device for device in sycl_devices if device.get("device_type") in {"gpu", "acc", "accelerator"}
        )

    for name, backend, cmd, out_name, device_key in [
        ("zeinfo", "intel_sycl", [], "zeinfo.txt", "intel_level_zero"),
        ("clinfo", "intel_sycl", ["-l"], "clinfo.txt", "opencl"),
    ]:
        key = name.replace("-", "_")
        queries[key] = command_query(
            backend=backend,
            name=name,
            cmd=cmd,
            timeout=timeout,
            out_path=hardware_dir / out_name,
            artifacts=artifacts,
            run_dir=run_dir,
        )
        out_path = hardware_dir / out_name
        if queries[key]["status"] == "ok" and out_path.exists():
            devices[device_key].extend(parse_generic_device_blocks(out_path.read_text(encoding="utf-8", errors="replace")))

    ocloc = resolve_tool_path("intel_sycl", "ocloc")
    ocloc_ids: dict[str, Any] = {}
    if ocloc:
        ids_dir = hardware_dir / "ocloc-ids"
        ids_dir.mkdir(parents=True, exist_ok=True)
        for acronym in INTEL_OCLOC_ID_ACRONYMS:
            out_path = ids_dir / f"{acronym}.txt"
            result = run_command([ocloc, "ids", acronym], timeout=timeout)
            write_text(out_path, result.stdout + result.stderr)
            add_artifact(artifacts, kind="hardware.intel_sycl.ocloc.ids", path=out_path, run_dir=run_dir)
            matching_versions = [
                line.strip()
                for line in (result.stdout + result.stderr).splitlines()
                if re.fullmatch(r"\d+\.\d+\.\d+", line.strip())
            ]
            ocloc_ids[acronym] = {
                "status": "ok" if result.returncode == 0 else "unsupported",
                "matching_versions": matching_versions,
                "artifact": relpath(out_path, run_dir),
            }
    else:
        queries["ocloc_ids"] = {"status": "missing_tool", "tool": "ocloc", "path": None}

    profile_fragment = build_profile_fragment(devices, ocloc_ids)
    write_text(run_dir / "reports" / "hardware-profiles.yaml", simple_yaml_dump(profile_fragment))
    add_artifact(artifacts, kind="hardware.profile_fragment", path=run_dir / "reports" / "hardware-profiles.yaml", run_dir=run_dir)
    status = "ok"
    if not any(devices.values()):
        status = "warn"
    return {
        "schema_version": 1,
        "status": status,
        "run_dir": str(run_dir),
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "queries": queries,
        "devices": devices,
        "ocloc_ids": ocloc_ids,
        "suggested_config_fragment": profile_fragment,
        "artifacts": artifacts,
    }


def markdown_hardware_report(report: dict[str, Any]) -> str:
    lines = [
        "# GPU Hardware Probe Report",
        "",
        f"Run directory: `{report['run_dir']}`",
        f"Status: `{report['status']}`",
        "",
        "## Devices",
        "",
        "| Backend | Count | Notes |",
        "| --- | --- | --- |",
    ]
    devices = report.get("devices", {})
    for backend in ["cuda", "rocm", "intel_sycl", "intel_level_zero", "opencl"]:
        items = devices.get(backend, [])
        note_parts: list[str] = []
        for item in items[:3]:
            name = item.get("name") or item.get("marketing_name") or item.get("raw_header") or item.get("selector")
            if name:
                note_parts.append(str(name).replace("|", "\\|"))
        if len(items) > 3:
            note_parts.append(f"+{len(items) - 3} more")
        lines.append(f"| `{backend}` | {len(items)} | {', '.join(note_parts) or '-'} |")

    lines.extend(
        [
            "",
            "## Queries",
            "",
            "| Query | Status | Artifact |",
            "| --- | --- | --- |",
        ]
    )
    for name, query in report.get("queries", {}).items():
        if not isinstance(query, dict):
            continue
        lines.append(f"| `{name}` | `{query.get('status')}` | `{query.get('artifact', '-')}` |")

    lines.extend(
        [
            "",
            "## Suggested Config",
            "",
            "A mergeable config fragment was written to `reports/hardware-profiles.yaml`.",
            "",
            "This is a seed from local hardware/tool queries. Keep vendor profile values explicit when using it for gating.",
        ]
    )
    return "\n".join(lines) + "\n"


def command_probe(args: argparse.Namespace) -> int:
    targets = parse_targets(args.targets, args.target_set)
    run_dir = make_run_dir(Path(args.out_dir), args.run_id)
    created_at = datetime.now().astimezone().isoformat(timespec="seconds")

    tool_probe = collect_tool_probe(args.timeout)
    target_probe = probe_targets(targets, run_dir=run_dir, timeout=args.timeout, smoke=args.smoke)
    manifest = {
        "schema_version": 1,
        "tool": "tools/gpu_audit.py",
        "run_id": run_dir.name,
        "created_at": created_at,
        "project_root": str(Path.cwd()),
        "smoke": args.smoke,
        "target_set": args.target_set if not args.targets else "custom",
        "targets": [{"backend": backend, "arch": arch} for backend, arch in targets],
    }

    write_json(run_dir / "manifest.json", manifest)
    write_json(run_dir / "probe" / "tools.json", tool_probe)
    write_json(run_dir / "probe" / "targets.json", target_probe)
    report = markdown_probe_report(tool_probe, target_probe, run_dir)
    write_text(run_dir / "reports" / "probe.md", report)

    print(f"wrote {run_dir / 'manifest.json'}")
    print(f"wrote {run_dir / 'probe' / 'tools.json'}")
    print(f"wrote {run_dir / 'probe' / 'targets.json'}")
    print(f"wrote {run_dir / 'reports' / 'probe.md'}")

    if args.strict:
        failures: list[str] = []
        for target in target_probe["targets"]:
            if target["backend"] == "cuda" and target.get("declared_support") is False:
                failures.append(f"{target['backend']}:{target['arch']} unsupported by declared arch list")
            smoke = target.get("smoke")
            if smoke and smoke.get("status") not in {"supported", "skipped"}:
                failures.append(f"{target['backend']}:{target['arch']} smoke status {smoke.get('status')}")
        if failures:
            print("strict probe failed:", file=sys.stderr)
            for failure in failures:
                print(f"- {failure}", file=sys.stderr)
            return 1

    return 0


def command_audit_ptxas(args: argparse.Namespace) -> int:
    result = audit_ptxas_log(
        Path(args.log),
        max_registers=args.max_registers,
        max_spill_bytes=args.max_spill_bytes,
    )
    if args.out:
        write_json(Path(args.out), result)
        print(f"wrote {args.out}")
    else:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    return 1 if args.strict and result["status"] == "fail" else 0


def command_audit_run(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    report = audit_probe_run(args)
    report_dir = run_dir / "reports"
    json_path = Path(args.out_json) if args.out_json else report_dir / "audit.json"
    md_path = Path(args.out_md) if args.out_md else report_dir / "audit.md"
    write_json(json_path, report)
    write_text(md_path, markdown_audit_report(report))
    print(f"wrote {json_path}")
    print(f"wrote {md_path}")
    print(f"status {report['status']} summary {report['summary']}")
    return 1 if args.strict and report["status"] == "fail" else 0


def command_hardware_probe(args: argparse.Namespace) -> int:
    run_dir = make_run_dir(Path(args.out_dir), args.run_id)
    report = collect_hardware_probe(run_dir, args.timeout)
    report_dir = run_dir / "reports"
    json_path = report_dir / "hardware.json"
    md_path = report_dir / "hardware.md"
    write_json(json_path, report)
    write_text(md_path, markdown_hardware_report(report))
    print(f"wrote {json_path}")
    print(f"wrote {md_path}")
    print(f"wrote {report_dir / 'hardware-profiles.yaml'}")
    device_count = sum(len(items) for items in report.get("devices", {}).values() if isinstance(items, list))
    print(f"status {report['status']} devices {device_count}")
    return 1 if args.strict and report["status"] != "ok" else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="GPU offline compiler probe and audit helper")
    subparsers = parser.add_subparsers(dest="command", required=True)

    probe = subparsers.add_parser("probe", help="probe local GPU compiler/disassembler tools")
    probe.add_argument("--out-dir", default="build/gpu-audit", help="base output directory")
    probe.add_argument("--run-id", default=None, help="explicit run id; defaults to timestamp-random")
    probe.add_argument("--timeout", type=int, default=45, help="per-command timeout in seconds")
    probe.add_argument("--smoke", action="store_true", help="run offline compile smoke tests")
    probe.add_argument(
        "--targets",
        default=None,
        help="comma-separated backend:arch list, e.g. cuda:sm_90,rocm:gfx90a",
    )
    probe.add_argument(
        "--target-set",
        default=DEFAULT_TARGET_SET,
        choices=sorted(TARGET_SETS),
        help="predefined target catalog to probe when --targets is not supplied",
    )
    probe.add_argument("--strict", action="store_true", help="return non-zero for unsupported targets")
    probe.set_defaults(func=command_probe)

    ptxas = subparsers.add_parser("audit-ptxas", help="parse and budget-check a ptxas verbose log")
    ptxas.add_argument("log", help="path to ptxas verbose log")
    ptxas.add_argument("--max-registers", type=int, default=None)
    ptxas.add_argument("--max-spill-bytes", type=int, default=0)
    ptxas.add_argument("--out", default=None, help="optional JSON output path")
    ptxas.add_argument("--strict", action="store_true", help="return non-zero on fail findings")
    ptxas.set_defaults(func=command_audit_ptxas)

    audit_run = subparsers.add_parser("audit-run", help="audit artifacts from a probe --smoke run")
    audit_run.add_argument("run_dir", help="probe run directory, e.g. build/gpu-audit/system-resolved-path-smoke")
    audit_run.add_argument("--timeout", type=int, default=45, help="per-extraction command timeout in seconds")
    audit_run.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="audit config path; defaults to gpu-audit.yaml")
    audit_run.add_argument("--max-registers", type=int, default=128)
    audit_run.add_argument("--max-spill-bytes", type=int, default=0)
    audit_run.add_argument("--max-stack-frame-bytes", type=int, default=1024)
    audit_run.add_argument("--max-vgpr", type=int, default=None)
    audit_run.add_argument("--max-sgpr", type=int, default=None)
    audit_run.add_argument("--max-agpr", type=int, default=None)
    audit_run.add_argument("--max-lds-bytes", type=int, default=49152)
    audit_run.add_argument("--max-private-segment-bytes", type=int, default=None)
    audit_run.add_argument("--max-rocm-spill-count", type=int, default=0)
    audit_run.add_argument("--out-json", default=None, help="optional JSON report path")
    audit_run.add_argument("--out-md", default=None, help="optional Markdown report path")
    audit_run.add_argument("--strict", action="store_true", help="return non-zero on fail findings")
    audit_run.set_defaults(func=command_audit_run)

    hardware = subparsers.add_parser("hardware-probe", help="query visible GPU hardware and profile seeds")
    hardware.add_argument("--out-dir", default="build/gpu-audit", help="base output directory")
    hardware.add_argument("--run-id", default=None, help="explicit run id; defaults to timestamp-random")
    hardware.add_argument("--timeout", type=int, default=20, help="per-query timeout in seconds")
    hardware.add_argument("--strict", action="store_true", help="return non-zero when no devices are discovered")
    hardware.set_defaults(func=command_hardware_probe)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
