# CLAUDE.md

## Project

This workspace defines and implements a GPU offline compilation and static audit system. It must work on machines without high-end NVIDIA/AMD/Intel GPUs by using vendor compiler, disassembler, and IR tooling.

Treat `rpcm` in earlier notes as AMD ROCm.

## Specs

Read these before changing behavior:

- `SPEC/README.md`: project scope and source links.
- `SPEC/001-toolchain-matrix.md`: CUDA/ROCm/Intel version baselines, local toolchain state, target architecture matrix.
- `SPEC/002-build-pipeline.md`: probe/compile/extract/audit/report flow and artifact layout.
- `SPEC/003-static-audit.md`: rule taxonomy for registers, spills, address spaces, offsets, bounds, synchronization, atomics, bank conflicts, coalescing, and bus-contention risk.
- `SPEC/004-artifacts-and-report-schema.md`: config, manifest, report, severity, and rule ID schema.
- `SPEC/005-roadmap.md`: implementation milestones and external tool candidates.
- `SPEC/006-static-audit-gap-report.md`: current static audit coverage, full catalog results, and known gaps.

## Current Tool

Use the local helper:

```bash
python3 tools/gpu_audit.py probe
```

Prefer the upgraded system toolchains in new shells:

```bash
source env/gpu-audit-env.sh
```

By default this probes the full target catalog: CUDA `sm_80+`, AMD GFX catalog, and Intel GPU AOT catalog. For a quick local subset:

```bash
python3 tools/gpu_audit.py probe --target-set representative
```

For offline compile smoke checks:

```bash
python3 tools/gpu_audit.py probe --smoke
```

Default output goes to:

```text
build/gpu-audit/<run-id>/
  manifest.json
  probe/tools.json
  probe/targets.json
  reports/probe.md
```

For CUDA ptxas verbose logs:

```bash
python3 tools/gpu_audit.py audit-ptxas path/to/ptxas.verbose.txt --max-registers 128 --max-spill-bytes 0 --strict
```

For static artifact audit on a probe smoke run:

```bash
python3 tools/gpu_audit.py audit-run build/gpu-audit/<run-id> --strict
```

This writes `reports/audit.json`, `reports/audit.md`, and backend extraction artifacts under `audit/<backend>-<arch>/`. Current checks cover CUDA `ptxas` budgets plus `cuobjdump`/`nvdisasm` measurements, ROCm offload bundle unbundling plus metadata/ELF/ISA extraction, Intel SPIR-V/LLVM/ocloc measurements where available, and derived resource/compute-quality summaries.

`audit-run` loads `gpu-audit.yaml` by default. That file controls heuristic resource analysis inputs such as assumed block/workgroup size, minimum estimated occupancy, high resource pressure ratio, and backend hardware profile fields. These profiles are static audit assumptions, not a replacement for target-device profiler counters.

For local hardware/device profile discovery:

```bash
python3 tools/gpu_audit.py hardware-probe --run-id hardware-local
```

This writes `reports/hardware.json`, `reports/hardware.md`, and `reports/hardware-profiles.yaml`. It queries `nvidia-smi`, `rocminfo`, `rocm_agent_enumerator`, `sycl-ls`, optional `zeinfo`/`clinfo`, and `ocloc ids`. Treat the generated profile YAML as a seed for `gpu-audit.yaml`; verify exact SKU resource values before using them as CI gates.

The current artifact audit also captures tool-driven measurement outputs:

- CUDA: `cuobjdump --dump-resource-usage`, `--dump-elf-symbols`, `--dump-sass`; `nvdisasm --emit-json`, instruction encodings, register life ranges, and CFG DOT.
- ROCm: `llvm-readobj`, `llvm-readelf`, `llvm-nm`, `llvm-objdump --section-headers --syms`, and AMDGPU ISA counts.
- Intel SYCL: `spirv-val --target-env spv1.4`, `spirv-dis`, `spirv-opt --validate-after-all`, `spirv-cfg`, `llvm-spirv --spirv-print-report`, `llvm-spirv -r`, `llvm-dis`, plus `ocloc` compile/validate/disasm when this host's `ocloc` has a device mapping.

Derived static measurement findings include:

- CUDA: `cuda.resource.occupancy.estimated_*` and `cuda.compute.instruction_mix.summary`.
- ROCm: `rocm.resource.pressure.estimated_*` and `rocm.compute.instruction_mix.summary`.
- Intel SYCL: `intel.resource.pressure.estimated_*` when `.ze_info` is available, `intel.resource.native_metadata.missing` when only SPIR-V/LLVM is available, plus `intel.compute.instruction_mix.summary` or `intel.compute.ir_mix.summary`.

Intel smoke compiles use `-fsycl-device-obj=spirv` plus `-Xspirv-translator=<target> -spirv-ext=-SPV_INTEL_memory_access_aliasing` so SPIRV-Tools validation stays clean. If an external optimized artifact still contains `SPV_INTEL_memory_access_aliasing` and fails on `NoAliasINTELMask`, classify it as `intel.spirv.validator.memory_access_aliasing_compat` warn rather than a generic SPIR-V format failure.

## Local Baseline

As of 2026-04-08 the host has system-level upgraded offline toolchains:

- CUDA Toolkit 13.2 under `/usr/local/cuda-13.2`, including `nvcc`, `ptxas`, `cuobjdump`, `nvdisasm`, `nvlink`, `nvprune`, `compute-sanitizer`, and `tileiras`.
- ROCm 7.2.1 under `/opt/rocm-7.2.1`, including HIP 7.2.53211, ROCm LLVM 22, `hipcc`, `amdclang++`, `llvm-objdump`, and `llvm-readobj`.
- Intel oneAPI DPC++/C++ Compiler 2025.3.3 under `/opt/intel/oneapi`, including `icpx`, `dpcpp`, `llvm-spirv`, `sycl-post-link`, and `clang-offload-bundler`.
- SPIRV-Tools from `~/.local/opt/spirv-tools`.
- `ocloc` is available from the VTune tool tree. It needs its colocated libraries and the oneAPI debugger IGA library; `env/gpu-audit-env.sh` and `tools/gpu_audit.py` set these paths for probes and audit runs. Its device catalog currently covers several older Intel platforms through MTL/PVC/DG2, but not BMG/PTL/NVL-era names.
- `roc-objdump` is a user-local shim to `llvm-objdump`, not a distinct native ROCm binary.

The earlier user-local CUDA/ROCm/Intel wrappers remain as fallback under `~/.local`, but `source env/gpu-audit-env.sh` now puts system `/usr/local/cuda-13.2`, `/opt/rocm-7.2.1`, and `/opt/intel/oneapi` first. Plain inherited shells may still see `~/.local/bin` first depending on the user's login PATH, so source the env file before authoritative probes.

`tools/gpu_audit.py` also has backend-specific path preferences so shared tool names, such as `clang-offload-bundler`, resolve to the correct vendor tree before falling back to PATH.

## Safety

- Missing tools should be reported as `skipped` or `missing_tool`, not silently ignored.
- Unsupported architectures should be reported as `unsupported_arch`, not treated as generic compile failures.
- Static rules may flag runtime-only problems such as bank conflicts or bus contention as risk only; do not present them as proven without hardware/profiler evidence.
