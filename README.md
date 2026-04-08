# GPU Offline Audit

Offline compilation and static audit scaffolding for CUDA, ROCm/HIP, and Intel oneAPI/SYCL GPU targets.

The project is designed to run even when the host does not have high-end GPUs installed. It probes compiler and disassembler toolchains, performs smoke compilation across target catalogs, extracts device artifacts, and emits static audit reports for code generation quality.

## Quick Start

```bash
source env/gpu-audit-env.sh

python3 tools/gpu_audit.py probe --target-set representative --smoke --run-id quick
python3 tools/gpu_audit.py audit-run build/gpu-audit/quick --timeout 90
python3 tools/gpu_audit.py hardware-probe --run-id hardware-local
```

## Current Scope

- CUDA `sm_80+` offline smoke compile and SASS/resource extraction.
- AMD ROCm GFX catalog smoke compile and HSACO/metadata/ISA extraction.
- Intel SYCL AOT catalog smoke compile, SPIR-V validation, LLVM reverse translation, and `ocloc` native binary inspection where available.
- Config-driven resource and compute-quality estimates through `gpu-audit.yaml`.
- Hardware/device query seed generation through `hardware-probe`.

Static resource estimates are heuristic. They help find code generation regressions and suspicious resource pressure, but they do not replace real hardware execution, profiler counters, or sanitizers.

## Main Commands

```bash
python3 tools/gpu_audit.py probe --target-set full --smoke --run-id full-smoke
python3 tools/gpu_audit.py audit-run build/gpu-audit/full-smoke --timeout 120
python3 tools/gpu_audit.py hardware-probe --run-id hardware-local
```

Reports are written under:

```text
build/gpu-audit/<run-id>/reports/
```

The detailed specification lives in `SPEC/`.
