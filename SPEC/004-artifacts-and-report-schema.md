# 004 - 产物与报告 Schema

## 配置文件

默认配置文件名: `gpu-audit.yaml`

```yaml
version: 1

project:
  name: example
  root: .

toolchains:
  cuda:
    required: false
    min_version: "13.2"
  rocm:
    required: false
    min_version: "7.2"
  intel_sycl:
    required: false
    min_version: "2025.3"

target_sets:
  default: full
  available:
    - full
    - cuda-sm80-plus
    - rocm-gfx-all
    - intel-all
    - representative

targets:
  - name: nvidia-blackwell
    backend: cuda
    arch: sm_100
    required: false
  - name: amd-cdna4
    backend: rocm
    arch: gfx950
    required: false
  - name: intel-battlemage
    backend: intel_sycl
    arch: intel_gpu_bmg_g21
    required: false

sources:
  - path: kernels/example.cu
    language: cuda
    entrypoints:
      - example_kernel

budgets:
  default:
    max_registers_per_thread: 128
    max_spill_bytes_per_thread: 0
    max_stack_frame_bytes: 1024
    max_static_shared_bytes: 49152
  overrides:
    nvidia-blackwell:
      max_registers_per_thread: 160

audit:
  assumed_block_threads: 256
  min_estimated_occupancy: 0.5
  high_resource_pressure_ratio: 0.8

hardware_profiles:
  cuda:
    default:
      profile_source: config_generic_cuda_sm80_plus
      warp_size: 32
      max_threads_per_sm: 2048
      max_blocks_per_sm: 32
      max_warps_per_sm: 64
      registers_per_sm: 65536
      shared_memory_per_sm: 102400
  rocm:
    default:
      profile_source: config_generic_amdgpu
      max_waves_per_cu: 40
      lds_bytes_per_cu: 65536
      max_vgpr_per_thread: 256
      max_sgpr_per_wave: 128
  intel_sycl:
    default:
      profile_source: config_generic_intel_gpu
      max_grf_per_thread: 256
      max_threads_per_eu: 8

target_overrides:
  "cuda:sm_100":
    assumed_block_threads: 256
```

当前 `tools/gpu_audit.py audit-run` 会读取 `gpu-audit.yaml` 中的 `audit`、`hardware_profiles`、`target_overrides`。内置 parser 支持简单 mapping、数字、字符串和布尔值；复杂 list/schema 后续应升级为正式 YAML parser 或 JSON schema 校验。

## Manifest

`manifest.json` 描述一次 run。

```json
{
  "schema_version": 1,
  "run_id": "20260408T103000Z-abcdef",
  "created_at": "2026-04-08T10:30:00+08:00",
  "project_root": "/home/putao/play/gpu",
  "config_hash": "sha256:...",
  "source_hashes": [
    {
      "path": "kernels/example.cu",
      "sha256": "..."
    }
  ],
  "targets": [
    {
      "name": "nvidia-blackwell",
      "backend": "cuda",
      "arch": "sm_100"
    }
  ]
}
```

## Tool probe

`probe/tools.json`:

```json
{
  "cuda": {
    "status": "present",
    "tools": {
      "nvcc": {
        "path": "/usr/local/cuda-13.2/bin/nvcc",
        "version": "13.2.51",
        "raw_version": "Cuda compilation tools, release 13.2, V13.2.51"
      },
      "nvdisasm": {
        "path": "/usr/local/cuda-13.2/bin/nvdisasm",
        "version": "13.2.51"
      }
    }
  },
  "intel_sycl": {
    "status": "present",
    "present_tools": ["icpx", "dpcpp", "ocloc", "spirv-val", "spirv-dis", "spirv-opt", "spirv-cfg", "llvm-spirv", "llvm-dis"],
    "missing_tools": []
  }
}
```

## Audit report

`reports/audit.json` from the current `audit-run` helper, and the later full-pipeline `reports/report.json`, use this shape:

```json
{
  "schema_version": 1,
  "status": "fail",
  "summary": {
    "fail": 1,
    "warn": 2,
    "info": 4,
    "skipped": 3
  },
  "audit_config": {
    "metadata": {
      "path": "gpu-audit.yaml",
      "source": "simple_yaml",
      "loaded": true,
      "sha256": "sha256:..."
    },
    "audit": {
      "assumed_block_threads": 256,
      "min_estimated_occupancy": 0.5,
      "high_resource_pressure_ratio": 0.8
    },
    "hardware_profiles": {}
  },
  "findings": [
    {
      "rule_id": "cuda.resource.occupancy.estimated_summary",
      "severity": "info",
      "confidence": "heuristic",
      "backend": "cuda",
      "target": "nvidia-hopper",
      "arch": "sm_90",
      "source": "kernels/example.cu",
      "entrypoint": "example_kernel",
      "message": "Estimated CUDA occupancy is 1.0 using 256 assumed threads per block; limiting resources: threads, warps.",
      "evidence": {
        "registers_per_thread": 64,
        "assumed_block_threads": 256,
        "active_blocks_per_sm": 8,
        "estimated_occupancy": 1.0,
        "limiting_resources": ["threads", "warps"]
      },
      "suggested_next_step": "Tune block size, register pressure, shared memory use, or launch bounds for the target GPU profile."
    }
  ],
  "artifacts": [
    {
      "kind": "sass",
      "path": "nvidia-sm_90/disasm/nvdisasm.sass.txt",
      "sha256": "..."
    }
  ]
}
```

Current first-pass report paths:

```text
build/gpu-audit/<run-id>/
  hardware/
    nvidia-smi.query.csv
    nvidia-smi.query.xml
    rocminfo.txt
    rocm_agent_enumerator.txt
    sycl-ls.verbose.txt
    ocloc-ids/
  audit/
    cuda-sm_100/
      cuobjdump.elf.txt
      cuobjdump.resources.txt
      cuobjdump.sass.txt
      cuobjdump.symbols.txt
      nvdisasm.txt
      nvdisasm.json.txt
      nvdisasm.code.txt
      nvdisasm.lifetimes.txt
      nvdisasm.cfg.txt
    rocm-gfx950/
      device.hsaco
      llvm-readobj.txt
      llvm-readelf.txt
      llvm-nm.txt
      llvm-objdump.sections.txt
      llvm-objdump.isa.txt
    intel_sycl-intel_gpu_bmg_g21/
      spirv-val.stderr.txt
      spirv-dis.txt
      spirv-opt.stderr.txt
      spirv-cfg.dot
      llvm-spirv.report.txt
      llvm-spirv.text.txt
      llvm-spirv.reverse.bc
      llvm-spirv.reverse.ll
    intel_sycl-intel_gpu_dg2_g10/
      ocloc/
        probe.bin
        dump/
          .ze_info
          *.asm
  reports/
    hardware.json
    hardware.md
    hardware-profiles.yaml
    audit.json
    audit.md
```

## Hardware probe report

`hardware-probe` writes:

```json
{
  "schema_version": 1,
  "status": "ok",
  "queries": {
    "nvidia_smi_query": {
      "status": "ok",
      "artifact": "hardware/nvidia-smi.query.csv"
    },
    "rocminfo": {
      "status": "error",
      "artifact": "hardware/rocminfo.txt"
    }
  },
  "devices": {
    "cuda": [
      {
        "name": "NVIDIA GeForce GTX 1060 6GB",
        "compute_capability": "6.1",
        "arch": "sm_61",
        "memory_total_mib": 6144
      }
    ],
    "rocm": [],
    "intel_sycl": []
  },
  "suggested_config_fragment": {
    "hardware_profiles": {
      "cuda": {
        "sm_61": {
          "profile_source": "hardware-probe.nvidia-smi",
          "compute_capability": "6.1"
        }
      }
    }
  }
}
```

`reports/hardware-profiles.yaml` is a mergeable seed for `gpu-audit.yaml`. It may include local installed compiler device-id support from `ocloc ids`; those entries mean the offline compiler recognizes an acronym, not that the host has that Intel GPU installed.

## Severity

- `fail`: 构建或审计必须失败。例如 required target 编译失败、spill 不允许但出现、validator error。
- `warn`: 高风险但不能静态证明。例如 bank conflict risk、coalescing risk、bus contention risk。
- `info`: 记录型信息。例如寄存器数量、目标架构、工具版本。
- `skipped`: 因工具缺失、架构不支持或配置禁用而未运行。

## Rule ID 命名

格式:

```text
<backend|common>.<layer>.<category>.<name>
```

示例:

- `common.probe.tool.missing`
- `common.target.arch.unsupported`
- `cuda.ptxas.registers.over_budget`
- `cuda.resource.occupancy.estimated_summary`
- `cuda.resource.occupancy.estimated_low`
- `cuda.compute.instruction_mix.summary`
- `cuda.sass.async_copy.missing_wait`
- `rocm.metadata.vgpr.over_budget`
- `rocm.resource.pressure.estimated_summary`
- `rocm.resource.pressure.estimated_high`
- `rocm.compute.instruction_mix.summary`
- `rocm.isa.waitcnt.suspicious`
- `intel.spirv.validator.error`
- `intel.resource.pressure.estimated_summary`
- `intel.resource.native_metadata.missing`
- `intel.compute.instruction_mix.summary`
- `intel.compute.ir_mix.summary`
- `intel.spirv.memory_barrier.scope_suspicious`

## SARIF 映射

后续为代码平台接入 SARIF:

- `rule_id` -> SARIF `rule.id`
- `severity fail` -> SARIF `error`
- `severity warn` -> SARIF `warning`
- `severity info/skipped` -> SARIF `note`
- artifact evidence -> SARIF `partialFingerprints` + `properties`

如果某个 finding 只能定位到反汇编 artifact，SARIF location 指向 artifact 文件；如果可以映射 debug line，则指向源文件。
