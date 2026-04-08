# 002 - 编译流水线

## 总体流程

每次构建分为七个阶段:

1. `probe`: 查找工具、记录版本、验证目标架构是否被当前工具链接受。
2. `hardware-probe`: 可选，查询当前可见 GPU/driver/runtime 和离线 compiler device-id catalog，生成硬件 profile seed。
3. `normalize`: 展开统一目标别名、编译 flags、include path、宏定义、源码列表。
4. `compile`: 为每个后端生成 device artifact 和 host artifact。
5. `extract`: 从 fat binary、object、code object、SPIR-V bundle 中提取可审计文件。
6. `audit`: 跑静态规则、反汇编规则、资源预算、格式验证、资源饱和度估算和 compute/memory mix 摘要。
7. `report`: 生成 JSON/SARIF/Markdown 报告，并保留原始日志。

所有阶段都必须是可缓存的。缓存 key 至少包含:

- source content hash
- config hash
- tool path + tool version
- backend + arch
- full command line
- selected environment variables

## Artifact layout

建议目录:

```text
build/
  gpu-audit/
    <run-id>/
      manifest.json
      probe/
        tools.json
        env.json
      hardware/
        nvidia-smi.query.csv
        nvidia-smi.query.xml
        rocminfo.txt
        rocm_agent_enumerator.txt
        sycl-ls.verbose.txt
        ocloc-ids/
      nvidia-sm_90/
        compile/
        extract/
        disasm/
        audit/
      amd-gfx950/
        compile/
        extract/
        disasm/
        audit/
      intel-bmg_g21/
        compile/
        extract/
        disasm/
        audit/
      reports/
        report.json
        hardware.json
        hardware.md
        hardware-profiles.yaml
        report.sarif
        report.md
```

## CUDA 编译阶段

最小产物:

- `.ptx`
- `.cubin`
- `.fatbin` 或包含 device image 的 executable/object
- `ptxas.verbose.txt`
- `cuobjdump.elf.txt`
- `cuobjdump.resources.txt`
- `cuobjdump.symbols.txt`
- `cuobjdump.sass.txt`
- `nvdisasm.sass.txt`
- `nvdisasm.json.txt`
- `nvdisasm.lifetimes.txt`
- `nvdisasm.cfg.txt`

示例命令模板:

```bash
nvcc -std=c++20 -O3 \
  -gencode arch=compute_90,code=sm_90 \
  --ptx --keep --keep-dir <artifact-dir>/keep \
  -Xptxas=-v,-warn-spills,-warn-lmem-usage \
  -o <artifact-dir>/kernel.ptx \
  <src>

nvcc -std=c++20 -O3 \
  -gencode arch=compute_90,code=sm_90 \
  --cubin \
  -Xptxas=-v,-warn-spills,-warn-lmem-usage \
  -o <artifact-dir>/kernel.sm_90.cubin \
  <src>

cuobjdump --dump-elf <binary> > cuobjdump.elf.txt
cuobjdump --dump-resource-usage <binary> > cuobjdump.resources.txt
cuobjdump --dump-elf-symbols <binary> > cuobjdump.symbols.txt
cuobjdump --dump-sass <binary> > cuobjdump.sass.txt
nvdisasm <artifact-dir>/kernel.sm_90.cubin > nvdisasm.sass.txt
nvdisasm --emit-json <artifact-dir>/kernel.sm_90.cubin > nvdisasm.json.txt
nvdisasm --print-life-ranges --life-range-mode count <artifact-dir>/kernel.sm_90.cubin > nvdisasm.lifetimes.txt
nvdisasm --output-control-flow-graph-with-basic-blocks <artifact-dir>/kernel.sm_90.cubin > nvdisasm.cfg.dot
```

版本注意:

- 当前本机系统级 CUDA 13.2 已支持 `sm_100*`、`sm_110*`、`sm_120*`、`sm_121*` 离线编译。
- 旧版 CUDA 或发行版默认命令可能不支持 `sm_100+`；报告必须记录实际 `nvcc` 路径和版本。

## ROCm/HIP 编译阶段

最小产物:

- LLVM IR 或 bitcode
- AMDGPU code object
- clang/hipcc verbose log
- code object metadata
- ELF section/symbol metadata
- AMDGPU ISA disassembly

示例命令模板:

```bash
hipcc -O3 --offload-arch=gfx950 \
  -save-temps=obj \
  -Werror \
  -o <artifact-dir>/kernel.gfx950.o \
  <src>

clang++ -x hip -O3 --offload-arch=gfx950 \
  -S -emit-llvm \
  -o <artifact-dir>/kernel.gfx950.ll \
  <src>

llvm-objdump --disassemble --mcpu=gfx950 <artifact> > amdgpu.isa.txt
llvm-readobj --file-headers --notes --symbols --sections <artifact> > amdgpu.metadata.txt
llvm-readelf --file-header --sections --symbols --notes <artifact> > amdgpu.readelf.txt
llvm-nm --print-size --size-sort <artifact> > amdgpu.nm.txt
```

- `gfx950`、`gfx1200`、`gfx1201` 需要 ROCm 7.2.1 级别的 LLVM 支持。当前本机通过系统级 `/opt/rocm-7.2.1` 的 `hipcc` 和 `amdclang++` 支持这些目标。
- `xnack`/`sramecc` target id 是目标的一部分，例如 `gfx908:xnack+:sramecc-`，不能在报告中丢失。

## Intel SYCL 编译阶段

最小产物:

- LLVM IR/bitcode
- SPIR-V
- offload bundle
- AOT device binary 或 `ocloc` 输出
- SPIR-V validator 输出
- 可用时的 Intel GPU ISA disassembly

示例命令模板:

```bash
icpx -fsycl -O3 \
  -fsycl-targets=spir64_gen \
  -Xsycl-target-backend=spir64_gen "-device intel_gpu_bmg_g21" \
  -save-offload-code=<artifact-dir>/offload \
  -o <artifact-dir>/app \
  <src>

icpx -fsycl -fsycl-device-only -O3 \
  -fsycl-targets=spir64_gen \
  -Xsycl-target-backend=spir64_gen "-device intel_gpu_bmg_g21" \
  -Xspirv-translator=spir64_gen -spirv-ext=-SPV_INTEL_memory_access_aliasing \
  -fsycl-device-obj=spirv \
  -o <artifact-dir>/kernel.spv \
  <src>

spirv-val --target-env spv1.4 <artifact-dir>/kernel.spv > spirv-val.txt
spirv-dis <artifact-dir>/kernel.spv > spirv-dis.txt
spirv-opt --target-env=spv1.4 --validate-after-all <artifact-dir>/kernel.spv -o spirv-opt.normalized.spv
spirv-cfg -o spirv-cfg.dot <artifact-dir>/kernel.spv
llvm-spirv --spirv-print-report <artifact-dir>/kernel.spv -o llvm-spirv.report.out > llvm-spirv.report.txt
llvm-spirv -r <artifact-dir>/kernel.spv -o llvm-spirv.reverse.bc
llvm-dis llvm-spirv.reverse.bc -o llvm-spirv.reverse.ll
```

版本注意:

- 当前本机通过系统级 Intel oneAPI 2025.3.3 支持 `icpx`/`dpcpp`，并保留 `missing_tool` 降级逻辑用于精简环境或 CI。
- Intel LLVM users manual 支持简化目标名，例如 `intel_gpu_bmg_g21`、`intel_gpu_ptl_h`。实际可用性仍以当前安装的 compiler `probe` 为准。
- 当前本机 `ocloc` 可以离线生成/反汇编一批旧到 MTL/PVC/DG2 的 Intel native device binary，但它的 catalog 尚不覆盖 BMG/PTL/NVL 新目标名；这些目标以 SPIR-V/LLVM artifact 审计为主，直到补齐更新的 Intel native binary 工具。

## 统一编译配置

配置示例:

```yaml
project:
  name: gpu-audit-sample
  language: cxx
  standard: c++20

sources:
  - path: kernels/vector_add.cu
    entrypoints: [vector_add]

target_sets:
  default: full # cuda sm_80+ + AMD GFX catalog + Intel GPU catalog

matrix:
  - target: nvidia-hopper
    mode: release
  - target: amd-cdna4
    mode: release
  - target: intel-battlemage
    mode: release

budgets:
  max_registers_per_thread: 128
  max_spill_bytes_per_thread: 0
  max_stack_frame_bytes: 1024
  max_static_shared_bytes: 49152

audit:
  assumed_block_threads: 256
  min_estimated_occupancy: 0.5
  high_resource_pressure_ratio: 0.8

hardware_profiles:
  cuda:
    default:
      warp_size: 32
      max_threads_per_sm: 2048
      max_blocks_per_sm: 32
      max_warps_per_sm: 64
      registers_per_sm: 65536
      shared_memory_per_sm: 102400
  rocm:
    default:
      max_waves_per_cu: 40
      lds_bytes_per_cu: 65536
      max_vgpr_per_thread: 256
      max_sgpr_per_wave: 128
  intel_sycl:
    default:
      max_grf_per_thread: 256
      max_threads_per_eu: 8
```

实现工具可以提供较小的 `representative` target set 方便本机快速 smoke test，但默认验证环境应以 `full` catalog 为准。

当前 `audit-run` 默认读取工作区根目录 `gpu-audit.yaml`。其中的硬件 profile 是静态估算输入，用于生成 `*.resource.*estimated*` 和 `*.compute.*mix*` findings；真实目标设备是否吃满 SM/CU/EU、内存控制器、cache、PCIe/NVLink/XGMI/NoC 仍需要 profiler 和硬件 runner。

当前 `hardware-probe` 命令:

```bash
python3 tools/gpu_audit.py hardware-probe --run-id hardware-local
```

它查询 `nvidia-smi`、`rocminfo`、`rocm_agent_enumerator`、`sycl-ls`、可选 `zeinfo`/`clinfo`、以及 `ocloc ids`。输出的 `reports/hardware-profiles.yaml` 是可合并进 `gpu-audit.yaml` 的 seed，但不能自动替代人工确认的 SKU 资源配置。

## 失败策略

- `missing_tool`: 工具缺失，结果为 `skipped`。
- `unsupported_arch`: 当前工具链不支持目标架构，结果为 `skipped` 或 `warn`，取决于目标是否 required。
- `compile_error`: 编译失败，结果为 `fail`。
- `extract_error`: 编译成功但产物不可提取，结果为 `fail`。
- `audit_violation`: 审计规则触发，按 severity 决定结果。
