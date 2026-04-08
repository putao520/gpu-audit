# 001 - 工具链矩阵

日期: 2026-04-08

## 官方基线

| 后端 | 当前规格基线 | 说明 |
| --- | --- | --- |
| NVIDIA CUDA | CUDA Toolkit 13.2，关键编译/反汇编组件版本 `13.2.51` | CUDA 13.2 release notes 列出 NVCC、cuobjdump、nvdisasm、nvvm、nvptxcompiler 等组件版本。 |
| AMD ROCm | ROCm 7.2.1 | ROCm release history 在 2026-03-25 列出 7.2.1。构建系统后续如接入 preview/nightly 工具链，必须与 production 基线分开记录。 |
| Intel oneAPI | Intel oneAPI DPC++/C++ Compiler 2025 latest，release notes 已更新到 2025.3.3 patch；规格默认按 `2025.3.x` 系列建模 | Intel release notes 在 2026-03-26 更新，列出 2025.3.3、2025.3.2、2025.3.1 patch 和 2025.3 compiler release。 |

## 本机探测结果

本机系统级安装和工作区探测结果:

| 工具 | 状态 | 本机版本 |
| --- | --- | --- |
| `nvcc` | present | system `/usr/local/cuda-13.2/bin/nvcc`, CUDA 13.2.51 |
| `nvidia-smi` | present | system `/usr/bin/nvidia-smi`, driver query used by `hardware-probe`; current visible GPU is GTX 1060 `sm_61` |
| `ptxas` | present | system `/usr/local/cuda-13.2/bin/ptxas`, CUDA 13.2.51 |
| `cuobjdump` | present | system `/usr/local/cuda-13.2/bin/cuobjdump`, CUDA 13.2.51 |
| `nvdisasm` | present | system `/usr/local/cuda-13.2/bin/nvdisasm`, CUDA 13.2.51 |
| `compute-sanitizer` | present | system `/usr/local/cuda-13.2/bin/compute-sanitizer`, Compute Sanitizer 2026.1.0.0 |
| `tileiras` | present | system `/usr/local/cuda-13.2/bin/tileiras`, CUDA 13.2 Tile IR optimizing assembler |
| `hipcc` | present | system `/opt/rocm-7.2.1/bin/hipcc`, HIP 7.2.53211 |
| `rocminfo` | present | system `/opt/rocm-7.2.1/bin/rocminfo`; current host reports ROCk module not loaded |
| `rocm_agent_enumerator` | present | system `/opt/rocm-7.2.1/bin/rocm_agent_enumerator`; current host enumerates no GFX agent |
| `amdclang++` | present | system `/opt/rocm-7.2.1/lib/llvm/bin/amdclang++`, AMD clang 22.0.0git, ROCm 7.2.1 |
| `clang++` | present | source env path uses ROCm `/opt/rocm-7.2.1/lib/llvm/bin/clang++`; Ubuntu clang remains available outside the env |
| `llvm-objdump` | present | AMD LLVM 22.0.0git, ROCm 7.2.1 |
| `llvm-readobj` | present | AMD LLVM 22.0.0git, ROCm 7.2.1 |
| `llvm-nm` | present | resolved through available LLVM toolchain; used for ROCm resource ABS symbol extraction |
| `roc-objdump` | present | `~/.local/bin` shim to `llvm-objdump`; not a distinct native ROCm `roc-objdump` binary |
| `offload-arch`/`amdgpu-offload-arch` | present | system ROCm 7.2.1 `offload-arch`; `amdgpu-offload-arch` is a user-local compatibility shim |
| `llvm-readelf` | present | ROCm 7.2.1 LLVM shim to `llvm-readobj` |
| `icpx` | present | system `/opt/intel/oneapi/compiler/2025.3/bin/icpx`, Intel oneAPI DPC++/C++ Compiler 2025.3.3 |
| `dpcpp` | present | system `/opt/intel/oneapi/compiler/2025.3/bin/dpcpp`, Intel oneAPI DPC++/C++ Compiler 2025.3.3; deprecated wrapper, prefer `icpx -fsycl` |
| `sycl-ls` | present | system `/opt/intel/oneapi/compiler/2025.3/bin/sycl-ls`; current host exposes Intel OpenCL CPU only, no Intel GPU |
| `ocloc` | present | system `/opt/intel/oneapi/vtune/2025.8/bin64/gma/GTPin/Profilers/ocloc/Bin/intel64/ocloc`; use `ocloc --help` for probe |
| `zeinfo`/`clinfo` | missing | optional hardware/runtime query tools; `hardware-probe` marks them `missing_tool` |
| `spirv-val` | present | user-local SPIRV-Tools v2026.2-dev |
| `spirv-dis` | present | user-local SPIRV-Tools v2026.2-dev |
| `spirv-opt` | present | user-local SPIRV-Tools v2026.2-dev |
| `spirv-cfg` | present | user-local SPIRV-Tools v2026.2-dev |
| `llvm-spirv` | present | system Intel oneAPI compiler path, LLVM 21.1.1 |
| `llvm-dis` | present | resolved through available LLVM toolchain; used to inspect LLVM IR reverse-translated from SPIR-V |

结论: 本机已通过系统级安装覆盖 CUDA 13.2、ROCm 7.2.1/HIP 7.2.53211、Intel oneAPI 2025.3.3 的离线编译/反汇编工具。早期 user-local wrappers 仍保留为 fallback；权威验证前应 source `env/gpu-audit-env.sh`，确保 `/usr/local/cuda-13.2`、`/opt/rocm-7.2.1`、`/opt/intel/oneapi` 优先于用户 PATH 中的旧 wrapper 或发行版默认命令。

## NVIDIA CUDA 后端

默认前端:

- Native CUDA C++: `.cu` 通过 `nvcc` 编译。
- SYCL-to-CUDA: 使用 Intel/LLVM SYCL CUDA 插件时，目标为 `nvptx64-nvidia-cuda` 或简化目标名。

关键工具:

- `nvcc`: 生成 host object、PTX、cubin、fatbin。
- `ptxas`: 由 `nvcc` 调用或手动调用，用于资源用量和 ptx 到 cubin。
- `cuobjdump`: 提取 fatbin、ELF 段、SASS、PTX。
- `nvdisasm`: 对 cubin 做 SASS 反汇编。
- `nvprune`, `nvlink`, `nvJitLink`: 后续做 fatbin 裁剪和链接审计。

本项目默认验证 catalog 覆盖 CUDA `sm_80` 以来所有规格内 SM 变体:

- Ampere/Ada/Hopper: `sm_80`, `sm_86`, `sm_87`, `sm_88`, `sm_89`, `sm_90`, `sm_90a`
- Blackwell: `sm_100`, `sm_100f`, `sm_100a`, `sm_103`, `sm_103f`, `sm_103a`, `sm_110`, `sm_110f`, `sm_110a`, `sm_120`, `sm_120f`, `sm_120a`, `sm_121`, `sm_121f`, `sm_121a`

旧架构例如 `sm_75` 可以作为项目覆盖目标加入，但不是本环境默认验证 catalog 的核心范围。

审计重点:

- `ptxas -v` 的 registers、spill stores/loads、local memory、stack frame、shared memory。
- 结合 `gpu-audit.yaml` 中的 SM profile 和 block size 假设，估算 occupancy、limiting resource 和 compute/memory instruction mix。
- `--resource-usage`、`--warn-spills`、`--warn-lmem-usage`、`--sp-bounds-check`、`--device-stack-protector`、`--g-tensor-memory-access-check`。
- fatbin 是否包含预期 `sm_*` 和 `compute_*` image，是否错误依赖 JIT fallback。
- SASS 中 load/store、barrier、atomics、async copy、WGMMA/MMA、predicate、cache policy、address space 指令模式。

## AMD ROCm/HIP 后端

默认前端:

- HIP C++: `.hip`/`.cpp` 通过 `hipcc` 或 `amdclang++`。
- OpenMP offload: `clang -fopenmp --offload-arch=<gfx*>`。
- SYCL-to-HIP: 使用 Intel/LLVM SYCL HIP 插件时，目标为 `amdgcn-amd-amdhsa` 或简化目标名。

关键工具:

- `hipcc`, `amdclang++`, `clang++`: 编译和 offload。
- `offload-arch`/`amdgpu-offload-arch`: 查询设备和 target id，可用于 runtime image capability 说明。
- `llvm-objdump`, `roc-objdump`, `llvm-readelf`, `llvm-readobj`, `llvm-nm`: 提取 code object、metadata、ELF section/symbol、AMDGPU ISA。

本项目默认验证 catalog 覆盖 AMD GFX target:

- Legacy/GCN: `gfx700`, `gfx701`, `gfx702`, `gfx703`, `gfx704`, `gfx705`, `gfx801`, `gfx802`, `gfx803`, `gfx805`, `gfx810`
- Vega/CDNA family: `gfx900`, `gfx902`, `gfx904`, `gfx906`, `gfx908`, `gfx909`, `gfx90a`, `gfx90c`, `gfx940`, `gfx941`, `gfx942`, `gfx950`
- RDNA family: `gfx1010`, `gfx1011`, `gfx1012`, `gfx1013`, `gfx1030`, `gfx1031`, `gfx1032`, `gfx1033`, `gfx1034`, `gfx1035`, `gfx1036`, `gfx1100`, `gfx1101`, `gfx1102`, `gfx1103`, `gfx1150`, `gfx1151`, `gfx1200`, `gfx1201`

ROCm 7.2 当前官方支持重点仍包括 `gfx950`、`gfx942`、`gfx90a`、`gfx908`、`gfx1200`、`gfx1201`、`gfx1100`、`gfx1101`、`gfx1030` 等；旧 GFX target 在本系统中应被探测并明确标为 supported、unsupported 或 deprecated。

当前系统 full smoke 结果中 `gfx940` 和 `gfx941` 被 ROCm 7.2.1 编译器明确报 `unsupported HIP gpu architecture`；它们保留在 catalog 中用于审计和兼容性记录，不作为 latest-feature 必须通过项。`gfx942`、`gfx950`、`gfx1200`、`gfx1201` 已通过无 GPU device-only smoke compile。

审计重点:

- VGPR/SGPR/AGPR 使用量、spill、scratch、LDS、wavefront size、occupancy metadata。
- 结合 `gpu-audit.yaml` 中的 CU profile 和 workgroup size 假设，估算 wave occupancy、VGPR/SGPR/LDS pressure 和 compute/memory instruction mix。
- `xnack`、`sramecc` target id 是否匹配目标矩阵。
- `flat`/`global`/`local`/`ds` 地址空间混用，64-bit pointer 截断，offset 越界或未对齐访问。
- `s_waitcnt`、barrier、DS/LDS 指令、global atomic、buffer/image 指令的顺序和语义。

## Intel oneAPI/SYCL 后端

默认前端:

- SYCL: `icpx -fsycl` 或兼容的 `clang++ -fsycl`。
- OpenMP offload: Intel oneAPI compiler 的 OpenMP GPU offload。
- Level Zero/OpenCL offline: 后续可接 `ocloc` 与 SPIR-V 工具。

关键工具:

- `icpx`/`dpcpp`: SYCL/OpenMP 编译。
- `clang-offload-bundler`, `sycl-post-link`, `llvm-spirv`: 产物拆包、post-link、SPIR-V 处理。
- `ocloc`: Intel GPU offline compile 和反汇编候选；本机 VTune bundle 需要 colocated libraries 和 IGA library，当前 catalog 不覆盖 BMG/PTL/NVL 新名字。
- `spirv-dis`, `spirv-val`, `spirv-opt`, `spirv-cfg`: SPIR-V 层验证、标准化和 CFG 提取。
- `llvm-dis`: 查看 `llvm-spirv -r` 反翻译出的 LLVM IR。

本项目默认验证 catalog 覆盖 Intel LLVM users manual 记录的 Intel AOT target:

- Generic: `spir64`, `spir64_gen`, `spir64_x86_64`
- 新/近代 Intel GPU: `intel_gpu_cri`, `intel_gpu_35_11_0`, `intel_gpu_nvl_p`, `intel_gpu_35_10_0`, `intel_gpu_nvl_u`, `intel_gpu_nvl_h`, `intel_gpu_30_5_0`, `intel_gpu_nvl_s`, `intel_gpu_nvl_hx`, `intel_gpu_nvl_ul`, `intel_gpu_30_4_0`, `intel_gpu_wcl`, `intel_gpu_30_3_0`, `intel_gpu_ptl_u`, `intel_gpu_30_1_1`, `intel_gpu_ptl_h`, `intel_gpu_30_0_4`, `intel_gpu_lnl_m`, `intel_gpu_20_4_4`, `intel_gpu_bmg_g31`, `intel_gpu_20_2_0`, `intel_gpu_bmg_g21`, `intel_gpu_20_1_4`
- 数据中心/独显: `intel_gpu_pvc`, `intel_gpu_pvc_vg`, `intel_gpu_acm_g10`, `intel_gpu_acm_g11`, `intel_gpu_acm_g12`, `intel_gpu_dg2_g10`, `intel_gpu_dg2_g11`, `intel_gpu_dg2_g12`, plus numeric aliases `intel_gpu_12_60_7`, `intel_gpu_12_61_7`, `intel_gpu_12_55_8`, `intel_gpu_12_56_5`, `intel_gpu_12_57_0`
- 现有集显/legacy: `intel_gpu_dg1`, `intel_gpu_12_10_0`, `intel_gpu_adl_n`, `intel_gpu_adl_p`, `intel_gpu_rpl_s`, `intel_gpu_adl_s`, `intel_gpu_rkl`, `intel_gpu_tgllp`, `intel_gpu_tgl`, `intel_gpu_12_0_0`, `intel_gpu_jsl`, `intel_gpu_ehl`, `intel_gpu_icllp`, `intel_gpu_icl`, `intel_gpu_11_0_0`, `intel_gpu_cml`, `intel_gpu_9_7_0`, `intel_gpu_aml`, `intel_gpu_9_6_0`, `intel_gpu_whl`, `intel_gpu_9_5_0`, `intel_gpu_glk`, `intel_gpu_9_4_0`, `intel_gpu_bxt`, `intel_gpu_apl`, `intel_gpu_9_3_0`, `intel_gpu_cfl`, `intel_gpu_9_2_9`, `intel_gpu_kbl`, `intel_gpu_9_1_9`, `intel_gpu_skl`, `intel_gpu_9_0_9`, `intel_gpu_bdw`, `intel_gpu_8_0_0`

审计重点:

- SPIR-V validator 结果、device image 是否成功拆包、AOT/JIT 目标是否混用。
- USM/accessor、stateful/stateless memory、address space cast、barrier/fence scope、sub-group 操作。
- Intel GPU backend 的 GRF/register pressure、spill、SLM 使用、send/message 指令模式。
- 可用 `ocloc` `.ze_info` 时结合 `gpu-audit.yaml` 中的 EU/GRF profile 估算 GRF pressure、EU thread ratio 和 native asm compute/send mix；不可用时回退到 SPIR-V/LLVM IR proxy 并标记 native metadata missing。

## 统一目标别名

构建配置不直接硬编码工具链 flag，而使用统一别名:

```yaml
targets:
  nvidia-hopper:
    backend: cuda
    arch: sm_90
  nvidia-blackwell:
    backend: cuda
    arch: sm_100
  amd-cdna4:
    backend: rocm
    arch: gfx950
  amd-rdna4:
    backend: rocm
    arch: gfx1200
  intel-battlemage:
    backend: intel_sycl
    arch: intel_gpu_bmg_g21
  intel-pantherlake:
    backend: intel_sycl
    arch: intel_gpu_ptl_h
```

别名文件必须允许项目覆盖，因为厂商目标名会随工具链升级变化。
