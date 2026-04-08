# 005 - 路线图

## Milestone 0: SPEC

交付:

- `SPEC/README.md`
- `SPEC/001-toolchain-matrix.md`
- `SPEC/002-build-pipeline.md`
- `SPEC/003-static-audit.md`
- `SPEC/004-artifacts-and-report-schema.md`
- `SPEC/005-roadmap.md`

完成标准:

- 明确支持 CUDA、ROCm/HIP、Intel oneAPI/SYCL。
- 明确无 GPU 环境下能做什么，不能做什么。
- 明确静态审计规则和报告 schema。

## Milestone 1: Probe CLI

目标:

- 实现 `gpu-audit probe`。
- 探测 `nvcc`、`cuobjdump`、`nvdisasm`、`hipcc`、`clang++`、`amdclang++`、`llvm-objdump`、`llvm-readobj`、`llvm-readelf`、`llvm-nm`、`icpx`、`dpcpp`、`ocloc`、`spirv-val`、`spirv-dis`、`spirv-opt`、`spirv-cfg`、`llvm-spirv`、`llvm-dis`。
- 对 CUDA `sm_*`、ROCm `gfx*`、Intel `intel_gpu_*` 做最小 compile/probe。

输出:

- `probe/tools.json`
- `probe/targets.json`
- `reports/probe.md`

状态: 已实现 `tools/gpu_audit.py probe`，默认覆盖 full catalog，并支持 representative 快速集。

## Milestone 1.5: Hardware Probe CLI

目标:

- 查询当前机器可见 GPU/driver/runtime，生成 hardware profile seed。
- 支持 `nvidia-smi`、`rocminfo`、`rocm_agent_enumerator`、`sycl-ls`、可选 `zeinfo`/`clinfo`。
- 查询 Intel `ocloc ids`，记录当前离线 Intel compiler 支持的 device acronym/version mapping。

输出:

- `reports/hardware.json`
- `reports/hardware.md`
- `reports/hardware-profiles.yaml`

状态: 已实现 `tools/gpu_audit.py hardware-probe`。当前本机结果发现 1 块 NVIDIA GTX 1060 `sm_61`，AMD ROCk module 未加载，Intel SYCL 未发现 GPU；`ocloc ids` 可查询当前离线 compiler 支持的若干 Intel device acronym。该命令生成的是配置 seed，不自动声明硬件性能已吃满。

## Milestone 2: CUDA backend

目标:

- 编译 `.cu` 到 PTX/cubin/fatbin。
- 提取 `ptxas -v`、`cuobjdump`、`nvdisasm`。
- 实现 CUDA 最小审计规则: registers、spills、local memory、stack、shared memory、required arch。

本机当前通过系统级 CUDA 13.2 做验证；旧版 CUDA 只作为外部 regression test case，不再作为本机默认路径。

状态: 第一版 `audit-run` 已实现 `ptxas` resources、`cuobjdump --dump-elf`/`--dump-elf-symbols`/`--dump-resource-usage`/`--dump-sass`、`nvdisasm` text/JSON/encoded SASS/lifetime/CFG 存档和 SASS 指令类别摘要；尚未实现 fatbin required-image 完整性规则和 SARIF。

增量状态: 已接入 `gpu-audit.yaml` 驱动的 CUDA occupancy 静态估算和 SASS compute/memory instruction mix summary。该估算使用配置中的 block size 与 SM profile，是 heuristic 审计信号，不替代 Nsight Compute。

## Milestone 3: ROCm backend

目标:

- 编译 HIP/OpenMP offload 到 AMDGPU code object。
- 提取 LLVM IR、metadata、AMDGPU ISA。
- 实现 ROCm 最小审计规则: VGPR/SGPR/AGPR、scratch、LDS、target id。

本机当前通过系统级 ROCm 7.2.1 `hipcc` 和 `amdclang++` 做无 GPU 的 device-only smoke compile；旧 HIP 只作为外部 legacy regression path。

状态: 第一版 `audit-run` 已实现 ROCm offload bundle 解包、HSACO 存档、`llvm-readobj` metadata 提取、`llvm-readelf`/`llvm-nm`/`llvm-objdump` ELF 与 symbol 指标、`llvm-objdump` ISA 提取、VGPR/SGPR/AGPR/LDS/spill metadata 预算检查；尚未实现 target-id feature 细分规则和源码级 address-space 分析。

增量状态: 已接入 `gpu-audit.yaml` 驱动的 ROCm wave occupancy、VGPR/SGPR/LDS pressure 静态估算和 AMDGPU ISA compute/memory/tensor mix summary。该估算使用配置中的 workgroup size 与 CU profile，是 heuristic 审计信号，不替代 rocprofiler。

## Milestone 4: Intel SYCL backend

目标:

- 支持 `icpx -fsycl` 或兼容 `clang++ -fsycl`。
- 提取 SPIR-V/offload bundle。
- 接 `spirv-val`、`spirv-dis`、`spirv-opt`、`spirv-cfg`、`llvm-spirv`。
- 可用时接 `ocloc` 做 Intel GPU AOT 和 ISA/metadata 提取。

当前本机已有系统级 Intel oneAPI 2025.3.3 `icpx`/`dpcpp`、`ocloc`，以及 user-local SPIR-V tools；实现仍要保留 missing/skipped 逻辑，便于在精简环境或 CI 容器里运行。

状态: 第一版 `audit-run` 已实现 `spirv-val`、`spirv-dis`、`spirv-opt --validate-after-all`、`spirv-cfg`、`llvm-spirv` module report、SPIR-V to LLVM IR 反翻译和 LLVM IR 指标。`ocloc` compile/validate/disasm 已接入可映射目标，能提取 `.ze_info`、GRF/SIMD/EU thread count 和 KernelHeap asm send/message 指标；当前本机 `ocloc` catalog 仍不覆盖 BMG/PTL/NVL 新名字。已定位 Intel optimized SPIR-V 的 SPIRV-Tools validator 噪声来自 `SPV_INTEL_memory_access_aliasing`/`NoAliasINTELMask` metadata；新的 smoke compile 默认使用 `-Xspirv-translator=<target> -spirv-ext=-SPV_INTEL_memory_access_aliasing` 生成 validator-clean SPIR-V，外部 artifact 若仍触发该兼容性问题则标为 warn。

增量状态: 已接入 `gpu-audit.yaml` 驱动的 Intel GRF pressure 和 EU thread ratio 静态估算；可映射 `ocloc` 目标使用 `.ze_info` 和 native asm，BMG/PTL/NVL 等当前无 native mapping 的目标显式输出 `intel.resource.native_metadata.missing` 并回退到 LLVM IR compute/memory proxy。

## Milestone 5: 静态规则扩展

目标:

- Source/AST 层规则: index overflow、unguarded grid-stride loop、unsafe cast、barrier divergence pattern。
- IR 层规则: address space cast、SPIR-V memory model、LLVM addrspace、atomic scope。
- ISA 层规则: memory instruction stride/predicate、barrier/wait、async copy、tensor op、bank conflict heuristic。
- 资源/能力审计: 将当前 `gpu-audit.yaml` profile 从通用默认值升级为每个真实目标硬件的精确 SM/CU/EU profile，并校准 occupancy/pressure 阈值。
- 基线对比: 同一 kernel 的 resource regression 和 compute/memory mix regression。

## 开源工具候选

候选工具只作为辅助，必须先评估维护状态、许可证、目标语言和现代架构支持。

| 工具 | 用途 | 初步判断 |
| --- | --- | --- |
| GPUVerify | CUDA/OpenCL kernel race/divergence 静态验证 | GitHub README 明确是 GPU kernel 静态分析器，但 latest release 停在 2018，适合研究和 legacy kernel 对照，不应作为现代 CUDA/HIP 唯一验证器。 |
| SPIRV-Tools | SPIR-V assembler/disassembler/validator/optimizer | Khronos 官方项目，适合作为 Intel/SYCL/SPIR-V 层基础 validator。 |
| LLVM/Clang tooling | AST matcher、LLVM pass、objdump/readobj | 作为自研分析器主基础。 |
| Accel-Sim | NVIDIA GPU SASS/PTX simulation | 需要真实或预采集 trace；适合后续性能/架构模拟，不属于第一版静态审计核心。 |
| GPGPU-Sim | CUDA/OpenCL 详细模拟 | 研究级模拟器，适合后续实验，不替代真实硬件 correctness。 |

## 需要后续硬件验证的问题

以下问题可以静态标记风险，但不能只靠本系统第一版定论:

- PCIe/NVLink/XGMI/Infinity Fabric 总线或互连竞争。
- L2/cache/memory controller 饱和。
- 多 stream、多 queue、多 process 的调度交互。
- Managed memory/USM 页面迁移和 page fault 行为。
- 实际 occupancy、latency hiding、wave/warp 调度瓶颈。
- 数据相关的越界访问、race、atomic 热点。
- 驱动和 runtime 版本相关行为。

后续应接入:

- NVIDIA: Compute Sanitizer、Nsight Compute、Nsight Systems、有卡 runner。
- AMD: ROCm profiler、rocgdb、rocsmi、rocprofiler/rocprof、有卡 runner。
- Intel: Level Zero tools、VTune、ocloc、oneAPI runtime diagnostics、有卡 runner。
