# GPU 统一编译与静态审计系统规格

状态: Draft 0.1
日期: 2026-04-08
工作区: `/home/putao/play/gpu`

## 目标

本项目要搭建一套无须本机具备高端 GPU 也能工作的 GPU 统一计算编译与审计系统。这里把用户提到的 `rpcm` 统一理解为 AMD ROCm。

核心目标:

- 支持 NVIDIA CUDA、AMD ROCm/HIP、Intel oneAPI/SYCL/OpenMP GPU offload 的离线编译。
- 默认验证 catalog 覆盖 CUDA `sm_80` 以来所有规格内 SM 变体、AMD GFX catalog、Intel LLVM users manual 中的 Intel GPU AOT target。
- 为每个后端生成可审计中间产物: 预处理源码、LLVM IR、PTX、SASS、AMDGPU ISA、SPIR-V、Intel GPU device image 或可反汇编文本。
- 提供统一的构建描述、目标架构矩阵、工具链探测、版本记录和 artifact layout。
- 建立静态检查和反汇编审计规则，覆盖寄存器、栈/局部内存、地址空间、偏移、边界、同步、原子、内存访问模式、指令选择和目标架构兼容性。
- 基于配置化硬件 profile 估算目标资源压力、occupancy 和 compute/memory 指令混合度，作为代码生成质量审计信号。
- 允许接入开源工具作为辅助验证，但不把旧工具或研究模拟器当成唯一可信源。

非目标:

- 第一版不要求真实执行 kernel。
- 第一版不承诺静态分析能证明总线竞争、cache 争用、L2/NOC 饱和、PCIe/NVLink/XGMI 拓扑瓶颈等运行期问题；只能做风险识别，最终需要 profiler 或硬件 runner。
- 第一版不承诺静态估算能证明目标硬件已经吃满 SM/CU/EU、内存控制器或互连带宽；`gpu-audit.yaml` profile 只是审计假设，最终需要真实设备 counter 校准。
- 第一版不做跨厂商统一运行时抽象。编译层可以统一，运行层必须保持后端语义差异。

## 文档结构

- [001-toolchain-matrix.md](001-toolchain-matrix.md): 官方版本基线、本机工具链状态、目标架构矩阵。
- [002-build-pipeline.md](002-build-pipeline.md): 统一构建流水线、后端编译命令、artifact 目录约定。
- [003-static-audit.md](003-static-audit.md): 静态检查和反汇编审计规则。
- [004-artifacts-and-report-schema.md](004-artifacts-and-report-schema.md): 配置、产物、审计报告和 severity schema。
- [005-roadmap.md](005-roadmap.md): 迭代计划、开源工具候选、硬件验证接入点。
- [006-static-audit-gap-report.md](006-static-audit-gap-report.md): 当前静态审计实现覆盖面、full catalog 检查结果和缺口。

## 设计原则

- 工具链版本必须记录到报告里，不能只记录 `cuda` 或 `rocm` 这样的宽泛名字。
- 所有后端先跑 `probe`，再决定能跑哪些编译和审计阶段。缺少工具时应降级为 `skipped`，而不是静默通过。
- 编译命令必须可复现: 记录源码 hash、flags、目标架构、环境变量、工具绝对路径和工具版本。
- 静态规则分为 `must-fail`、`warn`、`info` 和 `unsupported`。不能分析的内容必须显式报告为 `unsupported`。
- 反汇编解析先保留原始文本，再生成结构化摘要。结构化解析器不完整时，原始文本仍作为审计证据。
- 硬件查询生成的 profile fragment 只能作为 seed；真实目标资源必须保留来源，并在用于 CI gate 前人工确认。

## 已核对的官方资料

- NVIDIA CUDA Toolkit 13.2 Release Notes: https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html
- NVIDIA NVCC 13.2 documentation: https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html
- AMD ROCm release versions: https://rocm.docs.amd.com/en/latest/release/versions.html
- AMD ROCm Linux system requirements: https://rocm.docs.amd.com/projects/install-on-linux/en/latest/reference/system-requirements.html
- AMD ROCm compiler reference: https://rocm.docs.amd.com/projects/llvm-project/en/latest/reference/rocmcc.html
- Intel oneAPI DPC++/C++ Compiler release notes: https://www.intel.com/content/www/us/en/developer/articles/release-notes/oneapi-dpcpp/2025.html
- Intel oneAPI DPC++/C++ Compiler product page: https://www.intel.com/content/www/us/en/developer/tools/oneapi/dpc-compiler.html
- Intel LLVM SYCL users manual: https://intel.github.io/llvm/UsersManual.html
