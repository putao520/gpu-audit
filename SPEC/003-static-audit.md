# 003 - 静态审计规则

## 审计层级

静态审计分四层:

1. Source/AST 层: `clang-tidy`、自定义 AST matcher、正则仅作兜底。
2. IR 层: LLVM IR、SPIR-V、PTX、AMDGPU LLVM IR。
3. Binary metadata 层: fatbin/code object/offload bundle 元数据、资源用量、符号和 section。
4. ISA 层: SASS、AMDGPU ISA、Intel GPU ISA 或 SPIR-V disassembly。

规则结果必须记录 `confidence`:

- `exact`: 工具链或格式明确给出，例如 ptxas spill、SPIR-V validator error。
- `strong`: 解析器能稳定定位模式，例如未受 predicate 保护的显式越界地址计算。
- `heuristic`: 需要运行期信息验证，例如 coalescing 风险、bank conflict、总线竞争。
- `unsupported`: 当前产物或工具不足以判断。

## 规则分类

### A. 工具链和目标兼容性

可审计问题:

- 目标架构不存在或当前工具链不支持。
- fatbin/code object 缺少 required arch。
- PTX-only fallback 被误认为 native SASS。
- CUDA `sm_*` 与 `compute_*` 组合错误。
- ROCm `gfx*` 与 `xnack`/`sramecc` target id 不一致。
- SYCL AOT/JIT 目标混用但未在配置中声明。
- 使用 deprecated 或 unsupported GPU target。

### B. 寄存器、栈、scratch/local memory

可审计问题:

- 每线程寄存器超过预算。
- ptxas spill stores/loads 非零。
- CUDA local memory 或 stack frame 超过预算。
- AMD VGPR/SGPR/AGPR 超过预算，scratch spill 非零。
- Intel GRF/register pressure 超过预算，spill/fill 指令出现。
- 结合配置中的 target hardware profile 和 block/workgroup 假设，估算 CUDA occupancy、AMD wave occupancy、Intel GRF/EU thread 压力是否明显偏低或偏高。
- 资源增长超过基线百分比，例如本次寄存器数比上次 release 增加 20%。

说明:

- 这类问题通常可以高置信度审计，但寄存器预算必须按架构、block size、occupancy 目标设置，不能全项目统一一个死值。
- 离线估算只能说明“按当前配置假设可能受某资源限制”，不能替代 Nsight Compute、rocprofiler、VTune 或真实硬件 occupancy/profiler counters。

### C. 地址、偏移、对齐和边界

可审计问题:

- 32-bit index 乘法或加法用于字节偏移，可能溢出。
- pointer-to-int cast 后宽度截断。
- constant/global/local/shared 地址空间 cast 不安全。
- load/store offset 超过指令编码范围或出现符号扩展风险。
- vectorized load/store 未满足对齐要求。
- `reinterpret_cast` 或 packed struct 导致非对齐设备访问。
- grid-stride loop 未保护 `idx < n`。
- `blockIdx * blockDim + threadIdx` 计算未使用足够宽度。
- host 传入尺寸和 kernel 内部访问维度不一致。

可补充的审计输入:

- kernel launch 参数 schema。
- buffer shape/stride/element type metadata。
- entrypoint 参数约束，例如 `n % 4 == 0`。

### D. 内存访问错误地址

可审计问题:

- 明显空指针路径进入 device load/store。
- 地址空间混用，例如 AMD `flat`/`global`/`local` 互转后直接访问。
- CUDA shared memory 指针被当作 global pointer 使用，或反过来。
- SYCL accessor/USM 指针生命周期从源码层无法证明时标记风险。
- 设备端指针来自 host stack 或 pageable host allocation 的可疑路径。
- 跨 kernel 传递 device pointer 但缺少 stream/event 顺序约束。

限制:

- 真正的非法地址通常需要运行时 sanitizer 或硬件执行确认。静态规则只能识别可证明错误和高风险模式。

### E. 同步、原子和数据竞争

可审计问题:

- shared/LDS/SLM 写后读之间缺少 barrier。
- barrier 在分支中，可能发生 barrier divergence。
- warp-synchronous 写读依赖但缺少 `__syncwarp` 或对应 subgroup barrier。
- async copy 后缺少 wait/commit 或 wait group 顺序不正确。
- global/shared update 非原子，且多个 thread 可写同一地址。
- atomic scope/semantics 过弱，例如 device/system scope 与跨 block 或跨 device 用法不匹配。
- fence 与 memory space 不匹配。
- cooperative groups、cluster group、subgroup 调用的参与线程集合不一致。

限制:

- 精确 race proof 需要线程索引约束和内存别名分析。第一版做模式匹配和约束检查，复杂场景标为 `needs_dynamic_validation`。

### F. 指令选择和优化正确性

可审计问题:

- `--use_fast_math`、FMA contraction、approx div/sqrt、FTZ/DAZ 与项目数值策略冲突。
- tensor core/MMA/WGMMA 指令 shape、dtype、layout 与源码注解不一致。
- cache policy 与声明不一致，例如需要 streaming 但生成 cached load。
- predicated load/store 被优化成无条件访问。
- loop unroll/vectorization 导致尾部访问缺少 guard。
- inline asm clobber、predicate、barrier 或 waitcnt 约束不完整。
- NVIDIA `setmaxnreg`、TMA/TMEM、AMD `s_waitcnt`、Intel send/message 指令出现未建模模式。
- compute/memory 指令混合度偏离预期，例如简单 compute kernel 生成大量 global memory/send 指令，或 tensor kernel 未出现预期 MMA/MFMA/WMMA/WGMMA 指令。

说明:

- 这类规则必须允许项目定义数值策略。例如某些 ML kernel 允许 `fmad` 和 approximate math，金融/科学计算可能必须禁止。
- 指令混合度是 heuristic quality signal。它适合做 regression gate 和人工审计入口，不应单独断言峰值算力是否已吃满。

### G. 共享内存、LDS、SLM 和 bank conflict

可审计问题:

- shared/LDS/SLM 静态分配超过预算。
- 可推导的 stride 导致 bank conflict 高风险。
- vectorized shared access 跨 bank/跨 line 模式异常。
- AMD LDS `ds_*` 指令访问宽度与布局不匹配。
- Intel SLM message pattern 与预期 tile layout 不一致。
- CUDA `ldmatrix`/`mma`/`wgmma` 使用时缺少 swizzle 或 padding 注解。

限制:

- bank conflict 是强启发式，不是完整证明。需要结合 warp/wave/subgroup mapping、实际 shape 和硬件 bank 宽度。

### H. 全局内存、coalescing 和总线/互连竞争

可审计问题:

- per-thread stride 明显不可 coalesced。
- 每线程访问宽度、对齐、vector width 与缓存线边界冲突。
- 大量全局 atomic 或 reduction 热点地址。
- kernel 内频繁 uncached/global store，且无合并策略。
- host 侧 H2D/D2H copy 与 kernel stream 排序可疑。
- P2P、UVA、managed memory、unified shared memory 使用时缺少 topology/placement 注解。

限制:

- PCIe/NVLink/XGMI/Infinity Fabric/内存总线竞争不能靠单个 kernel ISA 静态证明。第一版只能做 `bus_contention_risk`，最终需要 profiler counters 或多 kernel 调度 trace。

### I. 控制流和异常路径

可审计问题:

- early return 出现在 barrier 前后，可能造成参与线程集合不一致。
- device assert/trap 出现在 release profile。
- divergent loop 中包含 barrier、async copy wait 或 collective。
- dynamic parallelism 或 indirect call 未被目标工具链支持。
- recursion、函数指针、虚函数在 device code 中造成无法分析路径。

## 后端专属规则

CUDA:

- 解析 `ptxas -v`，抽取 `reg`、`spill stores`、`spill loads`、`cmem`、`smem`。
- 解析 `cuobjdump --dump-resource-usage`，交叉核对 register、stack、shared、local、constant memory。
- 用 `gpu-audit.yaml` 中的 `hardware_profiles.cuda`、`assumed_block_threads` 和 `min_estimated_occupancy` 从寄存器、shared memory、thread/warp/block 上限估算 `cuda.resource.occupancy.estimated_*`。
- 存档并解析 `nvdisasm --emit-json`，产出 kernel 数、instruction 数、opcode 直方图。
- 存档 `nvdisasm --print-code --print-instruction-encoding`、`--print-life-ranges`、`--output-control-flow-graph-with-basic-blocks`，作为编码、寄存器 lifetime、CFG 审计输入。
- 解析 SASS 中 `LDG`、`STG`、`LDS`、`STS`、`ATOM`、`RED`、`BAR`、`MEMBAR`、`CP.ASYNC`、`WGMMA`、`HMMA`、`LDMatrix`。
- 汇总 SASS opcode 和 memory/tensor 类别，生成 `cuda.compute.instruction_mix.summary`。
- 检查 `cuobjdump --dump-elf` 中 arch image 是否完整。

ROCm:

- 解析 code object metadata 中 `.vgpr_count`、`.sgpr_count`、`.agpr_count`、`.lds_size`、`.scratch_memory_size`。
- 用 `gpu-audit.yaml` 中的 `hardware_profiles.rocm`、`assumed_block_threads`、`min_estimated_occupancy`、`high_resource_pressure_ratio` 估算 wave occupancy 和 VGPR/SGPR/LDS pressure。
- 用 `llvm-readelf`、`llvm-objdump --section-headers --syms`、`llvm-nm --print-size` 提取 ELF header、section size、kernel resource ABS symbols。
- 解析 ISA 中 `global_load`、`global_store`、`flat_*`、`buffer_*`、`ds_*`、`s_waitcnt`、`s_barrier`、`global_atomic_*`。
- 汇总 AMDGPU ISA compute/memory/tensor 类别，生成 `rocm.compute.instruction_mix.summary`。
- 检查 target id feature 与配置一致。

Intel:

- 对 SPIR-V 先跑 `spirv-val --target-env spv1.4`，再做 `spirv-dis` 规则。
- 用 `spirv-opt --validate-after-all` 做 SPIRV-Tools 二次验证，用 `spirv-cfg` 导出 CFG DOT。
- 用 `llvm-spirv --spirv-print-report` 提取 module version、memory model、addressing model、capability、extension；用 `llvm-spirv -r` 和 `llvm-dis` 反翻译为 LLVM IR 后统计 load/store/GEP/call/branch/fast-math 模式。
- 解析 `OpMemoryBarrier`、`OpControlBarrier`、`OpAtomic*`、`OpAccessChain`、`OpLoad`、`OpStore`、addressing model。
- 对 `SPV_INTEL_memory_access_aliasing`/`NoAliasINTELMask` 触发的 SPIRV-Tools 兼容性报错单独分类为 warn；validator-clean smoke artifact 默认通过 `-Xspirv-translator=<target> -spirv-ext=-SPV_INTEL_memory_access_aliasing` 关闭该 metadata extension。
- 可用 `ocloc`/backend 输出时，编译 Intel native device binary，提取 `.ze_info`、GRF、SIMD、EU thread count、KernelHeap asm、send/message 指令模式。当前本机 `ocloc` catalog 还不覆盖 BMG/PTL/NVL 新名字，因此这些目标默认保留 SPIR-V/LLVM 审计。
- 用 `gpu-audit.yaml` 中的 `hardware_profiles.intel_sycl` 估算 GRF pressure 和 EU thread ratio；若没有 `ocloc` `.ze_info`，生成 `intel.resource.native_metadata.missing` 并回退到 LLVM IR 层 compute/memory proxy。
- 汇总 `ocloc` asm send/math/barrier/branch 指标生成 `intel.compute.instruction_mix.summary`；native ISA 不可用时用 reverse-translated LLVM IR 生成 `intel.compute.ir_mix.summary`。

## 最小可实现规则集

第一版必须实现:

- 工具链缺失和架构不支持检测。
- CUDA `ptxas -v` 资源解析。
- CUDA `cuobjdump`/`nvdisasm` artifact 存档。
- ROCm code object metadata/ISA 提取，若工具缺失则显式 skipped。
- Intel SPIR-V validator/disassembler，若工具缺失则显式 skipped。
- 统一预算规则: registers、spill、stack、shared/LDS/SLM。
- 明确的启发式规则输出格式: `rule_id`、`confidence`、`evidence`、`suggested_next_step`。

当前 `tools/gpu_audit.py audit-run` 已覆盖上述最小集的大部分: CUDA `ptxas`/`cuobjdump`/`nvdisasm` 多种输出、ROCm offload bundle 解包后的 metadata/ELF/ISA、Intel `spirv-val`/`spirv-dis`/`spirv-opt`/`spirv-cfg`/`llvm-spirv`，以及 `ocloc` 可映射目标的 native binary/ISA/metadata。它还会读取 `gpu-audit.yaml` 生成 CUDA/ROCm/Intel 的资源饱和度估算和 compute/memory mix findings。尚未覆盖 Source/AST 层规则、fatbin required-image 规则、ROCm target-id feature 细分规则、基线对比和 SARIF。
