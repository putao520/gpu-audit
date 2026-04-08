# 006 - 静态审计覆盖检查

日期: 2026-04-08

## 结论

当前工具已经从单纯的 probe 进入多工具驱动的静态 artifact 审计阶段，但还没有达到完整 Source/IR 数据流静态分析器的水平。

已覆盖:

- CUDA: `ptxas -v` 资源解析和预算检查，`cuobjdump --dump-elf`、`--dump-elf-symbols`、`--dump-resource-usage`、`--dump-sass`，`nvdisasm` text/JSON/encoded SASS/register lifetime/CFG DOT，SASS opcode 与 memory/barrier/tensor 指令类别摘要。
- ROCm: HIP offload bundle 解包，HSACO 存档，`llvm-readobj` metadata，`llvm-readelf` ELF section/symbol，`llvm-nm` resource ABS symbol，`llvm-objdump --section-headers --syms` 和 ISA 提取，VGPR/SGPR/AGPR/LDS/spill metadata 预算检查。
- Intel SYCL: `spirv-val --target-env spv1.4` validator，`spirv-dis` 指令摘要，`spirv-opt --validate-after-all` 二次验证，`spirv-cfg` CFG DOT，`llvm-spirv --spirv-print-report`，SPIR-V -> LLVM bitcode 反翻译，`llvm-dis` IR 指标；`ocloc` 可映射目标的 native binary compile/validate/disasm、`.ze_info`、GRF/SIMD/EU thread count、KernelHeap asm send/message 指标。
- 资源/能力估算: `gpu-audit.yaml` 驱动的 CUDA occupancy、ROCm wave occupancy/VGPR/SGPR/LDS pressure、Intel GRF pressure/EU thread ratio，以及三后端 compute/memory instruction mix 或 IR proxy。
- 硬件查询: `hardware-probe` 可查询 `nvidia-smi`、`rocminfo`、`rocm_agent_enumerator`、`sycl-ls`、可选 `zeinfo`/`clinfo`、以及 `ocloc ids`，并生成 `reports/hardware-profiles.yaml` 作为 `gpu-audit.yaml` seed。
- 统一报告: `reports/audit.json`、`reports/audit.md`，包含 `rule_id`、`severity`、`confidence`、`evidence`、`suggested_next_step`。

仍缺:

- Source/AST 层: index overflow、unguarded grid-stride loop、unsafe cast、barrier divergence 等源码规则。
- IR 层: LLVM addrspace、PTX、AMDGPU LLVM IR、SPIR-V memory model 的数据流/别名级解析。
- Binary metadata 层: fatbin required arch 完整性、ROCm target-id feature (`xnack`/`sramecc`) 细分检查、offload bundle 多 image 策略、Intel 最新 BMG/PTL/NVL native binary 工具覆盖。
- ISA 层: CUDA async copy/WGMMA wait 语义、AMD `s_waitcnt` 数据流、Intel SLM/spill/fill 更精细识别。
- 报告层: SARIF、baseline regression、per-kernel target-specific budget 配置。
- 硬件 profile: 当前 `gpu-audit.yaml` 提供通用默认 profile 和少量 override；要判断“目标硬件是否吃满”，仍需要按具体 GPU SKU 填入精确 SM/CU/EU 资源、频率/带宽、shared/LDS/SLM 配置和 launch shape。
- 动态问题: bank conflict、coalescing、总线/互连竞争只能先作为 heuristic 风险，最终仍需要 profiler/hardware runner。

## 验证结果

代表性 run:

```bash
python3 tools/gpu_audit.py audit-run build/gpu-audit/system-resolved-path-smoke --timeout 90
```

结果:

- 状态: `warn`
- summary: `fail=0`, `warn=6`, `info=53`, `skipped=3`
- warn 来源: 3 个旧 Intel representative target 的 `intel.spirv.validator.memory_access_aliasing_compat`，以及同 3 个 target 的 `spirv-opt --validate-after-all` 二次确认。
- skipped 来源: 当前本机 `ocloc` 不支持 `spir64_gen`、`bmg_g21`、`ptl_h` 的 native device mapping。
- CUDA/ROCm representative artifact 审计均能完成，并产出新增 measurement artifacts。

新的 validator-clean representative run:

```bash
python3 tools/gpu_audit.py probe --target-set representative --smoke --run-id validator-clean-representative --timeout 90
python3 tools/gpu_audit.py audit-run build/gpu-audit/validator-clean-representative --timeout 90
```

结果:

- 状态: `ok`
- summary: `fail=0`, `warn=0`, `info=76`, `skipped=6`
- Intel smoke compile 使用 `-fsycl-device-obj=spirv` 和 `-Xspirv-translator=<target> -spirv-ext=-SPV_INTEL_memory_access_aliasing`，避免 SPIRV-Tools 对 `NoAliasINTELMask` metadata 的兼容性报错。
- 新增资源/能力 findings: CUDA `sm_90/sm_100/sm_120` 生成 `cuda.resource.occupancy.estimated_summary` 和 `cuda.compute.instruction_mix.summary`；ROCm `gfx90a/gfx942/gfx950/gfx1200` 生成 `rocm.resource.pressure.estimated_summary` 和 `rocm.compute.instruction_mix.summary`；Intel BMG/PTL/spir64_gen 因当前无 `ocloc` native mapping，生成 `intel.resource.native_metadata.missing` 并回退到 `intel.compute.ir_mix.summary`。

可映射 Intel native run:

```bash
python3 tools/gpu_audit.py audit-run build/gpu-audit/validator-clean-dg2 --timeout 90
```

结果:

- 状态: `ok`
- summary: `fail=0`, `warn=0`, `info=11`, `skipped=0`
- 新增资源/能力 findings: `intel.resource.pressure.estimated_summary` 从 `.ze_info` 提取两个 kernel 的 GRF pressure `0.5`、EU thread ratio `1.0`；`intel.compute.instruction_mix.summary` 从 `ocloc` asm 提取 math/send/barrier/branch 摘要。

本机硬件查询 run:

```bash
python3 tools/gpu_audit.py hardware-probe --run-id hardware-local-2 --timeout 20
```

结果:

- 状态: `ok`
- 发现设备: CUDA `1`，为 `NVIDIA GeForce GTX 1060 6GB` / `sm_61`；ROCm GPU `0`；Intel SYCL GPU `0`。
- 查询状态: `nvidia-smi` ok，`rocminfo` 因 ROCk module 未加载报 error，`rocm_agent_enumerator` ok 但无 GFX agent，`sycl-ls` ok 但只枚举到 CPU，`zeinfo`/`clinfo` missing。
- `ocloc ids`: 当前本机离线 compiler 对 45 个 acronym 查询中有 29 个返回 matching version；这代表 compiler acronym 支持，不代表本机安装了对应 GPU。

新的 validator-clean Intel full run:

```bash
python3 tools/gpu_audit.py probe --target-set intel-all --smoke --run-id validator-clean-intel-all --timeout 120
python3 tools/gpu_audit.py audit-run build/gpu-audit/validator-clean-intel-all --timeout 120
```

结果:

- smoke: Intel AOT catalog `82/82` supported。
- audit 状态: `ok`
- summary: `fail=0`, `warn=0`, `info=552`, `skipped=55`
- skipped 来源: 49 个 target 当前无 `ocloc` device mapping，6 个 legacy patch-token binary 的 `ocloc validate` 不适用；SPIR-V validator/optimizer 没有 fail 或 warn。

Full catalog run:

```bash
python3 tools/gpu_audit.py audit-run build/gpu-audit/system-full-smoke --timeout 120
```

结果:

- 状态: `warn`
- summary: `fail=0`, `warn=164`, `info=736`, `skipped=63`
- CUDA `sm_80+`: artifact audit 全部完成，无 ptxas 预算 violation。
- ROCm: metadata 提取覆盖 supported smoke target；`gfx940`、`gfx941` 因 smoke unsupported 被跳过；`gfx700`-`gfx705` 因当前 LLVM objdump 不支持 legacy subtarget disassembly 被标为 `skipped`。
- Intel: 旧 full smoke 产物中的 82 个 Intel target 都包含 `SPV_INTEL_memory_access_aliasing`/`NoAliasINTELMask`，被 `spirv-val` 归类为 `intel.spirv.validator.memory_access_aliasing_compat` warn；`spirv-opt` 对同一问题给出 82 个 warn。`llvm-spirv` report/reverse translation 覆盖 82/82；`ocloc` 对 33 个可映射目标成功 disasm，其中 27 个 Zebin validate 为 ok，6 个 legacy patch-token binary 的 validate 不适用并被标为 `skipped`。

## 当前最高优先级

1. 将通用硬件 profile 细化为按真实 GPU SKU 的 target profile，并加入 launch shape/kernel metadata 输入。
2. 加入 baseline regression: 同一 kernel 的寄存器、spill、shared/LDS/SLM、occupancy estimate、compute/memory mix 回归。
3. 加入 SARIF 输出前，先稳定 JSON schema 和 rule taxonomy。
4. 增加最小源码规则集，优先覆盖 index overflow、unguarded access、barrier-in-branch。
5. 对 Intel 保留双轨策略: validator-clean smoke artifact 默认禁用 `SPV_INTEL_memory_access_aliasing`；若用户审计外部 artifact 且该 extension 触发 SPIRV-Tools 兼容性报错，标为 warn 而不是通用 fail。
