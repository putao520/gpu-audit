# Source this file to prefer the system GPU offline compiler toolchains.
#
# It falls back to the earlier user-local installs only if a system toolchain is
# absent, so the workspace keeps working in cloned or partially provisioned
# environments.

export CUDA_13_2_HOME="${CUDA_13_2_HOME:-/usr/local/cuda-13.2}"
if [ ! -d "${CUDA_13_2_HOME}" ]; then
  export CUDA_13_2_HOME="/home/putao/.local/opt/cuda-13.2-root/usr/local/cuda-13.2"
fi
export CUDA_HOME="${CUDA_13_2_HOME}"
export CUDA_PATH="${CUDA_13_2_HOME}"

export ROCM_PATH="${ROCM_PATH:-/opt/rocm-7.2.1}"
if [ ! -d "${ROCM_PATH}" ]; then
  export ROCM_PATH="/home/putao/.local/opt/rocm-7.2.1-root/opt/rocm-7.2.1"
fi
export HIP_PATH="${ROCM_PATH}"
export HIP_PLATFORM="amd"
export HIP_CLANG_PATH="${HIP_CLANG_PATH:-${ROCM_PATH}/lib/llvm/bin}"

export INTEL_ONEAPI_2025_3_3_ROOT="${INTEL_ONEAPI_2025_3_3_ROOT:-/opt/intel/oneapi}"
if [ ! -d "${INTEL_ONEAPI_2025_3_3_ROOT}/compiler/2025.3" ]; then
  export INTEL_ONEAPI_2025_3_3_ROOT="/home/putao/.local/opt/intel-oneapi-2025.3.3-root/opt/intel/oneapi"
fi
export ONEAPI_ROOT="${INTEL_ONEAPI_2025_3_3_ROOT}"
export INTEL_GPU_OCLOC_BIN="${INTEL_GPU_OCLOC_BIN:-${INTEL_ONEAPI_2025_3_3_ROOT}/vtune/2025.8/bin64/gma/GTPin/Profilers/ocloc/Bin/intel64}"
export INTEL_GPU_IGA_LIB="${INTEL_GPU_IGA_LIB:-${INTEL_ONEAPI_2025_3_3_ROOT}/debugger/2025.3/opt/debugger/lib}"

export PATH="${CUDA_13_2_HOME}/bin:${ROCM_PATH}/bin:${HIP_CLANG_PATH}:${INTEL_ONEAPI_2025_3_3_ROOT}/compiler/2025.3/bin:${INTEL_ONEAPI_2025_3_3_ROOT}/compiler/2025.3/bin/compiler:${INTEL_GPU_OCLOC_BIN}:/home/putao/.local/opt/spirv-tools/bin:/home/putao/.local/bin:${PATH}"

export LD_LIBRARY_PATH="${CUDA_13_2_HOME}/lib64:${CUDA_13_2_HOME}/nvvm/lib64:${ROCM_PATH}/lib:${ROCM_PATH}/lib/llvm/lib:${HIP_CLANG_PATH}/../lib:${INTEL_ONEAPI_2025_3_3_ROOT}/2025.3/lib:${INTEL_ONEAPI_2025_3_3_ROOT}/umf/1.0/lib:${INTEL_ONEAPI_2025_3_3_ROOT}/compiler/2025.3/lib:${INTEL_ONEAPI_2025_3_3_ROOT}/compiler/2025.3/opt/compiler/lib:${INTEL_GPU_OCLOC_BIN}:${INTEL_GPU_IGA_LIB}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
