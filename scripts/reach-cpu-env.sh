#!/usr/bin/env bash
# Source before importing MuJoCo/OpenGL. EGL is restricted to Mesa software
# rendering; the NVIDIA EGL vendor is never selected in the CPU default.
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export OPENBLAS_NUM_THREADS=${REACH_CPU_THREADS:-2}
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export LIBGL_ALWAYS_SOFTWARE=1
export EGL_PLATFORM=surfaceless
export __EGL_VENDOR_LIBRARY_FILENAMES=${REACH_MESA_VENDOR_JSON:-/usr/share/glvnd/egl_vendor.d/50_mesa.json}
if [[ ! -f "$__EGL_VENDOR_LIBRARY_FILENAMES" ]]; then
  echo 'Mesa EGL vendor file missing; set REACH_MESA_VENDOR_JSON to your Mesa vendor JSON.' >&2
  return 1
fi
