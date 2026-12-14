# SPDX-FileCopyrightText: 2011-2026 Blender Foundation
#
# SPDX-License-Identifier: Apache-2.0

set(INC
  ../../..
)

set(INC_SYS

)

set(SRC_KERNEL_DEVICE_CPU
  globals.cpp
  kernel.cpp
  kernel_avx2.cpp
  # Light Bender: the kernel without the caustic photon pass (photon_caustics_features.h).
  kernel_photon_free.cpp
  kernel_avx2_photon_free.cpp
  # Light Bender (D63), M3.11.T1: the kernel with the direct caustic's classes.
  kernel_photon_classes.cpp
  kernel_avx2_photon_classes.cpp
  # Light Bender (D63), M3.13.T3-D: the kernel with the one-class split.
  kernel_photon_split.cpp
  kernel_avx2_photon_split.cpp
)

set(SRC_KERNEL_DEVICE_CPU_HEADERS
  bvh.h
  compat.h
  globals.h
  kernel.h
  kernel_arch.h
  kernel_arch_impl.h
  # Light Bender: photon caustics.
  kernel_photon_free.h
  kernel_photon_classes.h
  kernel_photon_split.h
)

set(LIB
  PUBLIC cycles_util
)

# -----------------------------------------------------------------------------
# CPU module.

include_directories(${INC})
include_directories(SYSTEM ${INC_SYS})

if(DEFINED CYCLES_KERNEL_FLAGS)
  set_source_files_properties(kernel.cpp PROPERTIES COMPILE_FLAGS "${CYCLES_KERNEL_FLAGS}")
  # Light Bender: photon caustics.
  set_source_files_properties(kernel_photon_free.cpp PROPERTIES COMPILE_FLAGS "${CYCLES_KERNEL_FLAGS}")
  set_source_files_properties(kernel_photon_classes.cpp PROPERTIES COMPILE_FLAGS "${CYCLES_KERNEL_FLAGS}")
  set_source_files_properties(kernel_photon_split.cpp PROPERTIES COMPILE_FLAGS "${CYCLES_KERNEL_FLAGS}")
endif()

if(CXX_HAS_AVX2 AND CXX_HAS_F16C)
  set_source_files_properties(kernel_avx2.cpp PROPERTIES COMPILE_FLAGS "${CYCLES_AVX2_F16C_FLAGS}")
  set_source_files_properties(kernel_avx2_photon_free.cpp PROPERTIES COMPILE_FLAGS "${CYCLES_AVX2_F16C_FLAGS}")
  set_source_files_properties(kernel_avx2_photon_classes.cpp PROPERTIES COMPILE_FLAGS "${CYCLES_AVX2_F16C_FLAGS}")
  set_source_files_properties(kernel_avx2_photon_split.cpp PROPERTIES COMPILE_FLAGS "${CYCLES_AVX2_F16C_FLAGS}")
endif()

# Warnings to avoid using doubles in the kernel.
if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_C_COMPILER_ID MATCHES "Clang")
  add_check_cxx_compiler_flags(
    CMAKE_CXX_FLAGS
    _has_cxxflag_float_conversion "-Werror=float-conversion"
    _has_cxxflag_double_promotion "-Werror=double-promotion"
  )
  unset(_has_cxxflag_float_conversion)
  unset(_has_cxxflag_double_promotion)
endif()

if(WITH_CYCLES_OSL)
  list(APPEND LIB
    PUBLIC cycles_kernel_osl
  )
endif()

cycles_add_library(cycles_kernel_cpu "${LIB}"
  ${SRC_KERNEL_DEVICE_CPU}
  ${SRC_KERNEL_DEVICE_CPU_HEADERS}
)
cycles_set_solution_folder(cycles_kernel_cpu)

source_group("device\\cpu" FILES ${SRC_KERNEL_DEVICE_CPU} ${SRC_KERNEL_DEVICE_CPU_HEADERS})
