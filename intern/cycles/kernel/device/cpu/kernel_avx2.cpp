/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* Optimized CPU kernel entry points. This file is compiled with AVX2
 * optimization flags and nearly all functions inlined, while kernel.cpp
 * is compiled without for other CPU's. */

#include "util/optimization.h"

#ifndef WITH_CYCLES_OPTIMIZED_KERNEL_AVX2
#  define KERNEL_STUB
#else
/* SSE optimization disabled for now on 32 bit, see bug #36316. */
#  if !(defined(__GNUC__) && (defined(i386) || defined(_M_IX86)))
#    define __KERNEL_SSE__
#    define __KERNEL_SSE2__
#    define __KERNEL_SSE3__
#    define __KERNEL_SSSE3__
#    define __KERNEL_SSE42__
#    define __KERNEL_AVX__
#    define __KERNEL_AVX2__
#  endif
#endif /* WITH_CYCLES_OPTIMIZED_KERNEL_AVX2 */

#include "kernel/device/cpu/globals.h"
#include "kernel/device/cpu/kernel.h"
/* Light Bender: the photon-free copy of this file (kernel_avx2_photon_free.cpp) has entry points
 * of its own, kernel_cpu_avx2_photon_free_*. */
#ifdef __PHOTON_HUNKS__
/* Light Bender (D63), M3.11.T1: and the copy with the direct caustic's classes
 * (kernel_avx2_photon_classes.cpp), kernel_cpu_avx2_photon_classes_*. */
/* Light Bender (D63), M3.13.T3-D: and the copy with the one-class split
 * (kernel_avx2_photon_split.cpp), kernel_cpu_avx2_photon_split_*, which also defines
 * __KERNEL_CPU_PHOTON_CLASSES__. */
#  ifdef __KERNEL_CPU_PHOTON_SPLIT__
#    include "kernel/device/cpu/kernel_photon_split.h"
#    define KERNEL_ARCH cpu_avx2_photon_split
#  elif defined(__KERNEL_CPU_PHOTON_CLASSES__)
#    include "kernel/device/cpu/kernel_photon_classes.h"
#    define KERNEL_ARCH cpu_avx2_photon_classes
#  else
#    define KERNEL_ARCH cpu_avx2
#  endif
#else
#  include "kernel/device/cpu/kernel_photon_free.h"
#  define KERNEL_ARCH cpu_avx2_photon_free
#endif
#include "kernel/device/cpu/kernel_arch_impl.h"
