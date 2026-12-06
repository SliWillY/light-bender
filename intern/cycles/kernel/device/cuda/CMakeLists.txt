# SPDX-FileCopyrightText: 2011-2026 Blender Foundation
#
# SPDX-License-Identifier: Apache-2.0

set(INC
  ../../..
)

set(INC_SYS

)

set(SRC_KERNEL_DEVICE_CUDA
  kernel.cu
)
# Light Bender: photon caustics on the GPU.
if(WITH_CYCLES_PHOTON_CAUSTICS_GPU)
  list(APPEND SRC_KERNEL_DEVICE_CUDA
    kernel_photon.cu
    kernel_photon_coop.cu
    kernel_photon_coop_guide.cu
    kernel_photon_guide.cu
    kernel_photon_classes.cu
    kernel_photon_classes_coop.cu
    kernel_photon_classes_coop_guide.cu
    kernel_photon_classes_guide.cu
  )
endif()  # WITH_CYCLES_PHOTON_CAUSTICS_GPU

set(SRC_KERNEL_DEVICE_CUDA_HEADERS
  compat.h
  config.h
  globals.h
)

set(LIB

)

function(cuda_get_version nvcc_executable out_version)
  execute_process(COMMAND "${nvcc_executable}" "--version" OUTPUT_VARIABLE NVCC_OUT)
  string(REGEX REPLACE ".*release ([0-9]+)\\.([0-9]+).*" "\\1" version_major "${NVCC_OUT}")
  string(REGEX REPLACE ".*release ([0-9]+)\\.([0-9]+).*" "\\2" version_minor "${NVCC_OUT}")
  set(${out_version} "${version_major}.${version_minor}" PARENT_SCOPE)
endfunction()

function(cuda_get_arch_supported nvcc_executable arch out_is_supported)
  if("${arch}" MATCHES "^compute_[0-9]+$")
    execute_process(COMMAND "${nvcc_executable}" "--list-gpu-arch"
                    OUTPUT_VARIABLE NVCC_OUT
                    ERROR_VARIABLE NVCC_OUT
                    RESULTS_VARIABLE NVCC_RESULT
                    ERROR_QUIET)
  elseif("${arch}" MATCHES "^sm_[0-9]+$")
    execute_process(COMMAND "${nvcc_executable}" "--list-gpu-code"
                    OUTPUT_VARIABLE NVCC_OUT
                    ERROR_VARIABLE NVCC_OUT
                    RESULTS_VARIABLE NVCC_RESULT
                    ERROR_QUIET)
  else()
    message(WARNING "Unknown CUDA architecture ${arch}")
    # Leave the actual check to the toolkit.
    set(${out_is_supported} TRUE PARENT_SCOPE)
    return()
  endif()

  # CUDA 10 does not support --list-gpu-arch and --list-gpu-code command line arguments,
  # Detect it by the exit code, and replicate logic of the supported architectures.
  if(NOT ${NVCC_RESULT} EQUAL 0)
    string(REPLACE "compute_" "" sm_version "${arch}")
    string(REPLACE "sm_" "" sm_version "${sm_version}")
    if(${sm_version} GREATER_EQUAL 30 AND ${sm_version} LESS_EQUAL 75)
      set(${out_is_supported} TRUE PARENT_SCOPE)
    else()
      set(${out_is_supported} FALSE PARENT_SCOPE)
    endif()
    return()
  endif()

  # Normalize the new lines for easier regex.
  string(REPLACE "\r\n" "\n" NVCC_OUT "${NVCC_OUT}")

  if("${NVCC_OUT}" MATCHES "(^|\n)${arch}\n")
    set(${out_is_supported} TRUE PARENT_SCOPE)
    return()
  endif()

  set(${out_is_supported} FALSE PARENT_SCOPE)
endfunction()

# The function first tests toolkits with an explicitly provided major version,
# defined by CUDA<version>_TOOLKIT_ROOT_DIR and  CUDA<version>_NVCC_EXECUTABLE.
# If there is no explicit preference for the architecture, or if there is no
# toolkit with such explicit version, a default CUDA toolkit will be attempted
# to be used.
# The function tests whether the toolkit is capable of building the given
# architecture.
function(cuda_get_toolkit_for_arch arch out_root_dir out_nvcc_executable out_version)
  set(${out_root_dir}        PARENT_SCOPE)
  set(${out_nvcc_executable} PARENT_SCOPE)
  set(${out_version}         PARENT_SCOPE)

  # List of all known toolkits that could participate in the selection.
  # These lists will be used if there is no rule for the given architecture.
  #
  # For the sm we choose the highest available toolkit to take advantage of the new
  # compiler, potentially improving performance.
  # For the compute we choose the oldest toolkit to improve compatibility with the
  # client-side drivers.
  set(_preferred_toolkits_sm      13 12)
  set(_preferred_toolkits_compute 12 13)

  # Per-architecture lists of preferred toolkits.
  # The "_preferred_toolkits_" is the common prefix, followed by either an explicit
  # architecture version, or by a "mask": an architecture with the least significant
  # digit replaces with an "x" character. The latter one allows to match an entire
  # family of architectures. An exact architecture match takes priority over the
  # mask.
  set(_preferred_toolkits_sm_5x       13 12)
  set(_preferred_toolkits_sm_6x       13 12)
  set(_preferred_toolkits_sm_7x       13 12)
  set(_preferred_toolkits_sm_8x       13 12)
  set(_preferred_toolkits_sm_12x      13 12)
  set(_preferred_toolkits_compute_50  13 12)
  set(_preferred_toolkits_compute_75  12 13)

  # Try to use preferred toolkits for an exact architecture match.
  set(_toolkits_to_test ${_preferred_toolkits_${arch}})
  if(NOT DEFINED _toolkits_to_test)
    # Try to get information by the architecture mask.
    string(REGEX REPLACE ".$" "x" _arch_mask "${arch}")
    set(_toolkits_to_test ${_preferred_toolkits_${_arch_mask}})
  endif()
  if(NOT DEFINED _toolkits_to_test)
    # If there is no preferred information provided, fallback to the list of all
    # toolkits (depending on whether it is sm or compute architecture).
    if(arch MATCHES "^compute_")
      set(_toolkits_to_test ${_preferred_toolkits_compute})
    else()
      set(_toolkits_to_test ${_preferred_toolkits_sm})
    endif()
  endif()

  foreach(major_toolkit_version ${_toolkits_to_test})
    if(DEFINED "CUDA${major_toolkit_version}_TOOLKIT_ROOT_DIR")
      if(NOT EXISTS "${CUDA${major_toolkit_version}_TOOLKIT_ROOT_DIR}")
        message(WARNING "CUDA${major_toolkit_version}_TOOLKIT_ROOT_DIR does not exist: ${CUDA${major_toolkit_version}_TOOLKIT_ROOT_DIR}")
        continue()
      endif()
      if(NOT EXISTS "${CUDA${major_toolkit_version}_NVCC_EXECUTABLE}")
        message(WARNING "CUDA${major_toolkit_version}_NVCC_EXECUTABLE does not exist: ${CUDA${major_toolkit_version}_NVCC_EXECUTABLE}")
        continue()
      endif()

      set(_root_dir        "${CUDA${major_toolkit_version}_TOOLKIT_ROOT_DIR}")
      set(_nvcc_executable "${CUDA${major_toolkit_version}_NVCC_EXECUTABLE}")
      cuda_get_version("${_nvcc_executable}" _version)
    else()
      continue()
    endif()

    cuda_get_arch_supported("${_nvcc_executable}" "${arch}" _is_supported)
    if(NOT ${_is_supported})
      continue()
    endif()

    set(${out_root_dir}        "${_root_dir}"         PARENT_SCOPE)
    set(${out_nvcc_executable} "${_nvcc_executable}"  PARENT_SCOPE)
    set(${out_version}         "${_version}"          PARENT_SCOPE)
    return()
  endforeach()

  # No suitable explicit toolkit found. Fallback to the default.

  cuda_get_arch_supported("${CUDA_NVCC_EXECUTABLE}" "${arch}" _is_supported)
  if(NOT _is_supported)
    return()
  endif()

  cuda_get_version("${CUDA_NVCC_EXECUTABLE}" _version)
  set(${out_root_dir}        "${CUDA_TOOLKIT_ROOT_DIR}" PARENT_SCOPE)
  set(${out_nvcc_executable} "${CUDA_NVCC_EXECUTABLE}"  PARENT_SCOPE)
  set(${out_version}         "${_version}"              PARENT_SCOPE)
endfunction()

function(cuda_add_common_flags cuda_version arch in_flags out_flags)
  set(flags ${in_flags})

  if(CUDA_HOST_COMPILER)
    set(flags ${flags} -ccbin="${CUDA_HOST_COMPILER}")
  endif()

  if(WIN32 AND CMAKE_C_COMPILER_ID MATCHES "Clang")
    set(flags ${flags} --force-cl-env-setup)
  endif()

  set(flags ${flags}
    # Helps with compatibility when using recent clang host compiler.
    "-std=c++17"
    --use_fast_math
    -Wno-deprecated-gpu-targets)

  if(WITH_CYCLES_DEBUG)
    set(flags ${flags}
      -D WITH_CYCLES_DEBUG
      --ptxas-options="-v")
  endif()

  if(WITH_NANOVDB)
    set(flags ${flags} -D WITH_NANOVDB)
  endif()

  if("${cuda_version}" VERSION_GREATER_EQUAL 12.3)
    string(REPLACE "compute_" "" sm_version "${arch}")
    string(REPLACE "sm_" "" sm_version "${sm_version}")
    # Enable jump table generation for the SVM switch statement where it benefits.
    if(sm_version GREATER_EQUAL 120)
      set(flags ${flags} --jump-table-density 80)
    endif()
  endif()

  if(NOT WITH_CYCLES_CUDA_BUILD_SERIAL AND "${cuda_version}" VERSION_GREATER_EQUAL 12.9)
    # Only use split compile with few binaries, to avoid excessive memory usage.
    # This is mainly helpful for quick local builds for one architecture.
    list(LENGTH CYCLES_CUDA_BINARIES_ARCH _num_binaries)
    if(_num_binaries LESS_EQUAL 2)
      set(flags ${flags} --split-compile=0)
    endif()
  endif()

  set(${out_flags} ${flags} PARENT_SCOPE)
endfunction()

if(WITH_CYCLES_CUDA_BINARIES)
  # Warn for other versions.
  if((CUDA_VERSION_MAJOR STREQUAL "12") OR
     (CUDA_VERSION_MAJOR STREQUAL "13"))
  else()
    message(WARNING
      "CUDA version ${CUDA_VERSION_MAJOR}.${CUDA_VERSION_MINOR} detected, "
      "build may succeed but only CUDA 13 and 12 have been tested")
  endif()

  # Build for each architecture.
  set(cuda_sources kernel.cu
    ${SRC_KERNEL_DEVICE_CUDA_HEADERS}
    $<TARGET_PROPERTY:cycles_kernel,INTERFACE_SOURCES>
  )
  # Light Bender: photon caustics.
  if(WITH_CYCLES_PHOTON_CAUSTICS_GPU)
  # The caustic photon pass's kernels (kernel_photon.cu): a binary of their own, loaded only by
  # renders with the photon pass on the GPU.
  set(cuda_photon_sources kernel_photon.cu
    ${SRC_KERNEL_DEVICE_CUDA_HEADERS}
    $<TARGET_PROPERTY:cycles_kernel,INTERFACE_SOURCES>
  )
  # The camera's surface shading with the general photon gather (kernel_photon_coop.cu, M3.IQF):
  # a binary of its own, for interactive sessions.
  set(cuda_photon_coop_sources kernel_photon_coop.cu ${cuda_photon_sources})
  # The same two with Guiding (kernel_photon_guide.cu, kernel_photon_coop_guide.cu include
  # kernel_photon.cu): a scene with Guiding off loads the binaries without the guiding code.
  set(cuda_photon_guide_sources kernel_photon_guide.cu ${cuda_photon_sources})
  set(cuda_photon_coop_guide_sources kernel_photon_coop_guide.cu ${cuda_photon_sources})
  # The camera's surface shading of each of the four with the direct caustic's classes, alone
  # (kernel_photon_classes*.cu, M3.11.T1): a render without the direct pass loads none of them.
  set(cuda_photon_classes_sources kernel_photon_classes.cu ${cuda_photon_sources})
  set(cuda_photon_classes_guide_sources kernel_photon_classes_guide.cu ${cuda_photon_sources})
  set(cuda_photon_classes_coop_sources kernel_photon_classes_coop.cu ${cuda_photon_sources})
  set(cuda_photon_classes_coop_guide_sources
    kernel_photon_classes_coop_guide.cu ${cuda_photon_sources})
  endif()  # WITH_CYCLES_PHOTON_CAUSTICS_GPU
  set(cuda_cubins "")

  # Modifies in parent scope:
  # - `cuda_cubins`: appended with compressed `cubin/ptx` output.
  function(CYCLES_CUDA_KERNEL_ADD arch prev_arch name flags sources experimental)
    if(${arch} MATCHES "compute_.*")
      set(format "ptx")
    else()
      set(format "cubin")
    endif()
    set(cuda_file ${name}_${arch}.${format})
    set(cuda_file_compressed ${cuda_file}.zst)

    set(kernel_sources ${sources})
    if(NOT ${prev_arch} STREQUAL "none")
      if(${prev_arch} MATCHES "compute_.*")
        set(kernel_sources ${kernel_sources} ${name}_${prev_arch}.ptx)
      else()
        set(kernel_sources ${kernel_sources} ${name}_${prev_arch}.cubin)
      endif()
    endif()

    set(cuda_kernel_src "/${name}.cu")

    set(cuda_flags ${flags}
      -D CCL_NAMESPACE_BEGIN=
      -D CCL_NAMESPACE_END=
      -D NVCC
      -D _ALLOW_COMPILER_AND_STL_VERSION_MISMATCH
      -I ${CMAKE_CURRENT_SOURCE_DIR}/../../..
      -o ${CMAKE_CURRENT_BINARY_DIR}/${cuda_file})

    cuda_add_common_flags(${cuda_version} ${arch} "${cuda_flags}" cuda_flags)

    set(_cuda_nvcc_args
      -arch=${arch}
      ${CUDA_NVCC_FLAGS}
      --${format}
      ${CMAKE_CURRENT_SOURCE_DIR}${cuda_kernel_src}
      ${cuda_flags}
    )

    if(WITH_COMPILER_CCACHE AND CCACHE_PROGRAM)
      add_custom_command(
        OUTPUT ${cuda_file}
        COMMAND ${CCACHE_PROGRAM} ${cuda_nvcc_executable} ${_cuda_nvcc_args}
        DEPENDS ${kernel_sources})
    else()
      add_custom_command(
        OUTPUT ${cuda_file}
        COMMAND ${cuda_nvcc_executable} ${_cuda_nvcc_args}
        DEPENDS ${kernel_sources})
    endif()

    add_custom_command(
      OUTPUT ${cuda_file_compressed}
      COMMAND "$<TARGET_FILE:zstd_compress>" ${cuda_file} ${cuda_file_compressed}
      DEPENDS ${cuda_file})

    unset(_cuda_nvcc_args)
    delayed_install("${CMAKE_CURRENT_BINARY_DIR}" "${cuda_file_compressed}" ${CYCLES_INSTALL_PATH}/lib)
    list(APPEND cuda_cubins ${cuda_file_compressed})
    set(cuda_cubins "${cuda_cubins}" PARENT_SCOPE)
  endfunction()

  set(prev_arch "none")
  # Light Bender: photon caustics.
  if(WITH_CYCLES_PHOTON_CAUSTICS_GPU)
  set(prev_photon_arch "none")
  endif()  # WITH_CYCLES_PHOTON_CAUSTICS_GPU
  foreach(arch ${CYCLES_CUDA_BINARIES_ARCH})
    if("${arch}" MATCHES ".*_3.")
      message(STATUS "CUDA binaries for ${arch} are no longer supported, skipped.")
      continue()
    endif()
    cuda_get_toolkit_for_arch("${arch}" cuda_toolkit_root_dir cuda_nvcc_executable cuda_version)
    if(DEFINED cuda_nvcc_executable AND DEFINED cuda_toolkit_root_dir)
      message(STATUS "Cycles CUDA: Using CUDA toolkit ${cuda_toolkit_root_dir} (version ${cuda_version}) for ${arch}")

      # Compile regular kernel
      cycles_cuda_kernel_add(${arch} ${prev_arch} kernel "" "${cuda_sources}" FALSE)

      # Light Bender: photon caustics.
      if(WITH_CYCLES_PHOTON_CAUSTICS_GPU)
      # The caustic photon pass's kernels need Turing (compute capability 7.5) or newer: their
      # sort uses warp match instructions that older cards lack. Cards without a photon binary
      # render without the photon pass (OptiXDevice::has_photon_caustics_kernels()).
      string(REGEX REPLACE "^(sm|compute)_([0-9]+).*$" "\\2" _photon_arch_version "${arch}")
      if(_photon_arch_version GREATER_EQUAL 75)
        # With split compile (one or two architectures, cuda_add_common_flags()) every ptxas runs
        # a thread per core, and two at once took over 8 times as long each (M3.IQF): so here the
        # photon binaries follow the main binary of their architecture, one after the other.
        set(_photon_sources ${cuda_photon_sources})
        set(_photon_coop_sources ${cuda_photon_coop_sources})
        set(_photon_guide_sources ${cuda_photon_guide_sources})
        set(_photon_coop_guide_sources ${cuda_photon_coop_guide_sources})
        set(_photon_classes_sources ${cuda_photon_classes_sources})
        set(_photon_classes_guide_sources ${cuda_photon_classes_guide_sources})
        set(_photon_classes_coop_sources ${cuda_photon_classes_coop_sources})
        set(_photon_classes_coop_guide_sources ${cuda_photon_classes_coop_guide_sources})
        list(LENGTH CYCLES_CUDA_BINARIES_ARCH _photon_num_binaries)
        if(${arch} MATCHES "compute_.*")
          set(_photon_format "ptx")
        else()
          set(_photon_format "cubin")
        endif()
        if(NOT WITH_CYCLES_CUDA_BUILD_SERIAL AND "${cuda_version}" VERSION_GREATER_EQUAL 12.9 AND
           _photon_num_binaries LESS_EQUAL 2)
          list(APPEND _photon_sources kernel_${arch}.${_photon_format})
          list(APPEND _photon_coop_sources kernel_photon_${arch}.${_photon_format})
          list(APPEND _photon_guide_sources kernel_photon_coop_${arch}.${_photon_format})
          list(APPEND _photon_coop_guide_sources kernel_photon_guide_${arch}.${_photon_format})
          list(APPEND _photon_classes_sources kernel_photon_coop_guide_${arch}.${_photon_format})
          list(APPEND _photon_classes_guide_sources kernel_photon_classes_${arch}.${_photon_format})
          list(APPEND _photon_classes_coop_sources
            kernel_photon_classes_guide_${arch}.${_photon_format})
          list(APPEND _photon_classes_coop_guide_sources
            kernel_photon_classes_coop_${arch}.${_photon_format})
        elseif(WITH_CYCLES_CUDA_BUILD_SERIAL)
          # Serial builds compile one binary at a time: the coop binary follows its architecture's
          # photon binary, which follows the previous architecture's (prev_photon_arch; M3.5.GF,
          # gate review A-n6); the two guided binaries follow the coop binary, one after the other.
          list(APPEND _photon_coop_sources kernel_photon_${arch}.${_photon_format})
          list(APPEND _photon_guide_sources kernel_photon_coop_${arch}.${_photon_format})
          list(APPEND _photon_coop_guide_sources kernel_photon_guide_${arch}.${_photon_format})
          # The four classed copies follow, one after the other (M3.11.T1).
          list(APPEND _photon_classes_sources kernel_photon_coop_guide_${arch}.${_photon_format})
          list(APPEND _photon_classes_guide_sources kernel_photon_classes_${arch}.${_photon_format})
          list(APPEND _photon_classes_coop_sources
            kernel_photon_classes_guide_${arch}.${_photon_format})
          list(APPEND _photon_classes_coop_guide_sources
            kernel_photon_classes_coop_${arch}.${_photon_format})
        endif()
        unset(_photon_format)
        cycles_cuda_kernel_add(
          ${arch} ${prev_photon_arch} kernel_photon "" "${_photon_sources}" FALSE)
        cycles_cuda_kernel_add(
          ${arch} none kernel_photon_coop "" "${_photon_coop_sources}" FALSE)
        cycles_cuda_kernel_add(
          ${arch} none kernel_photon_guide "" "${_photon_guide_sources}" FALSE)
        cycles_cuda_kernel_add(
          ${arch} none kernel_photon_coop_guide "" "${_photon_coop_guide_sources}" FALSE)
        cycles_cuda_kernel_add(
          ${arch} none kernel_photon_classes "" "${_photon_classes_sources}" FALSE)
        cycles_cuda_kernel_add(
          ${arch} none kernel_photon_classes_guide "" "${_photon_classes_guide_sources}" FALSE)
        cycles_cuda_kernel_add(
          ${arch} none kernel_photon_classes_coop "" "${_photon_classes_coop_sources}" FALSE)
        cycles_cuda_kernel_add(${arch}
                               none
                               kernel_photon_classes_coop_guide
                               ""
                               "${_photon_classes_coop_guide_sources}"
                               FALSE)
        unset(_photon_sources)
        unset(_photon_coop_sources)
        unset(_photon_guide_sources)
        unset(_photon_coop_guide_sources)
        unset(_photon_classes_sources)
        unset(_photon_classes_guide_sources)
        unset(_photon_classes_coop_sources)
        unset(_photon_classes_coop_guide_sources)
        unset(_photon_num_binaries)
        if(WITH_CYCLES_CUDA_BUILD_SERIAL)
          set(prev_photon_arch ${arch})
        endif()
      else()
        message(STATUS "Cycles CUDA: no caustic photon kernels for ${arch} (Turing, sm_75, and newer only)")
      endif()
      unset(_photon_arch_version)
      endif()  # WITH_CYCLES_PHOTON_CAUSTICS_GPU

      if(WITH_CYCLES_CUDA_BUILD_SERIAL)
        set(prev_arch ${arch})
      endif()

      unset(cuda_nvcc_executable)
      unset(cuda_toolkit_root_dir)
    else()
      if(WITH_STRICT_BUILD_OPTIONS)
        message(FATAL_ERROR "Unable to find CUDA toolkit for ${arch}")
      else()
        message(WARNING "Unable to find CUDA toolkit for ${arch}, skipping the architecture")
      endif()
    endif()
  endforeach()

  add_custom_target(cycles_kernel_cuda
    ALL
    DEPENDS ${cuda_cubins}
    SOURCES ${SRC_KERNEL_DEVICE_CUDA} ${SRC_KERNEL_DEVICE_CUDA_HEADERS}
  )
  cycles_set_solution_folder(cycles_kernel_cuda)

  source_group("device\\cuda" FILES ${SRC_KERNEL_DEVICE_CUDA} ${SRC_KERNEL_DEVICE_CUDA_HEADERS})

  add_dependencies(cycles_kernel cycles_kernel_cuda)
endif()

delayed_install(${CMAKE_CURRENT_SOURCE_DIR} "${SRC_KERNEL_DEVICE_CUDA}" ${CYCLES_INSTALL_PATH}/source/kernel/device/cuda)
delayed_install(${CMAKE_CURRENT_SOURCE_DIR} "${SRC_KERNEL_DEVICE_CUDA_HEADERS}" ${CYCLES_INSTALL_PATH}/source/kernel/device/cuda)
