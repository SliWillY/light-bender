# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# Light Bender (D127). Only change CPack's staged copy. Keep the public crash symbols.
get_filename_component(out "${CPACK_PACKAGE_DIRECTORY}" ABSOLUTE)
set(stage "${CPACK_TEMPORARY_DIRECTORY}")
if(NOT stage MATCHES "/_CPack_Packages/[^/]+/ZIP/LightBender-0[.]9-beta-windows-x64/?$" OR
   NOT EXISTS "${stage}/blender.exe" OR NOT EXISTS "${stage}/blender.pdb")
  message(FATAL_ERROR "Unexpected ZIP staging folder or missing executable or public symbols")
endif()
file(GLOB_RECURSE dlss "${stage}/nvngx_dlssd.dll")
if(dlss)
  message(FATAL_ERROR "The driver supplies DLSS. Cannot distribute ${dlss}")
endif()
file(GLOB_RECURSE extras RELATIVE "${stage}" "${stage}/*.pdb" "${stage}/*.lib" "${stage}/*.exp")
list(REMOVE_ITEM extras "blender.pdb")
foreach(item IN LISTS extras)
  set(dest "${out}/symbols/${item}")
  get_filename_component(folder "${dest}" DIRECTORY)
  file(MAKE_DIRECTORY "${folder}")
  message(STATUS "Holding back ${item}")
  file(RENAME "${stage}/${item}" "${dest}" NO_REPLACE)
endforeach()
execute_process(
  COMMAND "${CPACK_LB_PYTHON}" -B "${CMAKE_CURRENT_LIST_DIR}/metadata.py"
    "${stage}" "${out}" "${CPACK_LB_SOURCE}" "${CPACK_LB_BUILD}"
  COMMAND_ERROR_IS_FATAL ANY
)
