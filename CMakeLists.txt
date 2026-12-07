cmake_minimum_required(VERSION 3.20)
include(cmake/ColiteVersion.cmake)

project(
  colite
  VERSION ${COLITE_VERSION}
  DESCRIPTION "A compact C++ SfM and MVS reconstruction system"
  LANGUAGES C CXX
)

include(GNUInstallDirs)
if(WIN32)
  if(NOT MSVC)
    enable_language(RC)
    set(COLITE_WINDOWS_MANIFEST_RC "${PROJECT_BINARY_DIR}/colite_windows_manifest.rc")
    configure_file(cmake/windows_manifest.rc.in "${COLITE_WINDOWS_MANIFEST_RC}" @ONLY)
  endif()
endif()

function(colite_embed_windows_manifest target)
  if(MSVC)
    target_sources(${target} PRIVATE "${PROJECT_SOURCE_DIR}/cmake/windows.manifest")
  elseif(WIN32)
    target_sources(${target} PRIVATE "${COLITE_WINDOWS_MANIFEST_RC}")
  endif()
endfunction()

if(MSVC)
  add_compile_definitions(_USE_MATH_DEFINES)
  add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:/utf-8>)
  add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>)
  add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>)
  set(CMAKE_INSTALL_SYSTEM_RUNTIME_DESTINATION ${CMAKE_INSTALL_BINDIR})
  set(CMAKE_INSTALL_OPENMP_LIBRARIES TRUE)
  include(InstallRequiredSystemLibraries)
endif()

option(COLITE_BUILD_TESTS "Build unit tests" ON)
option(COLITE_BUILD_GUI "Build the optional Qt 5.15.2 desktop workbench" OFF)
option(COLITE_ENABLE_CUDA_SIFT "Build the optimized CUDA SIFT feature backend when CUDA is available" ON)
option(COLITE_ENABLE_CUDA_MATCHER "Build the CUDA brute-force descriptor matcher" ON)
option(COLITE_ENABLE_CUDA_MVS "Build the optional CUDA MVS PatchMatch backend" OFF)
option(COLITE_ENABLE_SIFT_PARALLEL "Enable the persistent SIFT worker pool" ON)
set(colite_target_arches "${CMAKE_SYSTEM_PROCESSOR}")
if(CMAKE_CXX_COMPILER_ARCHITECTURE_ID)
  set(colite_target_arches "${CMAKE_CXX_COMPILER_ARCHITECTURE_ID}")
endif()
if(CMAKE_CXX_COMPILER_TARGET)
  string(REGEX REPLACE "-.*" "" colite_target_arches "${CMAKE_CXX_COMPILER_TARGET}")
endif()
if(CMAKE_OSX_ARCHITECTURES)
  set(colite_target_arches "${CMAKE_OSX_ARCHITECTURES}")
endif()
set(colite_can_build_avx2 ON)
foreach(arch IN LISTS colite_target_arches)
  string(TOLOWER "${arch}" arch)
  if(NOT arch MATCHES "^(x86_64|amd64|x64|x86|i[3-6]86)$")
    set(colite_can_build_avx2 OFF)
  endif()
endforeach()
if(NOT colite_target_arches)
  set(colite_can_build_avx2 OFF)
endif()
option(COLITE_ENABLE_AVX2 "Build runtime-dispatched AVX2/FMA CPU kernels"
       ${colite_can_build_avx2})
if(COLITE_ENABLE_AVX2 AND NOT colite_can_build_avx2)
  message(FATAL_ERROR "COLITE_ENABLE_AVX2 requires an x86 target")
endif()
option(COLITE_ENABLE_POISSON_MESHING "Build the bundled PoissonRecon mesher" ON)
option(COLITE_ENABLE_DELAUNAY_MESHING "Build the CGAL Delaunay mesher when CGAL is available" ON)
option(COLITE_ENABLE_ONNX "Build optional ONNX Runtime learned feature backends" OFF)

if(COLITE_ENABLE_CUDA_SIFT OR COLITE_ENABLE_CUDA_MATCHER OR COLITE_ENABLE_CUDA_MVS)
  # WSL non-login shells commonly omit /usr/local/cuda/bin from PATH even
  # when the toolkit is installed there.
  if(UNIX AND NOT CMAKE_CUDA_COMPILER AND
     EXISTS "/usr/local/cuda/bin/nvcc")
    set(CMAKE_CUDA_COMPILER "/usr/local/cuda/bin/nvcc" CACHE FILEPATH
        "CUDA compiler" FORCE)
  endif()
  include(CheckLanguage)
  check_language(CUDA)
endif()

if((COLITE_ENABLE_CUDA_SIFT OR COLITE_ENABLE_CUDA_MATCHER OR COLITE_ENABLE_CUDA_MVS) AND
   CMAKE_CUDA_COMPILER)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND "$ENV{CUDAARCHS}" STREQUAL "")
    # Turing is the oldest target supported by CUDA 13. Include PTX for
    # forward compatibility. Packages can select an explicit architecture.
    set(CMAKE_CUDA_ARCHITECTURES 75 CACHE STRING "CUDA target architectures")
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  find_package(CUDAToolkit REQUIRED)
elseif(COLITE_ENABLE_CUDA_SIFT OR COLITE_ENABLE_CUDA_MATCHER OR COLITE_ENABLE_CUDA_MVS)
  message(STATUS "CUDA compiler not found: CUDA SIFT/matcher/MVS backends are disabled")
  set(COLITE_ENABLE_CUDA_SIFT OFF)
  set(COLITE_ENABLE_CUDA_MATCHER OFF)
  set(COLITE_ENABLE_CUDA_MVS OFF)
endif()

install(
  FILES
    LICENSE
    THIRD_PARTY_NOTICES.md
    README.md
    README.en.md
    INSTALL.md
    CHANGELOG.md
    CONTRIBUTING.md
  DESTINATION ${CMAKE_INSTALL_DATADIR}/colite
)

install(
  FILES
    thirdparty/PoissonRecon/LICENSE
    thirdparty/PoissonRecon/NOTICE.txt
    thirdparty/PoissonRecon/README.colite.md
  DESTINATION ${CMAKE_INSTALL_DATADIR}/colite/licenses/PoissonRecon
)

install(
  DIRECTORY docs/
  DESTINATION ${CMAKE_INSTALL_DATADIR}/colite/docs
  FILES_MATCHING PATTERN "*.md" PATTERN "*.png"
)

# Keep both offline bridges and their local Python imports together. These
# tools exchange files; the reconstruction backend does not use SQLite.
install(
  FILES
    scripts/convert_colmap_database_to_colite_workspace.py
    scripts/convert_colite_workspace_to_colmap_database.py
    scripts/colite_workspace_features.py
    scripts/colite_workspace_geometry.py
    scripts/analyze_sfm_geometric_merges.py
  DESTINATION ${CMAKE_INSTALL_DATADIR}/colite/scripts
)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Eigen3 3.4 REQUIRED NO_MODULE)
find_package(OpenCV REQUIRED COMPONENTS core imgcodecs imgproc)
find_package(Ceres REQUIRED)
find_package(glog REQUIRED)
find_package(PoseLib QUIET)
find_library(FLANN_CPP_LIBRARY NAMES flann_cpp REQUIRED)
find_library(LZ4_LIBRARY NAMES lz4 REQUIRED)

if(COLITE_ENABLE_ONNX)
  set(ONNXRUNTIME_ROOT "" CACHE PATH "Path to an unpacked ONNX Runtime SDK")
  if(NOT ONNXRUNTIME_ROOT)
    find_package(onnxruntime CONFIG QUIET)
  endif()
  if(NOT TARGET onnxruntime::onnxruntime)
    # Official Windows SDK archives ship headers/import libraries without a
    # package config. Accept the same SDK root on either platform.
    find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
      HINTS "${ONNXRUNTIME_ROOT}/include" REQUIRED)
    find_library(ONNXRUNTIME_LIBRARY onnxruntime
      HINTS "${ONNXRUNTIME_ROOT}/lib" REQUIRED)
    add_library(onnxruntime::onnxruntime UNKNOWN IMPORTED)
    set_target_properties(onnxruntime::onnxruntime PROPERTIES
      IMPORTED_LOCATION "${ONNXRUNTIME_LIBRARY}"
      INTERFACE_INCLUDE_DIRECTORIES "${ONNXRUNTIME_INCLUDE_DIR}")
  endif()
endif()

if(COLITE_ENABLE_DELAUNAY_MESHING)
  find_package(CGAL QUIET)
  if(NOT CGAL_FOUND)
    message(STATUS "CGAL not found: Delaunay meshing will be unavailable")
  endif()
endif()

if(COLITE_ENABLE_POISSON_MESHING)
  add_subdirectory(thirdparty/PoissonRecon)
endif()

add_subdirectory(src/colite)
add_subdirectory(src/colite/exe)

if(COLITE_BUILD_GUI)
  add_subdirectory(gui)
endif()

if(COLITE_BUILD_TESTS)
  enable_testing()
  find_package(GTest REQUIRED)
  add_subdirectory(dev/test tests)
endif()
