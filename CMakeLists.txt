# Strata Engine - top-level build (P1.S1).
#
# Targets (phase-1 Ă‚Â§P1.S1): `strata_artifact` (no CUDA dependency), `tests`.  `strata_plan` and the C++
# `strata-pack` are added when their sources exist - a target with no sources would make the build graph
# claim something the tree does not have, which is worse than an absent target.
#
# CUDA targets arrive in Phase 2.  The kernels need sm_80 or newer (tf32 mma, bf16 math) and the guard
# below refuses anything older: silently building for a pre-Ampere arch would produce a binary that runs
# and is wrong about its own performance, which is the worst of both outcomes.
cmake_minimum_required(VERSION 3.24)
project(strata VERSION 0.1.58 LANGUAGES CXX)
# EXPERIMENTAL: the Intel Arc engine, the SYCL port in sycl/ (PR #423; icpx + oneMKL, docs/INTEL_ARC.md). It is its
# own project that takes the unported sources from src/; with this on, nothing below is configured.
option(STRATA_ENABLE_SYCL "EXPERIMENTAL: build the Intel Arc (SYCL) engine from sycl/ - docs/INTEL_ARC.md" OFF)
if(STRATA_ENABLE_SYCL)
  if(STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP)
    message(FATAL_ERROR "STRATA_ENABLE_SYCL is a separate backend; leave STRATA_ENABLE_CUDA and STRATA_ENABLE_HIP off")
  endif()
  message(WARNING "STRATA_ENABLE_SYCL: the Intel Arc engine is experimental (community port, docs/INTEL_ARC.md)")
  add_subdirectory(sycl)
  return()
endif()
add_compile_definitions(STRATA_VERSION="${PROJECT_VERSION}")
# issue #31: release builds keep a PDB beside the exe (not shipped in it), so a minidump from a stalled engine can
# be read back to the exact source line
if(MSVC AND CMAKE_BUILD_TYPE STREQUAL "Release")
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/Zi>)
  add_link_options(/DEBUG /OPT:REF /OPT:ICF)
endif()

# The prebuilt release (setup.py downloads it, so users need no compiler): ggml's CPU backend for any AVX2 CPU
# instead of this machine's (Strata's own AVX-512 kernels are per-file and chosen at run time either way), and
# the MSVC runtime linked in, so no Visual C++ redistributable is needed.
option(STRATA_PORTABLE "build for other PCs: AVX2 baseline, static MSVC runtime" OFF)
# EXPERIMENTAL, opt-in: an engine for CPUs without AVX2 (#394, #595, #623), compiled on that PC.  ggml-cpu, which then
# computes every CPU expert row, is built for this floor instead of AVX2 or the build host: "avx" (Sandy/Ivy Bridge:
# AVX, no FMA/F16C/AVX2) or "none" (SSE4.2 + POPCNT: Nehalem/Westmere).  Strata's own AVX2/AVX-512 kernels stay in the
# binary behind their CPU checks; the router lookahead gets an AVX1 kernel.  Empty (the default) changes nothing.
set(STRATA_ISA_FLOOR "" CACHE STRING "experimental older-CPU build: empty (default, AVX2 floor), avx, or none (SSE4.2)")
set_property(CACHE STRATA_ISA_FLOOR PROPERTY STRINGS "" avx none)
if(NOT STRATA_ISA_FLOOR STREQUAL "" AND NOT STRATA_ISA_FLOOR STREQUAL "avx" AND NOT STRATA_ISA_FLOOR STREQUAL "none")
  message(FATAL_ERROR "STRATA_ISA_FLOOR must be empty, avx or none (got '${STRATA_ISA_FLOOR}')")
endif()
if(STRATA_ISA_FLOOR AND STRATA_PORTABLE)
  message(FATAL_ERROR "STRATA_ISA_FLOOR (an older-CPU build) and STRATA_PORTABLE (the AVX2 release build) exclude each other")
endif()
if(STRATA_PORTABLE AND MSVC)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")
endif()
# pancake-strata (opt-in, local builds only): Strata's own host C++ for THIS CPU (-march=native: AVX2/FMA/BMI in the
# generic code around the explicit kernels - dispatch, pool, pre-sum, quantizers) with -ffp-contract=off, so the compiler
# adds no FMA contractions the default build does not have.  The per-file ISA flags below still pin the AVX1/SSE files.
# HIP/CUDA device code is not touched (CXX only).  A/B: bench/specs/08-build.json (needs its own build directory).
option(STRATA_HOST_NATIVE "pancake: host C++ built for this CPU (-march=native -ffp-contract=off)" OFF)
if(STRATA_HOST_NATIVE AND NOT STRATA_PORTABLE AND NOT MSVC AND STRATA_ISA_FLOOR STREQUAL "")
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-march=native> $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
  message(STATUS "STRATA_HOST_NATIVE: host C++ with -march=native -ffp-contract=off")
endif()

# #3202: Windows hands a program its command line in the system's ANSI code page (cp1251 / cp866 on a Russian Windows, cp1252 on an
# English one), but the engine reads every path as UTF-8 (the run configs and the server write UTF-8). A model folder with
# Cyrillic letters arrived as other bytes, or as "?" where the page has no such letter, and the model did not open. This manifest
# makes the process's ANSI code page UTF-8 (Windows 10 1903 and newer; older Windows ignores it and nothing changes), so the
# command line, fopen and std::ifstream all take UTF-8.
function(strata_utf8_manifest target)
  if(MSVC)
    target_sources(${target} PRIVATE ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/cmake/strata-utf8.manifest)
  endif()
endfunction()

# The AVX kernels exist for x86 only.  On aarch64 (DGX Spark / GB10) portable.cpp stands in for them and
# native experts run on ggml-cpu's NEON dot products.
if(NOT CMAKE_SYSTEM_PROCESSOR OR CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64|X64|i[3-6]86|x86|X86)$")   # an unset processor stays the x86 build, as before
  set(STRATA_CPU_X86 ON)
else()
  set(STRATA_CPU_X86 OFF)
endif()
if(STRATA_ISA_FLOOR AND NOT STRATA_CPU_X86)
  message(WARNING "STRATA_ISA_FLOOR is an x86 older-CPU build and does not apply to ${CMAKE_SYSTEM_PROCESSOR}; ignored")
  set(STRATA_ISA_FLOOR "" CACHE STRING "" FORCE)
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(STRATA_ENABLE_CUDA "Build the CUDA targets (Phase 2+)" OFF)
# AMD gfx906 (MI50, wave64): the same .cu sources compiled as HIP through the gfx906 compat layer.  The CUDA runtime and
# cuBLAS names are mapped by the headers in include/strata/platform/hip_compat/, which go first on the include path,
# and CUDA::cudart / CUDA::cublas become aliases of HIP's targets, so every CUDA target below stays as it is.  This is
# separate from STRATA_ENABLE_HIP (the wave32 RDNA backend): with it on, STRATA_ENABLE_CUDA is on and
# STRATA_ENABLE_HIP stays off, so every "CUDA" branch of the tree is the one taken.
option(STRATA_HIP_GFX906 "Build the CUDA targets for AMD gfx906 through HIP (wave64 compat layer)" OFF)
if(STRATA_HIP_GFX906)
  if(STRATA_ENABLE_HIP)
    message(FATAL_ERROR "STRATA_HIP_GFX906 and STRATA_ENABLE_HIP are separate backends; enable only one")
  endif()
  set(STRATA_ENABLE_CUDA ON CACHE BOOL "" FORCE)
endif()
option(STRATA_ENABLE_HIP "Build the HIP targets for wave32 AMD GPUs (gfx1100, gfx1201; gfx1012/gfx1030 unvalidated)" OFF)
option(STRATA_PREFILL_MMQ "Build the optional GGML MMQ prefill path for HIP" OFF)
# llama.cpp PR #31751 on the pinned ggml (cmake/strata_ggml_rdna3_j32.cmake): the RDNA3 MMQ q8_0 vec-dot keeps its k01
# loop rolled at J == 32 (no register spill; same bits). Opt-in until a build-vs-build A/B (MOD_PLAN.md section 6).
option(STRATA_MMQ_RDNA3_J32_ROLLED "HIP prompt MMQ: llama.cpp #31751 J=32 rolled k01 loop on RDNA3 (needs STRATA_PREFILL_MMQ)" OFF)
# llama.cpp PR #31625 (thelittlefireman, d32eba80ba): fast-math for the ggml HIP sources (here: the strata_mmq prompt library),
# the -use_fast_math analogue without -ffinite-math-only (INFINITY masks) and without -fassociative-math (FMA order of the
# mmvf/mmvq sums).  Lossy risk: approximate transcendentals and denormals flushed to zero.  Opt-in until a build-vs-build
# A/B with token forcing (LEADS.md Part F, #31625).
option(STRATA_HIP_FAST_MATH "HIP prompt MMQ: llama.cpp #31625 fast-math flags on strata_mmq (lossy risk; needs STRATA_PREFILL_MMQ)" OFF)
# LEADS.md Part U U8: the register-prefetch decode attention chunk kernel (attn_chunk_pf_kernel in qsa_decode_attn.cu), compiled in only with
# this option and switched on at run time by STRATA_ATTN_KV_PREFETCH=1 (off by default); bitwise the default kernel (a parity test, no tolerance).
option(STRATA_ATTN_KV_PREFETCH "Compile the U8 register-prefetch decode attention kernel (run-time switch STRATA_ATTN_KV_PREFETCH=1, default off)" OFF)
# The community-made AMD changes (include/strata/core/amd_community.hpp): on by default.  This option is the build half of the one
# switch STRATA_AMD_COMMUNITY_TUNING: OFF compiles the portable signed-byte dot for gfx1010 again (the SDWA sequence of #4855).
# The rocBLAS tables are switched at run time (STRATA_AMD_COMMUNITY_TUNING=0).
option(STRATA_AMD_COMMUNITY_TUNING "Compile the community-made gfx1010 SDWA dot product (the runtime switch of the same name controls the gfx1030 rocBLAS tables)" ON)
if(NOT STRATA_AMD_COMMUNITY_TUNING)
  add_compile_definitions(STRATA_AMD_COMMUNITY_DOT_OFF=1)
endif()
# The rows one verify / batch window holds (include/strata/kernels/window_limits.hpp): 8, the 0.2.7 window, or 16 (four pipelined
# groups of 16 slots = 64 slots on a four-card split, docs/BATCHING.md).  Only the CUDA and HIP engines are built from
# these sources with a wide window; the SYCL and Metal builds never read this variable and keep 8.  A window of up to
# 8 rows runs the kernels it always ran, whichever is chosen (the wide instantiations are extra code).  "auto" = 16 for
# the HIP engines (a HIP code object loads on first use, so the extra kernels cost nothing until a wide window forms)
# and 8 for CUDA, which loads every kernel at start (CUDA_MODULE_LOADING=EAGER: the wide kernels would take VRAM from
# the expert cache of every card); -DSTRATA_WINDOW_MAX_T=16 builds the wide CUDA engine.
set(STRATA_WINDOW_MAX_T "auto" CACHE STRING "rows of a verify / batch window: 8, 12, 16 or auto (HIP 16, CUDA 8)")
set_property(CACHE STRATA_WINDOW_MAX_T PROPERTY STRINGS auto 8 12 16)
if(NOT STRATA_WINDOW_MAX_T STREQUAL "auto" AND NOT STRATA_WINDOW_MAX_T STREQUAL "8" AND NOT STRATA_WINDOW_MAX_T STREQUAL "12" AND NOT STRATA_WINDOW_MAX_T STREQUAL "16")
  message(FATAL_ERROR "STRATA_WINDOW_MAX_T must be auto, 8, 12 or 16 (got '${STRATA_WINDOW_MAX_T}')")
endif()
if(STRATA_ENABLE_HIP OR STRATA_ENABLE_CUDA)
  if(STRATA_WINDOW_MAX_T STREQUAL "auto")
    if(STRATA_ENABLE_HIP)
      set(_strata_window_max_t 16)
    else()
      set(_strata_window_max_t 8)
    endif()
  else()
    set(_strata_window_max_t ${STRATA_WINDOW_MAX_T})
  endif()
  add_compile_definitions(STRATA_VERIFY_MAX_T=${_strata_window_max_t})
  message(STATUS "Strata: verify / batch windows hold up to ${_strata_window_max_t} rows")
endif()
# MMQ prompt kernels for Q4_K / Q5_K / Q5_1 / Q6_K (Unsloth's UD-Q4/Q5/Q6_K_XL experts; on HIP also the dense GGUF
# projections, STRATA_DENSE_MMQ).  On by default since MODEL-UPDATE Phase 1: on CUDA they are their own library
# (strata_kq, loaded only for a model with these formats: the engine loads every kernel of its own binary at start,
# CUDA_MODULE_LOADING=EAGER, and these took ~3.8 MB of VRAM - 3 IQ3_XXS expert slots on a P100 - from every model); on
# HIP a code object loads on first use, so they cost other models nothing there (R9700: the same slots).  Used at run
# time with STRATA_MMQ_KQ=1 (opt-in: it changes the prompt's rounding against the FP16 path).
option(STRATA_MMQ_TQ_OVERLAY "Gyro trellis MMQ prompt kernels on an upstream llama.cpp: an overlay of its ggml-cuda headers written at configure time (cmake/strata_ggml_tq_overlay.cmake)" ON)
option(STRATA_MMQ_KQUANTS "Build the MMQ prompt kernels for Q4_K / Q5_K / Q5_1 / Q6_K: the experts of Unsloth's K-quant files, and on HIP the dense GGUF projections (STRATA_DENSE_MMQ)" ON)
# Q6_K gate/up in the grouped expert kernels (Unsloth's UD-Q6_K_XL, and layer 2 of UD-Q5_K_XL; docs/QUANTS.md).  On by
# default since MODEL-UPDATE Phase 1: one more instance per grouped kernel in iq_kernels.cu, +19 KB of sm_60 code,
# measured to leave every expert-cache slot count as it was (P100, R9700).  -DSTRATA_Q6K_EXPERTS=OFF drops it.
option(STRATA_Q6K_EXPERTS "Build the Q6_K gate/up grouped expert kernels (UD-Q6_K_XL, UD-Q5_K_XL)" ON)
if(STRATA_Q6K_EXPERTS)
  add_compile_definitions(STRATA_Q6K_EXPERTS=1)
endif()
option(STRATA_ORCA_Q4KS_MMQ "Build the GGML Q5_0 MMQ instance for OrcaRouter Q4_K_S" OFF)
# CUDA: the pointer-table MMQ behind STRATA_MMQ_DIRECT=1 (the prompt path's MMQ reads resident experts in their cache
# slots through a Strata-side copy of llama.cpp's MMQ scheduler, src/prefill/moe_mmq_tab.cuh).  Off by default, like
# the K-quant options above: the engine loads every kernel when it starts (CUDA_MODULE_LOADING=EAGER), and these nine
# instances (+15 MB of binary) take 36-38 MiB of VRAM per GPU on sm_86 - expert slots every model would lose, with
# STRATA_MMQ_DIRECT unset too.  They also add ~70% of the upstream MMQ instances' compile time per CUDA arch (175 s
# of CPU for the nine at sm_86 alone).  Off, the build's device code is byte for byte the one without this feature.  CUDA
# only (not HIP, not gfx906); switched off at configure time when the llama.cpp tree's mmq.cuh is not one the copy
# was verified against.
option(STRATA_MMQ_TAB "Build the pointer-table prompt MMQ for STRATA_MMQ_DIRECT=1 (CUDA; ~37 MiB VRAM per GPU)" OFF)
if(STRATA_PREFILL_MMQ AND NOT STRATA_ENABLE_HIP)
  message(FATAL_ERROR "STRATA_PREFILL_MMQ requires STRATA_ENABLE_HIP=ON")
endif()
if(STRATA_ENABLE_CUDA AND STRATA_ENABLE_HIP AND NOT STRATA_HIP_GFX906)
  message(FATAL_ERROR "STRATA_ENABLE_CUDA and STRATA_ENABLE_HIP are separate backends; enable only one")
endif()
if(STRATA_ENABLE_HIP)
  include(cmake/hip_backend.cmake)
endif()
# LEADS.md Part S S4 / Part T T8: compiler flag options for the HIP sources, default-off (no flag, byte-identical build).
# STRATA_HIP_VOPD=default|off|on (-mllvm -amdgpu-enable-vopd=false|true on every HIP source); STRATA_HIP_EXTRA_FLAGS="..."
# (strings passed as given, UNVERIFIED flag names; scope STRATA_HIP_EXTRA_FLAGS_SCOPE=mmq|all). See cmake/strata_hip_flags.cmake.
set(STRATA_HIP_VOPD "default" CACHE STRING "HIP VOPD dual-issue pairing: default (no flag), off or on (-mllvm -amdgpu-enable-vopd=...)")
set_property(CACHE STRATA_HIP_VOPD PROPERTY STRINGS default off on)
set(STRATA_HIP_EXTRA_FLAGS "" CACHE STRING "Extra hipcc/amdclang flags for the HIP sources (default empty; flag names unverified)")
set(STRATA_HIP_EXTRA_FLAGS_SCOPE "mmq" CACHE STRING "Where STRATA_HIP_EXTRA_FLAGS applies: mmq (strata_mmq only) or all")
set_property(CACHE STRATA_HIP_EXTRA_FLAGS_SCOPE PROPERTY STRINGS mmq all)
include(cmake/strata_hip_flags.cmake)
set(_strata_hip_vopd_items "")
set(_strata_hip_extra_items "")
if(STRATA_ENABLE_HIP)
  strata_hip_flag_items("${STRATA_HIP_VOPD}" "" _strata_hip_vopd_items)
  strata_hip_flag_items("default" "${STRATA_HIP_EXTRA_FLAGS}" _strata_hip_extra_items)
  if(NOT STRATA_HIP_EXTRA_FLAGS_SCOPE STREQUAL "mmq" AND NOT STRATA_HIP_EXTRA_FLAGS_SCOPE STREQUAL "all")
    message(FATAL_ERROR "STRATA_HIP_EXTRA_FLAGS_SCOPE must be mmq or all (got '${STRATA_HIP_EXTRA_FLAGS_SCOPE}')")
  endif()
  foreach(_it IN LISTS _strata_hip_vopd_items)
    add_compile_options("$<$<COMPILE_LANGUAGE:HIP>:${_it}>")
  endforeach()
  if(_strata_hip_vopd_items)
    message(STATUS "HIP VOPD option: ${STRATA_HIP_VOPD} (${_strata_hip_vopd_items})")
  endif()
  if(_strata_hip_extra_items AND STRATA_HIP_EXTRA_FLAGS_SCOPE STREQUAL "all")
    foreach(_it IN LISTS _strata_hip_extra_items)
      add_compile_options("$<$<COMPILE_LANGUAGE:HIP>:${_it}>")
    endforeach()
  endif()
  if(_strata_hip_extra_items)
    message(STATUS "HIP extra flags (${STRATA_HIP_EXTRA_FLAGS_SCOPE}): ${STRATA_HIP_EXTRA_FLAGS}")
  endif()
  if(STRATA_BUILD_TESTS)
    add_test(NAME hip_flag_options COMMAND ${CMAKE_COMMAND} -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/strata_hip_flags_test.cmake)
    set_tests_properties(hip_flag_options PROPERTIES LABELS cpu)
  endif()
endif()
# The test suite and the micro benchmarks live in tests/ and bench/micro/, which the published source leaves out.
set(_strata_tests_default OFF)
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/CMakeLists.txt AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/bench/micro)
  set(_strata_tests_default ON)
endif()
if(NOT STRATA_CPU_X86)
  # arm64 Linux (DGX Spark): much of the suite drives the x86 CPU kernels, which this build does not have.  A default, not a
  # prohibition: -DSTRATA_BUILD_TESTS=ON still builds what builds (classifying the tests by capability is a follow-up).
  set(_strata_tests_default OFF)
endif()
option(STRATA_BUILD_TESTS "Build the test suite" ${_strata_tests_default})
# A test that needs a model file (a real expert blob from a pack, which is not in the source tree): registered as the real test
# when the file is there, and otherwise as a stated skip that ctest lists as "Skipped" with this reason, never as a pass of nothing
# and not as a failure on a machine that has no pack.  (upstream e396ce821, the pack-test part only)
function(strata_add_pack_test name needs)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${needs}")
    add_test(NAME ${name} COMMAND ${ARGN} WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  else()
    add_test(NAME ${name} COMMAND ${CMAKE_COMMAND} -E echo "SKIPPED: ${name} needs ${needs} (a Q2_0 expert pack, a model file), which is not in this tree")
    set_tests_properties(${name} PROPERTIES SKIP_REGULAR_EXPRESSION "SKIPPED: ")
  endif()
endfunction()
option(STRATA_BUILD_CONVERSATION_TESTS "Build standalone conversation cache tests" OFF)
option(STRATA_WERROR "Treat compiler warnings as errors" OFF)
# #2027: defined here, before the GPU section reads it to register the native-expert tests (it was defined at the
# native-experts section far below, so a first configure registered four tests fewer than the second)
option(STRATA_NATIVE_EXPERTS "Native (IQ) expert support through ggml-cpu" ON)

# MOD_PLAN item 93: every executable a registered test runs (its COMMAND target, or a $<TARGET_FILE:x> inside it) is
# recorded here, so the end of this file can make `strata_tests` - one target that builds exactly the test binaries
# (`all` also holds engines that a test build does not need, e.g. strata-poly, which does not compile on HIP) - and
# give every test its label (cpu / gpu / model).  The wrapper only records; the test is registered as before.
set_property(GLOBAL PROPERTY STRATA_TEST_EXES "")
function(add_test)
  _add_test(${ARGV})
  set(_cmd OFF)
  foreach(_a IN LISTS ARGV)
    if(_a STREQUAL "COMMAND")
      set(_cmd ON)
      continue()
    endif()
    if(_a MATCHES "^(NAME|WORKING_DIRECTORY|CONFIGURATIONS|COMMAND_EXPAND_LISTS)$")
      set(_cmd OFF)
    endif()
    if(_cmd)
      if(_a MATCHES "\\$<TARGET_FILE:([^>]+)>")
        set_property(GLOBAL APPEND PROPERTY STRATA_TEST_EXES "${CMAKE_MATCH_1}")
      elseif(_a MATCHES "^[A-Za-z0-9_.+-]+$")
        set_property(GLOBAL APPEND PROPERTY STRATA_TEST_EXES "${_a}")   # filtered by if(TARGET) at the end
      endif()
    endif()
  endforeach()
endfunction()

if(STRATA_BUILD_CONVERSATION_TESTS)
  enable_testing()
  add_executable(conversation_cache_test src/core/conversation_cache_test.cpp)
  target_include_directories(conversation_cache_test PRIVATE include)
  add_test(NAME conversation_cache_test COMMAND conversation_cache_test)
  add_executable(conversation_split_failure_test src/core/conversation_split_failure_test.cpp)
  target_include_directories(conversation_split_failure_test PRIVATE include)
  add_test(NAME conversation_split_failure_test COMMAND conversation_split_failure_test)
  add_executable(conversation_cache_publication_test src/core/conversation_cache_publication_test.cpp)
  target_include_directories(conversation_cache_publication_test PRIVATE include)
  add_test(NAME conversation_cache_publication_test COMMAND conversation_cache_publication_test)
  add_executable(conversation_memory_test src/core/conversation_memory_test.cpp src/core/conversation_memory.cpp)
  target_include_directories(conversation_memory_test PRIVATE include)
  add_test(NAME conversation_memory_test COMMAND conversation_memory_test)
  add_executable(conversation_file_test src/core/conversation_file_test.cpp src/core/conversation_file.cpp)
  target_include_directories(conversation_file_test PRIVATE include)
  add_test(NAME conversation_file_test COMMAND conversation_file_test)
  add_executable(session_save_reclaim_test src/core/session_save_reclaim_test.cpp src/core/conversation_file.cpp)
  target_include_directories(session_save_reclaim_test PRIVATE include)
  add_test(NAME session_save_reclaim_test COMMAND session_save_reclaim_test)
endif()

if(STRATA_HIP_GFX906)
  if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
    set(CMAKE_HIP_ARCHITECTURES gfx906 CACHE STRING "HIP architectures" FORCE)
  endif()
  enable_language(HIP)
  find_package(hip REQUIRED)
  find_package(hipblas REQUIRED)
  add_library(CUDA::cudart INTERFACE IMPORTED)
  target_link_libraries(CUDA::cudart INTERFACE hip::host)
  target_compile_definitions(CUDA::cudart INTERFACE STRATA_HIP_GFX906=1 __HIP_PLATFORM_AMD__=1)
  target_include_directories(CUDA::cudart BEFORE INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include/strata/platform/hip_compat)
  add_library(CUDA::cublas INTERFACE IMPORTED)
  target_link_libraries(CUDA::cublas INTERFACE roc::hipblas CUDA::cudart)
  set(CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES ${CMAKE_CURRENT_SOURCE_DIR}/include/strata/platform/hip_compat)
  include_directories(BEFORE ${CMAKE_CURRENT_SOURCE_DIR}/include/strata/platform/hip_compat)
  add_compile_definitions(STRATA_HIP_GFX906=1)
  message(STATUS "Strata: HIP (gfx906 compat) enabled, arch ${CMAKE_HIP_ARCHITECTURES}")
  set(_strata_gpu_runtime_target CUDA::cudart)
  set(_strata_gpu_blas_target CUDA::cublas)
  set(_strata_gpu_include_directories ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
elseif(STRATA_ENABLE_CUDA)
  # #585: CMake links CUDA code with the STATIC runtime by default, and the targets below also link CUDA::cudart (the
  # DLL's import library).  MSVC with a CUDA 12.x toolkit - the experimental Pascal/Volta build - then fails with
  # LNK1169 (every cudart symbol defined twice); GNU ld lets it pass.  That build links the shared runtime alone.  The
  # ready-made engine (CUDA 13, no STRATA_EXPERIMENTAL_SM60) is unchanged; -DCMAKE_CUDA_RUNTIME_LIBRARY overrides.
  if(MSVC AND STRATA_EXPERIMENTAL_SM60 AND NOT DEFINED CMAKE_CUDA_RUNTIME_LIBRARY)
    set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
  endif()
  # #4023: the default below has to be set BEFORE enable_language(CUDA): since CMake 3.18 that call fills an unset
  # CMAKE_CUDA_ARCHITECTURES with nvcc's own default (sm_75 for CUDA 13), so a test after it never saw "undefined" and
  # a build with no option was an sm_75 build.  -DCMAKE_CUDA_ARCHITECTURES and the CUDAARCHS environment variable win.
  set(_strata_cuda_arch_defaulted OFF)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
    if(STRATA_BUILD_DSV41)
      # #3935: the DeepSeek engine's own release shape (sm_86, sm_89, sm_120 + PTX 120, as packaging/build_dsv41_cuda.sh), so a hand
      # build of strata-dsv41 with no architecture runs on an RTX 30, 40 or 50 card; the Qwen engine's default below is unchanged
      set(CMAKE_CUDA_ARCHITECTURES "86-real;89-real;120" CACHE STRING "CUDA architectures")
    else()
      set(CMAKE_CUDA_ARCHITECTURES 120 CACHE STRING "CUDA architectures")
    endif()
    set(_strata_cuda_arch_defaulted ON)
  endif()
  enable_language(CUDA)
  # `enable_language(CUDA)` gives the .cu compile rules but NOT the imported targets, so `CUDA::cudart` has to
  # be brought in explicitly for the host-side tests that call cudaMalloc themselves.
  find_package(CUDAToolkit REQUIRED)
  option(STRATA_EXPERIMENTAL_SM60 "community build for GPUs below compute capability 7.5: Pascal sm_60, Volta sm_70 (#236)" OFF)
  if(_strata_cuda_arch_defaulted)
    # a recommendation, not a refusal: the release engine is built for 75;86;89;120, a hand build names its card
    message(WARNING "Strata: CMAKE_CUDA_ARCHITECTURES was not set, so this build is for ${CMAKE_CUDA_ARCHITECTURES} only (sm_120 = RTX 50). For another "
                    "card pass it: -DCMAKE_CUDA_ARCHITECTURES=native (the GPUs in this PC), 75 (RTX 20), 86 (RTX 30), "
                    "89 (RTX 40), or a list like \"86;120\".")
  endif()
  foreach(_a IN LISTS CMAKE_CUDA_ARCHITECTURES)
    string(REGEX REPLACE "-.*$" "" _base "${_a}")     # 120-real / 120-virtual are still 120
    # Turing port: developed and measured on sm_120 (RTX 50); the tf32 mma in the QSA scorer has a
    # portable fp32-FMA fallback, so RTX 20 (75), 30 (86), RTX 40 (89) and RTX 50 (120) build too.
    # Pre-sm_75 is refused.
    if(_base STREQUAL "native" OR _base STREQUAL "all" OR _base STREQUAL "all-major")
      continue()
    endif()
    # STRATA_EXPERIMENTAL_SM60: a Pascal (sm_60, GP100-class) or Volta (sm_70, V100 / Titan V, #236) build.
    # These sit below every architecture the kernels were written for, so two intrinsics are replaced below
    # their arch - `__dp4a` (6.1+) and `__nanosleep` (7.0+) - in include/strata/kernels/dp4a.hpp, which is
    # bit-exact for the first and merely a shorter pause for the second (sm_70 has both).  Community-tested,
    # not in the ready-made engine; RTX 20/30/40/50 cards must use the release engine instead.  It needs a CUDA
    # 12.x toolkit: CUDA 13 dropped sm_60 and sm_70 (nvcc fails CMake's compiler test with "compute_70").
    if(_base LESS 75 AND NOT STRATA_EXPERIMENTAL_SM60)
      message(FATAL_ERROR
        "Strata needs an NVIDIA GPU of compute capability 7.5 or newer (RTX 20 / 30 / 40 / 50 series), but "
        "CMAKE_CUDA_ARCHITECTURES is '${CMAKE_CUDA_ARCHITECTURES}'.  (A Pascal sm_60 or Volta sm_70 build is "
        "-DSTRATA_EXPERIMENTAL_SM60=ON; upstream does not support it.)")
    endif()
    if(_base LESS 52)
      message(FATAL_ERROR "CMAKE_CUDA_ARCHITECTURES '${CMAKE_CUDA_ARCHITECTURES}': even the experimental build "
                          "needs compute capability 5.2 (sm_52, Maxwell) or newer")
    endif()
    # Maxwell (sm_52, #3218): one reporter built and ran this on two Quadro M6000 (CUDA 12.x, Qwen3.8-Flash-Next
    # IQ1, about 22 t/s).  It has no native half-precision arithmetic, so it is slower per byte than Pascal; only
    # this opt-in build gets the floor.  Warn, do not refuse.
    if(_base LESS 60)
      message(WARNING "Building for sm_${_base} (Maxwell): community-tested on one reporter's Quadro M6000 only, "
                      "no native half-precision arithmetic, CUDA 12.x toolkit required (docs/OLDER_GPUS.md).")
    endif()
    # #220 / #224: RTX 50 engines built with CUDA 12.8 crashed in the prompt path on Linux (13.0 and newer did not)
    if(_base GREATER_EQUAL 120 AND CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13.0)
      message(WARNING "Building for sm_${_base} (RTX 50) with CUDA ${CMAKE_CUDA_COMPILER_VERSION}: engines built with "
                      "CUDA 12.8 crashed on long prompts on these cards (issues #220, #224). Use CUDA 13.0 or newer.")
    endif()
  endforeach()
  if(STRATA_EXPERIMENTAL_SM60)
    # every target sees it: the Pascal / Volta code paths (the Volta prompt attention, PR #600) are compiled into this
    # build only, so the ready-made engine (sm_75+) keeps exactly the code it had
    add_compile_definitions(STRATA_EXPERIMENTAL_SM60=1)
  endif()
  message(STATUS "Strata: CUDA enabled, arch ${CMAKE_CUDA_ARCHITECTURES}")
  set(_strata_gpu_runtime_target CUDA::cudart)
  set(_strata_gpu_blas_target CUDA::cublas)
  set(_strata_gpu_include_directories ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
elseif(STRATA_ENABLE_HIP)
  set(_strata_gpu_runtime_target strata_hip_runtime)
  set(_strata_gpu_blas_target ${STRATA_HIP_BLAS_TARGETS})
  set(_strata_gpu_include_directories ${STRATA_HIP_COMPAT_INCLUDE_DIR})
endif()

# Warnings live on an INTERFACE target the project's own code links, NOT in add_compile_options: applied
# globally they would also hit FetchContent'd Catch2, whose -W4 warnings are not this project's to fix and
# whose /WX failures would be indistinguishable from our own.
#
# Every flag is guarded by COMPILE_LANGUAGE:CXX.  Without that guard nvcc receives bare `/W4 /utf-8` and dies
# with "A single input file is required for a non-link phase" - it parses them as inputs rather than host
# flags.  Host flags for CUDA must go through -Xcompiler, which is what COMPILE_LANGUAGE:CUDA does below.
add_library(strata_warnings INTERFACE)
target_compile_options(strata_warnings INTERFACE
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/W4>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/utf-8>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Wall>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Wextra>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=/W4>
  $<$<COMPILE_LANGUAGE:HIP>:-Wall>
  $<$<COMPILE_LANGUAGE:HIP>:-Wextra>)
if(STRATA_WERROR)
  target_compile_options(strata_warnings INTERFACE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/WX>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Werror>
    $<$<COMPILE_LANGUAGE:HIP>:-Werror>)
endif()

# ---- strata_artifact -------------------------------------------------------
# Header-only, and that is a deliberate property rather than an unfinished split: the GGUF reader and the
# scalar dequantizers hold no state worth hiding, and a header-only boundary cannot introduce a
# duplicate-symbol or missing-declaration bug into code that is already validated against the real artifact.
add_library(strata_artifact INTERFACE)
target_include_directories(strata_artifact INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(strata_artifact INTERFACE strata_warnings)

add_executable(strata-gguf src/artifact/gguf_reader.cpp)
target_link_libraries(strata-gguf PRIVATE strata_artifact)

add_executable(strata-dequant src/artifact/dequant.cpp)
target_link_libraries(strata-dequant PRIVATE strata_artifact)
# this file is now nothing but the CLI entry point, and its inherited guard spells that as a "selftest"
target_compile_definitions(strata-dequant PRIVATE STRATA_DEQUANT_SELFTEST)
if(STRATA_BUILD_TESTS)
  add_executable(batch_telemetry_test src/core/batch_telemetry_test.cpp)
  target_include_directories(batch_telemetry_test PRIVATE include)
  add_test(NAME batch_telemetry_test COMMAND batch_telemetry_test)
  # LEADS.md Part U U7: the integer re-association of STRATA_VERIFY_GEMV_CHAINS on the host (no GPU)
  add_executable(rdna_chain_split_test tests/core/rdna_chain_split_test.cpp)
  target_include_directories(rdna_chain_split_test PRIVATE include)
  add_test(NAME rdna_chain_split_test COMMAND rdna_chain_split_test)
  # #5718 follow-up: the stall report's list of GPU streams a host may wait on, and its lines (faked queries, no GPU)
  add_executable(stream_watch_test tests/core/stream_watch_test.cpp)
  target_include_directories(stream_watch_test PRIVATE include)
  add_test(NAME stream_watch_test COMMAND stream_watch_test)
  # LEADS.md Part U U3: the served-path census counters of dispatch_stats.hpp (default off, hits / declines, merged names; one process a mode)
  add_executable(dispatch_served_test tests/core/dispatch_served_test.cpp)
  target_include_directories(dispatch_served_test PRIVATE include)
  foreach(mode off on report stats0)
    add_test(NAME dispatch_served_test_${mode} COMMAND dispatch_served_test ${mode})
  endforeach()
  # AMD on Linux: how long the driver paused this process's GPU work (a fake KFD tree; the stall and request lines)
  add_executable(gpu_pause_time_test tests/core/gpu_pause_time_test.cpp)
  target_include_directories(gpu_pause_time_test PRIVATE include)
  add_test(NAME gpu_pause_time_test COMMAND gpu_pause_time_test)
  add_executable(logit_bias_test src/core/logit_bias_test.cpp)
  target_include_directories(logit_bias_test PRIVATE include)
  add_test(NAME logit_bias_test COMMAND logit_bias_test)
  # the reader refuses a duplicate tensor name at open, naming it (a synthetic GGUF: no model, no GPU)
  add_executable(gguf_reader_test src/artifact/gguf_reader_test.cpp)
  target_link_libraries(gguf_reader_test PRIVATE strata_artifact)
  add_test(NAME gguf_reader_test COMMAND gguf_reader_test)
  # a split model's shards and their joint view: missing shard, split keys, duplicates, truncation (synthetic)
  add_executable(gguf_split_test tests/core/gguf_split_test.cpp)
  target_link_libraries(gguf_split_test PRIVATE strata_artifact)
  add_test(NAME gguf_split_test COMMAND gguf_split_test)
  # the model families (qwen4exp, qwen35moe): the guards, the geometry from metadata, the layout tables (synthetic)
  add_executable(model_family_test tests/core/model_family_test.cpp)
  target_link_libraries(model_family_test PRIVATE strata_artifact)
  add_test(NAME model_family_test COMMAND model_family_test)
  # how --batch cuts a prompt read into pieces (a layer split with no slot decoding must still reach a BYIELD)
  add_executable(batch_read_test tests/program/batch_read_test.cpp)
  target_include_directories(batch_read_test PRIVATE include)
  add_test(NAME batch_read_test COMMAND batch_read_test)
  # the model's geometry from its metadata, and the check against the kernels' compiled shape (synthetic)
  add_executable(gguf_geometry_test tests/core/gguf_geometry_test.cpp)
  target_link_libraries(gguf_geometry_test PRIVATE strata_artifact)
  add_test(NAME gguf_geometry_test COMMAND gguf_geometry_test)

  # the hipBLASLt tuning header's architecture gate: RDNA4 siblings share solution IDs, RDNA3 siblings share
  # theirs, cross-family pairs and version mismatches stay rejected (synthetic tables: no model, no GPU)
  add_executable(tuning_header_arch_family_test tests/prefill/tuning_header_arch_family_test.cpp)
  target_include_directories(tuning_header_arch_family_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/prefill")
  add_test(NAME tuning_header_arch_family_test COMMAND tuning_header_arch_family_test)

  # the hipBLASLt policy layer (LEADS.md Part T T2 / T3 / T4): table lookup miss / strict / nearest, heuristic selection and the
  # warm-up plan against fake backends (host only; the HIP adapters in src/prefill/gemm.cu are box-only)
  add_executable(hipblaslt_policy_test tests/prefill/hipblaslt_policy_test.cpp)
  target_include_directories(hipblaslt_policy_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/prefill")
  target_compile_definitions(hipblaslt_policy_test PRIVATE STRATA_TEST_TABLE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tools/hip")
  add_test(NAME hipblaslt_policy_test COMMAND hipblaslt_policy_test)

  # the auto layer split's minimum stage size (#1616): header-only rule, no GPU
  add_executable(split_rules_test tests/program/split_rules_test.cpp)
  target_include_directories(split_rules_test PRIVATE include)
  add_test(NAME split_rules_test COMMAND split_rules_test)

  # #3797: the out-of-memory report at start (per card free/total, the largest other programs): the text is a pure
  # function; the driver query (NVML, loaded at run time) is only checked to be safe to call. No GPU needed.
  add_executable(gpu_report_test tests/program/gpu_report_test.cpp)
  target_include_directories(gpu_report_test PRIVATE include)
  target_link_libraries(gpu_report_test PRIVATE ${CMAKE_DL_LIBS})
  add_test(NAME gpu_report_test COMMAND gpu_report_test)

  # #3702: the later-stage reserve of the layer split search (header-only arithmetic, pinned against the old expression)
  add_executable(stage_reserve_test tests/program/stage_reserve_test.cpp)
  target_include_directories(stage_reserve_test PRIVATE include)
  add_test(NAME stage_reserve_test COMMAND stage_reserve_test)
  # STRATA_VRAM_CALIB (upstream PR #5691): the measured VRAM reserve's header-only arithmetic, no GPU
  add_executable(vram_calib_test tests/program/vram_calib_test.cpp)
  target_include_directories(vram_calib_test PRIVATE include)
  add_test(NAME vram_calib_test COMMAND vram_calib_test)

  # the layer split's spill walk (header-only arithmetic: who is short, which step comes next)
  add_executable(split_walk_test tests/program/split_walk_test.cpp)
  target_include_directories(split_walk_test PRIVATE include)
  add_test(NAME split_walk_test COMMAND split_walk_test)

  # the prompt planner's host-memory model (#2824): header-only, no GPU
  add_executable(prefill_plan_test tests/program/prefill_plan_test.cpp)
  target_include_directories(prefill_plan_test PRIVATE include)
  add_test(NAME prefill_plan_test COMMAND prefill_plan_test)

  # the default CPU prefill share is not armed when every expert is resident (#1595): header-only rule, no GPU
  add_executable(share_rules_test tests/prefill/share_rules_test.cpp)
  target_include_directories(share_rules_test PRIVATE include)
  add_test(NAME share_rules_test COMMAND share_rules_test)

  # STRATA_SELECT_TWO_PASS: the bound between the single-pass and 3xTF32 QSA block scores and the cut-off rule that
  # keeps the selection (header-only, no GPU)
  add_executable(qsa_two_pass_test tests/prefill/qsa_two_pass_test.cpp)
  target_include_directories(qsa_two_pass_test PRIVATE include)
  add_test(NAME qsa_two_pass_test COMMAND qsa_two_pass_test)
  # STRATA_SELECT_TWO_PASS: the request's parse and the line it prints once where the scorer cannot run (no GPU)
  add_executable(qsa_two_pass_status_test tests/prefill/qsa_two_pass_status_test.cpp)
  target_include_directories(qsa_two_pass_status_test PRIVATE include)
  add_test(NAME qsa_two_pass_status_test COMMAND qsa_two_pass_status_test
           "${CMAKE_CURRENT_BINARY_DIR}/qsa_two_pass_status_test.log")
           
  # STRATA_PREFILL_ROUTED_STREAM: the prompt stream's issuer walk and route gate, on a simulated link and consumer
  # (header-only, no GPU)
  add_executable(routed_stream_test tests/prefill/routed_stream_test.cpp)
  target_include_directories(routed_stream_test PRIVATE include)
  target_link_libraries(routed_stream_test PRIVATE Threads::Threads)
  add_test(NAME routed_stream_test COMMAND routed_stream_test)

  # PR #4006: STRATA_PREFILL_TIMING does not record a mark in the phase already running (header-only, no GPU)
  add_executable(timer_marks_test tests/prefill/timer_marks_test.cpp)
  target_include_directories(timer_marks_test PRIVATE include)
  add_test(NAME timer_marks_test COMMAND timer_marks_test)

  # STRATA_STOP_LAYERS (LEADS.md Part H): the prompt read polls a Stop between layers (header-only, no GPU)
  add_executable(stop_rule_test tests/prefill/stop_rule_test.cpp)
  target_include_directories(stop_rule_test PRIVATE include)
  add_test(NAME stop_rule_test COMMAND stop_rule_test)
  add_executable(pf_ahead_rule_test tests/prefill/pf_ahead_rule_test.cpp)   # STRATA_PF_AHEAD_DEPTH=2 (MOD_PLAN.md item 47)
  target_include_directories(pf_ahead_rule_test PRIVATE include)
  add_test(NAME pf_ahead_rule_test COMMAND pf_ahead_rule_test)
  add_executable(combine_write_rule_test tests/prefill/combine_write_rule_test.cpp)   # T-630: STRATA_PF_COMBINE_WRITE vs STRATA_PF_HC_REGION
  target_include_directories(combine_write_rule_test PRIVATE include)
  add_test(NAME combine_write_rule_test COMMAND combine_write_rule_test)

  # PR #5108: the MMQ row table's over-read margin follows the backend tile bound; every fixup read stays inside (header-only, no GPU)
  add_executable(mmq_ids_margin_test tests/prefill/mmq_ids_margin_test.cpp)
  target_include_directories(mmq_ids_margin_test PRIVATE include)
  add_test(NAME mmq_ids_margin_test COMMAND mmq_ids_margin_test)

  # PR #4844: the adaptive tier's copy-in range across serial, pipelined and drained rounds (header-only, no GPU)
  add_executable(adaptive_range_test tests/program/adaptive_range_test.cpp)
  target_include_directories(adaptive_range_test PRIVATE include)
  add_test(NAME adaptive_range_test COMMAND adaptive_range_test)

  # MOD_PLAN 16 A7 (STRATA_PROMO_CHUNK): chunked, cancellable promotions of the async adaptive tier (header-only, no GPU)
  add_executable(promo_chunk_test tests/program/promo_chunk_test.cpp)
  target_include_directories(promo_chunk_test PRIVATE include)
  add_test(NAME promo_chunk_test COMMAND promo_chunk_test)

  # MOD_PLAN 11 items 3-4: the adaptive tier's seed at a request's start, per-domain profile and conversation working set
  # (STRATA_DOMAIN_PROFILES, STRATA_CONV_WORKSET; header-only, no GPU)
  add_executable(expert_seed_test tests/program/expert_seed_test.cpp)
  target_include_directories(expert_seed_test PRIVATE include)
  add_test(NAME expert_seed_test COMMAND expert_seed_test)

  # LEADS.md Part Q5: STRATA_MTP_KV_FP16, the drafter's K/V format rule (header-only, no GPU)
  add_executable(mtp_kv_policy_test tests/core/mtp_kv_policy_test.cpp)
  target_include_directories(mtp_kv_policy_test PRIVATE include)
  add_test(NAME mtp_kv_policy_test COMMAND mtp_kv_policy_test)

  # LEADS.md Part Q2: STRATA_PROMPT_TAIL, the last prompt chunk's routing seeds the decode tier (header-only, no GPU)
  add_executable(prompt_tail_test tests/program/prompt_tail_test.cpp)
  target_include_directories(prompt_tail_test PRIVATE include)
  add_test(NAME prompt_tail_test COMMAND prompt_tail_test)

  # MOD_PLAN F13: which verify windows may take STRATA_ROUTE_PRIOR's bonus (STRATA_ROUTE_PRIOR_SCOPE: think / tool call / code fence state; header-only, no GPU)
  add_executable(route_prior_scope_test tests/program/route_prior_scope_test.cpp)
  target_include_directories(route_prior_scope_test PRIVATE include)
  add_test(NAME route_prior_scope_test COMMAND route_prior_scope_test)

  # MOD_PLAN 17.1: STRATA_ROUTE_PRIOR's bonus only in lookup (suffix-draft) windows (STRATA_ROUTE_PRIOR_AUTO; header-only, no GPU)
  add_executable(route_prior_auto_test tests/program/route_prior_auto_test.cpp)
  target_include_directories(route_prior_auto_test PRIVATE include)
  add_test(NAME route_prior_auto_test COMMAND route_prior_auto_test)

  # MOD_PLAN 28 / A4: the deferral's heavy rule, rank guard and pool split with STRATA_VERIFY_DEFER_CPU_FOLD (header-only, no GPU)
  add_executable(defer_rank_test tests/core/defer_rank_test.cpp)
  target_include_directories(defer_rank_test PRIVATE include)
  add_test(NAME defer_rank_test COMMAND defer_rank_test)

  # MOD_PLAN 17.1 note: STRATA_VERIFY_DEFER_AUTO, which verify windows defer and the rank guard they stage (header-only, no GPU)
  add_executable(defer_auto_test tests/core/defer_auto_test.cpp)
  target_include_directories(defer_auto_test PRIVATE include)
  add_test(NAME defer_auto_test COMMAND defer_auto_test)

  # MOD_PLAN item 39: the disk tier's key, index, choice, eviction policy and size cap, and a write/read round trip on
  # a temporary folder - no GPU, no CUDA (here, not with the GPU targets, so a CPU-only build runs it too)
  add_executable(conversation_disk_tier_test tests/core/conversation_disk_tier_test.cpp src/core/conversation_disk_tier.cpp
                 src/core/conversation_file.cpp)
  target_include_directories(conversation_disk_tier_test PRIVATE include)
  target_link_libraries(conversation_disk_tier_test PRIVATE Threads::Threads)
  add_test(NAME conversation_disk_tier_test COMMAND conversation_disk_tier_test)
  set_tests_properties(conversation_disk_tier_test PROPERTIES TIMEOUT 60)

  # MOD_PLAN 16b disk-key: every STRATA_* string in src/ and include/ is classified in src/core/conversation_disk_env.def (a new switch
  # without a line fails), and the class and the disk tier's key agree - no GPU, no model
  add_executable(conversation_disk_env_test tests/core/conversation_disk_env_test.cpp src/core/conversation_disk_tier.cpp
                 src/core/conversation_file.cpp)
  target_include_directories(conversation_disk_env_test PRIVATE include)
  target_compile_definitions(conversation_disk_env_test PRIVATE STRATA_SRC_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(conversation_disk_env_test PRIVATE Threads::Threads)
  add_test(NAME conversation_disk_env_test COMMAND conversation_disk_env_test)
  set_tests_properties(conversation_disk_env_test PROPERTIES TIMEOUT 60)

  # MOD_PLAN "Project features discovered" item 1: the once-only "strata switch:" lines (format, once per kind, threads; header-only, no GPU)
  add_executable(switch_report_test tests/core/switch_report_test.cpp)
  target_include_directories(switch_report_test PRIVATE include)
  target_link_libraries(switch_report_test PRIVATE Threads::Threads)
  add_test(NAME switch_report_test COMMAND switch_report_test)

  # MOD_PLAN Phase 15 F14: host proof that the Q2_0 down row on 4 lanes keeps the 16-lane tree's bits (the sub4 kernel's sum order
  # modelled on the host), tied to the kernel source by a text guard; no GPU, no model
  add_executable(gpu_rewrite_parity_test tests/core/gpu_rewrite_parity_test.cpp)
  target_compile_definitions(gpu_rewrite_parity_test PRIVATE STRATA_SRC_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  add_test(NAME gpu_rewrite_parity_test COMMAND gpu_rewrite_parity_test)

  # MOD_PLAN A19: the learned thinking stop's host side (STRATA_HIDDEN_DUMP / STRATA_THINK_PROBE: settings, check points, stop
  # rule, probe file, dump file bytes; header-only, no GPU)
  add_executable(think_probe_test tests/program/think_probe_test.cpp)
  target_include_directories(think_probe_test PRIVATE include)
  add_test(NAME think_probe_test COMMAND think_probe_test)

  # P0.1 (lite): STRATA_MANIFEST, the machine-readable record of the selected paths, tensor formats, engine and budgets (header-only, no GPU)
  add_executable(run_manifest_test tests/core/run_manifest_test.cpp)
  target_include_directories(run_manifest_test PRIVATE include)
  add_test(NAME run_manifest_test COMMAND run_manifest_test)

  # the Windows HIP auto prefill chunk cap (#1630) and the commit-limit verdict (#1607): header-only, no GPU
  add_executable(host_limits_test tests/platform/host_limits_test.cpp)
  target_include_directories(host_limits_test PRIVATE include)
  add_test(NAME host_limits_test COMMAND host_limits_test)
  # #4733: an engine started at Low I/O priority goes back to Normal (Windows; else skips)
  add_executable(io_priority_test tests/platform/io_priority_test.cpp src/platform/io_priority.cpp)
  target_include_directories(io_priority_test PRIVATE include)
  add_test(NAME io_priority_test COMMAND io_priority_test)
  set_tests_properties(io_priority_test PROPERTIES SKIP_RETURN_CODE 77)
endif()

# ---- strata_plan ----------------------------------------------------------
# Also header-only.  A "planner" that hides state would be one whose decision is not inspectable, and the
# whole point of P1.S9 is that the decision is arithmetic you can check by hand.
add_library(strata_plan INTERFACE)
target_include_directories(strata_plan INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(strata_plan INTERFACE strata_warnings)

add_executable(strata-plan src/plan/plan_main.cpp)
target_link_libraries(strata-plan PRIVATE strata_plan)

# ---- strata_core (GPU runtime) ---------------------------------------------
# Only built when a GPU backend is on, so the Phase 1 targets keep working without a toolkit.
if(STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP)
  add_library(strata_core STATIC src/core/device.cu src/core/pinned.cu src/platform/memory.cpp src/platform/io_priority.cpp src/platform/mem_pressure.cpp src/core/graph.cpp src/core/weights.cpp
                               src/core/layout.cpp)
  target_include_directories(strata_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  # the DFlash2 drafter (src/core/dflash2.cpp, src/kernels/cuda/dflash2.cu) exists in the CUDA and HIP builds; the Metal and SYCL builds compile without it
  target_compile_definitions(strata_core PUBLIC STRATA_HAVE_DFLASH2=1)
  if(STRATA_ENABLE_CUDA AND STRATA_EXPERIMENTAL_SM60)
    # the runtime device check (src/core/device.cu) admits the cards this build was made for (#236)
    target_compile_definitions(strata_core PRIVATE STRATA_EXPERIMENTAL_SM60=1)
  endif()
  # The selected runtime is PUBLIC because graph.cpp is a HOST translation unit that calls cudaGraphLaunch and
  # cudaEventQuery: the .cu sources get cudart through the CUDA language rules, a .cpp does not, and the
  # linker error ("unresolved external symbol cudaGraphInstantiate") names the function rather than the cause.
  target_link_libraries(strata_core PUBLIC strata_plan strata_warnings ${_strata_gpu_runtime_target})

  add_executable(strata-device src/core/device_main.cpp)
  target_link_libraries(strata-device PRIVATE strata_core)

  add_executable(strata-load src/core/load_main.cpp)
  target_link_libraries(strata-load PRIVATE strata_core strata_kernels)

  add_executable(strata-concurrent src/core/concurrent_main.cpp)
  target_include_directories(strata-concurrent PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(strata-concurrent PRIVATE strata_core strata_kernels ${_strata_gpu_runtime_target})

  add_executable(strata-overlap src/core/overlap_main.cpp)
  # a .cpp that calls cudaMemcpyAsync itself needs the toolkit headers and cudart explicitly
  target_include_directories(strata-overlap PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(strata-overlap PRIVATE strata_core strata_kernels ${_strata_gpu_runtime_target})

  # The load test needs the 34 GB artifact, so it is registered ONLY where that artifact exists.  A test that
  # silently skips is a test that stops running; an absent registration is visible in the configure output.
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/pack/full/experts.bin)
    add_test(NAME expert_arena_load
             COMMAND strata-load --file ${CMAKE_CURRENT_SOURCE_DIR}/pack/full/experts.bin --layers 1)
    set_tests_properties(expert_arena_load PROPERTIES PASS_REGULAR_EXPRESSION "per-layer checksums")
  else()
    message(STATUS "strata: pack/full/experts.bin absent - the expert arena load test is NOT registered")
  endif()

  # ---- strata_kernels (P2.S2) ----
  # Naive first, each with a parity test against a reference that was itself validated against ggml.  The
  # kernels link `strata_artifact` for the scalar dequantizers, because using the VALIDATED scalar path as the
  # reference is the whole point - a kernel checked against another copy of itself proves nothing.
  add_library(strata_kernels STATIC src/kernels/cuda/dequant_s2.cu src/kernels/cuda/s2_gemv.cu
                          src/kernels/cuda/s_gemv.cu
                          src/kernels/cuda/s_gemv_pair.cu
                          src/kernels/cuda/s2_gemv_quads.cu
                          src/kernels/cuda/s2_gemv_fast.cu
                          src/kernels/cuda/router_top10.cu
                          src/kernels/cuda/quantize_act.cu
                          src/kernels/cuda/rope.cu
                          src/kernels/cuda/sampler.cu
                          src/kernels/cuda/s2_gemv_q8.cu
    src/kernels/cuda/s2_expert_grouped.cu
                          src/kernels/cuda/shared_expert.cu
                          src/kernels/cuda/gr.cu
                          src/kernels/cuda/gdn.cu
                          src/kernels/cuda/qsa.cu
                          src/kernels/cuda/elementwise.cu
                          src/kernels/cuda/bf16_gemv.cu
                          src/kernels/cuda/native_mmvq.cu
                          src/kernels/cuda/head_wide.cu
                          src/kernels/cuda/head_shortlist.cu
                          src/kernels/cuda/route_plan.cu
                          src/kernels/cuda/native_bf16.cu
                          src/kernels/cuda/native_gr_norm.cu
                          src/kernels/cuda/native_moe.cu
                          src/kernels/cuda/native_gdn.cu
                          src/kernels/cuda/native_gr_postops.cu
                          src/kernels/cuda/native_router.cu
                          src/kernels/cuda/route_prior.cu
                          src/kernels/cuda/native_gdn_preprocess.cu
                          src/kernels/cuda/native_qsa.cu
                          src/kernels/cuda/native_rope.cu
                          src/kernels/cuda/native_ple_postops.cu
                          src/kernels/cuda/native_flash_attn.cu
                          src/kernels/cuda/bfla.cu
                          src/kernels/cuda/native_qsa_indexer.cu
                          src/kernels/cuda/native_qsa_score.cu
                          src/kernels/cuda/ple.cu
                          src/kernels/cuda/kv_q8.cu
                          src/kernels/cuda/kv_stream.cu
                          src/kernels/cuda/kv_q4.cu
                          src/kernels/cuda/fused_gr.cu
                          src/kernels/cuda/cvec.cu
                          src/kernels/cuda/qsa_decode_attn.cu
                          src/kernels/cuda/qsa_decode_attn_wmma.cu
                          src/kernels/cuda/qsa_prompt_attn.cu
                          src/kernels/cuda/fused_gdn.cu
                          src/kernels/cuda/dequant_bf16.cu
                          src/kernels/cuda/qsa_select.cu
                          src/kernels/cuda/qsa_pattn.cu
                          src/kernels/cuda/verify_kernels.cu
                          src/kernels/cuda/subfit_apply.cu     # LEADS.md HotRod substitute fit (STRATA_SUBFIT_APPLY)
                          src/kernels/cuda/subfit_capture.cu   # ... its probe / shadow captures (STRATA_SUBFIT_LOG / _LEARN)
                          src/kernels/cuda/dflash2.cu
                          src/kernels/cuda/iq_kernels.cu
                          src/kernels/ngram.cpp
                          src/ngram/ple_reader.cpp
                          src/platform/direct_file.cpp)
  target_link_libraries(strata_kernels PUBLIC strata_core strata_artifact)
  if(STRATA_ATTN_KV_PREFETCH)   # LEADS.md Part U U8: compiles attn_chunk_pf_kernel (off: nothing new is built)
    target_compile_definitions(strata_kernels PRIVATE STRATA_ATTN_KV_PREFETCH=1)
  endif()
  # pancake, opt-in kernels: STRATA_TEAL / _TEAL_UNION / _DOWN_T / _LQER (ffn_sparse.cu)
  target_sources(strata_kernels PRIVATE src/kernels/cuda/ffn_sparse.cu)
  target_sources(strata_kernels PRIVATE src/kernels/cuda/rkv.cu)   # STRATA_RKV
  target_sources(strata_kernels PRIVATE src/kernels/cuda/xattn.cu)   # STRATA_XATTN
  # pancake: the RDNA kernels (DPP / permlanex16 / sudot4) build on wave32 HIP only; CUDA and gfx906 builds take their
  # "not available" answers from rdna_stub.cpp (MOD_PLAN 95b; tools/pancake/check_stubs.py keeps it in step with the headers)
  if(STRATA_ENABLE_HIP)
    target_sources(strata_kernels PRIVATE src/kernels/cuda/rdna_gr.cu src/kernels/cuda/rdna_mmvq.cu)
  else()
    target_sources(strata_kernels PRIVATE src/kernels/cuda/rdna_stub.cpp)
  endif()
  # pancake-strata: basalt's Q5_K head kernels (q5k_head.cu: the head GEMV bitwise equal to native_mmvq, its fused
  # top-1, and the 2-bit proxy two-stage top-1), CUDA builds; STRATA_HAVE_Q5K_HEAD tells the callers
  if(STRATA_ENABLE_CUDA AND NOT STRATA_ENABLE_HIP AND NOT STRATA_HIP_GFX906)
    target_sources(strata_kernels PRIVATE src/kernels/cuda/q5k_head.cu)
    target_compile_definitions(strata_kernels PUBLIC STRATA_HAVE_Q5K_HEAD=1)
    add_executable(q5k_head_test src/kernels/cuda/q5k_head_test.cu)
    target_include_directories(q5k_head_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(q5k_head_test PRIVATE strata_kernels)
    # pancake-strata: specialized head kernels per head format of the Flash-Next files (IQ4_XS, Q6_K), basalt's design
    target_sources(strata_kernels PRIVATE src/kernels/cuda/head_fmt.cu)
    add_executable(head_fmt_test src/kernels/cuda/head_fmt_test.cu)
    target_include_directories(head_fmt_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(head_fmt_test PRIVATE strata_kernels)
    # MOD_PLAN.md section 6 item 17 part 18 (STRATA_HEAD_ARGMAX_FUSED): the fused head pick, bitwise vs native_mmvq + argmax_rows
    add_executable(head_argmax_parity src/kernels/cuda/head_argmax_parity.cu)
    target_include_directories(head_argmax_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(head_argmax_parity PRIVATE strata_kernels)
    add_test(NAME head_argmax_parity COMMAND head_argmax_parity)
    set_tests_properties(head_argmax_parity PROPERTIES SKIP_RETURN_CODE 77)
    # item 38 STRATA_HEAD_SHORTLIST_GATHER: the gathered IQ4_XS head vs the full head + mask, bitwise (card needed)
    add_executable(head_gather_parity src/kernels/cuda/head_gather_parity.cu)
    target_include_directories(head_gather_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(head_gather_parity PRIVATE strata_kernels)
    add_test(NAME head_gather_parity COMMAND head_gather_parity)
    set_tests_properties(head_gather_parity PROPERTIES SKIP_RETURN_CODE 77)
  endif()
  # MOD_PLAN.md section 6 item 17 part 18: the head-format GEMVs on HIP, for STRATA_HEAD_ARGMAX_FUSED (opt-in build switch;
  # run head_argmax_parity on the card - bitwise vs native_mmvq - before setting the env switch)
  option(STRATA_HIP_HEAD_FMT "Build head_fmt.cu on HIP (STRATA_HEAD_ARGMAX_FUSED)" OFF)
  if(STRATA_ENABLE_HIP AND STRATA_HIP_HEAD_FMT AND NOT STRATA_HIP_GFX906)
    set_source_files_properties(src/kernels/cuda/head_fmt.cu src/kernels/cuda/head_argmax_parity.cu src/kernels/cuda/head_gather_parity.cu PROPERTIES LANGUAGE HIP)
    target_sources(strata_kernels PRIVATE src/kernels/cuda/head_fmt.cu)
    target_compile_definitions(strata_kernels PUBLIC STRATA_HAVE_HEAD_FMT=1)
    add_executable(head_argmax_parity src/kernels/cuda/head_argmax_parity.cu)
    target_include_directories(head_argmax_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(head_argmax_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME head_argmax_parity COMMAND head_argmax_parity)
    set_tests_properties(head_argmax_parity PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(head_gather_parity src/kernels/cuda/head_gather_parity.cu)
    target_include_directories(head_gather_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(head_gather_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME head_gather_parity COMMAND head_gather_parity)
    set_tests_properties(head_gather_parity PROPERTIES SKIP_RETURN_CODE 77)
  endif()
  # LEADS.md "LongSpec/Hybrid Tree" (STRATA_ATTN_QMAJOR): the decode attention parity harness on HIP too (the CUDA build
  # registers it as qsa_merge_daily_parity*): chunk kernel 2 and the production entry with the query-major launch on
  if(STRATA_ENABLE_HIP AND STRATA_BUILD_TESTS AND NOT STRATA_HIP_GFX906)
    add_executable(qsa_qmajor_parity src/kernels/qsa_merge_daily_parity.cpp)
    target_include_directories(qsa_qmajor_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(qsa_qmajor_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME qsa_qmajor_parity COMMAND qsa_qmajor_parity)
    set_tests_properties(qsa_qmajor_parity PROPERTIES ENVIRONMENT "STRATA_ATTN_QMAJOR=1" SKIP_RETURN_CODE 77)
    # LEADS.md Part V #13 (STRATA_ATTN_SPLIT_OCC): the production entries with the split target = workgroups resident at once, bitwise against the reference
    add_test(NAME qsa_split_occ_parity COMMAND qsa_qmajor_parity)
    set_tests_properties(qsa_split_occ_parity PROPERTIES ENVIRONMENT "STRATA_ATTN_SPLIT_OCC=1" SKIP_RETURN_CODE 77)
  endif()
  # Exact gfx1100 prompt scorer (PR1825 method port): optional standalone test,
  # also available where the published source omits tests/.
  option(STRATA_PARITY_GFX1100_QSA_SCORES "Build the exact gfx1100 QSA score/ID check" OFF)
  if(STRATA_ENABLE_HIP AND (STRATA_BUILD_TESTS OR STRATA_PARITY_GFX1100_QSA_SCORES))
    set_source_files_properties(src/kernels/cuda/qsa_scores_gfx1100_test.cu
                                src/kernels/qsa_scores_gfx1100_parity.cpp PROPERTIES LANGUAGE HIP)
    add_executable(qsa_scores_gfx1100_parity src/kernels/qsa_scores_gfx1100_parity.cpp
                                           src/kernels/cuda/qsa_scores_gfx1100_test.cu)
    target_include_directories(qsa_scores_gfx1100_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(qsa_scores_gfx1100_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    enable_testing()
    add_test(NAME qsa_scores_gfx1100_parity COMMAND qsa_scores_gfx1100_parity --full)
    set_tests_properties(qsa_scores_gfx1100_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180
      ENVIRONMENT "STRATA_SCORES_THREAD=1;STRATA_SCORES_THREAD_TRACE=1")
  endif()
  # pancake: the fused prompt attention (bfla.cu, gfx11 WMMA; STRATA_BFLA_DENSE exact, STRATA_BFLA_SPARSE lossy) against
  # an FP64 reference, its selection against a host copy of the rule, and a microbench (--bench); GPU, synthetic, no
  # model.  HIP wave32 only (CUDA has the stubs).  With the tests.
  if(STRATA_BUILD_TESTS AND STRATA_ENABLE_HIP AND NOT STRATA_HIP_GFX906)
    add_executable(bfla_test src/kernels/cuda/bfla_test.cu)
    target_include_directories(bfla_test PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(bfla_test PRIVATE strata_kernels ${_strata_gpu_runtime_target} ${STRATA_HIP_BLAS_TARGETS})
    enable_testing()
    add_test(NAME bfla_test COMMAND bfla_test)
    set_tests_properties(bfla_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  endif()
  # LEADS.md HotRod substitute fit: subfit_apply (+ the table allocation) against a CPU reference in modes all / dynamic / flip and at
  # 512 and 256 experts per layer (GPU, synthetic, no model; label gpu; skips with 77 without a device).  CUDA and HIP.
  if(STRATA_BUILD_TESTS)
    add_executable(subfit_apply_test tests/cuda/subfit_apply_test.cu)
    target_include_directories(subfit_apply_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories})
    target_link_libraries(subfit_apply_test PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME subfit_apply_test COMMAND subfit_apply_test)
    set_tests_properties(subfit_apply_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  endif()
  # perf-review D-1: the tensor-core prompt attention vs the FP32 kernel and FP64 (GPU, synthetic, no model); with
  # the tests, or alone with -DSTRATA_PARITY_PROMPT_ATTN=ON.  CUDA only: HIP compiles the tensor-core kernel out.
  if((STRATA_BUILD_TESTS OR STRATA_PARITY_PROMPT_ATTN) AND STRATA_ENABLE_CUDA)
    add_executable(qsa_prompt_attn_parity src/kernels/qsa_prompt_attn_parity.cpp)
    target_include_directories(qsa_prompt_attn_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_prompt_attn_parity PRIVATE strata_kernels CUDA::cudart)
  endif()
  # PR #3943: STRATA_PATTN_SM60's score and value kernels against the decode kernels' output (the Daily's chunk kernel and
  # the merge), bitwise, on random int8 K/V (GPU, synthetic, no model).  Only in the experimental sm_60 build; it skips
  # (77) on a build without the kernels.
  if(STRATA_BUILD_TESTS AND STRATA_ENABLE_CUDA AND STRATA_EXPERIMENTAL_SM60)
    add_executable(qsa_pattn_parity src/kernels/qsa_pattn_parity.cpp)
    target_include_directories(qsa_pattn_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_pattn_parity PRIVATE strata_kernels CUDA::cudart)
    add_test(NAME qsa_pattn_parity COMMAND qsa_pattn_parity)
    set_tests_properties(qsa_pattn_parity PROPERTIES SKIP_RETURN_CODE 77)
  endif()
  # PR #3820: STRATA_SELECT_LONG's multi-CTA top-k and shuffle-free decode scorer against qsa_block_topk and
  # qsa_block_scores, bitwise, on random scores (GPU, synthetic, no model).  The switches force the new kernels on any
  # card; the "n3" case fixes three CTAs a query.  Only in the experimental sm_60 build (skips with 77 otherwise).
  if(STRATA_BUILD_TESTS AND STRATA_ENABLE_CUDA AND STRATA_EXPERIMENTAL_SM60)
    add_executable(qsa_select_long_parity src/kernels/qsa_select_long_parity.cpp)
    target_include_directories(qsa_select_long_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_select_long_parity PRIVATE strata_kernels CUDA::cudart)
    add_test(NAME qsa_select_long_parity COMMAND qsa_select_long_parity)
    add_test(NAME qsa_select_long_parity_n3 COMMAND qsa_select_long_parity)
    set_tests_properties(qsa_select_long_parity qsa_select_long_parity_n3 PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(qsa_select_long_parity PROPERTIES ENVIRONMENT "STRATA_SCORES_DX=1;STRATA_TOPK_MULTI=1")
    set_tests_properties(qsa_select_long_parity_n3 PROPERTIES ENVIRONMENT "STRATA_SCORES_DX=1;STRATA_TOPK_MULTI=1;STRATA_TOPK_MULTI_N=3")
  endif()
  # PR #600: the Volta (sm_70) prompt attention's latency pipeline against the FP32 kernel it replaces.  Only in the
  # experimental sm_60/sm_70 build, where prompt_attn_v70_kernel is compiled in.
  if(STRATA_BUILD_TESTS AND STRATA_ENABLE_CUDA AND STRATA_EXPERIMENTAL_SM60)
    add_executable(qsa_prompt_attn_sm70_bench bench/qsa_prompt_attn_sm70_bench.cpp)
    target_include_directories(qsa_prompt_attn_sm70_bench PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_prompt_attn_sm70_bench PRIVATE strata_kernels CUDA::cudart)
  endif()
  # #512: the top-k's active-block bound (Turing's dispatch, forced on any card by STRATA_TOPK_ACTIVE_ANY) against
  # the capacity rule, selected ids bitwise
  if(STRATA_BUILD_TESTS AND STRATA_ENABLE_CUDA)
    add_executable(qsa_topk_active_parity src/kernels/qsa_topk_active_parity.cpp)
    target_include_directories(qsa_topk_active_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_topk_active_parity PRIVATE strata_kernels CUDA::cudart)
    add_test(NAME qsa_topk_active_parity COMMAND qsa_topk_active_parity)
    set_tests_properties(qsa_topk_active_parity PROPERTIES SKIP_RETURN_CODE 77)
    # STRATA_QSA_SLOTS: a batch window's scores, top-k and attention as one launch over rows of different slots
    # against one call per row, bitwise (synthetic, no model)
    add_executable(qsa_slots_parity src/kernels/qsa_slots_parity.cpp)
    target_include_directories(qsa_slots_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_slots_parity PRIVATE strata_kernels CUDA::cudart)
    add_test(NAME qsa_slots_parity COMMAND qsa_slots_parity)
    add_test(NAME qsa_slots_parity_lanecell COMMAND qsa_slots_parity)
    set_tests_properties(qsa_slots_parity qsa_slots_parity_lanecell PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(qsa_slots_parity_lanecell PROPERTIES ENVIRONMENT "STRATA_ATTN_LANECELL=1")
    # fork: the Daily's decode attention (STRATA_ATTN_DAILY=1: PR #540's chunk kernel on every card and the bounded
    # merge) against upstream's kernels, bitwise; the production entries checked with the variable off and on
    # LEADS.md Part U U8: the register-prefetch decode attention against the default kernel, bitwise (only in a build with -DSTRATA_ATTN_KV_PREFETCH=ON; exit 77 otherwise)
    add_executable(qsa_kv_prefetch_parity src/kernels/qsa_kv_prefetch_parity.cpp)
    target_include_directories(qsa_kv_prefetch_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_kv_prefetch_parity PRIVATE strata_kernels CUDA::cudart)
    add_test(NAME qsa_kv_prefetch_parity COMMAND qsa_kv_prefetch_parity)
    set_tests_properties(qsa_kv_prefetch_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
    # LEADS.md Part V row 6 (L3 + O8): the verify-window attention that scans the union of its rows' selections once
    # (STRATA_VERIFY_SHARED_SCAN=1) against the default chunk kernel, bitwise; `qsa_shared_scan_parity --bench` is the kernel microbench
    add_executable(qsa_shared_scan_parity src/kernels/qsa_shared_scan_parity.cpp)
    target_include_directories(qsa_shared_scan_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_shared_scan_parity PRIVATE strata_kernels CUDA::cudart)
    add_test(NAME qsa_shared_scan_parity COMMAND qsa_shared_scan_parity)
    add_test(NAME qsa_shared_scan_parity_on COMMAND qsa_shared_scan_parity)
    set_tests_properties(qsa_shared_scan_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
    set_tests_properties(qsa_shared_scan_parity_on PROPERTIES ENVIRONMENT "STRATA_VERIFY_SHARED_SCAN=1" SKIP_RETURN_CODE 77 TIMEOUT 600)
    add_executable(qsa_merge_daily_parity src/kernels/qsa_merge_daily_parity.cpp)
    target_include_directories(qsa_merge_daily_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_merge_daily_parity PRIVATE strata_kernels CUDA::cudart)
    add_test(NAME qsa_merge_daily_parity_default COMMAND qsa_merge_daily_parity)
    add_test(NAME qsa_merge_daily_parity_daily COMMAND qsa_merge_daily_parity)
    set_tests_properties(qsa_merge_daily_parity_default PROPERTIES ENVIRONMENT "STRATA_ATTN_DAILY=0"
                         SKIP_RETURN_CODE 77)
    set_tests_properties(qsa_merge_daily_parity_daily PROPERTIES ENVIRONMENT "STRATA_ATTN_DAILY=1"
                         SKIP_RETURN_CODE 77)
    # LEADS.md "LongSpec/Hybrid Tree" (STRATA_ATTN_QMAJOR): the production entry with the query-major launch on
    add_test(NAME qsa_merge_daily_parity_qmajor COMMAND qsa_merge_daily_parity)
    set_tests_properties(qsa_merge_daily_parity_qmajor PROPERTIES ENVIRONMENT "STRATA_ATTN_DAILY=0;STRATA_ATTN_QMAJOR=1"
                         SKIP_RETURN_CODE 77)
    # LEADS.md Part V #13 (STRATA_ATTN_SPLIT_OCC): the same sweep with the occupancy split target (the split kernel serves the production entries)
    add_test(NAME qsa_merge_daily_parity_split_occ COMMAND qsa_merge_daily_parity)
    set_tests_properties(qsa_merge_daily_parity_split_occ PROPERTIES ENVIRONMENT "STRATA_ATTN_DAILY=0;STRATA_ATTN_SPLIT_OCC=1"
                         SKIP_RETURN_CODE 77)
    # the prompt path's block scores on the thread-per-head kernel (Turing) against the warp kernel, bitwise
    add_executable(qsa_scores_parity src/kernels/qsa_scores_parity.cpp)
    target_include_directories(qsa_scores_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_scores_parity PRIVATE strata_kernels CUDA::cudart)
    add_test(NAME qsa_scores_parity COMMAND qsa_scores_parity)
    set_tests_properties(qsa_scores_parity PROPERTIES SKIP_RETURN_CODE 77 ENVIRONMENT "STRATA_SCORES_THREAD=1")
    # STRATA_SELECT_TWO_PASS: the two-pass prompt scores' selection against the tensor-core scorer's, ids and the
    # scored-again blocks bitwise (sm_80+, synthetic, no model)
    add_executable(qsa_two_pass_parity src/kernels/qsa_two_pass_parity.cpp)
    target_include_directories(qsa_two_pass_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_two_pass_parity PRIVATE strata_kernels CUDA::cudart)
    add_test(NAME qsa_two_pass_parity COMMAND qsa_two_pass_parity)
    set_tests_properties(qsa_two_pass_parity PROPERTIES SKIP_RETURN_CODE 77 ENVIRONMENT "STRATA_SELECT_TWO_PASS=1")
  endif()
  # QSAROWS (docs/QSAROWS.md): what the T rows of a verification window cost in a QSA layer's decode kernels at a long
  # context (block scores, top-k, attention over each row's selection, indexer append), row by row; GPU, synthetic, no
  # model.  Not in the default build: `cmake --build <dir> --target qsa_rows_bench`.
  if(STRATA_ENABLE_CUDA)
    add_executable(qsa_rows_bench EXCLUDE_FROM_ALL src/kernels/qsa_rows_bench.cpp)
    target_include_directories(qsa_rows_bench PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_rows_bench PRIVATE strata_kernels CUDA::cudart)
  endif()
  # the QSA selection (block scores on the warp kernel and the tensor-core one, top-k): a GPU bench with a
  # scorer-vs-scorer comparison and an FP64 accuracy gate (synthetic, no model); the ctest runs a 32K context under a
  # 262144-cell capacity (the top-k dispatch follows the capacity) and exits non-zero on a failed gate
  if((STRATA_BUILD_TESTS OR STRATA_PARITY_PROMPT_ATTN) AND STRATA_ENABLE_HIP)
    add_executable(qsa_select_bench src/kernels/qsa_select_bench.cpp)
    set_source_files_properties(src/kernels/qsa_select_bench.cpp PROPERTIES LANGUAGE HIP)
    target_link_libraries(qsa_select_bench PRIVATE strata_kernels strata_hip_runtime)
    add_test(NAME qsa_select_bench COMMAND qsa_select_bench 32768 256 3 262144)
    # the FP32 tiled scorer (STRATA_SELECT_SIMT=1) on HIP: FP64 gate and selections against the warp kernel at 131K
    add_test(NAME qsa_select_bench_fp32_tiled COMMAND qsa_select_bench 131072 256 3 262144)
    set_tests_properties(qsa_select_bench_fp32_tiled PROPERTIES ENVIRONMENT "STRATA_SELECT_SIMT=1")
    # MOD_PLAN.md section 6 item 14: STRATA_QSA_PARTIAL_TOPK ids against the exact top-k (must match) and
    # STRATA_QSA_PAGE_SEL recall against the exact selection, 4K / 12K / 64K contexts under a 262144-cell capacity
    add_executable(qsa_page_select_recall src/kernels/qsa_page_select_recall.cpp)
    set_source_files_properties(src/kernels/qsa_page_select_recall.cpp PROPERTIES LANGUAGE HIP)
    target_link_libraries(qsa_page_select_recall PRIVATE strata_kernels strata_hip_runtime)
    add_test(NAME qsa_page_select_recall COMMAND qsa_page_select_recall 65536 262144 5)
  endif()
  if(STRATA_ENABLE_HIP)
    add_executable(claude_bench src/kernels/claude_bench.cpp)
    set_source_files_properties(src/kernels/claude_bench.cpp PROPERTIES LANGUAGE HIP)
    target_link_libraries(claude_bench PRIVATE strata_kernels strata_hip_runtime)
    add_executable(claude_cpubench src/kernels/claude_cpubench.cpp)
    target_link_libraries(claude_cpubench PRIVATE strata_core strata_kernels_cpu)
  endif()
  # the same on CUDA: the tensor-core scorer (sm_80+) or the FP32 tiled one (below sm_80, and forced on any card by
  # STRATA_QSA_WARP=1 in the second test) against the warp kernel and FP64, at 32K and 131K
  if(STRATA_BUILD_TESTS AND STRATA_ENABLE_CUDA)
    add_executable(qsa_select_bench src/kernels/qsa_select_bench.cpp)
    target_include_directories(qsa_select_bench PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_select_bench PRIVATE strata_kernels CUDA::cudart)
    add_test(NAME qsa_select_bench COMMAND qsa_select_bench 32768 256 3 262144)
    add_test(NAME qsa_select_bench_fp32_tiled COMMAND qsa_select_bench 131072 256 3 262144)
    set_tests_properties(qsa_select_bench_fp32_tiled PROPERTIES ENVIRONMENT "STRATA_QSA_WARP=1;STRATA_SELECT_SIMT=1")
    add_executable(qsa_page_select_recall src/kernels/qsa_page_select_recall.cpp)
    target_include_directories(qsa_page_select_recall PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_page_select_recall PRIVATE strata_kernels CUDA::cudart)
    add_test(NAME qsa_page_select_recall COMMAND qsa_page_select_recall 65536 262144 5)
  endif()
  if(STRATA_BUILD_TESTS AND STRATA_ENABLE_CUDA)   # the prompt attention on a recorded selection (STRATA_QSA_DUMP)
    add_executable(pa_bench tests/cuda/pa_bench.cpp)
    target_include_directories(pa_bench PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(pa_bench PRIVATE strata_kernels CUDA::cudart)
  endif()
  # plan v0.3 P6: llama.cpp's block layouts and codebook grids for the i-quant formats (MIT, third_party/ggml)
  target_include_directories(strata_kernels PRIVATE third_party/ggml)
  # Match the pinned llama.cpp CUDA arithmetic contract for this adapter only.
  if(STRATA_ENABLE_CUDA)
    set_source_files_properties(src/kernels/cuda/native_mmvq.cu src/kernels/cuda/native_bf16.cu
      src/kernels/cuda/native_gr_norm.cu
      src/kernels/cuda/native_moe.cu
      src/kernels/cuda/native_gdn.cu
      src/kernels/cuda/native_gr_postops.cu
      src/kernels/cuda/native_router.cu
      src/kernels/cuda/native_gdn_preprocess.cu
      src/kernels/cuda/native_qsa.cu
      src/kernels/cuda/native_rope.cu
      src/kernels/cuda/native_ple_postops.cu
      src/kernels/cuda/native_flash_attn.cu
      src/kernels/cuda/native_qsa_indexer.cu
      src/kernels/cuda/native_qsa_score.cu
      PROPERTIES COMPILE_OPTIONS "$<IF:$<BOOL:${STRATA_HIP_GFX906}>,,--use_fast_math>")
  elseif(STRATA_ENABLE_HIP)
    # Keep Q8_K's multiply and magic-bias rounding as separate FP32 operations on HIP; contraction to an
    # FMA changes tie results. The embedding gather also relies on separately rounded operations.
    set_source_files_properties(src/kernels/cuda/elementwise.cu src/kernels/cuda/quantize_act.cu
      PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
  endif()

  set(STRATA_ORACLE_SOURCE_DIR "" CACHE PATH "Pinned llama.cpp source for independent CUDA parity tests")
  set(STRATA_ORACLE_BUILD_DIR "" CACHE PATH "Matching existing shared llama.cpp build")
  # This oracle is a CUDA ggml build; do not pull CUDA libraries into a HIP build.
  if(STRATA_ENABLE_CUDA AND STRATA_ORACLE_SOURCE_DIR AND STRATA_ORACLE_BUILD_DIR)
    foreach(parity IN ITEMS native_mmvq native_bf16 native_shared native_gr_norm native_moe native_gdn native_gr_postops native_router native_gdn_preprocess native_gdn_pipeline native_qsa native_rope native_ple_postops native_flash_attn native_qsa_indexer native_qsa_score)
    add_executable(${parity}_parity bench/micro/${parity}_parity.cpp)
    target_include_directories(${parity}_parity PRIVATE
      "${STRATA_ORACLE_SOURCE_DIR}/ggml/include" ${_strata_gpu_include_directories})
    target_compile_definitions(${parity}_parity PRIVATE GGML_SHARED GGML_BACKEND_SHARED)
    target_link_libraries(${parity}_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    foreach(component IN ITEMS ggml ggml-base ggml-cpu ggml-cuda)
      string(REPLACE "-" "_" variable "STRATA_ORACLE_${component}")
      find_library(${variable} NAMES ${component} PATHS
        "${STRATA_ORACLE_BUILD_DIR}/ggml/src" "${STRATA_ORACLE_BUILD_DIR}/ggml/src/${component}"
        "${STRATA_ORACLE_BUILD_DIR}/bin" NO_DEFAULT_PATH REQUIRED)
      target_link_libraries(${parity}_parity PRIVATE "${${variable}}")
    endforeach()
    add_test(NAME ${parity}_parity COMMAND ${parity}_parity --selftest)
    if(WIN32)
      set_tests_properties(${parity}_parity PROPERTIES
        ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${STRATA_ORACLE_BUILD_DIR}/bin")
    endif()
    endforeach()
  endif()

  # ---- strata_engine (P2.S5) -----------------------------------------------------
  # The COMPOSED layer lives here and not in `strata_core`, because it calls kernels and `strata_kernels`
  # already links `strata_core` - putting `gdn_layer` in core would make the two mutually dependent.  A third
  # library is the honest shape of the dependency graph: core knows about devices and weights, kernels know
  # about arithmetic, and this one knows the ORDER the arithmetic happens in.
  add_library(strata_engine STATIC src/core/layer.cpp src/core/session.cpp src/core/expert_source.cpp src/core/remote_experts.cpp
    src/core/remote_expert_opt.cu
    src/core/expert_cache.cpp src/core/native_head.cpp src/core/native_dense.cpp src/core/verify.cpp src/core/mtp.cpp src/core/dflash2.cpp
    src/core/conversation_snapshot.cpp src/core/conversation_state.cpp src/core/conversation_memory.cpp src/core/peer_experts.cpp
    src/core/arch_defaults.cpp src/core/nv_defaults.cpp src/core/vmm.cpp src/core/conversation_file.cpp
    src/core/conversation_disk_tier.cpp
    src/core/subfit_learn.cpp src/core/subfit_samples.cpp src/core/subfit_shadow.cpp)   # LEADS.md HotRod substitute fit (host side)
  target_include_directories(strata_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(strata_engine PUBLIC strata_core strata_kernels strata_kernels_cpu ${_strata_gpu_runtime_target})
  # LEADS.md HotRod substitute fit: the offline fit tool (reads a STRATA_SUBFIT_LOG sample file, the pack and the expert profile; CPU
  # expert kernels only, no GPU work).  Optional: -DSTRATA_BUILD_SUBFIT_FIT=ON, then --target subfit_fit
  option(STRATA_BUILD_SUBFIT_FIT "Build tools/subfit_fit (the HotRod substitute fit's offline fit)" OFF)
  if(STRATA_BUILD_SUBFIT_FIT)
    add_executable(subfit_fit tools/subfit_fit/subfit_fit.cpp tools/subfit_fit/fit_math.cpp)
    target_include_directories(subfit_fit PRIVATE tools/subfit_fit ${_strata_gpu_include_directories})
    target_link_libraries(subfit_fit PRIVATE strata_engine strata_kernels_cpu ${_strata_gpu_runtime_target})
  endif()
  if(STRATA_BUILD_TESTS AND STRATA_ENABLE_CUDA AND NOT STRATA_HIP_GFX906)
    add_executable(host_graph_launch_test tests/core/host_graph_launch_test.cu)
    target_include_directories(host_graph_launch_test PRIVATE include)
    target_link_libraries(host_graph_launch_test PRIVATE CUDA::cudart Threads::Threads)
    add_test(NAME host_graph_launch_test COMMAND host_graph_launch_test)
    set_tests_properties(host_graph_launch_test PROPERTIES TIMEOUT 30)
  endif()
  if(STRATA_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/exchange_storage_test.cpp")
    add_executable(exchange_storage_test tests/core/exchange_storage_test.cpp)
    target_include_directories(exchange_storage_test PRIVATE include)
    target_link_libraries(exchange_storage_test PRIVATE Threads::Threads)
    add_test(NAME exchange_storage_test COMMAND exchange_storage_test)
    set_tests_properties(exchange_storage_test PROPERTIES TIMEOUT 60)
  endif()

  # available_host_bytes(): MemAvailable, cgroup limits and the operator's --memory-limit-mib cap on fixture directories
  # - no GPU, no CUDA
  if(STRATA_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/memory_guard_test.cpp")
    add_executable(memory_guard_test tests/core/memory_guard_test.cpp src/core/conversation_memory.cpp)
    target_include_directories(memory_guard_test PRIVATE include)
    add_test(NAME memory_guard_test COMMAND memory_guard_test)
    set_tests_properties(memory_guard_test PROPERTIES TIMEOUT 60)
  endif()

  # MOD_PLAN 86: PSI parsing, the cgroup path, the switches, the loader guard on fixture files - no GPU
  if(STRATA_BUILD_TESTS)
    add_executable(mem_pressure_test tests/platform/mem_pressure_test.cpp src/platform/mem_pressure.cpp)
    target_include_directories(mem_pressure_test PRIVATE include)
    target_link_libraries(mem_pressure_test PRIVATE Threads::Threads)
    add_test(NAME mem_pressure_test COMMAND mem_pressure_test)
    set_tests_properties(mem_pressure_test PROPERTIES TIMEOUT 60)
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/file_expert_source_test.cpp")
    enable_testing()
    add_executable(file_expert_source_test tests/core/file_expert_source_test.cpp)
    target_link_libraries(file_expert_source_test PRIVATE strata_engine)
    add_test(NAME file_expert_source_test COMMAND file_expert_source_test)
    set_tests_properties(file_expert_source_test PROPERTIES TIMEOUT 60)
    add_executable(vmm_test tests/core/vmm_test.cpp)
    target_link_libraries(vmm_test PRIVATE strata_engine)
    add_test(NAME vmm_test COMMAND vmm_test)
    set_tests_properties(vmm_test PROPERTIES TIMEOUT 60)
    # The resident RAM mode with a layer split: the copy keeps each stage's lend region, and the experts the
    # prompt path borrows are served from RAM (the file source reads none of them).  The device calls are
    # wrapped - conversation_transfer_test's pattern - and `pin = false` keeps the copy pageable, so this
    # runs on a CPU-only PC.
    if(NOT STRATA_ENABLE_HIP AND UNIX AND NOT APPLE AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
      add_executable(split_lend_complement_test tests/core/split_lend_complement_test.cpp)
      target_link_libraries(split_lend_complement_test PRIVATE strata_engine)
      target_link_options(split_lend_complement_test PRIVATE
        -Wl,--wrap=cudaMalloc -Wl,--wrap=cudaFree -Wl,--wrap=cudaMemset -Wl,--wrap=cudaMemcpy
        -Wl,--wrap=cudaMemcpyAsync -Wl,--wrap=cudaStreamSynchronize -Wl,--wrap=cudaDeviceSynchronize
        -Wl,--wrap=cudaGetLastError -Wl,--wrap=cudaGetDevice -Wl,--wrap=cudaSetDevice
        -Wl,--wrap=cudaMemGetInfo -Wl,--wrap=cudaHostAlloc -Wl,--wrap=cudaFreeHost)
      add_test(NAME split_lend_complement_test COMMAND split_lend_complement_test)
      set_tests_properties(split_lend_complement_test PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1" TIMEOUT 120)
    endif()
  endif()
  # #477: the learned expert profile (--expert-profile-save): its order and make_profile.py's file format (CPU only)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/expert_profile_save_test.cpp")
    enable_testing()
    add_executable(expert_profile_save_test tests/core/expert_profile_save_test.cpp)
    target_link_libraries(expert_profile_save_test PRIVATE strata_engine)
    add_test(NAME expert_profile_save_test COMMAND expert_profile_save_test)
    set_tests_properties(expert_profile_save_test PROPERTIES TIMEOUT 60)
  endif()
  # the profile header's version is enforced: a version other than 1 is refused by its number (CPU only)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/expert_profile_version_test.cpp")
    enable_testing()
    add_executable(expert_profile_version_test tests/core/expert_profile_version_test.cpp)
    target_link_libraries(expert_profile_version_test PRIVATE strata_engine)
    add_test(NAME expert_profile_version_test COMMAND expert_profile_version_test)
    set_tests_properties(expert_profile_version_test PROPERTIES TIMEOUT 60)
  endif()
  if(STRATA_BUILD_TESTS AND STRATA_NATIVE_EXPERTS)
    # native_experts.txt v2-v4 (the real packs' copies and the per-role shard column) and the arena filled from
    # synthetic GGUF shards at the real expert dimensions
    add_executable(expert_layout_test tests/core/expert_layout_test.cpp)
    target_link_libraries(expert_layout_test PRIVATE strata_engine)
    add_test(NAME expert_layout_test COMMAND expert_layout_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/native_experts)
    set_tests_properties(expert_layout_test PROPERTIES TIMEOUT 60)
    # #326: a native pack's BF16 (--compat-bf16) PLE key stays in the arena; a quantized key row loads as before
    add_executable(native_dense_ple_key_test tests/core/native_dense_ple_key_test.cpp)
    target_link_libraries(native_dense_ple_key_test PRIVATE strata_engine)
    add_test(NAME native_dense_ple_key_test COMMAND native_dense_ple_key_test)
    set_tests_properties(native_dense_ple_key_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
    # #369: per-layer admission on a sized (native pack) cache starts each layer in its own range
    add_executable(expert_cache_per_layer_test tests/core/expert_cache_per_layer_test.cpp)
    target_link_libraries(expert_cache_per_layer_test PRIVATE strata_engine)
    add_test(NAME expert_cache_per_layer_test COMMAND expert_cache_per_layer_test)
    set_tests_properties(expert_cache_per_layer_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
    add_executable(expert_cache_segmented_test tests/core/expert_cache_segmented_test.cpp)
    target_link_libraries(expert_cache_segmented_test PRIVATE strata_engine)
    add_test(NAME expert_cache_segmented_test COMMAND expert_cache_segmented_test)
    set_tests_properties(expert_cache_segmented_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
    # LEADS.md Part N N4: the same segments test with the arena on VmmRange (the backend of STRATA_HIP_VRAM_ELASTIC=1; the hook selects it on any build)
    add_test(NAME expert_cache_segmented_vmmrange_test COMMAND expert_cache_segmented_test)
    set_tests_properties(expert_cache_segmented_vmmrange_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60
                         ENVIRONMENT "STRATA_VRAM_ELASTIC_VMMRANGE=1")
    # STRATA_MMQ_DIRECT: slot_guard / slot_room / slot_tail on the uniform and the sized cache, and the default
    # (no guard) sized layout unchanged
    add_executable(expert_cache_slot_guard_test tests/core/expert_cache_slot_guard_test.cpp)
    target_link_libraries(expert_cache_slot_guard_test PRIVATE strata_engine)
    add_test(NAME expert_cache_slot_guard_test COMMAND expert_cache_slot_guard_test)
    set_tests_properties(expert_cache_slot_guard_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
  endif()
  if(STRATA_BUILD_CONVERSATION_TESTS)
    add_executable(conversation_snapshot_test src/core/conversation_snapshot_test.cpp)
    target_link_libraries(conversation_snapshot_test PRIVATE strata_engine)
    add_test(NAME conversation_snapshot_test COMMAND conversation_snapshot_test)
    set_tests_properties(conversation_snapshot_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
    # the same test with a GDN state over 1 MiB and the opt-in background checkpoint copy (STRATA_CKPT_ASYNC=1), alone and with
    # recent states kept in VRAM (STRATA_CKPT_VRAM_SLOTS): every checkpoint, capture and restore must give the same bytes
    add_test(NAME conversation_snapshot_test_ckpt_async COMMAND conversation_snapshot_test)
    set_tests_properties(conversation_snapshot_test_ckpt_async PROPERTIES
      ENVIRONMENT "STRATA_TEST_BIG_GDN=1;STRATA_CKPT_ASYNC=1" SKIP_RETURN_CODE 77 TIMEOUT 300)
    add_test(NAME conversation_snapshot_test_ckpt_vram_slots COMMAND conversation_snapshot_test)
    set_tests_properties(conversation_snapshot_test_ckpt_vram_slots PROPERTIES
      ENVIRONMENT "STRATA_TEST_BIG_GDN=1;STRATA_CKPT_ASYNC=1;STRATA_CKPT_VRAM_SLOTS=3" SKIP_RETURN_CODE 77 TIMEOUT 300)
    add_executable(conversation_validation_test src/core/conversation_validation_test.cpp)
    target_link_libraries(conversation_validation_test PRIVATE strata_engine)
    add_test(NAME conversation_validation_test COMMAND conversation_validation_test)
    set_tests_properties(conversation_validation_test PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1" TIMEOUT 120)
    if(NOT STRATA_ENABLE_HIP AND UNIX AND NOT APPLE AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
      add_executable(conversation_transfer_test src/core/conversation_validation_test.cpp)
      target_compile_definitions(conversation_transfer_test PRIVATE CONVERSATION_TEST_TRANSFERS)
      target_link_options(conversation_transfer_test PRIVATE
        -Wl,--wrap=cudaMemcpy -Wl,--wrap=cudaMemcpyAsync -Wl,--wrap=cudaStreamSynchronize
        -Wl,--wrap=cudaGetDevice -Wl,--wrap=cudaStreamCreateWithFlags
        -Wl,--wrap=cudaDeviceSynchronize -Wl,--wrap=cudaGetLastError)
      target_link_libraries(conversation_transfer_test PRIVATE strata_engine)
      add_test(NAME conversation_transfer_test COMMAND conversation_transfer_test)
      set_tests_properties(conversation_transfer_test PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1" TIMEOUT 120)
    endif()
  endif()

  # `strata generate` (P2.S6).  The FIRST user-facing program: everything under it is a component, and this is
  # what composes them into a token.  No tokenizer - the prompt arrives as ids - because Gate C1 compares logits
  # against llama.cpp on the SAME ids and a tokenizer on one side of that comparison is a second variable.
  # plan v0.3 P5: batched prompt processing (tensor-core GEMMs through cuBLAS).
  # moe_*_stub.cpp: the mmq:: / fused:: / ws:: answers of a build without those libraries (MOD_PLAN 95b); each file is
  # empty when its library is linked (STRATA_PREFILL_MMQ / _FUSED / _WS on strata_prefill, set further down)
  add_library(strata_prefill STATIC src/prefill/gemm.cu src/prefill/kernels.cu src/prefill/prefill.cpp
                                    src/prefill/moe_mmq_stub.cpp src/prefill/moe_fused_stub.cpp src/prefill/moe_ws_stub.cpp)
  if(STRATA_ENABLE_HIP)
    # #313: the RDNA3 WMMA GEMMs include hip_runtime.h: AMD builds only (a CUDA build never sees this file)
    target_sources(strata_prefill PRIVATE src/prefill/wmma_gemm.cu)
  endif()
  # STRATA_PF_GU_EXACT (opt-in at run time; android-imdad 90434843b4 / 9caad8f2bb): the experts' gate/up products for a
  # group of experts, bit for bit rocBLAS's.  Its Tensile kernel is the code object embedded in gu_tensile_gfx1100.inc
  # (assembled from gu_tensile_gfx1100.s, which is not built), loaded with hipModuleLoadData: no assembler step here.
  # Every backend compiles the file (a CUDA build gets its stubs, which answer false), so prefill.cpp links everywhere.
  target_sources(strata_prefill PRIVATE src/prefill/gu_exact.cu)
  target_include_directories(strata_prefill PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories})
  target_link_libraries(strata_prefill PUBLIC strata_engine ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
  if(STRATA_ENABLE_CUDA)
    # v100/gdn-chunk: the chunked Volta GDN prompt recurrence.  The dispatch (src/prefill/kernels.cu) is
    # Volta-only (cc 7.0) and gated on STRATA_EXPERIMENTAL_SM60; the path itself stays opt-in (STRATA_GDN_CHUNK).
    target_sources(strata_prefill PRIVATE src/prefill/gdn_chunk.cu)
  endif()
  if(STRATA_ENABLE_HIP AND STRATA_HIPBLASLT_AVAILABLE)
    target_compile_definitions(strata_prefill PRIVATE STRATA_HIPBLASLT_AVAILABLE=1)
    target_link_libraries(strata_prefill PRIVATE roc::hipblaslt)

    add_executable(tune_hipblaslt tools/hip/tune_hipblaslt.cpp)
    target_link_libraries(tune_hipblaslt PRIVATE hip::host roc::hipblas roc::hipblaslt)
  endif()
  if(STRATA_ENABLE_HIP AND STRATA_ROCBLAS_AVAILABLE)
    # the prompt path's rocBLAS solution table (STRATA_ROCBLAS_TUNING; tools/hip/tune_rocblas makes one)
    target_compile_definitions(strata_prefill PRIVATE STRATA_ROCBLAS_AVAILABLE=1)
    target_link_libraries(strata_prefill PRIVATE roc::rocblas)

    add_executable(tune_rocblas tools/hip/tune_rocblas.cpp)
    target_link_libraries(tune_rocblas PRIVATE hip::host roc::rocblas)
  endif()

  # DFlash2 drafter tools (not built by default: cmake --build <dir> --target dflash2_parity dflash2_gemm_bench dflash2_attn_bench): the drafter against
  # the torch port on a synthetic case (needs the pack and a case file, tools/dflash2/mk_parity_case.py), and the timing of its Q8 GEMM and attention
  add_executable(dflash2_parity EXCLUDE_FROM_ALL src/core/dflash2_parity.cpp)
  target_include_directories(dflash2_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(dflash2_parity PRIVATE strata_engine strata_kernels ${_strata_gpu_runtime_target})
  add_executable(dflash2_q4_parity EXCLUDE_FROM_ALL src/core/dflash2_q4_parity.cpp)
  target_include_directories(dflash2_q4_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(dflash2_q4_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_executable(dflash2_ring_test EXCLUDE_FROM_ALL src/core/dflash2_ring_test.cpp)   # the drafter's ring log and rebuild against an uninterrupted update sequence
  target_include_directories(dflash2_ring_test PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(dflash2_ring_test PRIVATE strata_engine strata_kernels ${_strata_gpu_runtime_target})
  add_executable(dflash2_gemm_bench EXCLUDE_FROM_ALL src/core/dflash2_gemm_bench.cpp)
  target_include_directories(dflash2_gemm_bench PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(dflash2_gemm_bench PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_executable(dflash2_launch_bench EXCLUDE_FROM_ALL src/core/dflash2_launch_bench.cu)
  target_include_directories(dflash2_launch_bench PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(dflash2_launch_bench PRIVATE ${_strata_gpu_runtime_target})
  add_executable(dflash2_bw_bench EXCLUDE_FROM_ALL src/core/dflash2_bw_bench.cu)
  target_include_directories(dflash2_bw_bench PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(dflash2_bw_bench PRIVATE ${_strata_gpu_runtime_target})
  add_executable(dflash2_small_bench EXCLUDE_FROM_ALL src/core/dflash2_small_bench.cpp)
  target_include_directories(dflash2_small_bench PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(dflash2_small_bench PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_executable(dflash2_attn_bench EXCLUDE_FROM_ALL src/core/dflash2_attn_bench.cpp)
  target_include_directories(dflash2_attn_bench PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(dflash2_attn_bench PRIVATE strata_kernels ${_strata_gpu_runtime_target})

  # the GBNF grammar engine, the JSON-schema and tool-call grammar builders and the per-request window guard (CPU only;
  # ported from basalt d64768699 + 02e1006fe, the engine itself credited to llama.cpp, MIT)
  add_library(strata_grammar STATIC src/program/grammar/grammar.cpp src/program/grammar/schema.cpp src/program/grammar/guard.cpp)
  target_include_directories(strata_grammar PUBLIC include)
  target_link_libraries(strata_grammar PRIVATE strata_warnings)
  foreach(_gt grammar_test grammar_schema_test grammar_guard_test)
    add_executable(${_gt} tests/program/${_gt}.cpp)
    target_link_libraries(${_gt} PRIVATE strata_grammar strata_warnings)
    add_test(NAME ${_gt} COMMAND ${_gt})
  endforeach()

  add_executable(strata src/program/generate.cpp)
  strata_utf8_manifest(strata)
  target_include_directories(strata PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(strata PRIVATE strata_engine strata_grammar strata_prefill strata_spec ${_strata_gpu_runtime_target})
  if(WIN32 AND STRATA_ENABLE_HIP)
    # 0.2.1.2: the ROCm math libraries live in <package>\rocm\bin, which is on PATH only when the launcher starts the engine; load them on first
    # use (main() adds that folder to the DLL search first) so `strata.exe --version` works from the package folder.  amdhip64_7.dll and the
    # C++ runtime sit beside the exe (tools/hip/package_windows.py) and stay normal imports.
    target_link_libraries(strata PRIVATE delayimp)
    target_link_options(strata PRIVATE "LINKER:/DELAYLOAD:hipblas.dll" "LINKER:/DELAYLOAD:libhipblaslt.dll" "LINKER:/DELAYLOAD:rocblas.dll")
  endif()

  # NEW-MODELS-PLAN.md T1: Qwen3.6-35B-A3B's reference path (one GPU, the model resident, plain kernels), checked
  # against llama.cpp by tools/qwen35/; the engine itself does not run the family yet
  add_executable(strata-q36ref src/qwen35/q36ref.cu)
  target_include_directories(strata-q36ref PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories})
  target_link_libraries(strata-q36ref PRIVATE strata_kernels strata_warnings ${_strata_gpu_runtime_target})
  # the engine path for the same family (serve protocol, prompt chunks, decode graph): src/qwen35/q36_engine.cu, a
  # library that `strata` switches to for a qwen35moe model (the family switch at the top of its main) and that
  # strata-q36 wraps on its own.  Not on gfx906 (#3172, #3271): it calls cuBLAS entry points the wave64 compat layer does
  # not map (cublasSgemm, cublasGemmStridedBatchedEx) and its kernels assume 32-lane warps; main() guards every use with
  # STRATA_HAVE_QWEN35, so a gfx906 build links and runs the Qwen3.8 family, and `strata --families` says so
  if(NOT STRATA_HIP_GFX906)
  add_library(strata_qwen35 STATIC src/qwen35/q36_engine.cu)
  target_include_directories(strata_qwen35 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(strata_qwen35 PRIVATE strata_prefill strata_kernels strata_warnings ${_strata_gpu_runtime_target})
  if(STRATA_NATIVE_EXPERTS)
    # the hybrid mode (experts that do not all fit in VRAM): the CPU expert pool on ggml-cpu's arithmetic
    target_link_libraries(strata_qwen35 PRIVATE strata_kernels_cpu)
    target_compile_definitions(strata_qwen35 PRIVATE STRATA_Q36_CPU_POOL=1)
  endif()
  add_executable(strata-q36 src/qwen35/q36_main.cpp)
  strata_utf8_manifest(strata-q36)
  target_link_libraries(strata-q36 PRIVATE strata_qwen35 ${_strata_gpu_runtime_target})
  target_link_libraries(strata PRIVATE strata_qwen35)
  target_compile_definitions(strata PRIVATE STRATA_HAVE_QWEN35=1)
  endif()

  # DeepSeek-V4.1-Flash: the third engine path (src/dsv41, from Project Maya's maya-ds4, MIT, third_party/project-maya).
  # Its own executable for now (strata-dsv41); a family switch in `strata` comes after first light.  OFF by default: it
  # changes no existing target (the vendored kernels live in strata::dsv41k, so no symbol is shared with strata_kernels).
  option(STRATA_BUILD_DSV41 "Build the DeepSeek-V4.1 engine path (strata-dsv41)" OFF)
  if(STRATA_BUILD_DSV41 AND NOT STRATA_HIP_GFX906)
    add_library(strata_dsv41_kernels STATIC src/dsv41/vendor/exl3.cu src/dsv41/vendor/sampler.cu src/dsv41/vendor/moe_win.cu
                src/dsv41/vendor/exl3_cpu.cpp)
    if(NOT STRATA_ENABLE_HIP)   # (the pre-sm_80 NVIDIA decode kernels exl3.cu dispatches to)
      target_sources(strata_dsv41_kernels PRIVATE src/dsv41/vendor/exl3_legacy.cu)
    endif()
    target_include_directories(strata_dsv41_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories})
    target_link_libraries(strata_dsv41_kernels PUBLIC ${_strata_gpu_runtime_target})
    add_executable(strata-dsv41 src/dsv41/ds4_main.cpp src/dsv41/ds4_model.cu src/dsv41/ds4_kernels.cu src/dsv41/ds4_vision.cu
                   src/dsv41/ds4_gguf.cu src/dsv41/ds4_gguf_cpu.cpp src/dsv41/ds4_iq.cu src/dsv41/ds4_iq_cpu.cpp
                   src/dsv41/ds4_tq.cu src/dsv41/ds4_tq_cpu.cpp src/dsv41/ds4_gg_cpu.cpp src/dsv41/ds4_packinfo.cpp src/platform/io_priority.cpp)
    # the commit the binary was built from, readable with --version (set -DSTRATA_BUILD_ID=... for a tree without .git)
    if(NOT STRATA_BUILD_ID AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/BUILD_ID)   # (a git archive has no .git: the packer writes the commit here)
      file(STRINGS ${CMAKE_CURRENT_SOURCE_DIR}/BUILD_ID STRATA_BUILD_ID LIMIT_COUNT 1)
    endif()
    if(NOT STRATA_BUILD_ID)
      execute_process(COMMAND git -C ${CMAKE_CURRENT_SOURCE_DIR} rev-parse --short=9 HEAD OUTPUT_VARIABLE STRATA_BUILD_ID
                      OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    endif()
    if(NOT STRATA_BUILD_ID)
      set(STRATA_BUILD_ID unknown)
    endif()
    set_source_files_properties(src/dsv41/ds4_main.cpp PROPERTIES COMPILE_DEFINITIONS "DS4_BUILD_ID=\"${STRATA_BUILD_ID}\"")
    target_include_directories(strata-dsv41 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories}
                               ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml ${CMAKE_CURRENT_SOURCE_DIR}/src/prefill)
    # strata_prefill: the RDNA3 WMMA dense GEMM (src/prefill/wmma_gemm.cu), which gemm() prefers over hipBLAS on gfx11 (measured
    # 4.97 -> 20-40 TFLOPS on this part: the chunked prompt's dense GEMM is 11.1 s of a 4K prompt at the library's rate)
    target_link_libraries(strata-dsv41 PRIVATE strata_prefill strata_dsv41_kernels ${_strata_gpu_runtime_target} ${_strata_gpu_blas_target})
    find_package(Threads REQUIRED)
    target_link_libraries(strata-dsv41 PRIVATE Threads::Threads)
    if(WIN32 AND STRATA_ENABLE_HIP)   # cudaMemGetInfo is the DXGI-budgeted hip_compat::mem_get_info (src/core/device.cu): on a Strix Halo the
      # carve-out is not all the GPU may use, and the engine sizes its expert tiers by what the budget says is free
      target_link_libraries(strata-dsv41 PRIVATE strata_core)
    endif()
    if(STRATA_NATIVE_EXPERTS)   # Strata's CPU trellis kernels (tq_cpu.hpp) for the trellis experts on the CPU lane
      target_link_libraries(strata-dsv41 PRIVATE strata_kernels_cpu)
      target_compile_definitions(strata-dsv41 PRIVATE STRATA_DSV41_TQ_CPU=1)
    endif()
    if(STRATA_NATIVE_EXPERTS)
      # the CPU lane's ggml-type rows: ggml-cpu's dots against Strata's AVX2 i-quant rows (bits and GB/s); no GPU, no model
      add_executable(ds4_gg_bench tests/dsv41/gg_dot_bench.cpp src/dsv41/ds4_gg_cpu.cpp)
      target_include_directories(ds4_gg_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src/dsv41
                                 ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml)
      target_link_libraries(ds4_gg_bench PRIVATE strata_kernels_cpu Threads::Threads)
      target_compile_definitions(ds4_gg_bench PRIVATE STRATA_DSV41_TQ_CPU=1)
      # the PCIe lane's cost model on this CPU (Project Maya #312's tests/ds4_lane_bench): no GPU, no model
      add_executable(ds4_lane_bench tests/dsv41/ds4_lane_bench.cpp src/dsv41/ds4_gguf_cpu.cpp src/dsv41/ds4_iq_cpu.cpp
                     src/dsv41/ds4_tq_cpu.cpp src/dsv41/ds4_gg_cpu.cpp)
      target_include_directories(ds4_lane_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src/dsv41
                                 ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml)
      target_link_libraries(ds4_lane_bench PRIVATE strata_dsv41_kernels strata_kernels_cpu Threads::Threads)
      target_compile_definitions(ds4_lane_bench PRIVATE STRATA_DSV41_TQ_CPU=1)
    endif()
    # the GGUF kernels against a double-precision reference, the PCIe lane's streamed experts against the VRAM ones' bit for
    # bit (--lane), and the packed KV caches against the BF16 rows (needs a GPU, no model; built by name)
    add_executable(ds4_gguf_test EXCLUDE_FROM_ALL tests/dsv41/ds4_gguf_test.cu src/dsv41/ds4_gguf.cu src/dsv41/ds4_gguf_cpu.cpp
                   src/dsv41/ds4_iq.cu src/dsv41/ds4_iq_cpu.cpp src/dsv41/ds4_kernels.cu src/dsv41/ds4_tq.cu
                   src/dsv41/ds4_tq_cpu.cpp src/dsv41/ds4_gg_cpu.cpp)
    target_include_directories(ds4_gguf_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories}
                               ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml ${CMAKE_CURRENT_SOURCE_DIR}/src/prefill)
    target_link_libraries(ds4_gguf_test PRIVATE strata_prefill strata_dsv41_kernels ${_strata_gpu_runtime_target} Threads::Threads)
    if(STRATA_NATIVE_EXPERTS)
      target_link_libraries(ds4_gguf_test PRIVATE strata_kernels_cpu)
      target_compile_definitions(ds4_gguf_test PRIVATE STRATA_DSV41_TQ_CPU=1)
    endif()
    # the router on a non-finite gate input (valid, distinct picks; the same picks as the host's top-k when finite) and its
    # launch times; needs a GPU, no model; built by name
    add_executable(ds4_route_guard_test EXCLUDE_FROM_ALL tests/dsv41/ds4_route_guard_test.cu src/dsv41/ds4_kernels.cu)
    target_include_directories(ds4_route_guard_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories})
    target_link_libraries(ds4_route_guard_test PRIVATE strata_dsv41_kernels ${_strata_gpu_runtime_target} Threads::Threads)
    if(STRATA_NATIVE_EXPERTS)
      # the trellis experts (device kernels ds4_tq.cu, CPU lane ds4_tq_cpu.cpp) against a double reference; needs a GPU, no model
      # both test .cpp files launch kernels, so they compile as HIP on the AMD backend and as CUDA on the NVIDIA one
      if(STRATA_ENABLE_HIP)
        set(_ds4_test_lang HIP)
      elseif(STRATA_ENABLE_CUDA)
        set(_ds4_test_lang CUDA)
      else()
        set(_ds4_test_lang CXX)
      endif()
      set_source_files_properties(tests/dsv41/tq_expert_test.cpp PROPERTIES LANGUAGE ${_ds4_test_lang})
      add_executable(ds4_tq_test tests/dsv41/tq_expert_test.cpp src/dsv41/ds4_tq.cu src/dsv41/ds4_iq.cu src/dsv41/ds4_tq_cpu.cpp
                     src/dsv41/ds4_iq_cpu.cpp src/dsv41/ds4_gg_cpu.cpp tools/trellis/tqenc.cpp)
      target_include_directories(ds4_tq_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories}
                                 ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/cpu)
      target_link_libraries(ds4_tq_test PRIVATE strata_kernels_cpu ${_strata_gpu_runtime_target} Threads::Threads)
      target_compile_definitions(ds4_tq_test PRIVATE STRATA_DSV41_TQ_CPU=1)
      # the same with the plain-FMA tile instead of the gfx12 WMMA one (what CUDA and gfx11 builds run)
      add_executable(ds4_tq_test_portable tests/dsv41/tq_expert_test.cpp src/dsv41/ds4_tq.cu src/dsv41/ds4_iq.cu src/dsv41/ds4_tq_cpu.cpp
                     src/dsv41/ds4_iq_cpu.cpp src/dsv41/ds4_gg_cpu.cpp tools/trellis/tqenc.cpp)
      target_include_directories(ds4_tq_test_portable PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories}
                                 ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/cpu)
      target_link_libraries(ds4_tq_test_portable PRIVATE strata_kernels_cpu ${_strata_gpu_runtime_target} Threads::Threads)
      target_compile_definitions(ds4_tq_test_portable PRIVATE STRATA_DSV41_TQ_CPU=1 DS4_TQ_PORTABLE=1)
      if(STRATA_ENABLE_HIP)
        target_compile_options(ds4_tq_test_portable PRIVATE "$<$<COMPILE_LANGUAGE:HIP,CXX>:SHELL:-include ${CMAKE_CURRENT_SOURCE_DIR}/include/strata/dsv41/hip_extra.h>")
      endif()
      if(STRATA_ENABLE_HIP)
        target_compile_options(ds4_tq_test PRIVATE "$<$<COMPILE_LANGUAGE:HIP,CXX>:SHELL:-include ${CMAKE_CURRENT_SOURCE_DIR}/include/strata/dsv41/hip_extra.h>")
      endif()
      # the i-quant experts (ds4_iq.cu) against ggml's own decode of the same blocks + a double reference, device and CPU
      # lane, for every type the device takes: the gate a new type (IQ2_XS ..) has to pass before the engine uses it
      set_source_files_properties(tests/dsv41/iq_expert_test.cpp PROPERTIES LANGUAGE ${_ds4_test_lang})
      add_executable(ds4_iq_test tests/dsv41/iq_expert_test.cpp src/dsv41/ds4_iq.cu src/dsv41/ds4_iq_cpu.cpp
                     src/dsv41/ds4_gg_cpu.cpp src/dsv41/ds4_tq.cu src/dsv41/ds4_tq_cpu.cpp)
      target_include_directories(ds4_iq_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories}
                                 ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/cpu)
      target_link_libraries(ds4_iq_test PRIVATE strata_kernels_cpu ${_strata_gpu_runtime_target} Threads::Threads)
      target_compile_definitions(ds4_iq_test PRIVATE STRATA_DSV41_TQ_CPU=1)
      if(STRATA_ENABLE_HIP)
        target_compile_options(ds4_iq_test PRIVATE "$<$<COMPILE_LANGUAGE:HIP,CXX>:SHELL:-include ${CMAKE_CURRENT_SOURCE_DIR}/include/strata/dsv41/hip_extra.h>")
      endif()
      # the dense weights (ds4_iq.cu dequant_rows / mv / f16_rows, ds4_gguf.cu rows / mv, the chunk GEMM) against a CPU reference for every
      # dense type and shape, no ggml, no model: tests/dsv41/dq_dense_test.cpp (run_dq_test.sh runs it a process a type and kernel)
      set_source_files_properties(tests/dsv41/dq_dense_test.cpp PROPERTIES LANGUAGE ${_ds4_test_lang})
      add_executable(ds4_dq_test tests/dsv41/dq_dense_test.cpp src/dsv41/ds4_iq.cu src/dsv41/ds4_tq.cu src/dsv41/ds4_gguf.cu)
      target_include_directories(ds4_dq_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories}
                                 ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml ${CMAKE_CURRENT_SOURCE_DIR}/src/dsv41)
      target_link_libraries(ds4_dq_test PRIVATE strata_prefill ${_strata_gpu_runtime_target} ${_strata_gpu_blas_target} Threads::Threads)
      target_compile_definitions(ds4_dq_test PRIVATE DQ_TEST_GGUF=1 DQ_TEST_GEMM=1)
      if(STRATA_ENABLE_HIP)
        target_compile_options(ds4_dq_test PRIVATE "$<$<COMPILE_LANGUAGE:HIP,CXX>:SHELL:-include ${CMAKE_CURRENT_SOURCE_DIR}/include/strata/dsv41/hip_extra.h>")
      endif()
      # the kept conversations' .meta file and prefix matching (ds4_slotmeta.hpp): no GPU, no model
      add_executable(ds4_slot_test tests/dsv41/slot_test.cpp)
      target_include_directories(ds4_slot_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/dsv41)
      target_compile_features(ds4_slot_test PRIVATE cxx_std_17)
      # restore points (ds4_marks.hpp, from Project Maya #639): which point a prompt goes back to, which ones a read keeps
      add_executable(ds4_marks_test tests/dsv41/marks_test.cpp)
      target_include_directories(ds4_marks_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/dsv41)
      target_compile_features(ds4_marks_test PRIVATE cxx_std_17)
      # the staging ring's slots by the measured host link (ds4_ring_link.hpp, from Project Maya #609)
      add_executable(ds4_ring_link_test tests/dsv41/ring_link_test.cpp)
      target_include_directories(ds4_ring_link_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/dsv41)
      target_compile_features(ds4_ring_link_test PRIVATE cxx_std_17)
      # the serve loop's event queue (ds4_evt.hpp, from Project Maya #587)
      add_executable(ds4_evt_test tests/dsv41/evt_test.cpp)
      target_include_directories(ds4_evt_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/dsv41)
      target_compile_features(ds4_evt_test PRIVATE cxx_std_17)
      find_package(Threads)
      if(Threads_FOUND)
        target_link_libraries(ds4_evt_test PRIVATE Threads::Threads)
      endif()
      add_executable(ds4_experts_rule_test tests/dsv41/experts_rule_test.cpp)
      target_include_directories(ds4_experts_rule_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/dsv41)
      target_compile_features(ds4_experts_rule_test PRIVATE cxx_std_17)
      # the timing pick's per-size-class flow correction (ds4_path_policy.hpp, from Project Maya #612)
      add_executable(ds4_path_policy_test tests/dsv41/path_policy_test.cpp)
      target_include_directories(ds4_path_policy_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/dsv41)
      target_compile_features(ds4_path_policy_test PRIVATE cxx_std_17)
      add_executable(ds4_pick_rule_test tests/dsv41/pick_rule_test.cpp)
      target_include_directories(ds4_pick_rule_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/dsv41)
      target_compile_features(ds4_pick_rule_test PRIVATE cxx_std_17)
    endif()
    if(STRATA_ENABLE_HIP)
      foreach(_t strata_dsv41_kernels strata-dsv41)
        target_compile_options(${_t} PRIVATE "$<$<COMPILE_LANGUAGE:HIP,CXX>:SHELL:-include ${CMAKE_CURRENT_SOURCE_DIR}/include/strata/dsv41/hip_extra.h>")
      endforeach()
    endif()
  endif()

  if(STRATA_ENABLE_HIP)
    enable_testing()
    set(_strata_hip_tests)
    add_executable(hip_prefill_gemm tests/hip/prefill_gemm.cpp)
    target_link_libraries(hip_prefill_gemm PRIVATE strata_prefill strata_hip_runtime)
    add_test(NAME hip_prefill_gemm COMMAND hip_prefill_gemm)
    list(APPEND _strata_hip_tests hip_prefill_gemm)
    add_executable(hip_gemm_f16_io_parity tests/hip/gemm_f16_io_parity.cpp)
    target_link_libraries(hip_gemm_f16_io_parity PRIVATE strata_prefill strata_hip_runtime)
    add_test(NAME hip_gemm_f16_io_parity COMMAND hip_gemm_f16_io_parity)
    list(APPEND _strata_hip_tests hip_gemm_f16_io_parity)
    add_executable(hip_q2_zero tests/hip/q2_zero.cpp)
    target_link_libraries(hip_q2_zero PRIVATE strata_kernels strata_hip_runtime)
    add_test(NAME hip_q2_zero COMMAND hip_q2_zero)
    list(APPEND _strata_hip_tests hip_q2_zero)
    # the QSA layer's fused norm + rope (rms_rope_rows, STRATA_QSA_FUSE_NR) against split_q + rms_rows + rope, bit for bit over the
    # whole output; and the gfx11 prompt GEMMs' full-output coverage (every element written, sampled rows against FP64).
    # GPU, synthetic, no model; exit 77 without a gfx11 device.
    add_executable(hip_qsa_nr_parity src/prefill/qsa_nr_parity.cu)
    target_link_libraries(hip_qsa_nr_parity PRIVATE strata_prefill strata_hip_runtime)
    add_test(NAME hip_qsa_nr_parity COMMAND hip_qsa_nr_parity)
    set_tests_properties(hip_qsa_nr_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
    list(APPEND _strata_hip_tests hip_qsa_nr_parity)
    add_executable(hip_pf_cover_test src/prefill/pf_cover_test.cu)
    target_include_directories(hip_pf_cover_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/prefill)
    target_link_libraries(hip_pf_cover_test PRIVATE strata_prefill strata_hip_runtime)
    add_test(NAME hip_pf_cover_test COMMAND hip_pf_cover_test)
    set_tests_properties(hip_pf_cover_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
    list(APPEND _strata_hip_tests hip_pf_cover_test)
    add_executable(hip_expert_cache_staging tests/hip/expert_cache_staging.cpp)
    target_link_libraries(hip_expert_cache_staging PRIVATE strata_engine)
    add_test(NAME hip_expert_cache_staging COMMAND hip_expert_cache_staging)
    list(APPEND _strata_hip_tests hip_expert_cache_staging)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/intrinsics.cpp")
      add_executable(hip_intrinsics tests/hip/intrinsics.cpp)
      target_link_libraries(hip_intrinsics PRIVATE strata_hip_runtime)
      add_test(NAME hip_intrinsics COMMAND hip_intrinsics)
      list(APPEND _strata_hip_tests hip_intrinsics)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/handoff.cpp")
      add_executable(hip_handoff tests/hip/handoff.cpp)
      target_link_libraries(hip_handoff PRIVATE strata_kernels strata_hip_runtime)
      add_test(NAME hip_handoff COMMAND hip_handoff)
      list(APPEND _strata_hip_tests hip_handoff)
    endif()
    # F21: the plan copy after a host flag, with the default kernels and with STRATA_WAIT_COPY256=1's 16-byte kernel
    add_executable(hip_wait_copy tests/hip/wait_copy.cpp)
    target_link_libraries(hip_wait_copy PRIVATE strata_kernels strata_hip_runtime)
    add_test(NAME hip_wait_copy COMMAND hip_wait_copy)
    add_test(NAME hip_wait_copy_256 COMMAND hip_wait_copy)
    set_tests_properties(hip_wait_copy_256 PROPERTIES ENVIRONMENT "STRATA_WAIT_COPY256=1")
    list(APPEND _strata_hip_tests hip_wait_copy hip_wait_copy_256)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/mapped_alias.cpp")
      # #325: reports what a hipHostGetDevicePointer alias is on this stack (on Windows: the host pointer, and a
      # D2D copy into it does not land - hip_handoff's timeout there). A diagnosis: exits 0 whenever it ran.
      add_executable(hip_mapped_alias tests/hip/mapped_alias.cpp)
      target_link_libraries(hip_mapped_alias PRIVATE strata_kernels strata_hip_runtime)
      add_test(NAME hip_mapped_alias COMMAND hip_mapped_alias)
      set_tests_properties(hip_mapped_alias PROPERTIES SKIP_RETURN_CODE 77)
      list(APPEND _strata_hip_tests hip_mapped_alias)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/native_qsa_score.cpp")
      add_executable(hip_native_qsa_score tests/hip/native_qsa_score.cpp)
      target_link_libraries(hip_native_qsa_score PRIVATE strata_kernels strata_hip_runtime)
      add_test(NAME hip_native_qsa_score COMMAND hip_native_qsa_score)
      list(APPEND _strata_hip_tests hip_native_qsa_score)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/prefill_native_batch.cpp")
      add_executable(hip_prefill_native_batch tests/hip/prefill_native_batch.cpp)
      target_link_libraries(hip_prefill_native_batch PRIVATE strata_kernels strata_hip_runtime)
      add_test(NAME hip_prefill_native_batch COMMAND hip_prefill_native_batch)
      list(APPEND _strata_hip_tests hip_prefill_native_batch)
    endif()
    # Aurora: the prompt GDN recurrence's per-head kernel against the column-split + norm kernels, bitwise
    add_executable(hip_gdn_rec_head tests/hip/gdn_rec_head.cpp)
    target_link_libraries(hip_gdn_rec_head PRIVATE strata_prefill strata_hip_runtime)
    add_test(NAME hip_gdn_rec_head COMMAND hip_gdn_rec_head)
    list(APPEND _strata_hip_tests hip_gdn_rec_head)
    # PR #5096: flag B stays behind queued copies (the same test as the CUDA build's flag_order_test; the HIP compat header maps the runtime calls)
    set_source_files_properties(tests/core/flag_order_test.cu PROPERTIES LANGUAGE HIP)
    add_executable(hip_flag_order_test tests/core/flag_order_test.cu)
    target_include_directories(hip_flag_order_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_link_libraries(hip_flag_order_test PRIVATE strata_hip_runtime Threads::Threads)
    add_test(NAME hip_flag_order_test COMMAND hip_flag_order_test)
    set_tests_properties(hip_flag_order_test PROPERTIES TIMEOUT 60)
    list(APPEND _strata_hip_tests hip_flag_order_test)
    # FK-36 STRATA_PF_COMBINE_WRITE (zsariboga 21107e9d05) and STRATA_HC_GATED16 (jstamagal/Strata-gfx1030): the fused
    # prompt kernels against the kernels they replace, bitwise (GPU, synthetic, no model)
    set_source_files_properties(src/prefill/combine_write_parity.cu src/prefill/gated16_parity.cu PROPERTIES LANGUAGE HIP)
    add_executable(hip_combine_write_parity src/prefill/combine_write_parity.cu)
    target_link_libraries(hip_combine_write_parity PRIVATE strata_prefill strata_hip_runtime)
    add_test(NAME hip_combine_write_parity COMMAND hip_combine_write_parity)
    set_tests_properties(hip_combine_write_parity PROPERTIES SKIP_RETURN_CODE 77)
    list(APPEND _strata_hip_tests hip_combine_write_parity)
    add_executable(hip_gated16_parity src/prefill/gated16_parity.cu)
    target_link_libraries(hip_gated16_parity PRIVATE strata_prefill strata_hip_runtime)
    add_test(NAME hip_gated16_parity COMMAND hip_gated16_parity)
    set_tests_properties(hip_gated16_parity PROPERTIES SKIP_RETURN_CODE 77)
    list(APPEND _strata_hip_tests hip_gated16_parity)
    add_executable(hip_gdn_chunked tests/hip/gdn_chunked.cpp)
    target_link_libraries(hip_gdn_chunked PRIVATE strata_prefill strata_hip_runtime)
    add_test(NAME hip_gdn_chunked COMMAND hip_gdn_chunked)
    add_test(NAME hip_gdn_chunked_off COMMAND hip_gdn_chunked --off)
    add_test(NAME hip_gdn_chunked_default COMMAND hip_gdn_chunked --default)
    # LEADS.md Part S S5: the chunk-32 WMMA kernels (STRATA_GDN_WMMA_PREFILL=1, gfx11), parity against the FP32 recurrence within the bounds of the
    # chunk-16 kernels; the off / default runs above assert that the new kernels never launched (hip_gdn_chunked_ck prints the launch count).
    add_test(NAME hip_gdn_chunked_ck COMMAND hip_gdn_chunked --ck)
    list(APPEND _strata_hip_tests hip_gdn_chunked hip_gdn_chunked_off hip_gdn_chunked_default hip_gdn_chunked_ck)
    # GDN prompt stage bench (gates + conv + recurrence, per-piece times and output/state hashes at 4K/16K/32K); a measurement
    # tool, run by hand with the STRATA_GDN_* knobs under test - no add_test
    add_executable(hip_gdn_stage_bench tests/hip/gdn_stage_bench.cpp)
    target_link_libraries(hip_gdn_stage_bench PRIVATE strata_prefill strata_hip_runtime)
    # #313: the RDNA3 / RDNA3.5 WMMA dense GEMMs (opt-in STRATA_WMMA_GEMM=1) against a reference
    add_executable(hip_prefill_wmma_gemm_parity tests/hip/prefill_wmma_gemm_parity.cpp)
    target_include_directories(hip_prefill_wmma_gemm_parity PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/prefill")
    target_link_libraries(hip_prefill_wmma_gemm_parity PRIVATE strata_prefill strata_hip_runtime)
    add_test(NAME hip_prefill_wmma_gemm_parity COMMAND hip_prefill_wmma_gemm_parity)
    set_tests_properties(hip_prefill_wmma_gemm_parity PROPERTIES SKIP_RETURN_CODE 77)   # no matrix cores: skipped
    list(APPEND _strata_hip_tests hip_prefill_wmma_gemm_parity)
    # S (STRATA_HCD_EXACT): the exact HC down kernel against hipBLASLt solution 1176 / 1177 (needs STRATA_HIPBLASLT_TUNING; exit 77 else)
    add_executable(hip_prefill_hcd_exact_parity tests/hip/prefill_hcd_exact_parity.cpp)
    target_link_libraries(hip_prefill_hcd_exact_parity PRIVATE strata_prefill strata_hip_runtime)
    add_test(NAME hip_prefill_hcd_exact_parity COMMAND hip_prefill_hcd_exact_parity)
    set_tests_properties(hip_prefill_hcd_exact_parity PROPERTIES SKIP_RETURN_CODE 77)
    list(APPEND _strata_hip_tests hip_prefill_hcd_exact_parity)
    # the HC write-back kernel timed at the prompt path's shapes with an output checksum (not a ctest; STRATA_GRW_V picks a variant)
    add_executable(hip_prefill_gr_write_bench tests/hip/prefill_gr_write_bench.cpp)
    target_link_libraries(hip_prefill_gr_write_bench PRIVATE strata_prefill strata_hip_runtime)
    # S6: the AMD fast router against the portable kernel, bitwise
    add_executable(hip_router_fast tests/hip/router_fast.cpp)
    target_link_libraries(hip_router_fast PRIVATE strata_kernels strata_hip_runtime)
    add_test(NAME hip_router_fast COMMAND hip_router_fast)
    list(APPEND _strata_hip_tests hip_router_fast)
    # S6: the RDNA4 matrix-core prompt attention (STRATA_HIP_WMMA) against the FP32 kernel and FP64; skips off gfx12
    # the prompt attention on a recorded selection (STRATA_QSA_DUMP), for A/B of kernel variants (STRATA_QSA_UNION=1)
    add_executable(hip_pa_bench tests/cuda/pa_bench.cpp)
    target_link_libraries(hip_pa_bench PRIVATE strata_kernels strata_hip_runtime)
    add_executable(hip_prompt_attn_wmma src/kernels/qsa_prompt_attn_parity.cpp)
    target_link_libraries(hip_prompt_attn_wmma PRIVATE strata_kernels strata_hip_runtime)
    add_test(NAME hip_prompt_attn_wmma COMMAND hip_prompt_attn_wmma 32768 2048 3)
    set_tests_properties(hip_prompt_attn_wmma PROPERTIES TIMEOUT 600 SKIP_RETURN_CODE 77)
    list(APPEND _strata_hip_tests hip_prompt_attn_wmma)
    # pancake: the BitDecoding-style decode attention on gfx11 matrix cores (STRATA_ATTN_WMMA) vs the FP32 kernel and
    # FP64, int8 / q4_0 / K8V4 pools (GPU, synthetic, no model); skips (77) off gfx11
    add_executable(hip_decode_attn_wmma_parity src/kernels/qsa_decode_attn_wmma_parity.cpp)
    target_link_libraries(hip_decode_attn_wmma_parity PRIVATE strata_kernels strata_hip_runtime)
    add_test(NAME hip_decode_attn_wmma_parity COMMAND hip_decode_attn_wmma_parity)
    set_tests_properties(hip_decode_attn_wmma_parity PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77)
    list(APPEND _strata_hip_tests hip_decode_attn_wmma_parity)
    # STRATA_QSA_WAVE32 (dardeaw 580e251e69): the wave32 decode set against the default kernel, bit for bit
    add_test(NAME hip_qsa_wave32_parity COMMAND ${CMAKE_COMMAND} -DEXE=$<TARGET_FILE:hip_decode_attn_wmma_parity>
             -DOUT=${CMAKE_BINARY_DIR}/qsa-wave32-parity -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/qsa_wave32_parity.cmake)
    # (not in _strata_hip_tests: its 60 s timeout would cut the two runs short)
    set_tests_properties(hip_qsa_wave32_parity PROPERTIES TIMEOUT 600 SKIP_REGULAR_EXPRESSION "SKIP: no gfx11 device")
    if(STRATA_HIPBLASLT_AVAILABLE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/prefill_hipblaslt_gemm.cpp")
      add_executable(hip_prefill_hipblaslt_gemm tests/hip/prefill_hipblaslt_gemm.cpp)
      target_include_directories(hip_prefill_hipblaslt_gemm PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/prefill")
      target_link_libraries(hip_prefill_hipblaslt_gemm PRIVATE strata_prefill strata_hip_runtime roc::hipblaslt roc::hipblas)
      add_test(NAME hip_prefill_hipblaslt_gemm COMMAND hip_prefill_hipblaslt_gemm)
      set_tests_properties(hip_prefill_hipblaslt_gemm PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
      list(APPEND _strata_hip_tests hip_prefill_hipblaslt_gemm)
    endif()
    if(STRATA_ROCBLAS_AVAILABLE)
      # the rocBLAS solution table of the FP16-out prompt GEMMs (gfx103x): opt-in, skips without STRATA_ROCBLAS_TUNING
      add_executable(hip_prefill_rocblas_gemm tests/hip/prefill_rocblas_gemm.cpp)
      target_include_directories(hip_prefill_rocblas_gemm PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/prefill")
      target_link_libraries(hip_prefill_rocblas_gemm PRIVATE strata_prefill strata_hip_runtime roc::rocblas roc::hipblas)
      add_test(NAME hip_prefill_rocblas_gemm COMMAND hip_prefill_rocblas_gemm)
      set_tests_properties(hip_prefill_rocblas_gemm PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
      list(APPEND _strata_hip_tests hip_prefill_rocblas_gemm)
    endif()
    if(_strata_hip_tests)
      set_tests_properties(${_strata_hip_tests} PROPERTIES TIMEOUT 60)
    endif()
    if(TARGET hip_prefill_native_batch)
      set_tests_properties(hip_prefill_native_batch PROPERTIES TIMEOUT 120)
    endif()
    if(TARGET hip_prefill_hipblaslt_gemm)
      set_tests_properties(hip_prefill_hipblaslt_gemm PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
    endif()
    if(TARGET hip_prefill_rocblas_gemm)
      set_tests_properties(hip_prefill_rocblas_gemm PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
    endif()
  endif()

  add_executable(dequant_s2_parity src/kernels/dequant_s2_parity.cpp)
  # The tests are HOST C++ files that call cudaMalloc/cudaMemcpy themselves, so they need the toolkit headers
  # and cudart explicitly: enabling the CUDA language gives those to .cu sources automatically, but a .cpp
  # target is just a C++ target and gets neither.
  target_include_directories(dequant_s2_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(dequant_s2_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME dequant_s2_parity COMMAND dequant_s2_parity --selftest)

  add_executable(s2_gemv_parity src/kernels/s2_gemv_parity.cpp)
  target_include_directories(s2_gemv_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(s2_gemv_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME s2_gemv_parity COMMAND s2_gemv_parity --selftest)

  add_executable(iq_parity src/kernels/iq_parity.cpp)
  target_include_directories(iq_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(iq_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  # TODO 24: the i-quant fixtures are generated, not shipped.  tools/iq_fixture.py needs python3 + numpy
  # and the repository's vendored gguf-py (no pip installs); it writes deterministic fixtures into the
  # BUILD directory (the source tree is not touched).  The CTest fixture makes generation-to-test order
  # explicit even under parallel execution; a fixture-generation failure fails iq_parity with it.
  find_package(Python3 COMPONENTS Interpreter QUIET)
  # the generator needs an interpreter WITH numpy: probe the configured one, the setup's .venv, and the
  # system python3; -DIQ_FIXTURE_PYTHON=... overrides the search outright.
  set(_iq_python "")
  set(_iq_candidates "")
  if(IQ_FIXTURE_PYTHON)
    list(APPEND _iq_candidates ${IQ_FIXTURE_PYTHON})
  else()
    if(Python3_Interpreter_FOUND)
      list(APPEND _iq_candidates ${Python3_EXECUTABLE})
    endif()
    list(APPEND _iq_candidates "${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin/python"
                                "${CMAKE_CURRENT_SOURCE_DIR}/.venv/Scripts/python.exe"
                                /usr/bin/python3
                                python3)
  endif()
  foreach(_cand IN LISTS _iq_candidates)
    if(_cand STREQUAL "")
      continue()
    endif()
    execute_process(COMMAND ${_cand} -c "import numpy" OUTPUT_QUIET ERROR_QUIET RESULT_VARIABLE _iq_probe)
    if(_iq_probe EQUAL 0)
      set(_iq_python "${_cand}")
      break()
    endif()
  endforeach()
  if(NOT _iq_python STREQUAL "")
    add_test(NAME iq_parity_fixtures
             COMMAND ${_iq_python} ${CMAKE_CURRENT_SOURCE_DIR}/tools/iq_fixture.py
                     --out ${CMAKE_CURRENT_BINARY_DIR}/iq_fixture)
    # exit 3: numpy or the vendored gguf-py is missing (a trimmed third_party) - a skip, not a failure
    set_tests_properties(iq_parity_fixtures PROPERTIES FIXTURES_SETUP iq_fixture_data SKIP_RETURN_CODE 3)
    add_test(NAME iq_parity COMMAND iq_parity ${CMAKE_CURRENT_BINARY_DIR}/iq_fixture)
    set_tests_properties(iq_parity PROPERTIES FIXTURES_REQUIRED iq_fixture_data SKIP_RETURN_CODE 3)
  else()
    message(STATUS "STRATA tests: no python3 with numpy was found (the configured interpreter and .venv "
                   "were probed) - the iq_parity fixtures and its test are not registered; the fixtures "
                   "need python3 with numpy and the repository's vendored gguf-py")
  endif()
  if(STRATA_ENABLE_CUDA)
    # native_mmvq's multi_exact contract, bitwise: a T-column call against T single-column calls on the same Q8_1
    # bytes, with the flag off as the negative control (synthetic, GPU, no model; the control assumes 32-lane warps)
    add_executable(mmvq_multi_parity src/kernels/mmvq_multi_parity.cpp)
    target_include_directories(mmvq_multi_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(mmvq_multi_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME mmvq_multi_parity COMMAND mmvq_multi_parity)
    if(STRATA_HIP_GFX906)   # the CUDA layout, where the negative control has power (the wave64 one is exact at every T)
      add_test(NAME mmvq_multi_parity_cuda_layout COMMAND mmvq_multi_parity)
      set_tests_properties(mmvq_multi_parity_cuda_layout PROPERTIES ENVIRONMENT "STRATA_MMVQ_WAVE=0")
    endif()
  endif()
  # android-imdad caa9b00115: a HIP build compiled with -DSTRATA_HIP_MMVQ_IL (in CMAKE_HIP_FLAGS or CMAKE_CXX_FLAGS) has
  # the interleaved path too, so its parity test is built there (the default HIP build is unchanged: no flag, no target)
  if(STRATA_ENABLE_HIP AND NOT STRATA_ENABLE_CUDA AND
     ("${CMAKE_HIP_FLAGS} ${CMAKE_CXX_FLAGS}" MATCHES "STRATA_HIP_MMVQ_IL"))
    add_executable(mmvq_il_parity src/kernels/mmvq_il_parity.cpp)
    set_source_files_properties(src/kernels/mmvq_il_parity.cpp PROPERTIES LANGUAGE HIP)
    target_link_libraries(mmvq_il_parity PRIVATE strata_kernels strata_hip_runtime)
    add_test(NAME mmvq_il_parity COMMAND mmvq_il_parity)
  endif()
  if(STRATA_ENABLE_CUDA)
    # fork F4: the 2-4 column dense projections from the interleaved q8_1 copy, bitwise vs native_mmvq (GPU, synthetic)
    add_executable(mmvq_il_parity src/kernels/mmvq_il_parity.cpp)
    target_include_directories(mmvq_il_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(mmvq_il_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME mmvq_il_parity COMMAND mmvq_il_parity)
    # sm_89's opt-in tables (#3453, STRATA_MMVQ_IL_89=1): the table check only (no case matches MMVQ_IL_ONLY)
    add_test(NAME mmvq_il_parity_89table COMMAND mmvq_il_parity)
    set_tests_properties(mmvq_il_parity_89table PROPERTIES ENVIRONMENT "STRATA_MMVQ_IL_89=1;MMVQ_IL_ONLY=no-such-case")
    # the opt-in STRATA_MMVQ_IL_PF kernels (hoisted group loads, exact integer forms): every variant bit-checked against
    # native_mmvq for every type, shape, T and rows choice
    add_test(NAME mmvq_il_parity_pf COMMAND mmvq_il_parity --pf 0,2,3,4,5,6)
    set_tests_properties(mmvq_il_parity_pf PROPERTIES TIMEOUT 900)
    # the wide dequant kernels (a thread per 8 values; sm_61's default), bitwise vs the per-group ones (GPU, synthetic,
    # no model; --bench adds old/new timings)
    add_executable(dequant_wide_parity src/kernels/dequant_wide_parity.cpp)
    target_include_directories(dequant_wide_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(dequant_wide_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME dequant_wide_parity COMMAND dequant_wide_parity)
  endif()
  # programmatic dependent launch (pdl.hpp) in a captured verify-shaped chain: bitwise vs ordinary launches over
  # replays with poisoned buffers, and only kernel-to-kernel programmatic edges (GPU, synthetic, no model; the edges
  # are only made on sm_90+, elsewhere it checks that there are none).  NVIDIA only: PDL is a CUDA feature.
  if(STRATA_ENABLE_CUDA AND NOT STRATA_HIP_GFX906)
    add_executable(pdl_parity src/kernels/pdl_parity.cpp)
    target_include_directories(pdl_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(pdl_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME pdl_parity COMMAND pdl_parity)
    # PDL is opt-in (STRATA_DF_PDL); the test checks the opted-in path, whose PDL capture forces programmatic launches
    set_tests_properties(pdl_parity PROPERTIES ENVIRONMENT "STRATA_DF_PDL=1")
  endif()
  # the IQ kernels that decode a weight part once for every column/entry, bitwise vs the per-column ones
  # (GPU, synthetic, no model; --bench adds old/new timings)
  add_executable(iq_multi_parity src/kernels/iq_multi_parity.cpp)
  target_include_directories(iq_multi_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(iq_multi_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME iq_multi_parity COMMAND iq_multi_parity)
  # the Gyro trellis decode kernels (TQ2_T / TQK6 / TQK7) on synthetic blocks: decode-once vs per-column bitwise, output
  # checksums to compare two builds byte for byte, --bench for timings (GPU, no model)
  add_executable(tq_pascal_bench src/kernels/tq_pascal_bench.cpp)
  target_include_directories(tq_pascal_bench PRIVATE ${_strata_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml)
  target_link_libraries(tq_pascal_bench PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME tq_pascal_bench COMMAND tq_pascal_bench)
  set_tests_properties(iq_multi_parity PROPERTIES ENVIRONMENT "STRATA_KQ_SPLIT=1")   # the Q4_K / Q5_K / Q8_0 Split path against the old kernels
  # the same Split path on the other routes it can meet: the generic multi kernels (no V2K) and the fused gate/up + SwiGLU kernel, and the sub-16-row
  # gate/up route switched off (a K-quant row has 160 dots, not the 80 the sub-16 rows assume: STRATA_KQ_SPLIT=1 must stay bitwise on all of them)
  add_test(NAME iq_multi_parity_kq_nov2k COMMAND iq_multi_parity)
  set_tests_properties(iq_multi_parity_kq_nov2k PROPERTIES ENVIRONMENT "STRATA_KQ_SPLIT=1;STRATA_EXPERT_V2K=0")
  add_test(NAME iq_multi_parity_kq_swiglu COMMAND iq_multi_parity)
  set_tests_properties(iq_multi_parity_kq_swiglu PROPERTIES ENVIRONMENT "STRATA_KQ_SPLIT=1;STRATA_GU_SWIGLU=1")
  add_test(NAME iq_multi_parity_kq_nosub16 COMMAND iq_multi_parity)
  set_tests_properties(iq_multi_parity_kq_nosub16 PROPERTIES ENVIRONMENT "STRATA_KQ_SPLIT=1;STRATA_NO_SUB16_GU=1")
  # A33 / item 48: the EXPDEC runs with STRATA_EXPDEC_SWIGLU=1 take expdec_gu_swiglu_kernel (gate/up + SwiGLU + q8_1 in one
  # launch): the grouped output must stay bitwise the old kernels' (its runs with LUT copies take the SwiGLU kernel too)
  add_test(NAME iq_multi_parity_expdec_swiglu COMMAND iq_multi_parity)
  set_tests_properties(iq_multi_parity_expdec_swiglu PROPERTIES ENVIRONMENT "STRATA_EXPDEC_SWIGLU=1")
  # the prompt path's DeltaNet recurrence: gdn_rec_kh_kernel against gdn_rec_cols_pipe_kernel, bitwise (GPU,
  # synthetic, no model; --bench adds timings).  NVIDIA only: cp.async and the CUDA occupancy API (not on gfx906)
  if(STRATA_ENABLE_CUDA AND NOT STRATA_HIP_GFX906)
    # Independent pinned expert uploads: byte parity and stream/event ordering.
    add_executable(dma_batch_parity tests/core/dma_batch_parity.cu)
    target_include_directories(dma_batch_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(dma_batch_parity PRIVATE ${_strata_gpu_runtime_target})
    add_test(NAME dma_batch_parity COMMAND dma_batch_parity)
    set_tests_properties(dma_batch_parity PROPERTIES TIMEOUT 120)
    # PR #5096: flag B stays behind queued copies (delayed host-function copy, a consumer kernel, graph replay, every device)
    add_executable(flag_order_test tests/core/flag_order_test.cu)
    target_include_directories(flag_order_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(flag_order_test PRIVATE ${_strata_gpu_runtime_target} Threads::Threads)
    add_test(NAME flag_order_test COMMAND flag_order_test)
    set_tests_properties(flag_order_test PROPERTIES TIMEOUT 60)
    if(WIN32)
      add_test(NAME dma_batch_registered_parity COMMAND dma_batch_parity --registered)
      set_tests_properties(dma_batch_registered_parity PROPERTIES TIMEOUT 120)
    endif()
    add_executable(gdn_rec_parity src/prefill/gdn_rec_parity.cu)
    target_link_libraries(gdn_rec_parity PRIVATE ${_strata_gpu_runtime_target})
    add_test(NAME gdn_rec_parity COMMAND gdn_rec_parity)
    add_executable(gdn_snap_parity src/prefill/gdn_snap_parity.cu)   # LEADS.md Part O O6: the in-chunk snapshot kernel against the plain recurrence, bit for bit
    target_include_directories(gdn_snap_parity PRIVATE include)
    target_link_libraries(gdn_snap_parity PRIVATE strata_prefill ${_strata_gpu_runtime_target})
    add_test(NAME gdn_snap_parity COMMAND gdn_snap_parity)
    # STRATA_GDN_TC=1: the tensor-core helpers of the scan, each on one warp against a double-precision reference.  Any sm_80+
    # card runs them; the scan itself needs 122 KB of shared memory a block (sm_80, sm_90), where gdn_rec_parity prints
    # "not on this card" for the tc variant
    add_test(NAME gdn_rec_parity_selftest_frag COMMAND gdn_rec_parity --selftest-frag)
    set_tests_properties(gdn_rec_parity_selftest_frag PROPERTIES SKIP_RETURN_CODE 77)
    # the production-linked GDN parity / benchmark harness (no kernel copies: it calls gdn_gates, gdn_conv and
    # gdn_recurrence of strata_prefill through the GdnProbe of include/strata/prefill/gdn_probe.hpp, against an FP64
    # oracle from tests/gdn/gdn_fixture.hpp).  Usage: docs/GDN_CONTRACT.md.  The smoke test is small and CPU-cheap.
    execute_process(COMMAND git -C ${CMAKE_CURRENT_SOURCE_DIR} rev-parse --short=9 HEAD OUTPUT_VARIABLE _gdn_sha
                    OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    if(NOT _gdn_sha)
      set(_gdn_sha unknown)
    endif()
    add_executable(gdn_harness src/prefill/gdn_harness.cu)
    target_include_directories(gdn_harness PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/gdn)
    target_compile_definitions(gdn_harness PRIVATE GDN_HARNESS_SHA="${_gdn_sha}")
    target_link_libraries(gdn_harness PRIVATE strata_prefill)
    add_test(NAME gdn_harness_smoke COMMAND gdn_harness --T 400 --chunk 160 --cuts 37 --paths auto,keyhead,pipe --ref-heads 0,17)
    set_tests_properties(gdn_harness_smoke PROPERTIES TIMEOUT 300)
    # the prompt path's BF16 products against cuBLAS's own BF16 GEMM, within fp32 rounding (sm_7x runs them on the
    # FP16 tensor cores; GPU, synthetic, no model; --bench adds timings)
    add_executable(gemm_bf16_parity src/prefill/gemm_bf16_parity.cu)
    target_link_libraries(gemm_bf16_parity PRIVATE strata_prefill )
    add_test(NAME gemm_bf16_parity COMMAND gemm_bf16_parity)
    # STRATA_DEQUANT_SIDE: Gemm::native with the dense dequant on a side stream (two scratches) against the serial form,
    # bitwise (GPU, synthetic, no model; 77 without a device)
    add_executable(gemm_dequant_side_parity src/prefill/gemm_dequant_side_parity.cu)
    target_link_libraries(gemm_dequant_side_parity PRIVATE strata_prefill )
    add_test(NAME gemm_dequant_side_parity COMMAND gemm_dequant_side_parity)
    set_tests_properties(gemm_dequant_side_parity PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(gemm_w16_parity src/prefill/gemm_w16_parity.cu)
    target_link_libraries(gemm_w16_parity PRIVATE strata_prefill )
    add_test(NAME gemm_w16_parity COMMAND gemm_w16_parity)
    set_tests_properties(gemm_w16_parity PROPERTIES SKIP_RETURN_CODE 77)
    # Pascal, opt-in STRATA_DENSE_F32=1: the dense projections' FP16 GEMMs as cublasSgemm on FP32 copies, bitwise vs
    # the cuBLAS FP16 call over a sweep of chunk sizes (GPU, synthetic, no model; --full sweeps every size, --bench
    # adds timings).  Not a ctest: whether the two agree is a property of the cuBLAS build, which this checks.
    add_executable(gemm_f32_parity src/prefill/gemm_f32_parity.cu)
    target_link_libraries(gemm_f32_parity PRIVATE strata_prefill )
    # the hyper-connection read's fused up projection + mix (gr_upmix, STRATA_HC_UPMIX) against cuBLAS + gr_mix_r,
    # bitwise where cuBLAS sums K in the same order, else within FP32 rounding and as close to FP64 (GPU, synthetic,
    # no model; --bench adds timings)
    add_executable(gr_upmix_parity src/prefill/gr_upmix_parity.cu)
    target_link_libraries(gr_upmix_parity PRIVATE strata_prefill )
    add_test(NAME gr_upmix_parity COMMAND gr_upmix_parity)
    set_tests_properties(gr_upmix_parity PROPERTIES SKIP_RETURN_CODE 77)
    # STRATA_HC_WN4 (rdna3 3dbb40516): the 16-byte-access write + norm against the scalar gr_write_norm_rs, bitwise
    # (GPU, synthetic, no model)
    add_executable(gr_wn4_parity src/prefill/gr_wn4_parity.cu)
    target_link_libraries(gr_wn4_parity PRIVATE strata_prefill )
    add_test(NAME gr_wn4_parity COMMAND gr_wn4_parity)
    set_tests_properties(gr_wn4_parity PROPERTIES SKIP_RETURN_CODE 77)
    # FK-36, STRATA_PF_COMBINE_WRITE (zsariboga 21107e9d05): the combine fused with the write + next-half norm against
    # moe_combine + gr_write_norm_rs, bitwise (GPU, synthetic, no model)
    add_executable(combine_write_parity src/prefill/combine_write_parity.cu)
    target_link_libraries(combine_write_parity PRIVATE strata_prefill )
    add_test(NAME combine_write_parity COMMAND combine_write_parity)
    set_tests_properties(combine_write_parity PROPERTIES SKIP_RETURN_CODE 77)
    # the two kernels of the layer-major prompt path (STRATA_PREFILL_LAYER_MAJOR=1, #3976): moe_shared_init and
    # moe_scatter_add against a host reference, bitwise for the scatter (GPU, synthetic, no model)
    add_executable(lm_kernels_parity src/prefill/lm_kernels_parity.cu)
    target_link_libraries(lm_kernels_parity PRIVATE strata_prefill )
    add_test(NAME lm_kernels_parity COMMAND lm_kernels_parity)
    set_tests_properties(lm_kernels_parity PROPERTIES SKIP_RETURN_CODE 77)
    # hc_q8_to_bf16 on the stream it is given: the layer-major prompt walk expanded a STRATA_HC_REQ8
    # hyper-connection projection on the default stream while its GEMMs read another.  Synthetic, no model.
    add_executable(hc_q8_stream_test tests/cuda/hc_q8_stream_test.cu)
    target_link_libraries(hc_q8_stream_test PRIVATE strata_prefill )
    add_test(NAME hc_q8_stream COMMAND hc_q8_stream_test)
    set_tests_properties(hc_q8_stream PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  endif()
  # native_expert_grouped's group stride and fused SwiGLU + q8_1, bitwise vs the launches before them (GPU, synthetic,
  # no model; --bench adds v1/new timings of a window's 48 calls in a graph)
  add_executable(native_grouped_parity src/kernels/native_grouped_parity.cpp)
  target_include_directories(native_grouped_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(native_grouped_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME native_grouped_parity COMMAND native_grouped_parity)
  add_executable(mmvf_rows_parity src/kernels/mmvf_rows_parity.cpp)
  target_include_directories(mmvf_rows_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(mmvf_rows_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME mmvf_rows_parity COMMAND mmvf_rows_parity)
  set_tests_properties(mmvf_rows_parity PROPERTIES ENVIRONMENT "STRATA_MMVF_ROWS=1" TIMEOUT 120)
  if(STRATA_HIP_GFX906)
    add_test(NAME native_grouped_fused_parity COMMAND native_grouped_parity)
    set_tests_properties(native_grouped_fused_parity PROPERTIES
      ENVIRONMENT "STRATA_HIP_SWIGLU_FUSED=1;STRATA_EXP_MODE=7" TIMEOUT 120)
    add_executable(gfx906_gdn_rec_head tests/hip/gdn_rec_head.cpp)
    target_include_directories(gfx906_gdn_rec_head PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(gfx906_gdn_rec_head PRIVATE strata_prefill ${_strata_gpu_runtime_target})
    add_test(NAME gfx906_gdn_rec_head COMMAND gfx906_gdn_rec_head)
    set_tests_properties(gfx906_gdn_rec_head PROPERTIES TIMEOUT 120)
  endif()
  if(STRATA_ENABLE_CUDA)
    # the Volta prompt experts (gemm_iq_f16_grouped, STRATA_PF_WMMA) against a double reference; skipped below sm_70
    add_executable(pf_wmma_parity src/kernels/pf_wmma_parity.cpp)
    target_include_directories(pf_wmma_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(pf_wmma_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME pf_wmma_parity COMMAND pf_wmma_parity)
    set_tests_properties(pf_wmma_parity PROPERTIES SKIP_RETURN_CODE 77)
  endif()
  add_executable(shared_expert_parity src/kernels/shared_expert_parity.cpp)
  target_include_directories(shared_expert_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(shared_expert_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME shared_expert_parity COMMAND shared_expert_parity --selftest)
  # the split / batched verify-window kernels (from eddoursul's fork), bitwise vs the kernels they replace
  if(STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP)
    add_executable(verify_parity src/kernels/verify_parity.cpp)
    target_include_directories(verify_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(verify_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME verify_parity COMMAND verify_parity --selftest)
  endif()
  # BW-DENSE: the v3 read's weight-prefetch variants against the plain v3 read, bit for bit, and their cold-weight time
  add_executable(gr_v3_screen src/kernels/gr_v3_screen.cpp)
  target_include_directories(gr_v3_screen PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(gr_v3_screen PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_executable(mmvf_unr_hash src/kernels/mmvf_unr_hash.cpp)
  target_include_directories(mmvf_unr_hash PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(mmvf_unr_hash PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_executable(fused_gr_bench src/kernels/fused_gr_bench.cpp)
  target_include_directories(fused_gr_bench PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(fused_gr_bench PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_executable(router_chain_bench src/kernels/router_chain_bench.cpp)
  target_include_directories(router_chain_bench PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(router_chain_bench PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  # B6: the dense projections' time per verify row at the model's shapes, default vs STRATA_B6_MMVQ_ROWS, bitwise
  if(STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP)
    add_executable(b6_mmvq_bench src/kernels/b6_mmvq_bench.cpp)
    target_include_directories(b6_mmvq_bench PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(b6_mmvq_bench PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  endif()
  add_executable(gr_parity src/kernels/gr_parity.cpp)
  target_include_directories(gr_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(gr_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME gr_parity COMMAND gr_parity --selftest)

  add_executable(gdn_parity src/kernels/gdn_parity.cpp)
  target_include_directories(gdn_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(gdn_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME gdn_parity COMMAND gdn_parity --selftest)
  # #3948: the same checks through the 4-blocks-a-head GDN step (the default on gfx1151), whose output-norm kernel writes the
  # STRATA_QFUSE q8_1 image on its own
  add_test(NAME gdn_parity_split COMMAND gdn_parity --selftest)
  set_tests_properties(gdn_parity_split PROPERTIES ENVIRONMENT "STRATA_GDN_SPLIT=1")

  # v100/gdn-chunk: the chunked GDN prompt recurrence vs the token recurrence and a host reference (GPU,
  # synthetic, no model).  The chunked path changes the summation order - FP32-level, not bit-exact - so the
  # test asserts measured error bounds, and --selftest pins them.
  if(STRATA_BUILD_TESTS AND STRATA_ENABLE_CUDA)
    add_executable(gdn_chunk_parity src/kernels/gdn_chunk_parity.cpp)
    target_include_directories(gdn_chunk_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(gdn_chunk_parity PRIVATE strata_prefill ${_strata_gpu_runtime_target})
    add_test(NAME gdn_chunk_parity COMMAND gdn_chunk_parity --selftest)
    set_tests_properties(gdn_chunk_parity PROPERTIES SKIP_RETURN_CODE 77)

    # v100/gdn-chunk: the micro benchmark (CUDA events, real GDN shapes): chunked vs recurrent prompt path.
    add_executable(gdn_chunk_bench bench/gdn_chunk_bench.cpp)
    target_include_directories(gdn_chunk_bench PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(gdn_chunk_bench PRIVATE strata_prefill ${_strata_gpu_runtime_target})
  endif()

  add_executable(s2_gemv_q8_parity src/kernels/s2_gemv_q8_parity.cpp)
  target_include_directories(s2_gemv_q8_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(s2_gemv_q8_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME s2_gemv_q8_parity COMMAND s2_gemv_q8_parity --selftest)

  add_executable(sampler_parity src/kernels/sampler_parity.cpp)
  target_include_directories(sampler_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(sampler_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME sampler_parity COMMAND sampler_parity --selftest)
  set_tests_properties(sampler_parity PROPERTIES ENVIRONMENT "STRATA_OLD_SAMPLER=0;STRATA_SAMPLER_ONE_BLOCK=0")
  # the GPU verifier of probabilistic draft acceptance against the host reference (STRATA_SPEC_PROB)
  add_executable(spec_verify_parity src/kernels/spec_verify_parity.cpp)
  target_include_directories(spec_verify_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(spec_verify_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME spec_verify_parity COMMAND spec_verify_parity)
  set_tests_properties(spec_verify_parity PROPERTIES ENVIRONMENT "STRATA_OLD_SAMPLER=0;STRATA_SAMPLER_ONE_BLOCK=0")
  # the DEVICE block verifier (STRATA_MTP_BLOCK_VERIFY, S12 follow-up) against its serial twin (spec_block_dev.hpp run_serial) on the same logits
  add_executable(spec_block_verify_parity src/kernels/spec_block_verify_parity.cpp)
  target_include_directories(spec_block_verify_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(spec_block_verify_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME spec_block_verify_parity COMMAND spec_block_verify_parity)
  set_tests_properties(spec_block_verify_parity PROPERTIES ENVIRONMENT "STRATA_OLD_SAMPLER=0;STRATA_SAMPLER_ONE_BLOCK=0")
  # MOD_PLAN.md section 6 item 17 part 17 (STRATA_DEVICE_ACCEPT): the device accept + commit record vs the host rule
  add_executable(device_accept_parity src/kernels/device_accept_parity.cpp)
  target_include_directories(device_accept_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(device_accept_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME device_accept_parity COMMAND device_accept_parity)
  set_tests_properties(device_accept_parity PROPERTIES SKIP_RETURN_CODE 77)
  # LEADS.md "OEA sibling-aware routing" (STRATA_OEA): the window re-route vs its host reference
  add_executable(oea_route_parity src/kernels/oea_route_parity.cpp)
  target_include_directories(oea_route_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(oea_route_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME oea_route_parity COMMAND oea_route_parity)
  set_tests_properties(oea_route_parity PROPERTIES SKIP_RETURN_CODE 77)
  # the explicit mu / NULL verifier of the gated proposal (STRATA_SPEC_PROB=1, pick gate) against a CPU oracle
  add_executable(spec_proposal_parity src/kernels/spec_proposal_parity.cpp)
  target_include_directories(spec_proposal_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(spec_proposal_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME spec_proposal_parity COMMAND spec_proposal_parity)
  set_tests_properties(spec_proposal_parity PROPERTIES ENVIRONMENT "STRATA_OLD_SAMPLER=0;STRATA_SAMPLER_ONE_BLOCK=0" TIMEOUT 120)
  # pancake (LEADS.md activation sparsity / BlockFFN union / PowerInfer down layout / LQER): teal_sparsify, down_t_gemv and
  # lowrank_q81_apply against host references (GPU, synthetic, no model)
  add_executable(ffn_sparse_parity src/kernels/ffn_sparse_parity.cpp)
  target_include_directories(ffn_sparse_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(ffn_sparse_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME ffn_sparse_parity COMMAND ffn_sparse_parity)
  # pancake (LEADS.md R-KV): rkv_update's eviction set and rkv_mask_scores against the host rule (GPU, synthetic)
  add_executable(rkv_parity src/kernels/rkv_parity.cpp)
  target_include_directories(rkv_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(rkv_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME rkv_parity COMMAND rkv_parity)
  # pancake (LEADS.md XAttention): the block selection against the host rule, tau >= 1 against dense causal attention in
  # FP64, the sparse attention against FP64 over the kernel's own mask (GPU, synthetic; skips on wave64)
  add_executable(xattn_parity src/kernels/xattn_parity.cpp)
  target_include_directories(xattn_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(xattn_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME xattn_parity COMMAND xattn_parity)
  set_tests_properties(xattn_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # the same fixtures on the other two sampled paths: the one-block kernel and the 0.1.20 kernel
  add_test(NAME sampler_parity_one_block COMMAND sampler_parity --selftest)
  set_tests_properties(sampler_parity_one_block PROPERTIES ENVIRONMENT "STRATA_OLD_SAMPLER=0;STRATA_SAMPLER_ONE_BLOCK=1")
  add_test(NAME sampler_parity_old COMMAND sampler_parity --selftest)
  set_tests_properties(sampler_parity_old PROPERTIES ENVIRONMENT "STRATA_OLD_SAMPLER=1;STRATA_SAMPLER_ONE_BLOCK=0")
  # S19: the decode QSA top-k and the greedy argmax on thread-block clusters (sm_90+) vs the one-CTA kernels, bitwise,
  # captured in a graph too (GPU, synthetic, no model; skips below sm_90); --bench: per-call times
  if(STRATA_ENABLE_CUDA)
    add_executable(decode_cluster_parity src/kernels/decode_cluster_parity.cpp)
    target_include_directories(decode_cluster_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(decode_cluster_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME decode_cluster_parity COMMAND decode_cluster_parity --selftest)
  endif()

  add_executable(rope_parity src/kernels/rope_parity.cpp)
  target_include_directories(rope_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(rope_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME rope_parity COMMAND rope_parity --selftest)
  if(STRATA_ENABLE_HIP)
    # STRATA_NORM_ROPE=2 / 3 (jstamagal/Strata-gfx1030): check 6 (fused norm + rope bitwise the two kernels) with the
    # rotation written as `apply` (2) or with contraction off (3); the form that passes on a card is the one to run
    add_test(NAME rope_parity_form2 COMMAND rope_parity --selftest)
    set_tests_properties(rope_parity_form2 PROPERTIES ENVIRONMENT "STRATA_NORM_ROPE=2")
    add_test(NAME rope_parity_form3 COMMAND rope_parity --selftest)
    set_tests_properties(rope_parity_form3 PROPERTIES ENVIRONMENT "STRATA_NORM_ROPE=3")
    # a diagnostic, not a gate: on gfx1100 form 3 is not bitwise (12372 elements differ) and form 2 is (TEST_LEDGER.md), so it
    # would fail `ctest -L gpu` there for ever.  -DSTRATA_ROPE_FORM_DIAG=ON runs it on another card.
    if(NOT STRATA_ROPE_FORM_DIAG)
      set_tests_properties(rope_parity_form3 PROPERTIES DISABLED TRUE)
    endif()
  endif()

  add_executable(quantize_act_parity src/kernels/quantize_act_parity.cpp)
  target_include_directories(quantize_act_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(quantize_act_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME quantize_act_parity COMMAND quantize_act_parity --selftest)

  # the verify window's routing in one multi-column BF16 projection + one top-k, bitwise the per-token calls
  add_executable(route_window_parity src/kernels/route_window_parity.cpp)
  target_include_directories(route_window_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(route_window_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME route_window_parity COMMAND route_window_parity)

  # STRATA_ROUTE_RESIDENT's swap: the warp-per-token kernel against a scalar reference of the same semantics,
  # bitwise on the ids, the weights and the four counters (GPU, synthetic, no model)
  add_executable(route_resident_parity src/kernels/route_resident_parity.cu)
  target_include_directories(route_resident_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(route_resident_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME route_resident_parity COMMAND route_resident_parity)
  set_tests_properties(route_resident_parity PROPERTIES TIMEOUT 120)

  add_executable(router_top10_parity src/kernels/router_top10_parity.cpp)
  target_include_directories(router_top10_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(router_top10_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME router_top10_parity COMMAND router_top10_parity --selftest)
  # U2b (STRATA_SAMPLER_F32, STRATA_ROUTER_F32): the f32 clones of the sampler tail and the router against the f64
  # originals through the public entry points, fixed seeds, --quick = 4096 rows per set (about 5 s).  Asserts the
  # TEST_LEDGER.md T-1111 / T-1113 bounds: default path launches no clone, greedy 0 mismatches, sampled tail <= 8 per 1e6
  # rows (boundary events), router ids 0 mismatches, weights within 5e-7 relative (about 4 f32 ulps).  77 = no device.  The one_block
  # twin runs the same on the one-block sampler path.
  add_executable(sampler_f32_parity tools/pancake/probes/sampler_f32_parity.cu)
  target_include_directories(sampler_f32_parity PRIVATE ${_strata_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(sampler_f32_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME sampler_f32_parity COMMAND sampler_f32_parity --quick)
  set_tests_properties(sampler_f32_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120
                       ENVIRONMENT "STRATA_OLD_SAMPLER=0;STRATA_SAMPLER_ONE_BLOCK=0")
  add_test(NAME sampler_f32_parity_one_block COMMAND sampler_f32_parity --quick)
  set_tests_properties(sampler_f32_parity_one_block PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120
                       ENVIRONMENT "STRATA_OLD_SAMPLER=0;STRATA_SAMPLER_ONE_BLOCK=1")
  # #783 PR-c: the multi-token router and the k = 10 float4 combine, bitwise against the single-token contracts
  add_executable(native_multi_parity src/kernels/native_multi_parity.cpp)
  target_include_directories(native_multi_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(native_multi_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME native_multi_parity COMMAND native_multi_parity)
  # #783 PR-d: the batched K/V append (INT8, Q4_0, the hybrid fold) against the per-cell appends, memcmp
  add_executable(kv_steps_parity src/kernels/kv_steps_parity.cpp)
  target_include_directories(kv_steps_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(kv_steps_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME kv_steps_parity COMMAND kv_steps_parity)
  # #783 PR-e: the device-built expert plan (parallel grouping + prefix scan) against a host replay of its contract
  add_executable(resident_plan_parity src/kernels/resident_plan_parity.cpp)
  target_include_directories(resident_plan_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(resident_plan_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME resident_plan_parity COMMAND resident_plan_parity)
  # #783 PR-g: the multi-token hyper-connection read/write (exact-T projections under them) against the single-token calls
  add_executable(gr_multi_parity src/kernels/gr_multi_parity.cpp)
  target_include_directories(gr_multi_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(gr_multi_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME gr_multi_parity COMMAND gr_multi_parity)
  # STRATA_HC_PERSIST=1: the persistent hyper-connection read against the default multi read (bounded, two runs bitwise),
  # and with the variable unset it never runs (a skip where the card cannot hold its 80 blocks, and on CUDA)
  add_executable(hc_persist_parity src/kernels/hc_persist_parity.cpp)
  target_include_directories(hc_persist_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(hc_persist_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME hc_persist_parity COMMAND hc_persist_parity)
  add_test(NAME hc_persist_default_off COMMAND hc_persist_parity --off)
  add_test(NAME hc_persist_q8_parity COMMAND hc_persist_parity --q8)   # STRATA_HC_PERSIST_Q8 (LEADS.md B64)
  # MOD_PLAN item 93: pancake's RDNA3 kernels against the generic ones on random inputs (bounded, two runs bitwise;
  # 77 = skip on a wave64 card).  rdna_gr.cu: one test per kernel variant the environment selects (the BF16 read with
  # 1 / 2 / 4 rows per wave, the int8 read, its int8-activation A8 form, A8 with the inject rows in their own blocks,
  # and that in one fused launch).  rdna_mmvq.cu: Q4_K / Q5_K / Q6_K / IQ4_XS, 1..8 columns.  Label `gpu`.
  if(STRATA_BUILD_TESTS AND STRATA_ENABLE_HIP AND NOT STRATA_HIP_GFX906)
    add_executable(rdna_gr_parity src/kernels/rdna_gr_parity.cpp)
    target_include_directories(rdna_gr_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(rdna_gr_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME rdna_gr_parity COMMAND rdna_gr_parity)
    add_test(NAME rdna_gr_parity_rw1 COMMAND rdna_gr_parity)
    add_test(NAME rdna_gr_parity_rw4 COMMAND rdna_gr_parity)
    add_test(NAME rdna_gr_parity_q8 COMMAND rdna_gr_parity --q8)
    add_test(NAME rdna_gr_parity_a8 COMMAND rdna_gr_parity --q8 --tol 3e-2)
    add_test(NAME rdna_gr_parity_a8_injup COMMAND rdna_gr_parity --q8 --tol 3e-2)
    add_test(NAME rdna_gr_parity_a8_fused COMMAND rdna_gr_parity --q8 --tol 3e-2)
    set(_rdna_gr_off "STRATA_GR_RDNA_A8=0;STRATA_GR_INJ_UP=0;STRATA_GR_FUSED=0;STRATA_GR_RDNA_ONLY=0")
    set_tests_properties(rdna_gr_parity rdna_gr_parity_q8 PROPERTIES ENVIRONMENT "${_rdna_gr_off};STRATA_GR_RDNA_RW=2")
    set_tests_properties(rdna_gr_parity_rw1 PROPERTIES ENVIRONMENT "${_rdna_gr_off};STRATA_GR_RDNA_RW=1")
    set_tests_properties(rdna_gr_parity_rw4 PROPERTIES ENVIRONMENT "${_rdna_gr_off};STRATA_GR_RDNA_RW=4")
    set_tests_properties(rdna_gr_parity_a8 PROPERTIES ENVIRONMENT "STRATA_GR_RDNA_A8=1;STRATA_GR_INJ_UP=0;STRATA_GR_FUSED=0")
    set_tests_properties(rdna_gr_parity_a8_injup PROPERTIES ENVIRONMENT "STRATA_GR_RDNA_A8=1;STRATA_GR_INJ_UP=1;STRATA_GR_FUSED=0")
    set_tests_properties(rdna_gr_parity_a8_fused PROPERTIES ENVIRONMENT "STRATA_GR_RDNA_A8=1;STRATA_GR_INJ_UP=1;STRATA_GR_FUSED=1")
    set_tests_properties(rdna_gr_parity rdna_gr_parity_rw1 rdna_gr_parity_rw4 rdna_gr_parity_q8 rdna_gr_parity_a8
                         rdna_gr_parity_a8_injup rdna_gr_parity_a8_fused PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
    add_executable(rdna_mmvq_parity src/kernels/rdna_mmvq_parity.cpp)
    target_include_directories(rdna_mmvq_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(rdna_mmvq_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME rdna_mmvq_parity COMMAND rdna_mmvq_parity)
    # the sweep goes to 32 columns; the kernel takes 17..32 only with this (default limit 16): 193 false FAILs without it
    set_tests_properties(rdna_mmvq_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120 ENVIRONMENT "STRATA_RDNA_KQ_MAXCOLS=32")
    # LEADS.md Part U U7 STRATA_VERIFY_GEMV_CHAINS=2|4: the chain kernels bitwise the original RDNA kernels (GPU; the env is set through rdna_chains_override)
    add_executable(rdna_chains_parity src/kernels/rdna_chains_parity.cpp)
    target_include_directories(rdna_chains_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(rdna_chains_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME rdna_chains_parity COMMAND rdna_chains_parity)
    set_tests_properties(rdna_chains_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
    # STRATA_MMVQ_SET (jstamagal/Strata-gfx1030 324081287b): the one-launch projection set bitwise native_mmvq, both reductions
    add_executable(mmvq_set_parity src/kernels/mmvq_set_parity.cpp)
    target_include_directories(mmvq_set_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(mmvq_set_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME mmvq_set_parity COMMAND mmvq_set_parity)
    add_test(NAME mmvq_set_parity_tsum COMMAND mmvq_set_parity)
    set_tests_properties(mmvq_set_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
    set_tests_properties(mmvq_set_parity_tsum PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120 ENVIRONMENT "STRATA_TSUM=1")
    # STRATA_HEAD_WIDE / STRATA_HEAD_SAMPLE / STRATA_ROUTE_PLAN (jstamagal/Strata-gfx1030 ef00764552): the wide head, the
    # staged sampler and the one-launch route plan bitwise the kernels they replace
    add_executable(head_wide_parity src/kernels/head_wide_parity.cpp)
    target_include_directories(head_wide_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(head_wide_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME head_wide_parity COMMAND head_wide_parity)
    add_test(NAME head_wide_parity_tsum COMMAND head_wide_parity)
    set_tests_properties(head_wide_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
    set_tests_properties(head_wide_parity_tsum PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600 ENVIRONMENT "STRATA_TSUM=1")
    add_executable(route_plan_parity src/kernels/route_plan_parity.cpp)
    target_include_directories(route_plan_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(route_plan_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME route_plan_parity COMMAND route_plan_parity)
    set_tests_properties(route_plan_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  endif()
  if(STRATA_HIP_GFX906)
    # the S6 router (STRATA_HIP_ROUTER_FAST=1 on gfx906) against the portable kernel, bitwise, on wave64
    add_executable(hip_router_fast tests/hip/router_fast.cpp)
    target_include_directories(hip_router_fast PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(hip_router_fast PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  endif()

  add_executable(s_gemv_parity src/kernels/s_gemv_parity.cpp)
  target_include_directories(s_gemv_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(s_gemv_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME s_gemv_parity COMMAND s_gemv_parity --selftest)

  add_executable(elementwise_parity src/kernels/elementwise_parity.cpp)
  target_include_directories(elementwise_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(elementwise_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME elementwise_parity COMMAND elementwise_parity --selftest)

  add_executable(bf16_gemv_parity src/kernels/bf16_gemv_parity.cpp)
  target_include_directories(bf16_gemv_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(bf16_gemv_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME bf16_gemv_parity COMMAND bf16_gemv_parity --selftest)

  # the V100 fusion work: every fused kernel against its unfused pipeline, bitwise, and the before/after
  # CUDA-event timings at decode shapes (`--bench`).  It is a .cu because it carries the unfused reference
  # kernels it compares against.
  if(STRATA_BUILD_TESTS AND STRATA_ENABLE_CUDA)
    add_executable(fusions_parity bench/micro/fusions_parity.cu)
    target_include_directories(fusions_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(fusions_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME fusions_parity COMMAND fusions_parity)
  endif()

  add_executable(s_gemv_q8k_parity src/kernels/s_gemv_q8k_parity.cpp)
  target_include_directories(s_gemv_q8k_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(s_gemv_q8k_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME s_gemv_q8k_parity COMMAND s_gemv_q8k_parity --selftest)

  add_executable(qsa_parity src/kernels/qsa_parity.cpp)
  target_include_directories(qsa_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(qsa_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME qsa_parity COMMAND qsa_parity --selftest)

  # the QSA top-k the engine dispatches against the original kernel: identical ids on both sides of the register
  # kernel's reach, with tied and with equal scores (synthetic, no model)
  add_executable(qsa_topk_parity src/kernels/qsa_topk_parity.cpp)
  target_include_directories(qsa_topk_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(qsa_topk_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME qsa_topk_parity COMMAND qsa_topk_parity --selftest)
  # the register kernel from the smallest prompt batch (the line gfx1151 moves to 4096 blocks): same ids at every case
  add_test(NAME qsa_topk_parity_reg_always COMMAND qsa_topk_parity --selftest)
  set_tests_properties(qsa_topk_parity_reg_always PROPERTIES ENVIRONMENT "STRATA_TOPK_REG_MIN_BLOCKS=0")

  # ---- P2.S4: the PLE n-gram hash, the IQ4_NL table read, and the PLE block ----
  # `ngram.cpp` is host-only but lives in `strata_kernels` because `ple.cu` shares its geometry constants, and
  # splitting them across two libraries would only add a layer.
  #
  # The pack, the original GGUF and the ggml capture are all REQUIRED inputs: this test's oracles are real
  # artifacts, so the working directory is pinned to the source tree and a missing input is a hard error
  # INSIDE the test.  A test that passes by finding nothing to compare is the failure mode this project keeps
  # re-learning.
  add_executable(ple_parity src/kernels/ple_parity.cpp)
  target_include_directories(ple_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(ple_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  set(STRATA_PLE_FIXTURE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/bench/micro" CACHE PATH
      "Directory containing required ple_in.bin and ple_out.bin parity fixtures")
  add_test(NAME ple_parity COMMAND ple_parity --selftest
    --in "${STRATA_PLE_FIXTURE_DIR}/ple_in.bin" --out "${STRATA_PLE_FIXTURE_DIR}/ple_out.bin"
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  # STRATA_PLE_COMPACT: the raw IQ4_NL rows dequantized on the device against the host decode, bit for bit (synthetic, no model)
  add_executable(ple_iq4nl_dequant_test src/kernels/ple_iq4nl_dequant_test.cpp)
  target_include_directories(ple_iq4nl_dequant_test PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(ple_iq4nl_dequant_test PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME ple_iq4nl_dequant_test COMMAND ple_iq4nl_dequant_test)
  set_tests_properties(ple_iq4nl_dequant_test PROPERTIES SKIP_RETURN_CODE 77)

  # Plan v0.3 P7: INT8 KV storage vs a host reference and vs the FP16 path (GPU, synthetic, no model).
  add_executable(kv_q8_parity src/kernels/kv_q8_parity.cpp)
  target_include_directories(kv_q8_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(kv_q8_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME kv_q8_parity COMMAND kv_q8_parity)

  # upstream #5655: STRATA_ROUTE_PRIOR's top-10 on NaN / -inf logits (valid distinct ids, no OOB) + host reference (GPU, synthetic)
  add_executable(route_prior_test src/kernels/route_prior_test.cpp)
  target_include_directories(route_prior_test PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(route_prior_test PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME route_prior_test COMMAND route_prior_test)

  # KV streaming (docs/kv-streaming-design.md): streamed vs resident attention, bitwise (GPU, synthetic, no model).
  add_executable(kv_stream_parity src/kernels/kv_stream_parity.cpp)
  target_include_directories(kv_stream_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(kv_stream_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME kv_stream_parity COMMAND kv_stream_parity)

  # #2403: the verify window's KV calls on a streamed layer and on a ring (steps appends with the host copy, batched
  # resolve + attention, plain launches and graph replays), q4_0 / int8 / K8V4 (GPU, synthetic, no model).
  add_executable(kv_window_parity src/kernels/kv_window_parity.cpp)
  target_include_directories(kv_window_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(kv_window_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME kv_window_parity COMMAND kv_window_parity)

  # PR #120: the hybrid K8V4 KV (INT8 K + rotated Q4_0 V) vs host references (GPU, synthetic, no model).
  add_executable(kv_hybrid_parity src/kernels/kv_hybrid_parity.cpp)
  target_include_directories(kv_hybrid_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(kv_hybrid_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME kv_hybrid_parity COMMAND kv_hybrid_parity)
  # PR #21: Q4_0 KV with Walsh-Hadamard rotation vs a host reference (GPU, synthetic, no model).
  add_executable(kv_q4_parity src/kernels/kv_q4_parity.cpp)
  target_include_directories(kv_q4_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(kv_q4_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME kv_q4_parity COMMAND kv_q4_parity)
  # the verify window's one-launch forms (hyper-connection write, PLE post-ops with the commit's
  # history snapshots) vs the per-token launches they replace, bitwise (GPU, synthetic, no model)
  add_executable(verify_batch_parity src/kernels/verify_batch_parity.cpp)
  target_include_directories(verify_batch_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(verify_batch_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME verify_batch_parity COMMAND verify_batch_parity)
  # #2234: the batch window's one-launch-for-all-rows kernels vs the per-row launches, bitwise (GPU, synthetic)
  add_executable(batch_rows_parity src/kernels/batch_rows_parity.cpp)
  target_include_directories(batch_rows_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(batch_rows_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME batch_rows_parity COMMAND batch_rows_parity)
  add_executable(cvec_parity src/kernels/cvec_parity.cpp)
  target_include_directories(cvec_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(cvec_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME cvec_parity COMMAND cvec_parity)

  # The rewritten per-hit and grouped expert kernels vs the previous ones, bitwise (GPU, synthetic, no model).
  # `--bench` adds previous/new timings on engine-like shapes.
  add_executable(s2_expert_grouped_parity src/kernels/s2_expert_grouped_parity.cpp)
  target_include_directories(s2_expert_grouped_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(s2_expert_grouped_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME s2_expert_grouped_parity COMMAND s2_expert_grouped_parity --selftest)

  # Plan v0.3 P3: native MMVQ for 1..8 tokens (bitwise selftest + --bench timing); synthetic data, no model.
  if(STRATA_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/micro/native_mmvq_multi.cpp")
    add_executable(native_mmvq_multi bench/micro/native_mmvq_multi.cpp)
    target_include_directories(native_mmvq_multi PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(native_mmvq_multi PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME native_mmvq_multi COMMAND native_mmvq_multi --selftest)
  endif()

  # Plan v0.3 P0.1: working-set lock of a host region (CPU only).
  add_executable(platform_memory_test src/platform/memory_test.cpp)
  target_link_libraries(platform_memory_test PRIVATE strata_core ${_strata_gpu_runtime_target})
  add_test(NAME platform_memory_test COMMAND platform_memory_test)
  set_tests_properties(platform_memory_test PROPERTIES SKIP_RETURN_CODE 77)   # 77: ulimit -l below the 256 MiB lock

  # The pinned-memory headroom (pin_budget.hpp) against a simulated ceiling; skips without a GPU.
  add_executable(pin_budget_test src/core/pin_budget_test.cpp)
  target_link_libraries(pin_budget_test PRIVATE strata_core ${_strata_gpu_runtime_target})
  add_test(NAME pin_budget_test COMMAND pin_budget_test)

  # #3431: the expert arena's registered ranges keep their GPU aliases clear of the process's own memory (Windows HIP; else skips)
  add_executable(pinned_alias_test src/core/pinned_alias_test.cpp)
  target_link_libraries(pinned_alias_test PRIVATE strata_core ${_strata_gpu_runtime_target})
  add_test(NAME pinned_alias_test COMMAND pinned_alias_test)
  set_tests_properties(pinned_alias_test PROPERTIES SKIP_RETURN_CODE 77)

  # #3350 / #3470: the conversation copy streams and events are pooled across short-lived threads (needs a device, else skips)
  add_executable(conversation_copy_streams_test src/core/conversation_copy_streams_test.cpp)
  target_include_directories(conversation_copy_streams_test PRIVATE include)
  target_link_libraries(conversation_copy_streams_test PRIVATE strata_core ${_strata_gpu_runtime_target})
  add_test(NAME conversation_copy_streams_test COMMAND conversation_copy_streams_test)
  set_tests_properties(conversation_copy_streams_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)

  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(pinned_shared_test src/core/pinned_shared_test.cpp)
    target_link_libraries(pinned_shared_test PRIVATE strata_core ${_strata_gpu_runtime_target})
    add_test(NAME pinned_shared_test COMMAND pinned_shared_test)
  endif()
  if(WIN32)   # the replicas' shared expert arena as a named section (src/core/pinned.cu): two arenas, a child process, the last handle
    add_executable(pinned_shared_win_test src/core/pinned_shared_win_test.cpp)
    target_include_directories(pinned_shared_win_test PRIVATE include)
    target_link_libraries(pinned_shared_win_test PRIVATE strata_core ${_strata_gpu_runtime_target})
    add_test(NAME pinned_shared_win_test COMMAND pinned_shared_win_test)
    set_tests_properties(pinned_shared_win_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
  endif()

  # Plan v0.3 P2: the n-gram table read straight from the SSD. The selftest needs only the CPU and a temp file.
  add_executable(ple_reader_test src/ngram/ple_reader_test.cpp)
  target_include_directories(ple_reader_test PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(ple_reader_test PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME ple_reader_selftest COMMAND ple_reader_test --selftest)

  # #3602: the same reader under load - several clients, a tiny row cache, one in-flight slot, injected delays, rows on
  # every page phase, late-writer checks, the reader after a failed read. CPU and a temp file only; 77 = no direct reads here.
  add_executable(ple_reader_stress_test src/ngram/ple_reader_stress_test.cpp)
  target_include_directories(ple_reader_stress_test PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(ple_reader_stress_test PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME ple_reader_stress COMMAND ple_reader_stress_test)
  set_tests_properties(ple_reader_stress PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

  # 0.2.7: the PLE residency rule (table + expert arena + headroom); header-only, needs nothing
  add_executable(ple_residency_test src/core/ple_residency_test.cpp)
  target_include_directories(ple_residency_test PRIVATE include)
  add_test(NAME ple_residency_test COMMAND ple_residency_test)

  # #4474: the automatic expert cache's slot rule (the late allocation priced); header-only, needs nothing
  add_executable(auto_cache_test src/core/auto_cache_test.cpp)
  target_include_directories(auto_cache_test PRIVATE include)
  add_test(NAME auto_cache_test COMMAND auto_cache_test)

  # 0.2.7 (#3911): the qwen35 host sampler's penalties on a short (draft-vocab) logit row; header-only, CPU
  add_executable(qwen35_sampling_test src/qwen35/sampling_test.cpp)
  target_include_directories(qwen35_sampling_test PRIVATE include)
  add_test(NAME qwen35_sampling_test COMMAND qwen35_sampling_test)
  # LEADS.md gputier 5f7c616102: STRATA_Q36_PROMPT_SWAPS's parse; header-only, CPU
  add_executable(q36_prompt_swaps_test src/qwen35/q36_prompt_swaps_test.cpp)
  add_test(NAME q36_prompt_swaps_test COMMAND q36_prompt_swaps_test)
  # LEADS.md gputier 803f98afdc: STRATA_SWIGLU_SKIM's rule (native_expert.hpp, inline); CPU
  add_executable(swiglu_skim_test src/kernels/cpu/swiglu_skim_test.cpp)
  target_include_directories(swiglu_skim_test PRIVATE include)
  add_test(NAME swiglu_skim_test COMMAND swiglu_skim_test)

  # The GPU test runs ON THE TARGET PC. `--selftest` allocates
  # and writes real VRAM, so a machine without a device fails this test rather than skipping it silently -
  # which is correct: an engine that targets one GPU should not report a pass for having no GPU.
  if(STRATA_ENABLE_CUDA)
    add_test(NAME cuda_device_selftest COMMAND strata-device --selftest)
  else()
    add_test(NAME hip_device_selftest COMMAND strata-device --selftest)
  endif()

  # ---- P2.S5: the GraphRegistry --------------------------------------------------
  # A .cu because the test needs real kernels to capture; it links `strata_core` and not `strata_kernels`,
  # because what it exercises is the capture machinery and not any kernel in it.
  if(STRATA_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/micro/graph_registry_test.cu")
    add_executable(graph_registry_test bench/micro/graph_registry_test.cu)
    target_include_directories(graph_registry_test PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(graph_registry_test PRIVATE strata_core ${_strata_gpu_runtime_target})
    add_test(NAME graph_registry_test COMMAND graph_registry_test)
  endif()

  # ---- P2.S5's GATE: is a device<->pinned-memory handoff graph-capturable? --------------------
  # The doorbell protocol puts the D2H of `x_f` and the miss list INSIDE G[l] - that is the whole overlap.  The
  # phase doc says to verify this "before building on it", and this project has already lost two rounds to
  # building first (a memory-only spin that DEADLOCKS on Windows, and a `cudaEventRecord` inside a capture that
  # is SILENTLY DROPPED).  It links only cudart: it is about the capture machinery, not about any kernel.
  if(STRATA_ENABLE_CUDA AND STRATA_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/micro/pinned_capture.cu")
    add_executable(pinned_capture bench/micro/pinned_capture.cu)
    target_include_directories(pinned_capture PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(pinned_capture PRIVATE ${_strata_gpu_runtime_target})
    add_test(NAME pinned_capture COMMAND pinned_capture)
  endif()

  # Tells tests/CMakeLists.txt to add the CUDA-dependent Catch2 target.  It cannot be declared there
  # unconditionally: tests/ is added at the end of this file, but the flag has to be known before it runs.
  if(STRATA_ENABLE_CUDA)
    set(STRATA_CUDA_TESTS ON)
  endif()
endif()

# ---- strata_kernels_cpu (P2.S3) ----
#
# A SEPARATE LIBRARY from `strata_kernels`, and `/arch:AVX512` is set on the SOURCE rather than on the target
# so that the flag applies only to the TU that needs it.  Both parts matter:
#
#   * the CPU expert kernel uses `_mm256_dpbusd_epi32` (AVX512-VNNI) and `_mm256_multishift_epi64_epi8`
#     (AVX512-VBMI); without the flag MSVC reports undeclared intrinsics and never mentions AVX-512;
#   * a TU compiled WITH `/arch:AVX512` may use AVX-512 in ANY of its code, so the scalar fallback and the
#     test drivers must NOT be in it - otherwise the fallback is not a fallback, it is the same bet with
#     worse opt-out.  `cpu_require_expert_support()` therefore refuses at startup on a CPU without the
#     features, and the fallback exists for tests, exactly as P2.S3 specifies.
# Plan v0.3 P6: speculation components that need no GPU.
add_library(strata_spec STATIC src/spec/suffix_drafter.cpp src/spec/controller.cpp src/spec/draft_policy.cpp
            src/spec/draft_source.cpp src/spec/disco.cpp src/spec/suffix_index.cpp)
target_include_directories(strata_spec PUBLIC include)
# LEADS.md section 3 (Token Recycling, SSD-lite, Hydra top-2): STRATA_TOKEN_RECYCLE / STRATA_SSD_LITE / STRATA_HYDRA_TOP2 (opt-in)
find_package(Threads REQUIRED)
target_sources(strata_spec PRIVATE src/spec/recycle_drafts.cpp)
target_link_libraries(strata_spec PUBLIC Threads::Threads)
if(STRATA_BUILD_TESTS)
  add_executable(arch_defaults_test src/core/arch_defaults_test.cpp src/core/arch_defaults.cpp)
  target_include_directories(arch_defaults_test PRIVATE include)
  add_test(NAME arch_defaults_test COMMAND arch_defaults_test)
  add_executable(pcie_share_rule_test src/core/pcie_share_rule_test.cpp)
  target_include_directories(pcie_share_rule_test PRIVATE include)
  add_test(NAME pcie_share_rule_test COMMAND pcie_share_rule_test)
  add_executable(calibrate_ratio_test src/core/calibrate_ratio_test.cpp)
  target_include_directories(calibrate_ratio_test PRIVATE include)
  add_test(NAME calibrate_ratio_test COMMAND calibrate_ratio_test)
  # STRATA_AMD_COMMUNITY_TUNING: the switch turns each community-made AMD change off (header only; run from the source tree)
  add_executable(amd_community_test src/core/amd_community_test.cpp)
  target_include_directories(amd_community_test PRIVATE include)
  target_compile_definitions(amd_community_test PRIVATE EXPECT_DOT_BUILT=1)
  add_test(NAME amd_community_test COMMAND amd_community_test WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_executable(amd_community_test_dot_off src/core/amd_community_test.cpp)   # the -DSTRATA_AMD_COMMUNITY_TUNING=OFF build
  target_include_directories(amd_community_test_dot_off PRIVATE include)
  target_compile_definitions(amd_community_test_dot_off PRIVATE EXPECT_DOT_BUILT=0 STRATA_AMD_COMMUNITY_DOT_OFF=1)
  add_test(NAME amd_community_test_dot_off COMMAND amd_community_test_dot_off WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_executable(gfx12_extra_test src/core/gfx12_extra_test.cpp src/core/arch_defaults.cpp)   # gfx12 extra defaults and their off switches
  target_include_directories(gfx12_extra_test PRIVATE include)
  add_test(NAME gfx12_extra_test COMMAND gfx12_extra_test)
  add_executable(nv_defaults_test src/core/nv_defaults_test.cpp src/core/nv_defaults.cpp)   # the sm_121 (GB10) table and its two off switches
  target_include_directories(nv_defaults_test PRIVATE include)
  add_test(NAME nv_defaults_test COMMAND nv_defaults_test)
  add_executable(kva_test src/prefill/kva_test.cpp)   # KVA: the switch, the automatic tail, the reasons a read is turned away
  target_include_directories(kva_test PRIVATE include)
  add_test(NAME kva_test COMMAND kva_test)
  add_executable(adapt_async_default_test src/core/adapt_async_default_test.cpp)
  target_include_directories(adapt_async_default_test PRIVATE include)
  add_test(NAME adapt_async_default_test COMMAND adapt_async_default_test)
  add_executable(epoch_bandit_test src/core/epoch_bandit_test.cpp)   # MOD_PLAN A44: STRATA_BANDIT's epoch bandit
  target_include_directories(epoch_bandit_test PRIVATE include)
  add_test(NAME epoch_bandit_test COMMAND epoch_bandit_test)
  add_executable(tier_protect_test src/program/tier_protect_test.cpp)   # MOD_PLAN.md section 6 items 19/26: STRATA_ADAPT_PROTECT
  target_include_directories(tier_protect_test PRIVATE include)
  add_test(NAME tier_protect_test COMMAND tier_protect_test)
  # LEADS.md Part Q7: STRATA_TUNE_PAIRED, the paired sequential decision of the swaps-per-round climb (header-only, no GPU)
  add_executable(swap_budget_paired_test tests/program/swap_budget_paired_test.cpp)
  target_include_directories(swap_budget_paired_test PRIVATE include)
  add_test(NAME swap_budget_paired_test COMMAND swap_budget_paired_test)

  # LEADS.md Part Q4: STRATA_SWAP_GRACE (a swapped-in expert is no victim for N rounds) and STRATA_COUNT_KEPT (the usage counts keep only the
  # rows a verify window kept); both header-only, no GPU
  add_executable(swap_grace_test tests/program/swap_grace_test.cpp)
  target_include_directories(swap_grace_test PRIVATE include)
  add_test(NAME swap_grace_test COMMAND swap_grace_test)
  add_executable(kept_count_test tests/program/kept_count_test.cpp)
  target_include_directories(kept_count_test PRIVATE include)
  add_test(NAME kept_count_test COMMAND kept_count_test)
  # LEADS.md Part Q3: STRATA_MTP_SLOTS, the host map + CLOCK policy of the MTP drafter's expert slots and the acceptance proxy (header-only, no GPU)
  add_executable(mtp_slots_test tests/core/mtp_slots_test.cpp)
  target_include_directories(mtp_slots_test PRIVATE include)
  add_test(NAME mtp_slots_test COMMAND mtp_slots_test)
  add_executable(head_shortlist_test src/program/head_shortlist_test.cpp)   # MOD_PLAN.md section 6 item 38: STRATA_HEAD_SHORTLIST
  target_include_directories(head_shortlist_test PRIVATE include)
  add_test(NAME head_shortlist_test COMMAND head_shortlist_test)
  add_executable(head_gather_test src/core/head_gather_test.cpp)   # item 38: STRATA_HEAD_SHORTLIST_GATHER, the gathered head against the full head + mask (host)
  target_include_directories(head_gather_test PRIVATE include)
  add_test(NAME head_gather_test COMMAND head_gather_test)
  add_executable(tier_miss_budget_test src/program/tier_miss_budget_test.cpp)   # MOD_PLAN.md section 6 item 20: STRATA_TIER_MISS_BUDGET
  target_include_directories(tier_miss_budget_test PRIVATE include)
  add_test(NAME tier_miss_budget_test COMMAND tier_miss_budget_test)
  add_executable(knob_trial_test src/program/knob_trial_test.cpp)   # MOD_PLAN.md section 6 item 36: STRATA_KNOB_TRIAL decision rule
  target_include_directories(knob_trial_test PRIVATE include)
  add_test(NAME knob_trial_test COMMAND knob_trial_test)
  add_executable(ckpt_async_plan_test src/program/ckpt_async_plan_test.cpp)   # MOD_PLAN.md section 6 item 37: STRATA_CKPT_ASYNC on HIP
  target_include_directories(ckpt_async_plan_test PRIVATE include)
  add_test(NAME ckpt_async_plan_test COMMAND ckpt_async_plan_test)
  add_executable(ckpt_stride_test src/program/ckpt_stride_test.cpp)   # MOD_PLAN.md section 6 item 42: STRATA_CKPT_STRIDE
  target_include_directories(ckpt_stride_test PRIVATE include)
  add_test(NAME ckpt_stride_test COMMAND ckpt_stride_test)
  add_executable(ple_warm_test src/program/ple_warm_test.cpp)   # MOD_PLAN.md section 6 item 50: STRATA_PLE_WARM
  target_include_directories(ple_warm_test PRIVATE include)
  add_test(NAME ple_warm_test COMMAND ple_warm_test)
  add_executable(ple_admit_test tests/program/ple_admit_test.cpp)   # LEADS.md Part W B99: STRATA_PLE_ADMIT_GATHER whole-prompt gather
  target_include_directories(ple_admit_test PRIVATE include)
  add_test(NAME ple_admit_test COMMAND ple_admit_test)
  add_executable(free_settle_test src/program/free_settle_test.cpp)   # LEADS.md Part P L5: STRATA_FREE_SETTLE_MS
  target_include_directories(free_settle_test PRIVATE include)
  add_test(NAME free_settle_test COMMAND free_settle_test)
  add_executable(copy_lane_test src/spec/copy_lane_test.cpp)   # LEADS.md Part P L1: STRATA_LOOKUP_COPYLANE
  target_include_directories(copy_lane_test PRIVATE include)
  add_test(NAME copy_lane_test COMMAND copy_lane_test)
  add_executable(session_keep_root_test src/core/session_keep_root_test.cpp src/core/conversation_file.cpp)   # MOD_PLAN.md section 6 item 44: STRATA_SESSION_KEEP_ROOT
  target_include_directories(session_keep_root_test PRIVATE include)
  add_test(NAME session_keep_root_test COMMAND session_keep_root_test)
  add_test(NAME session_keep_root_test_on COMMAND session_keep_root_test)
  set_tests_properties(session_keep_root_test_on PROPERTIES ENVIRONMENT "STRATA_SESSION_KEEP_ROOT=1")
  add_executable(diag_rules_test src/core/diag_rules_test.cpp)   # MOD_PLAN.md section 7: T-602 guard rule, T-613 / T-630 diagnostic lines
  target_include_directories(diag_rules_test PRIVATE include)
  add_test(NAME diag_rules_test COMMAND diag_rules_test)
  add_executable(lookahead_weights_test src/program/lookahead_weights_test.cpp)   # MOD_PLAN.md section 6 item 29: STRATA_LOOKAHEAD_WEIGHTS / STRATA_PRED_DUMP
  target_include_directories(lookahead_weights_test PRIVATE include)
  add_test(NAME lookahead_weights_test COMMAND lookahead_weights_test)
  add_executable(copy_batch_test src/core/copy_batch_test.cpp)   # LEADS.md Part T row T7: STRATA_DECODE_COPY_BATCH (host logic, fake backend)
  target_include_directories(copy_batch_test PRIVATE include)
  add_test(NAME copy_batch_test COMMAND copy_batch_test)
  add_executable(prefetch_prev_test src/program/prefetch_prev_test.cpp)   # MOD_PLAN.md section 6 (BigMoeOnEdge switches): STRATA_PREFETCH_PREV
  target_include_directories(prefetch_prev_test PRIVATE include)
  add_test(NAME prefetch_prev_test COMMAND prefetch_prev_test)
  add_executable(pcopy_rest_test src/program/pcopy_rest_test.cpp)   # LEADS.md Part S row S7: STRATA_PCOPY_REST_USAGE (the rule, host only)
  target_include_directories(pcopy_rest_test PRIVATE include)
  add_test(NAME pcopy_rest_test COMMAND pcopy_rest_test)
  add_executable(swap_budget_residency_test src/program/swap_budget_residency_test.cpp)   # LEADS.md Part S row S8: STRATA_SWAP_BUDGET_RESIDENCY (schedule + budget, host only)
  target_include_directories(swap_budget_residency_test PRIVATE include)
  add_test(NAME swap_budget_residency_test COMMAND swap_budget_residency_test)
  add_executable(decode_order_test src/core/decode_order_test.cpp)   # LEADS.md Part S row S11: STRATA_DECODE_ORDER_SMALL (launch-order table, host only)
  target_include_directories(decode_order_test PRIVATE include)
  add_test(NAME decode_order_test COMMAND decode_order_test)
  add_executable(mtp_head_host_test src/core/mtp_head_host_test.cpp)   # LEADS.md Part S row S13: STRATA_MTP_HEAD_HOST (placement rule + budget arithmetic, host only)
  target_include_directories(mtp_head_host_test PRIVATE include)
  add_test(NAME mtp_head_host_test COMMAND mtp_head_host_test)
  add_executable(qsa_skip_short_test src/core/qsa_skip_short_test.cpp)   # LEADS.md Part S row S10: STRATA_QSA_SKIP_SHORT (the host rule, not wired)
  target_include_directories(qsa_skip_short_test PRIVATE include)
  add_test(NAME qsa_skip_short_test COMMAND qsa_skip_short_test)
  add_executable(route_range_test src/program/route_range_test.cpp)   # MOD_PLAN.md section 6 (BigMoeOnEdge switches): STRATA_ROUTE_RANGE
  target_include_directories(route_range_test PRIVATE include)
  add_test(NAME route_range_test COMMAND route_range_test)
  add_executable(lookahead_skip_test src/program/lookahead_skip_test.cpp)   # MOD_PLAN.md section 6 (the BigMoeOnEdge switches, LEADS.md Part I): STRATA_LOOKAHEAD_SKIP_DROPPED
  target_include_directories(lookahead_skip_test PRIVATE include)
  add_test(NAME lookahead_skip_test COMMAND lookahead_skip_test)
  add_executable(lookahead_ctrl_test src/program/lookahead_ctrl_test.cpp)   # MOD_PLAN.md section 6 (the BigMoeOnEdge switches, LEADS.md Part I): STRATA_LOOKAHEAD_CTRL
  target_include_directories(lookahead_ctrl_test PRIVATE include)
  add_test(NAME lookahead_ctrl_test COMMAND lookahead_ctrl_test)
  add_executable(persist_tape_test src/program/persist_tape_test.cpp)   # LEADS.md Part O O7: the persistent-launch protocol (tape, claim, done counters, bases) on a CPU reference
  target_include_directories(persist_tape_test PRIVATE include)
  target_link_libraries(persist_tape_test PRIVATE Threads::Threads)
  add_test(NAME persist_tape_test COMMAND persist_tape_test)
  add_executable(persist_launch_test src/program/persist_launch_test.cpp)   # LEADS.md Part O O7: the flat arrays / carried bases of a persistent launch, the device claim rule run on them
  target_include_directories(persist_launch_test PRIVATE include)
  target_link_libraries(persist_launch_test PRIVATE Threads::Threads)
  add_test(NAME persist_launch_test COMMAND persist_launch_test)
  add_executable(qsa_split_test src/kernels/qsa_split_test.cpp)   # LEADS.md Part O O9: STRATA_QSA_SPLIT_GRID's blocks-per-head rule and chunk visit order
  target_include_directories(qsa_split_test PRIVATE include)
  add_test(NAME qsa_split_test COMMAND qsa_split_test)
  add_executable(gdn_wmma_ck_test src/prefill/gdn_wmma_ck_test.cpp)   # LEADS.md Part S S5: routing rule, shared index math and the CPU reference of the chunk-32 gfx11 GDN scan (no GPU)
  target_include_directories(gdn_wmma_ck_test PRIVATE include)
  add_test(NAME gdn_wmma_ck_test COMMAND gdn_wmma_ck_test)
  add_executable(gdn_snap_test src/prefill/gdn_snap_test.cpp)   # LEADS.md Part O O6: in-chunk snapshot chunk plan, layout, host reference of the recurrence
  target_include_directories(gdn_snap_test PRIVATE include)
  add_test(NAME gdn_snap_test COMMAND gdn_snap_test)
  add_executable(act_f16_test src/kernels/act_f16_test.cpp)   # LEADS.md Part O O10: activation rounding error, Q8_1 against fp16, host fixture
  add_test(NAME act_f16_test COMMAND act_f16_test)
  # MOD_PLAN A15 / F1: a recorded request trace through the real ConversationCache (tools/pancake/park_sim.py drives it offline)
  add_executable(park_replay_sim src/core/park_replay_sim.cpp)
  target_include_directories(park_replay_sim PRIVATE include)
  add_test(NAME park_replay_sim_test COMMAND park_replay_sim --selftest)
  add_executable(uma_cache_test src/core/uma_cache_test.cpp)
  target_include_directories(uma_cache_test PRIVATE include)
  add_test(NAME uma_cache_test COMMAND uma_cache_test)
  add_executable(suffix_drafter_test src/spec/suffix_drafter_test.cpp)
  target_link_libraries(suffix_drafter_test PRIVATE strata_spec)
  add_test(NAME suffix_drafter_test COMMAND suffix_drafter_test)
  add_executable(recycle_drafts_test src/spec/recycle_drafts_test.cpp)   # LEADS.md section 3: TOKEN_RECYCLE, SSD_LITE, HYDRA_TOP2, SPEC_REASON
  target_link_libraries(recycle_drafts_test PRIVATE strata_spec)
  add_test(NAME recycle_drafts_test COMMAND recycle_drafts_test)
  add_executable(suffix_index_test src/spec/suffix_index_test.cpp)   # A24: the cross-session suffix index (STRATA_SUFFIX_INDEX)
  target_link_libraries(suffix_index_test PRIVATE strata_spec Threads::Threads)
  add_test(NAME suffix_index_test COMMAND suffix_index_test)
  add_executable(ngram_mod_test src/spec/ngram_mod_test.cpp)   # STRATA_NGRAM_MOD: the shared n-gram table (tctien342 05c5a841e9)
  target_link_libraries(ngram_mod_test PRIVATE strata_spec Threads::Threads)
  add_test(NAME ngram_mod_test COMMAND ngram_mod_test)
  add_executable(controller_test src/spec/controller_test.cpp)
  target_link_libraries(controller_test PRIVATE strata_spec)
  add_test(NAME controller_test COMMAND controller_test)
  add_executable(draft_policy_test src/spec/draft_policy_test.cpp)
  target_link_libraries(draft_policy_test PRIVATE strata_spec)
  add_test(NAME draft_policy_test COMMAND draft_policy_test)
  add_executable(disco_test src/spec/disco_test.cpp)   # DISCO: the learned MTP window rule, its trace, exactness on a mock target
  target_link_libraries(disco_test PRIVATE strata_spec)
  add_test(NAME disco_test COMMAND disco_test)
  add_executable(row_miss_test src/core/row_miss_test.cpp)   # A22: the new CPU misses per window row and the window trace's record 5
  target_include_directories(row_miss_test PRIVATE include)
  add_test(NAME row_miss_test COMMAND row_miss_test)
  add_executable(window_rule_test src/spec/window_rule_test.cpp)   # which rule picks the window / whose q judges it, by the active draft source
  target_include_directories(window_rule_test PRIVATE include)
  add_test(NAME window_rule_test COMMAND window_rule_test)
  # MOD_PLAN section 6 item 21 STRATA_WINDOW_POLICY: the causal last-N-windows rule against tools/pancake/window_policy.py (header-only, CPU)
  add_executable(window_policy_test src/spec/window_policy_test.cpp)
  target_include_directories(window_policy_test PRIVATE include)
  add_test(NAME window_policy_test COMMAND window_policy_test)
  add_executable(draft_vocab_test src/spec/draft_vocab_test.cpp)   # the DFlash2-alone start's draft-vocabulary choice (a build's packaged default subset; the error elsewhere)
  target_include_directories(draft_vocab_test PRIVATE include)
  add_test(NAME draft_vocab_test COMMAND draft_vocab_test)
  add_executable(spec_start_test src/spec/spec_start_test.cpp)
  target_include_directories(spec_start_test PRIVATE include)
  add_test(NAME spec_start_test COMMAND spec_start_test)
endif()
if(STRATA_BUILD_TESTS OR STRATA_BUILD_CONVERSATION_TESTS)
  add_executable(message_boundary_test src/program/message_boundary_test.cpp)
  target_include_directories(message_boundary_test PRIVATE include)
  add_test(NAME message_boundary_test COMMAND message_boundary_test)
  # six exact fork bug fixes behind default-off switches (LEADS.md Part H): the decisions as pure functions
  add_executable(fork_bugfix_rules_test src/program/fork_bugfix_rules_test.cpp)
  target_include_directories(fork_bugfix_rules_test PRIVATE include)
  add_test(NAME fork_bugfix_rules_test COMMAND fork_bugfix_rules_test)
  add_executable(moe_tile_rule_test src/prefill/moe_tile_rule_test.cpp)
  target_include_directories(moe_tile_rule_test PRIVATE src/prefill)
  add_test(NAME moe_tile_rule_test COMMAND moe_tile_rule_test)
  # a layer split's ring override and the lend slots sized with it: the RAM copy must keep every borrowed slot (CPU)
  add_executable(split_ring_test src/program/split_ring_test.cpp)
  target_include_directories(split_ring_test PRIVATE include)
  add_test(NAME split_ring_test COMMAND split_ring_test)
  # the serve loop's conversation-cache retention policy (header-only, no library to link)
  add_executable(conv_cache_test src/program/conv_cache_test.cpp)
  target_include_directories(conv_cache_test PRIVATE include)
  add_test(NAME conv_cache_test COMMAND conv_cache_test)
  # --adapt-decay outside 0..1 falls back to 0.7 with a line (#1284; header-only, CPU)
  add_executable(adapt_decay_test src/program/adapt_decay_test.cpp)
  target_include_directories(adapt_decay_test PRIVATE include)
  add_test(NAME adapt_decay_test COMMAND adapt_decay_test)
  add_executable(tier_policy_score_test src/program/tier_policy_score_test.cpp)   # LEADS.md B11/B126/A46 tier policies
  target_include_directories(tier_policy_score_test PRIVATE include)
  add_test(NAME tier_policy_score_test COMMAND tier_policy_score_test)
  add_executable(tier_stat_policy_test src/program/tier_stat_policy_test.cpp)   # LEADS.md B143/B144: STRATA_ADAPT_FILL_FIRST / _TRANSITION
  target_include_directories(tier_stat_policy_test PRIVATE include)
  add_test(NAME tier_stat_policy_test COMMAND tier_stat_policy_test)
  add_executable(tier_victim_test src/program/tier_victim_test.cpp)   # LEADS.md B145/B146: STRATA_ADAPT_VICTIM_UNUSED / STRATA_ADAPT_DIRECT_SWAP
  target_include_directories(tier_victim_test PRIVATE include)
  add_test(NAME tier_victim_test COMMAND tier_victim_test)
  add_executable(tier_spec_copy_test src/program/tier_spec_copy_test.cpp)   # LEADS.md B147: STRATA_ADAPT_SPEC_COPY
  target_include_directories(tier_spec_copy_test PRIVATE include)
  add_test(NAME tier_spec_copy_test COMMAND tier_spec_copy_test)
  if(STRATA_ENABLE_CUDA AND NOT STRATA_ENABLE_HIP)
    # LEADS.md B147: copy times of expert-sized blobs and the staged scheme against the serial one on a card (SKIP 77 without a device)
    add_executable(tier_spec_copy_gpu_test src/program/tier_spec_copy_gpu_test.cu)
    target_include_directories(tier_spec_copy_gpu_test PRIVATE include)
    add_test(NAME tier_spec_copy_gpu_test COMMAND tier_spec_copy_gpu_test --quick)
    set_tests_properties(tier_spec_copy_gpu_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  endif()
  add_executable(expert_entropy_test src/core/expert_entropy_test.cpp)   # LEADS.md A29 lossless expert-byte coder
  target_include_directories(expert_entropy_test PRIVATE include)
  find_package(Threads REQUIRED)
  target_link_libraries(expert_entropy_test PRIVATE Threads::Threads)   # the tier's decode pool (STRATA_EXPERT_ENTROPY_TIER)
  add_test(NAME expert_entropy_test COMMAND expert_entropy_test)
  # the window limits (8 rows, or 16 in a wide CUDA / HIP build) and the pipelined-window probe (header-only, CPU)
  add_executable(window_limits_test src/core/window_limits_test.cpp)
  target_include_directories(window_limits_test PRIVATE include)
  add_test(NAME window_limits_test COMMAND window_limits_test)
  # #4677: the accepted rows a request commits are bounded to what it can emit (header-only, CPU; 2,736 cases against the old output loop)
  add_executable(serve_stop_bound_test tests/core/serve_stop_bound_test.cpp)
  target_include_directories(serve_stop_bound_test PRIVATE include)
  target_compile_features(serve_stop_bound_test PRIVATE cxx_std_17)
  add_test(NAME serve_stop_bound_test COMMAND serve_stop_bound_test)
  # the --lookup-max-t default (12 on the 8-row CUDA serve, off on Metal, HIP and every other case; header-only, CPU)
  add_executable(lookup_default_test tests/core/lookup_default_test.cpp)
  target_include_directories(lookup_default_test PRIVATE include)
  target_compile_features(lookup_default_test PRIVATE cxx_std_17)
  add_test(NAME lookup_default_test COMMAND lookup_default_test)
  # which window-size graph is freed when the next one does not fit (#3702; header-only, CPU)
  add_executable(window_evict_test src/core/window_evict_test.cpp)
  target_include_directories(window_evict_test PRIVATE include)
  add_test(NAME window_evict_test COMMAND window_evict_test)
  # which path computes the draft layer's prompt K/V, and STRATA_SPLIT_MTP_BATCH's parsing (header-only, CPU)
  add_executable(draft_kv_plan_test src/program/draft_kv_plan_test.cpp)
  target_include_directories(draft_kv_plan_test PRIVATE include)
  add_test(NAME draft_kv_plan_test COMMAND draft_kv_plan_test)
  # coupled draft sampling's counter and penalty-ring arithmetic (header-only, CPU)
  add_executable(coupled_draft_test src/core/coupled_draft_test.cpp)
  target_include_directories(coupled_draft_test PRIVATE include)
  add_test(NAME coupled_draft_test COMMAND coupled_draft_test)
  # #4590: the penalty window is the current reply by default, STRATA_PENALTY_PROMPT=1 the old prompt + reply window (header-only, CPU)
  add_executable(penalty_window_test src/kernels/penalty_window_test.cpp)
  target_include_directories(penalty_window_test PRIVATE include)
  add_test(NAME penalty_window_test COMMAND penalty_window_test)
  # the penalty-history rows of a batch window, per slot (header-only, CPU)
  add_executable(slot_history_test src/kernels/slot_history_test.cpp)
  target_include_directories(slot_history_test PRIVATE include)
  add_test(NAME slot_history_test COMMAND slot_history_test)
  # probabilistic draft acceptance (STRATA_SPEC_PROB): rejection sampling preserves p - chi-square over 2M trials per case (CPU)
  add_executable(spec_prob_test src/core/spec_prob_test.cpp)
  target_include_directories(spec_prob_test PRIVATE include)
  add_test(NAME spec_prob_test COMMAND spec_prob_test)
  # block verification of the MTP drafts (STRATA_MTP_BLOCK_VERIFY, LEADS.md S12): exact enumeration, chi-square, greedy equality (CPU)
  add_executable(spec_block_test src/core/spec_block_test.cpp)
  target_include_directories(spec_block_test PRIVATE include)
  add_test(NAME spec_block_test COMMAND spec_block_test)
  # the GDN state of a snapshot as FP16 (STRATA_SNAP_STATE_F16, LEADS.md S6): conversion, error bound, blob, restore model (CPU)
  add_executable(gdn_state_f16_test src/core/gdn_state_f16_test.cpp)
  target_include_directories(gdn_state_f16_test PRIVATE include)
  add_test(NAME gdn_state_f16_test COMMAND gdn_state_f16_test)
  # the compact snapshot store: blob blocks of any size, header flag both ways, streamed live state (STRATA_SNAP_STATE_F16, S6 follow-up) (CPU)
  add_executable(gdn_snap_blob_test src/core/gdn_snap_blob_test.cpp src/core/conversation_file.cpp)
  target_include_directories(gdn_snap_blob_test PRIVATE include)
  add_test(NAME gdn_snap_blob_test COMMAND gdn_snap_blob_test)
  # the device form of block verification: kernel flow on the flat layout against the rule, engine loop law, route (STRATA_MTP_BLOCK_VERIFY, S12 follow-up) (CPU)
  add_executable(spec_block_dev_test src/core/spec_block_dev_test.cpp)
  target_include_directories(spec_block_dev_test PRIVATE include)
  add_test(NAME spec_block_dev_test COMMAND spec_block_dev_test)
  # gated proposal packets (STRATA_SPEC_PROB=1, pick gate): masked measure, NULL tail, root rescue (header-only, CPU)
  add_executable(gated_proposal_test src/core/gated_proposal_test.cpp)
  target_include_directories(gated_proposal_test PRIVATE include)
  add_test(NAME gated_proposal_test COMMAND gated_proposal_test)
  # the admission law of that packet, enumerated exactly (no Monte Carlo), in the three gate modes (CPU)
  add_executable(spec_admission_test src/core/spec_admission_test.cpp src/spec/draft_policy.cpp)
  target_include_directories(spec_admission_test PRIVATE include)
  add_test(NAME spec_admission_default COMMAND ${CMAKE_COMMAND} -E env --unset=STRATA_SPEC_PROB_GATE $<TARGET_FILE:spec_admission_test>)
  add_test(NAME spec_admission_pick COMMAND ${CMAKE_COMMAND} -E env STRATA_SPEC_PROB_GATE=pick $<TARGET_FILE:spec_admission_test> pick)
  add_test(NAME spec_admission_top COMMAND ${CMAKE_COMMAND} -E env STRATA_SPEC_PROB_GATE=top $<TARGET_FILE:spec_admission_test> top)
  add_test(NAME spec_admission_exact_top_only COMMAND ${CMAKE_COMMAND} -E env STRATA_SPEC_PROB_GATE=TOP $<TARGET_FILE:spec_admission_test> pick)
  # the per-card window cap of --draft dflash2 (header-only, CPU)
  add_executable(draft_cap_test src/core/draft_cap_test.cpp)
  target_include_directories(draft_cap_test PRIVATE include)
  add_test(NAME draft_cap_test COMMAND draft_cap_test)
  # STRATA_WINDOW_CANARY: the fill-and-check helpers of the capacity canary (header-only, CPU; LEADS.md Part U U9)
  add_executable(window_canary_test src/core/window_canary_test.cpp)
  target_include_directories(window_canary_test PRIVATE include)
  add_test(NAME window_canary_test COMMAND window_canary_test)
  # STRATA_LIGHT_EXPERT_CPU's prior ranking (expert_tiers.hpp, tctien342/strata-x 5576b48144)
  add_executable(expert_tiers_test src/core/expert_tiers_test.cpp)
  target_include_directories(expert_tiers_test PRIVATE include)
  add_test(NAME expert_tiers_test COMMAND expert_tiers_test)
  # MOD_PLAN F5 STRATA_VERIFY_ECAP: the draft-row expert cap's rule against its promises (header-only, CPU)
  add_executable(verify_ecap_test src/core/verify_ecap_test.cpp)
  target_include_directories(verify_ecap_test PRIVATE include)
  add_test(NAME verify_ecap_test COMMAND verify_ecap_test)
  # MOD_PLAN section 6 item 20 STRATA_MISS_BUDGET: the per-token weight-budget rule (header-only, CPU)
  add_executable(miss_budget_test src/core/miss_budget_test.cpp)
  target_include_directories(miss_budget_test PRIVATE include)
  add_test(NAME miss_budget_test COMMAND miss_budget_test)
  # STRATA_SUBFIT_TRACE: the stand-in learner worker's timing line (header-only, CPU)
  add_executable(subfit_trace_test src/core/subfit_trace_test.cpp)
  target_include_directories(subfit_trace_test PRIVATE include)
  add_test(NAME subfit_trace_test COMMAND subfit_trace_test)
  # LEADS.md HotRod stand-ins: STRATA_FRAGILE_RECHECK's rules and the stand-in learner's estimate (header-only, CPU)
  add_executable(fragile_recheck_test src/core/fragile_recheck_test.cpp)
  target_include_directories(fragile_recheck_test PRIVATE include)
  add_test(NAME fragile_recheck_test COMMAND fragile_recheck_test)
  # LEADS.md HotRod substitute fit (sangharshadhyeta/Strata-HotRod's tests, CPU only): the sample file, the live ridge learner, the
  # fallback ladder + the shadow queue, the bound rule + the upload packer (+ a non-512 expert count), the offline tool's algebra
  add_executable(subfit_samples_test tests/core/subfit_samples_test.cpp src/core/subfit_samples.cpp)
  target_include_directories(subfit_samples_test PRIVATE include)
  add_test(NAME subfit_samples_test COMMAND subfit_samples_test)
  add_executable(subfit_learn_test tests/core/subfit_learn_test.cpp src/core/subfit_learn.cpp)
  target_include_directories(subfit_learn_test PRIVATE include)
  add_test(NAME subfit_learn_test COMMAND subfit_learn_test)
  add_executable(subfit_ladder_test tests/core/subfit_ladder_test.cpp src/core/subfit_learn.cpp src/core/subfit_shadow.cpp)
  target_include_directories(subfit_ladder_test PRIVATE include)
  target_link_libraries(subfit_ladder_test PRIVATE Threads::Threads)
  add_test(NAME subfit_ladder_test COMMAND subfit_ladder_test)
  add_executable(subfit_apply_host_test tests/core/subfit_apply_host_test.cpp src/core/subfit_learn.cpp)
  target_include_directories(subfit_apply_host_test PRIVATE include)
  add_test(NAME subfit_apply_host_test COMMAND subfit_apply_host_test)
  add_executable(subfit_fit_math_test tests/tools/subfit_fit_math_test.cpp tools/subfit_fit/fit_math.cpp)
  target_include_directories(subfit_fit_math_test PRIVATE tools/subfit_fit)
  add_test(NAME subfit_fit_math_test COMMAND subfit_fit_math_test)
  # STRATA_KV_RING_ADAPT: the depth-adaptive resident K/V ring's sizing rule (header-only, CPU)
  add_executable(kv_ring_test src/core/kv_ring_test.cpp)
  target_include_directories(kv_ring_test PRIVATE include)
  add_test(NAME kv_ring_test COMMAND kv_ring_test)
  # the f32 -> bf16 rounding against ggml's, NaN included, over every f32 bit pattern (header-only, CPU)
  add_executable(bf16_bits_test src/kernels/bf16_bits_test.cpp)
  target_include_directories(bf16_bits_test PRIVATE include)
  add_test(NAME bf16_bits_test COMMAND bf16_bits_test)
  # pancake BFLA (bfla.hpp): STRATA_BFLA_DENSE / _SPARSE parse, the Ratio-K rule, and a host model of the fused dense
  # kernel's arithmetic against plain softmax attention in FP64 (header-only, CPU; the kernel itself: bfla_test, GPU)
  add_executable(bfla_cpu_test src/kernels/bfla_cpu_test.cpp)
  target_include_directories(bfla_cpu_test PRIVATE include)
  add_test(NAME bfla_cpu_test COMMAND bfla_cpu_test)
  # pancake STRATA_LQER / STRATA_TEAL (lqer.hpp, ffn_sparse.hpp): the randomized SVD of a quantization error and the TEAL /
  # BlockFFN mask rule (header-only, CPU)
  add_executable(lqer_test src/core/lqer_test.cpp)
  target_include_directories(lqer_test PRIVATE include)
  add_test(NAME lqer_test COMMAND lqer_test)
  # the batch window's row layout (a slot's group of proposed rows, the layer split's hand-off capacity; header-only, CPU)
  add_executable(batch_rows_test tests/core/batch_rows_test.cpp)
  target_include_directories(batch_rows_test PRIVATE include)
  add_test(NAME batch_rows_test COMMAND batch_rows_test)
  # how many pipelined slot groups --batch runs with: the 0.1.41 default, and --batch-mtp keeping it serial (header-only, CPU)
  add_executable(batch_groups_test src/program/batch_groups_test.cpp)
  target_include_directories(batch_groups_test PRIVATE include)
  add_test(NAME batch_groups_test COMMAND batch_groups_test)
endif()

if(STRATA_CPU_X86)
  add_library(strata_kernels_cpu STATIC src/kernels/cpu/expert.cpp src/kernels/cpu/pool.cpp
              src/kernels/cpu/expert_layout.cpp src/kernels/cpu/q2_avx2.cpp src/kernels/cpu/hadamard.cpp)
else()
  add_library(strata_kernels_cpu STATIC src/kernels/cpu/portable.cpp src/kernels/cpu/pool.cpp
              src/kernels/cpu/expert_layout.cpp src/kernels/cpu/hadamard.cpp)
endif()
target_include_directories(strata_kernels_cpu PUBLIC include)
# expert_layout.cpp (above) names the AVX1 rung of the Q2_0 rows and the activation quantizer; with STRATA_NATIVE_EXPERTS=ON
# q2_avx1.cpp joins the library in the native-experts section below (default, release builds).  Without it the library has
# to carry that file itself, or every program that links it fails with undefined *_avx1 symbols.  (upstream e396ce821)
if(STRATA_CPU_X86 AND NOT STRATA_NATIVE_EXPERTS)
  target_sources(strata_kernels_cpu PRIVATE src/kernels/cpu/q2_avx1.cpp)
  if(MSVC)
    set_source_files_properties(src/kernels/cpu/q2_avx1.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX")
  else()
    set_source_files_properties(src/kernels/cpu/q2_avx1.cpp PROPERTIES COMPILE_OPTIONS "-msse4.2;-mavx;-mno-avx2;-mno-fma;-mno-f16c")
  endif()
endif()
# Plan v0.3 P6: only the kernel files get the AVX-512 / AVX2 flags; the pool and the probe run on any x86-64,
# and the engine picks the kernels at run time (cpu_avx512_ok).
if(MSVC)
  set_source_files_properties(src/kernels/cpu/expert.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
  set_source_files_properties(src/kernels/cpu/q2_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
else()
  # GCC/Clang spell it differently, and `-mavx512vnni` alone is not enough: VBMI is a separate feature bit.
  set_source_files_properties(src/kernels/cpu/expert.cpp
                              PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mf16c;-mfma")
  set_source_files_properties(src/kernels/cpu/q2_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
endif()
# AVX-VNNI (Alder Lake, Sapphire Rapids and later): the AVX-2 expert kernels' vpdpwssd / vpdpbusd copies (q2_avx2.cpp,
# iq_avx2.cpp; *_rows.inl), taken at run time where cpu_avxvnni_ok().  GCC and Clang compile only those functions with
# target("avxvnni") - never -mavxvnni on a file, which would let the compiler use it anywhere - and MSVC takes the
# intrinsics under /arch:AVX2.  A compiler without them (GCC < 11, Clang < 12) builds the files without the copies.
include(CheckCXXSourceCompiles)
if(MSVC)
  set(CMAKE_REQUIRED_FLAGS "/arch:AVX2")
else()
  set(CMAKE_REQUIRED_FLAGS "-mavx2 -mfma -mf16c")
endif()
check_cxx_source_compiles([=[
#include <immintrin.h>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avxvnni")))
#endif
static __m256i dots(__m256i a, __m256i b) { return _mm256_dpbusd_avx_epi32(_mm256_dpwssd_avx_epi32(a, a, b), a, b); }
int main() {
    volatile int x = 1;
    return _mm256_extract_epi32(dots(_mm256_set1_epi32(x), _mm256_set1_epi32(x)), 0) == 0;
}
]=] STRATA_HAVE_AVXVNNI_INTRINSICS)
unset(CMAKE_REQUIRED_FLAGS)
if(STRATA_HAVE_AVXVNNI_INTRINSICS)
  set(_strata_avxvnni STRATA_AVXVNNI=1)
else()
  set(_strata_avxvnni STRATA_AVXVNNI=0)
endif()
set_property(SOURCE src/kernels/cpu/q2_avx2.cpp APPEND PROPERTY COMPILE_DEFINITIONS ${_strata_avxvnni})
find_package(Threads REQUIRED)
target_link_libraries(strata_kernels_cpu PUBLIC Threads::Threads)

# ---- plan v0.3 P6: the i-quant models' CPU experts (IQ2_XS / IQ3_XXS files) ----
#
# The CPU computes a native expert with ggml-cpu's own dot products (`ggml_get_type_traits_cpu`), so an IQ
# weight means exactly what it means in llama.cpp.  ggml is built static from a llama.cpp checkout: a local one
# with -DSTRATA_GGML_DIR=..., otherwise the pinned upstream commit (third_party/ggml/VERSION.txt).
set(STRATA_GGML_DIR "" CACHE PATH "llama.cpp checkout to take ggml from (empty: fetch the pinned commit)")
if(STRATA_PREFILL_MMQ AND NOT STRATA_NATIVE_EXPERTS)
  message(FATAL_ERROR "STRATA_PREFILL_MMQ requires STRATA_NATIVE_EXPERTS=ON for GGML sources")
endif()
if(STRATA_ORCA_Q4KS_MMQ AND NOT STRATA_NATIVE_EXPERTS)
  message(FATAL_ERROR "STRATA_ORCA_Q4KS_MMQ requires STRATA_NATIVE_EXPERTS=ON for GGML sources")
endif()
if(STRATA_NATIVE_EXPERTS)
  enable_language(C)
  set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
  set(GGML_STATIC ON CACHE BOOL "" FORCE)
  set(GGML_CUDA OFF CACHE BOOL "" FORCE)
  set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
  set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
  set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  if(STRATA_PORTABLE AND NOT STRATA_CPU_X86)
    # arm64 (DGX Spark: Cortex-X925 + A725): ggml-cpu for any Armv8.2 CPU with dot product, FP16 and int8 matmul instead of the build
    # host's, so the engine built here does not depend on which core the compiler ran on.  Without it GGML_NATIVE OFF would leave
    # ggml-cpu at plain armv8-a, and a native pack's CPU experts would lose the NEON dot products.
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    set(STRATA_ARM64_ARCH "armv8.2-a+dotprod+fp16+i8mm" CACHE STRING "arm64: ggml-cpu's -march for a STRATA_PORTABLE build")
    set(GGML_CPU_ARM_ARCH "${STRATA_ARM64_ARCH}" CACHE STRING "" FORCE)
  elseif(STRATA_PORTABLE)
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    foreach(_f GGML_AVX GGML_AVX2 GGML_FMA GGML_F16C GGML_BMI2)
      set(${_f} ON CACHE BOOL "" FORCE)
    endforeach()
    # The DeepSeek engine (STRATA_BUILD_DSV41) builds ggml-cpu with BMI2 OFF: ggml's IQ1_S / IQ1_M dots use _pdep_u64 with it, and AMD
    # Zen 1/2 run PDEP in microcode (EPYC 7452, IQ1_M one-token dot 1.8 GB/s against 32 GB/s without it; IQ1_S 2.3 against 37). The
    # results are bit-identical either way (ds4_gg_bench --dump, types 19 and 29, 1-16 tokens). Other engines keep BMI2 until their
    # next rebuild is looked at: no Qwen package changes with this commit.
    if(STRATA_BUILD_DSV41)
      set(GGML_BMI2 OFF CACHE BOOL "" FORCE)
    endif()
  elseif(STRATA_ISA_FLOOR)
    # the experimental older-CPU build (STRATA_ISA_FLOOR above): one ggml-cpu for the floor, ggml's "sandybridge"
    # feature set (SSE4.2 + AVX) or SSE4.2 alone - not the build host's, which may be newer than the PC it runs on.
    # From the Strata_Dirigo fork (rwkeyes).  ggml's defaults turn the rest on when GGML_NATIVE is off: all off here.
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    set(GGML_CPU_ALL_VARIANTS OFF CACHE BOOL "" FORCE)
    set(GGML_SSE42 ON CACHE BOOL "" FORCE)
    if(STRATA_ISA_FLOOR STREQUAL "avx")
      set(GGML_AVX ON CACHE BOOL "" FORCE)
    else()
      set(GGML_AVX OFF CACHE BOOL "" FORCE)
    endif()
    foreach(_f GGML_AVX2 GGML_FMA GGML_F16C GGML_BMI2 GGML_AVX_VNNI GGML_AVX512 GGML_AVX512_VBMI GGML_AVX512_VNNI
               GGML_AVX512_BF16 GGML_AMX_TILE GGML_AMX_INT8 GGML_AMX_BF16)
      set(${_f} OFF CACHE BOOL "" FORCE)
    endforeach()
  else()
    set(GGML_NATIVE ON CACHE BOOL "" FORCE)
  endif()
  if(STRATA_GGML_DIR)
    add_subdirectory(${STRATA_GGML_DIR}/ggml ${CMAKE_BINARY_DIR}/ggml EXCLUDE_FROM_ALL)
  else()
    include(FetchContent)
    FetchContent_Declare(strata_llamacpp
      GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git
      GIT_TAG 3cf03257f219afbe7334045ff7c6a06ac68c627d
      GIT_SHALLOW FALSE)
    FetchContent_GetProperties(strata_llamacpp)
    if(NOT strata_llamacpp_POPULATED)
      FetchContent_Populate(strata_llamacpp)
    endif()
    add_subdirectory(${strata_llamacpp_SOURCE_DIR}/ggml ${CMAKE_BINARY_DIR}/ggml EXCLUDE_FROM_ALL)
  endif()
  # part of strata_kernels_cpu (the pool calls these and they call its CPU probe: one library, so GNU ld's
  # one-pass static linking has no cycle to resolve)
  target_sources(strata_kernels_cpu PRIVATE src/kernels/cpu/native_expert.cpp)
  if(STRATA_CPU_X86)
    target_sources(strata_kernels_cpu PRIVATE src/kernels/cpu/iq_avx512.cpp src/kernels/cpu/iq_avx2.cpp
                                             src/kernels/cpu/kq_avx2.cpp src/kernels/cpu/kq_avx1.cpp src/kernels/cpu/q2_avx1.cpp
                                             src/kernels/cpu/iq_avx1.cpp src/kernels/cpu/nvfp4_avx512.cpp src/kernels/cpu/nvfp4_avx2.cpp
                                             src/kernels/cpu/tq_cpu.cpp src/kernels/cpu/tq_avx2.cpp src/kernels/cpu/tq_avx512.cpp)
  else()
    # the trellis dispatcher alone (the DeepSeek engine's CPU lane and Gyro): tq_cpu.cpp runs its scalar rows when the x86 units are
    # not compiled (the Metal build does the same)
    target_sources(strata_kernels_cpu PRIVATE src/kernels/cpu/tq_cpu.cpp)
  endif()
  target_include_directories(strata_kernels_cpu PRIVATE third_party/ggml)
  if(MSVC)
    set_source_files_properties(src/kernels/cpu/iq_avx512.cpp src/kernels/cpu/nvfp4_avx512.cpp
                                PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    set_source_files_properties(src/kernels/cpu/iq_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(src/kernels/cpu/kq_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(src/kernels/cpu/nvfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(src/kernels/cpu/tq_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(src/kernels/cpu/tq_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    # the router lookahead's AVX1 dot (older CPUs; called behind cpu_avx1_ok): no FMA, no 256-bit integer ops
    set_source_files_properties(src/kernels/cpu/kq_avx1.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX")
    # the older CPUs' Q2_0 rows and activation quantizer (q2_avx1.cpp, issue #1699): 128-bit integer lanes,
    # no FMA/F16C, its own #error guard; called only behind cpu_avx1_ok() && !cpu_avx2_ok()
    set_source_files_properties(src/kernels/cpu/q2_avx1.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX")
    # the older CPUs' i-quant expert rows (iq_avx1.hpp): 128-bit SSSE3/SSE2 integer, SSE2 float, no FMA/F16C
    set_source_files_properties(src/kernels/cpu/iq_avx1.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX")
  else()
    set_source_files_properties(src/kernels/cpu/iq_avx512.cpp src/kernels/cpu/nvfp4_avx512.cpp PROPERTIES COMPILE_OPTIONS
                                "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mavx512vpopcntdq;-mbmi2;-mf16c;-mfma")
    set_source_files_properties(src/kernels/cpu/iq_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
    set_source_files_properties(src/kernels/cpu/kq_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
    set_source_files_properties(src/kernels/cpu/nvfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
    # the trellis kernels: AVX2 + FMA, and AVX-512 F/BW/VL/VBMI/VNNI (exactly what cpu_avx512_ok() checks)
    set_source_files_properties(src/kernels/cpu/tq_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
    set_source_files_properties(src/kernels/cpu/tq_avx512.cpp PROPERTIES COMPILE_OPTIONS
                                "-mavx512f;-mavx512bw;-mavx512vl;-mavx512vnni;-mavx512vbmi;-mavx2;-mfma;-mf16c")
    set_source_files_properties(src/kernels/cpu/kq_avx1.cpp PROPERTIES COMPILE_OPTIONS "-mavx")
    # the older CPUs' Q2_0 rows and activation quantizer (q2_avx1.cpp, issue #1699): SSE4.2 + AVX with
    # AVX2/FMA/F16C explicitly off, so a -march=native build host cannot leak AVX2 code into the file that
    # runs on a Sandy Bridge Xeon
    set_source_files_properties(src/kernels/cpu/q2_avx1.cpp PROPERTIES COMPILE_OPTIONS
                                "-msse4.2;-mavx;-mno-avx2;-mno-fma;-mno-f16c")
    # the older CPUs' i-quant expert rows (iq_avx1.hpp): SSE4.2 + AVX with AVX2/FMA/F16C explicitly off, so a
    # -march=native build host cannot leak AVX2 code into the file that runs on a Sandy Bridge Xeon
    set_source_files_properties(src/kernels/cpu/iq_avx1.cpp PROPERTIES COMPILE_OPTIONS
                                "-msse4.2;-mavx;-mno-avx2;-mno-fma;-mno-f16c")
  endif()
  set_property(SOURCE src/kernels/cpu/iq_avx2.cpp APPEND PROPERTY COMPILE_DEFINITIONS ${_strata_avxvnni})
  if(STRATA_ISA_FLOOR STREQUAL "avx")
    target_compile_definitions(strata_kernels_cpu PRIVATE STRATA_ISA_FLOOR_AVX=1)
  elseif(STRATA_ISA_FLOOR STREQUAL "none")
    target_compile_definitions(strata_kernels_cpu PRIVATE STRATA_ISA_FLOOR_NONE=1)
  endif()
  target_link_libraries(strata_kernels_cpu PUBLIC ggml-cpu ggml-base)
  target_compile_definitions(strata_kernels_cpu PUBLIC STRATA_NATIVE_EXPERTS=1)
  if(STRATA_BUILD_TESTS)
    # the Q5_1 block dequantizer (a Q5_1 PLE table) against ggml's, synthetic blocks: no model, no GPU
    add_executable(dequant_q5_1_test tests/core/dequant_q5_1_test.cpp)
    target_link_libraries(dequant_q5_1_test PRIVATE strata_artifact ggml-base)
    add_test(NAME dequant_q5_1_test COMMAND dequant_q5_1_test)
  endif()
  # the x86 kernels' parity programs and benches (to the matching endif below): not on arm64, which has none of those kernels
  if(STRATA_CPU_X86)
  # the router lookahead's dot on each rung this CPU has (AVX2, the older CPUs' AVX1) against a double reference
  add_executable(router_dot_parity src/kernels/cpu/router_dot_parity.cpp)
  target_link_libraries(router_dot_parity PRIVATE strata_kernels_cpu)
  if(STRATA_BUILD_TESTS)
    # a token's native expert rows are the same bits at every number of tokens that share its expert (window-invariant arithmetic)
    add_executable(native_arithmetic_parity src/kernels/cpu/native_arithmetic_parity.cpp)
    target_link_libraries(native_arithmetic_parity PRIVATE strata_kernels_cpu)
    add_test(NAME native_arithmetic_parity COMMAND native_arithmetic_parity)
    add_test(NAME native_arithmetic_parity_avx COMMAND ${CMAKE_COMMAND} -E env
             STRATA_FORCE_ISA=avx $<TARGET_FILE:native_arithmetic_parity>)
    add_test(NAME native_arithmetic_parity_kq256 COMMAND ${CMAKE_COMMAND} -E env
             STRATA_KQ256=1 $<TARGET_FILE:native_arithmetic_parity>)
    add_test(NAME native_arithmetic_parity_mt1 COMMAND ${CMAKE_COMMAND} -E env STRATA_IQ_MT_MIN=1 $<TARGET_FILE:native_arithmetic_parity>)
    add_test(NAME native_arithmetic_parity_no512 COMMAND ${CMAKE_COMMAND} -E env STRATA_NO_IQ512=1 $<TARGET_FILE:native_arithmetic_parity>)
    add_test(NAME native_arithmetic_parity_ggml COMMAND ${CMAKE_COMMAND} -E env STRATA_NO_IQ512=1 STRATA_NO_IQ256=1 STRATA_NO_IQ4NL=1 $<TARGET_FILE:native_arithmetic_parity>)
    add_test(NAME native_arithmetic_parity_nvfp4_avx2 COMMAND ${CMAKE_COMMAND} -E env
             STRATA_NO_NVFP4_512=1 $<TARGET_FILE:native_arithmetic_parity>)
    add_test(NAME native_arithmetic_parity_nvfp4_ggml COMMAND ${CMAKE_COMMAND} -E env
             STRATA_NO_NVFP4_512=1 STRATA_NO_NVFP4_256=1 $<TARGET_FILE:native_arithmetic_parity>)
    add_executable(pool_tasks_test src/kernels/cpu/pool_tasks_test.cpp)
    target_link_libraries(pool_tasks_test PRIVATE strata_kernels_cpu)
    add_test(NAME pool_tasks_test COMMAND pool_tasks_test)
    set_tests_properties(pool_tasks_test PROPERTIES TIMEOUT 180)
    # LEADS.md B122: STRATA_POOL_ROW_SPLIT / STRATA_POOL_TOUCH_NEXT (read once per process, so their own runs); the
    # test also checks the pool against a serial per-expert reference whenever either is set
    add_test(NAME pool_tasks_test_row_split COMMAND ${CMAKE_COMMAND} -E env STRATA_POOL_ROW_SPLIT=16
             STRATA_POOL_TOUCH_NEXT=1 $<TARGET_FILE:pool_tasks_test>)
    set_tests_properties(pool_tasks_test_row_split PROPERTIES TIMEOUT 180)
    add_test(NAME pool_tasks_test_fuse_row_split COMMAND ${CMAKE_COMMAND} -E env STRATA_POOL_FUSE_PHASES=1
             STRATA_POOL_ROW_SPLIT=40 STRATA_POOL_TOUCH_NEXT=8192 $<TARGET_FILE:pool_tasks_test>)
    set_tests_properties(pool_tasks_test_fuse_row_split PROPERTIES TIMEOUT 180)
    # STRATA_POOL_DEFER_ACTQ (bsorensen110 e06154af0e): input rows quantized by the pool's threads and the down inputs
    # in the down phase, bitwise against the serial reference
    add_test(NAME pool_tasks_test_defer_actq COMMAND ${CMAKE_COMMAND} -E env STRATA_POOL_DEFER_ACTQ=1 $<TARGET_FILE:pool_tasks_test>)
    set_tests_properties(pool_tasks_test_defer_actq PROPERTIES TIMEOUT 180)
    add_test(NAME router_dot_parity COMMAND router_dot_parity)
    add_test(NAME router_dot_parity_avx COMMAND ${CMAKE_COMMAND} -E env STRATA_FORCE_ISA=avx $<TARGET_FILE:router_dot_parity>)
  endif()
  # the AVX-2 expert kernels' variants (iq_avx2.cpp, q2_avx2.cpp) bit for bit against each other at 1..8 tokens and
  # against ggml-cpu's dot, on random blocks; --bench: ms per expert on one thread, the weights streamed from DRAM
  add_executable(iq_avx2_parity src/kernels/cpu/iq_avx2_parity.cpp)
  target_link_libraries(iq_avx2_parity PRIVATE strata_kernels_cpu)
  # STRATA_CPU_R4 (LEADS.md B123): the IQ2_XS gate/up rows on the row-interleaved R4 copy bit for bit against the plain rows
  add_executable(iq_r4_parity src/kernels/cpu/iq_r4_parity.cpp)
  target_link_libraries(iq_r4_parity PRIVATE strata_kernels_cpu)
  # the 512-bit i-quant rows against ggml-cpu's dot: the exact rows bit for bit at 1-4 tokens, the engine's multi-token rows to float
  # rounding, with the grid lookups as scalar loads and as gathers (SKIP without AVX-512)
  add_executable(iq512_gather_parity src/kernels/cpu/iq512_gather_parity.cpp)
  target_link_libraries(iq512_gather_parity PRIVATE strata_kernels_cpu)
  if(STRATA_BUILD_TESTS)
    add_test(NAME iq512_gather_parity_scalar COMMAND ${CMAKE_COMMAND} -E env STRATA_IQ_GATHER=0 $<TARGET_FILE:iq512_gather_parity>)
    add_test(NAME iq512_gather_parity_gather COMMAND ${CMAKE_COMMAND} -E env STRATA_IQ_GATHER=1 $<TARGET_FILE:iq512_gather_parity>)
  endif()
  # MODEL-UPDATE: the pool's expert rows per format on T threads against the RAM bandwidth (a benchmark, no test)
  add_executable(kq_cpu_bench src/kernels/cpu/kq_cpu_bench.cpp)
  target_link_libraries(kq_cpu_bench PRIVATE strata_kernels_cpu)
  # round 0216: a hash per (pair, token count, row range) of the pool's native expert calls, to compare a change switched off and on
  add_executable(cpu_dispatch_dump src/kernels/cpu/cpu_dispatch_dump.cpp)
  target_link_libraries(cpu_dispatch_dump PRIVATE strata_kernels_cpu)
  # round 0216: the CPU pool's part of a decode window replayed without a GPU (per-layer format pairs, calibrated expert and row counts, cold DRAM)
  add_executable(kq_window_bench src/kernels/cpu/kq_window_bench.cpp)
  target_link_libraries(kq_window_bench PRIVATE strata_kernels_cpu)
  if(STRATA_BUILD_TESTS)
    add_test(NAME iq_avx2_parity COMMAND iq_avx2_parity)
    add_test(NAME iq_avx2_parity_iq3s_mt1 COMMAND ${CMAKE_COMMAND} -E env STRATA_IQ3S_MT1=1 $<TARGET_FILE:iq_avx2_parity>)
    add_test(NAME iq_r4_parity COMMAND iq_r4_parity)
    set_tests_properties(iq_r4_parity PROPERTIES SKIP_RETURN_CODE 77)
  endif()
  # the older CPUs' AVX1 expert rows (iq_avx1.cpp) against ggml-cpu's dots and against their own one-token
  # rows at every width; --bench: ms per expert, the weights streamed from DRAM.  Runs on any AVX CPU:
  # on an AVX2 machine it checks the older-CPU path as an AVX-only machine would run it.
  add_executable(iq_avx1_parity src/kernels/cpu/iq_avx1_parity.cpp)
  target_link_libraries(iq_avx1_parity PRIVATE strata_kernels_cpu)
  if(STRATA_BUILD_TESTS)
    add_test(NAME iq_avx1_parity COMMAND iq_avx1_parity)
  endif()
  # the AVX-2 Q8_K activation quantizer against ggml's, byte for byte (--bench: its time)
  add_executable(q8k_quant_parity src/kernels/cpu/q8k_quant_parity.cpp)
  target_link_libraries(q8k_quant_parity PRIVATE strata_kernels_cpu)
  if(STRATA_BUILD_TESTS)
    add_test(NAME q8k_quant_parity COMMAND q8k_quant_parity)
    add_test(NAME q8k_quant_parity_avx COMMAND ${CMAKE_COMMAND} -E env STRATA_FORCE_ISA=avx $<TARGET_FILE:q8k_quant_parity>)
  endif()
  endif()   # STRATA_CPU_X86
  set(_strata_mmq_types q2_0 iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_nl iq4_xs q8_0)
  # APR: the agention llama.cpp fork has MMQ instances for its trellis expert types (f62fdead0); any other ggml
  # tree leaves them to the FP16 prompt path
  if(STRATA_GGML_DIR AND EXISTS "${STRATA_GGML_DIR}/ggml/src/ggml-cuda/template-instances/mmq-instance-tqk6.cu")
    list(APPEND _strata_mmq_types tq2_t tqk6 tqk7)
    # Gyro-L's pair trellis (types 147-149): the same fork's ggml has their MMQ instances
    if(EXISTS "${STRATA_GGML_DIR}/ggml/src/ggml-cuda/template-instances/mmq-instance-tqp5.cu")
      list(APPEND _strata_mmq_types tqp5 tqp6 tqp7)
      set(_strata_mmq_tqp ON)   # moe_mmq.cu names GGML_TYPE_TQP5-7 only where the ggml has them (STRATA_MMQ_TQP)
    endif()
    set(_strata_mmq_tq ON)
  elseif(STRATA_MMQ_TQ_OVERLAY AND (STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP))
    # an upstream llama.cpp: the trellis MMQ instances come from an overlay of the pinned ggml-cuda headers written at
    # configure time (cmake/strata_ggml_tq_overlay.cmake); off with a message if the llama.cpp tree is not the pinned one
    if(STRATA_GGML_DIR)
      set(_strata_tq_llama "${STRATA_GGML_DIR}")
    else()
      set(_strata_tq_llama "${strata_llamacpp_SOURCE_DIR}")
    endif()
    include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/strata_ggml_tq_overlay.cmake)
    set(_strata_tq_overlay_dir "${CMAKE_BINARY_DIR}/ggml-tq-overlay")
    strata_ggml_tq_overlay("${_strata_tq_llama}" "${_strata_tq_overlay_dir}")
    if(STRATA_TQ_OVERLAY_OK)
      configure_file(third_party/ggml/ggml-common-tq.h "${_strata_tq_overlay_dir}/ggml-common-tq.h" COPYONLY)
      configure_file(src/kernels/cuda/tq_lut_i8.cuh "${_strata_tq_overlay_dir}/tq_lut_i8.cuh" COPYONLY)
      set(_strata_mmq_tq ON)
      set(_strata_mmq_tqp ON)   # the overlay adds the pair-trellis enumerators and instances
      set(_strata_mmq_tq_overlay ON)
      message(STATUS "trellis MMQ (Gyro prompts): overlay on the pinned ggml-cuda in ${_strata_tq_overlay_dir}")
      if(STRATA_BUILD_TESTS)
        add_test(NAME ggml_tq_overlay COMMAND ${CMAKE_COMMAND} -DLLAMA=${_strata_tq_llama}
                 -DOUT=${CMAKE_BINARY_DIR}/ggml-tq-overlay-test -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/ggml_tq_overlay_test.cmake)
      endif()
    endif()
  endif()
  # #296: OrcaRouter Q4_K_S's Q5_0 experts (Q4_K and Q5_1 come with STRATA_MMQ_KQUANTS on CUDA, S5's branch)
  if(STRATA_ORCA_Q4KS_MMQ)
    list(APPEND _strata_mmq_types q5_0)
  endif()
  if(STRATA_ENABLE_CUDA)
    # prompt-speed plan step 2b: llama.cpp's MMQ kernels (ggml-cuda, MIT) for the prompt path's experts, compiled
    # from the same checkout as ggml above - only mmq.cuh's instances for the packs' types and the quantizer, with
    # the few host symbols of ggml-cuda.cu they use in src/prefill/ggml_cuda_host.cu
    if(STRATA_GGML_DIR)
      set(_strata_gg ${STRATA_GGML_DIR}/ggml)
    else()
      set(_strata_gg ${strata_llamacpp_SOURCE_DIR}/ggml)
    endif()
    set(_strata_mmq ${_strata_gg}/src/ggml-cuda)
    set(_strata_quantize_cu ${_strata_mmq}/quantize.cu)   # the overlay's copy when the trellis overlay is on: it includes mmq.cuh
    if(_strata_mmq_tq_overlay)
      set(_strata_quantize_cu ${_strata_tq_overlay_dir}/quantize.cu)
    endif()
    # #136: the Q2_0 pack's prompt experts on Strata's own int8 kernels (moe_fused.cu, opt-in STRATA_PF_FUSED=1; CUDA
    # only: the HIP branch below keeps MMQ, and an sm_75 device or an sm_75-only build reports them unavailable)
    add_library(strata_mmq STATIC src/prefill/moe_mmq.cu src/prefill/moe_iq4_w4a8.cu src/prefill/moe_fused.cu src/prefill/moe_fused_iq.cu
                src/prefill/mmq_nvfp4_w4a8.cu
                src/prefill/ggml_cuda_host.cu ${_strata_quantize_cu})
    if(STRATA_EXPERIMENTAL_SM60 AND NOT STRATA_HIP_GFX906)
      # GP100 (sm_60): a resident layer's experts weight-stationary, one launch per product (moe_ws.hpp; opt-in at
      # run time, STRATA_MMQ_WS=1, and only where every visible GPU is cc 6.0)
      target_sources(strata_mmq PRIVATE src/prefill/moe_ws.cu src/prefill/moe_ws_gu_iq2.cu src/prefill/moe_ws_gu_iq3.cu
                     src/prefill/moe_ws_down.cu)
    endif()
    # q8_0: the drafter's matrices (E-9); STRATA_ORCA_Q4KS_MMQ adds q5_0 (#296, in _strata_mmq_types), and
    # STRATA_MMQ_KQUANTS q4_k q5_k q5_1 q6_k, the experts of Unsloth's UD-Q4/Q5/Q6_K_XL (docs/QUANTS.md; the dispatch
    # follows eddoursul/Strata 7706c1b).  MODEL-UPDATE Phase 1: on CUDA they are a library of their own, strata_kq
    # (below), loaded only for a model with these experts: the engine loads every kernel of its own binary at start
    # (CUDA_MODULE_LOADING=EAGER), and these four took ~3.8 MB of VRAM (3 expert slots of IQ3_XXS on a P100) from every
    # model.  gfx906 (HIP: code objects load on first use) keeps them in strata_mmq.
    set(_strata_mmq_cuda_types ${_strata_mmq_types})
    set(_strata_kq_types q4_k q5_k q5_1 q6_k)
    set(_strata_kq_dso OFF)
    if(STRATA_MMQ_KQUANTS AND STRATA_HIP_GFX906)
      list(APPEND _strata_mmq_cuda_types ${_strata_kq_types})
    elseif(STRATA_MMQ_KQUANTS)
      set(_strata_kq_dso ON)
    endif()
    foreach(_t IN LISTS _strata_mmq_cuda_types)
      target_sources(strata_mmq PRIVATE ${_strata_mmq}/template-instances/mmq-instance-${_t}.cu)
    endforeach()
    if(_strata_mmq_tq_overlay)
      foreach(_t tq2_t tqk6 tqk7 tqp5 tqp6 tqp7)
        target_sources(strata_mmq PRIVATE ${_strata_tq_overlay_dir}/template-instances/mmq-instance-${_t}.cu)
      endforeach()
      # first on the include path: the patched mmq.cuh / ggml.h shadow the pinned ones for this target only
      target_include_directories(strata_mmq BEFORE PRIVATE ${_strata_tq_overlay_dir} ${_strata_tq_overlay_dir}/include)
    endif()
    # NVFP4: W4A8 (default) in mmq_nvfp4_w4a8.cu with the plain architectures; the opt-in W4A4 needs RTX 50's FP4 MMA,
    # which exists only in the arch-specific target, so its one unit alone is built with 12x -> 12xa (the default
    # binary is unchanged and runs on sm_121; a card without that image falls back to W4A8 at run time)
    set(_strata_w4a4_archs ${CMAKE_CUDA_ARCHITECTURES})
    # `native` is first replaced by the detected architectures (e.g. 120-real), so the 12x -> 12xa rewrite below applies
    # to it too: with plain sm_120 ptxas refuses the FP4 MMA of this one unit (#4023)
    if("native" IN_LIST _strata_w4a4_archs AND CMAKE_CUDA_ARCHITECTURES_NATIVE)
      list(REMOVE_ITEM _strata_w4a4_archs native)
      list(APPEND _strata_w4a4_archs ${CMAKE_CUDA_ARCHITECTURES_NATIVE})
    endif()
    # (two steps: CMake before 3.29 rejects a \2 whose optional group did not match, "120" alone)
    list(TRANSFORM _strata_w4a4_archs REPLACE "^(12[0-9])$" "\\1a")
    list(TRANSFORM _strata_w4a4_archs REPLACE "^(12[0-9])-(real|virtual)$" "\\1a-\\2")
    add_library(strata_mmq_w4a4 STATIC src/prefill/mmq_nvfp4_w4a4.cu)
    set_target_properties(strata_mmq_w4a4 PROPERTIES CUDA_ARCHITECTURES "${_strata_w4a4_archs}")
    target_include_directories(strata_mmq_w4a4 PRIVATE ${_strata_gg}/include ${_strata_gg}/src ${_strata_mmq})
    target_compile_options(strata_mmq_w4a4 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)
    if(MSVC)
      target_compile_options(strata_mmq_w4a4 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
    endif()
    target_link_libraries(strata_mmq_w4a4 PUBLIC ggml-base ${_strata_gpu_runtime_target})
    target_link_libraries(strata_mmq PRIVATE strata_mmq_w4a4)
    # STRATA_MMQ_TAB: the pointer-table copy of MMQ's scheduler mirrors mmq.cuh from mul_mat_q_process_tile through
    # mul_mat_q_case (struct mmq_args included).  A fingerprint of that text instead of a compile probe: nothing is
    # compiled at configure time, and a llama.cpp tree with another scheduler turns the feature off instead of
    # failing the build.  _strata_mmq_tab_known: the hashes moe_mmq_tab.cuh was verified against (3cf03257, the
    # fetched pin; the vendored third_party/llama.cpp tree has the same mmq.cuh).
    set(_strata_mmq_tab_on OFF)
    if(STRATA_MMQ_TAB AND NOT STRATA_HIP_GFX906)   # gfx906 compiles no .cu from here (its HIP glob): no tab at all
      set(_strata_mmq_tab_known 36e4dc716c504470ec09cc0852d29a6ac5eace257f6e5e72db3805ca4f043eb0)
      set(_strata_mmq_tab_hash "")
      if(EXISTS ${_strata_mmq}/mmq.cuh)
        file(READ ${_strata_mmq}/mmq.cuh _strata_mmq_src)
        string(REPLACE "\r\n" "\n" _strata_mmq_src "${_strata_mmq_src}")
        string(FIND "${_strata_mmq_src}" "static __device__ __forceinline__ void mul_mat_q_process_tile" _strata_tab_a)
        string(FIND "${_strata_mmq_src}" "#define DECL_MMQ_CASE" _strata_tab_b)
        if(_strata_tab_a GREATER -1 AND _strata_tab_b GREATER _strata_tab_a)
          math(EXPR _strata_tab_len "${_strata_tab_b} - ${_strata_tab_a}")
          string(SUBSTRING "${_strata_mmq_src}" ${_strata_tab_a} ${_strata_tab_len} _strata_tab_region)
          string(SHA256 _strata_mmq_tab_hash "${_strata_tab_region}")
        endif()
        unset(_strata_mmq_src)
        unset(_strata_tab_region)
      endif()
      if(_strata_mmq_tab_hash AND _strata_mmq_tab_hash IN_LIST _strata_mmq_tab_known)
        set(_strata_mmq_tab_on ON)
      else()
        message(STATUS "STRATA_MMQ_TAB off: mmq.cuh differs from the mirrored scheduler (${_strata_mmq_tab_hash})")
      endif()
    endif()
    if(_strata_mmq_tab_on)
      set(_strata_tab_cuh ${CMAKE_CURRENT_SOURCE_DIR}/src/prefill/moe_mmq_tab.cuh)
      # the native packs' nine types, the ones prefill_mmq_tab_test checks bit for bit; the optional Q5_0 / K-quant
      # instances (STRATA_ORCA_Q4KS_MMQ, STRATA_MMQ_KQUANTS) get no pointer table and keep the gather
      set(_strata_mmq_tab_types q2_0 iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_nl iq4_xs q8_0)
      foreach(_t IN LISTS _strata_mmq_tab_types)
        string(TOUPPER ${_t} _strata_tab_T)
        configure_file(src/prefill/mmq_tab_instance.cu.in ${CMAKE_BINARY_DIR}/mmq_tab/mmq-tab-${_t}.cu @ONLY)
        target_sources(strata_mmq PRIVATE ${CMAKE_BINARY_DIR}/mmq_tab/mmq-tab-${_t}.cu)
      endforeach()
      target_compile_definitions(strata_mmq PRIVATE STRATA_MMQ_TAB=1)
      message(STATUS "STRATA_MMQ_TAB on: pointer-table MMQ for ${_strata_mmq_tab_types}")
    endif()
    target_include_directories(strata_mmq PRIVATE ${_strata_gg}/include ${_strata_gg}/src ${_strata_mmq}
                               PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_options(strata_mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)
    if(MSVC)
      target_compile_options(strata_mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
    endif()
    # GGML's CUDA error reporting calls cuGetErrorString from the driver API.
    target_link_libraries(strata_mmq PUBLIC ggml-base ${_strata_gpu_runtime_target})
    if(TARGET CUDA::cuda_driver)   # not in the HIP (gfx906) build, whose CUDA::cudart is a stand-in
      target_link_libraries(strata_mmq PUBLIC CUDA::cuda_driver)
    endif()
    if(STRATA_MMQ_KQUANTS)
      target_compile_definitions(strata_mmq PRIVATE STRATA_MMQ_KQUANTS=1)
    endif()
    if(_strata_kq_dso)
      # strata_kq: the K-quant MMQ instances with their own copy of ggml_cuda_host.cu's symbols and the static CUDA
      # runtime, next to the engine (libstrata_kq.so / strata_kq.dll); moe_mmq.cu opens it when a model asks for one
      # of these formats (STRATA_MMQ_KQ=1).  Without the file the engine runs them on the FP16 prompt path, as before.
      target_compile_definitions(strata_mmq PRIVATE STRATA_KQ_DSO=1)
      target_sources(strata_mmq PRIVATE src/prefill/mmq_kq_loader.cpp)
      if(NOT WIN32)
        target_link_libraries(strata_mmq PUBLIC ${CMAKE_DL_LIBS})
      endif()
      add_library(strata_kq SHARED src/prefill/mmq_kq_lib.cu src/prefill/ggml_cuda_host.cu)
      foreach(_t IN LISTS _strata_kq_types)
        target_sources(strata_kq PRIVATE ${_strata_mmq}/template-instances/mmq-instance-${_t}.cu)
      endforeach()
      target_include_directories(strata_kq PRIVATE ${_strata_gg}/include ${_strata_gg}/src ${_strata_mmq}
                                 ${CMAKE_CURRENT_SOURCE_DIR}/include)
      target_compile_options(strata_kq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)
      if(MSVC)
        target_compile_options(strata_kq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
      endif()
      set_target_properties(strata_kq PROPERTIES CUDA_RUNTIME_LIBRARY Static POSITION_INDEPENDENT_CODE ON
                            CXX_VISIBILITY_PRESET hidden CUDA_VISIBILITY_PRESET hidden)
      # ggml-base is static: position-independent so a shared library can hold it (the same code otherwise)
      set_target_properties(ggml-base PROPERTIES POSITION_INDEPENDENT_CODE ON)
      target_link_libraries(strata_kq PRIVATE ggml-base)
      if(TARGET CUDA::cuda_driver)
        target_link_libraries(strata_kq PRIVATE CUDA::cuda_driver)
      endif()
      add_dependencies(strata_mmq strata_kq)
    endif()
    if(STRATA_ORCA_Q4KS_MMQ)
      target_compile_definitions(strata_mmq PRIVATE STRATA_ORCA_Q4KS_MMQ=1)
    endif()
    if(_strata_mmq_tq)
      target_compile_definitions(strata_mmq PRIVATE STRATA_MMQ_TQ=1)
    endif()
    if(_strata_mmq_tqp)
      target_compile_definitions(strata_mmq PRIVATE STRATA_MMQ_TQP=1)
    endif()
    target_link_libraries(strata_prefill PUBLIC strata_mmq)
    target_compile_definitions(strata_prefill PUBLIC STRATA_PREFILL_MMQ=1 STRATA_PREFILL_FUSED=1)
    if(STRATA_EXPERIMENTAL_SM60 AND NOT STRATA_HIP_GFX906)
      # the weight-stationary experts (moe_ws.hpp) are in strata_mmq: the prompt path may take them (STRATA_MMQ_WS=1)
      target_compile_definitions(strata_prefill PUBLIC STRATA_PREFILL_WS=1)
    endif()
    if(STRATA_BUILD_TESTS)
      # #136: the fused int8 experts against a double-precision reference and the MMQ path (exit 77 below sm_80)
      add_executable(prefill_fused_moe_test tests/cuda/prefill_fused_moe_test.cpp)
      target_link_libraries(prefill_fused_moe_test PRIVATE strata_mmq ggml-base ${_strata_gpu_runtime_target})
      add_test(NAME prefill_fused_moe_test COMMAND prefill_fused_moe_test)
      set_tests_properties(prefill_fused_moe_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
      # #136: the same for the native packs' formats (IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S IQ4_XS, down Q2_0 IQ4_NL)
      add_executable(prefill_fused_iq_test tests/cuda/prefill_fused_iq_test.cpp)
      target_link_libraries(prefill_fused_iq_test PRIVATE strata_mmq ggml-base ${_strata_gpu_runtime_target})
      add_test(NAME prefill_fused_iq_test COMMAND prefill_fused_iq_test)
      set_tests_properties(prefill_fused_iq_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
      # the opt-in STRATA_PF_FUSED_Q2N=1 on its own (the test leaves STRATA_PF_FUSED unset): the native Q2_0 pack's Q2_0 / Q2_0
      # layers on sm_80+ (77 below sm_80 and without a card)
      add_test(NAME prefill_fused_iq_test_q2n COMMAND prefill_fused_iq_test "--only=Q2_0 / Q2_0" --unset-pf-fused)
      set_tests_properties(prefill_fused_iq_test_q2n PROPERTIES ENVIRONMENT "STRATA_PF_FUSED_Q2N=1" SKIP_RETURN_CODE 77 TIMEOUT 600)
      # the opt-in STRATA_PF_FUSED_NT=256 kernels (256 threads, two blocks a multiprocessor, two-pass weight loads) against the
      # same references; the batches of the test reach them through the Batch overload of experts_native (77 below sm_80)
      add_test(NAME prefill_fused_iq_test_nt256 COMMAND prefill_fused_iq_test)
      set_tests_properties(prefill_fused_iq_test_nt256 PROPERTIES ENVIRONMENT "STRATA_PF_FUSED_NT=256" SKIP_RETURN_CODE 77 TIMEOUT 600)
      # the opt-in STRATA_PF_FUSED_F16=1 (f16 mma, rounding level) and STRATA_PF_FUSED_WS=1 (warp-specialized, the same F16 products;
      # about 101 KB of shared memory at its defaults, more than an sm_86 / sm_89 / sm_120 card's 99 KB, so it is set up on
      # sm_80 and sm_90 cards and the test skips (77) elsewhere)
      add_test(NAME prefill_fused_iq_test_f16 COMMAND prefill_fused_iq_test)
      set_tests_properties(prefill_fused_iq_test_f16 PROPERTIES ENVIRONMENT "STRATA_PF_FUSED_F16=1" SKIP_RETURN_CODE 77 TIMEOUT 600)
      add_test(NAME prefill_fused_iq_test_ws COMMAND prefill_fused_iq_test)
      set_tests_properties(prefill_fused_iq_test_ws PROPERTIES ENVIRONMENT "STRATA_PF_FUSED_WS=1" SKIP_RETURN_CODE 77 TIMEOUT 600)
      # the MoE input quantized per token and scattered to its rows (mmq::quantize_scatter) against the per-row
      # gather: the same q8_1 bytes for every MMQ layout (--bench: both at 2K, 8K and 32K tokens)
      # the Unsloth v3.1 sets' expert formats through MMQ (Q5_0 down only in a STRATA_ORCA_Q4KS_MMQ build), and --bench
      add_executable(prefill_mmq_v31_test tests/cuda/prefill_mmq_v31_test.cpp)
      target_link_libraries(prefill_mmq_v31_test PRIVATE strata_mmq strata_kernels ggml-base ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
      add_test(NAME prefill_mmq_v31_test COMMAND prefill_mmq_v31_test)
      set_tests_properties(prefill_mmq_v31_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
      add_executable(prefill_mmq_scatter_test tests/cuda/prefill_mmq_scatter_test.cpp)
      target_link_libraries(prefill_mmq_scatter_test PRIVATE strata_mmq ggml-base ${_strata_gpu_runtime_target})
      add_test(NAME prefill_mmq_scatter_test COMMAND prefill_mmq_scatter_test)
      set_tests_properties(prefill_mmq_scatter_test PROPERTIES TIMEOUT 120)
      # STRATA_MMQ_LINEAR (llama.cpp #31047, host-side form): the split launches against the one launch
      add_executable(prefill_mmq_linear_test tests/cuda/prefill_mmq_linear_test.cpp)
      target_link_libraries(prefill_mmq_linear_test PRIVATE strata_mmq ggml-base ${_strata_gpu_runtime_target})
      add_test(NAME prefill_mmq_linear_test COMMAND prefill_mmq_linear_test)
      set_tests_properties(prefill_mmq_linear_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
      if(STRATA_ENABLE_HIP AND NOT STRATA_HIP_GFX906 AND NOT STRATA_EXPERIMENTAL_SM60)
        # FK-36 STRATA_PF_SWIGLU_Q8 (zsariboga 21107e9d05): mmq::swiglu_quant on the HIP build against swiglu + quantize,
        # byte for byte (the switch turns the fused path on; without it every type reports "not on the fused path")
        add_executable(prefill_swiglu_quant_test tests/cuda/prefill_swiglu_quant_test.cpp)
        target_link_libraries(prefill_swiglu_quant_test PRIVATE strata_mmq ggml-base ${_strata_gpu_runtime_target})
        add_test(NAME prefill_swiglu_quant_test_hip COMMAND prefill_swiglu_quant_test)
        set_tests_properties(prefill_swiglu_quant_test_hip PROPERTIES ENVIRONMENT "STRATA_PF_SWIGLU_Q8=1" SKIP_RETURN_CODE 77 TIMEOUT 120)
      endif()
      if(STRATA_EXPERIMENTAL_SM60)
        # mmq::swiglu_quant: swiglu + the down product's q8_1 rows in one kernel against the two, byte for byte
        add_executable(prefill_swiglu_quant_test tests/cuda/prefill_swiglu_quant_test.cpp)
        target_link_libraries(prefill_swiglu_quant_test PRIVATE strata_mmq ggml-base ${_strata_gpu_runtime_target})
        add_test(NAME prefill_swiglu_quant_test COMMAND prefill_swiglu_quant_test)
        set_tests_properties(prefill_swiglu_quant_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
        # the weight-stationary experts (STRATA_MMQ_WS) against the per-group MMQ, byte for byte, on random experts; the
        # verdict is given on a compute capability 6.0 card only (77 elsewhere)
        add_executable(prefill_ws_parity_test tests/cuda/prefill_ws_parity_test.cpp)
        target_link_libraries(prefill_ws_parity_test PRIVATE strata_mmq ggml-base ${_strata_gpu_runtime_target})
        add_test(NAME prefill_ws_parity_test COMMAND prefill_ws_parity_test)
        set_tests_properties(prefill_ws_parity_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
      endif()
    endif()
    if(STRATA_BUILD_TESTS AND NOT STRATA_HIP_GFX906)
      # STRATA_IQ4_W4A8: the IQ4 W4A8 expert kernel against MMQ, bit for bit, on the group buffers and (with
      # STRATA_MMQ_TAB) the pointer table (exit 77 without a card or off sm_80..sm_88; gfx906: a stub, no test)
      add_executable(prefill_iq4_w4a8_test tests/cuda/prefill_iq4_w4a8_test.cu)
      target_link_libraries(prefill_iq4_w4a8_test PRIVATE strata_mmq ggml-base ${_strata_gpu_runtime_target})
      add_test(NAME prefill_iq4_w4a8_test COMMAND prefill_iq4_w4a8_test)
      set_tests_properties(prefill_iq4_w4a8_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
    endif()
    if(STRATA_BUILD_TESTS AND _strata_mmq_tab_on)
      # STRATA_MMQ_DIRECT: the pointer-table MMQ bit for bit against the gathered MMQ (exit 77 below sm_80)
      add_executable(prefill_mmq_tab_test tests/cuda/prefill_mmq_tab_test.cu)
      target_link_libraries(prefill_mmq_tab_test PRIVATE strata_mmq ggml-base ${_strata_gpu_runtime_target})
      add_test(NAME prefill_mmq_tab_test COMMAND prefill_mmq_tab_test)
      set_tests_properties(prefill_mmq_tab_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
    endif()
    if(STRATA_BUILD_TESTS AND STRATA_MMQ_KQUANTS)
      # the UD-Q4_K_XL expert formats through MMQ against ggml's dequantized weights (synthetic, a few seconds)
      add_executable(prefill_mmq_kquant_test tests/cuda/prefill_mmq_kquant_test.cpp)
      target_link_libraries(prefill_mmq_kquant_test PRIVATE strata_mmq ggml-base ${_strata_gpu_runtime_target})
      add_test(NAME prefill_mmq_kquant_test COMMAND prefill_mmq_kquant_test)
      # the K-quant MMQ is opt-in at run time (STRATA_MMQ_KQ=1), and on CUDA it is strata_kq next to the test
      set_tests_properties(prefill_mmq_kquant_test PROPERTIES TIMEOUT 120 ENVIRONMENT STRATA_MMQ_KQ=1)
    endif()
    # the NVFP4 expert products (w4a8 / w4a4, STRATA_PREFILL_NVFP4) against a double-precision reference
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i[3-6]86)$")   # its FP16 rounding helper is the x86 F16C intrinsics: not built on aarch64
      add_executable(mmq_nvfp4_parity src/prefill/mmq_nvfp4_parity.cpp)
      target_link_libraries(mmq_nvfp4_parity PRIVATE strata_mmq ggml-base CUDA::cudart)
      if(NOT MSVC)   # GCC/Clang need the target flag
        target_compile_options(mmq_nvfp4_parity PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-mf16c>)
      endif()
    endif()
    # the routed-expert products (MMQ) timed at the prompt path's shapes (16 experts a launch)
    add_executable(mmq_expert_bench src/prefill/mmq_expert_bench.cpp)
    target_link_libraries(mmq_expert_bench PRIVATE strata_mmq ggml-base CUDA::cudart)
  elseif(STRATA_PREFILL_MMQ)
    # Compile only the pinned GGML MMQ and activation-quantizer sources used by prefill. This uses
    # common.cuh's native HIP path without enabling a second GGML HIP backend.
    if(STRATA_GGML_DIR)
      set(_strata_gg "${STRATA_GGML_DIR}/ggml")
    else()
      set(_strata_gg "${strata_llamacpp_SOURCE_DIR}/ggml")
    endif()
    set(_strata_mmq "${_strata_gg}/src/ggml-cuda")
    set(_strata_quantize_cu "${_strata_mmq}/quantize.cu")   # the overlay's copy when the trellis overlay is on: it includes mmq.cuh
    if(_strata_mmq_tq_overlay)
      set(_strata_quantize_cu "${_strata_tq_overlay_dir}/quantize.cu")
    endif()
    if(NOT EXISTS "${_strata_mmq}/common.cuh" OR NOT EXISTS "${_strata_mmq}/quantize.cu")
      message(FATAL_ERROR "The selected GGML source is missing the ggml-cuda MMQ sources: ${_strata_mmq}")
    endif()
    # Aurora: moe_fused.cu's gfx11 and moe_fused_iq.cu's gfx11 / gfx12 WMMA kernels for the prompt experts (opt-in STRATA_PF_FUSED=1)
    set(_strata_mmq_sources
      src/prefill/moe_mmq.cu
      src/prefill/moe_fused.cu
      src/prefill/moe_fused_iq.cu
      src/prefill/moe_f16_kq.cu
      src/prefill/ggml_cuda_host.cu
      "${_strata_quantize_cu}")
    if(STRATA_MMQ_KQUANTS)
      # the same K-quant instances as the CUDA branch: on HIP they serve the dense GGUF projections
      # of Gemm::native (STRATA_DENSE_MMQ=1), the mixed-quant packs' attention/PLE tensors
      list(APPEND _strata_mmq_types q4_k q5_k q5_1 q6_k)
    endif()
    foreach(_t IN LISTS _strata_mmq_types)
      list(APPEND _strata_mmq_sources "${_strata_mmq}/template-instances/mmq-instance-${_t}.cu")
    endforeach()
    if(_strata_mmq_tq_overlay)
      foreach(_t tq2_t tqk6 tqk7 tqp5 tqp6 tqp7)
        list(APPEND _strata_mmq_sources "${_strata_tq_overlay_dir}/template-instances/mmq-instance-${_t}.cu")
      endforeach()
    endif()
    set(_strata_j32_on OFF)
    if(STRATA_MMQ_RDNA3_J32_ROLLED)
      # #31751: every MMQ instance compiles from an overlay whose mmq-vec-dot.cuh keeps the J == 32 k01 loop rolled
      include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/strata_ggml_rdna3_j32.cmake)
      set(_strata_j32_dir "${CMAKE_BINARY_DIR}/ggml-rdna3-j32")
      set(_strata_j32_from "${_strata_mmq}")
      set(_strata_j32_types ${_strata_mmq_types})
      if(_strata_mmq_tq_overlay)
        set(_strata_j32_from "${_strata_tq_overlay_dir}")
        list(APPEND _strata_j32_types tq2_t tqk6 tqk7 tqp5 tqp6 tqp7)
      endif()
      strata_ggml_rdna3_j32("${_strata_mmq}" "${_strata_j32_from}" "${_strata_j32_dir}" ${_strata_j32_types})
      if(STRATA_RDNA3_J32_OK)
        list(FILTER _strata_mmq_sources EXCLUDE REGEX "/template-instances/mmq-instance-[a-z0-9_]+[.]cu$")
        foreach(_t IN LISTS _strata_j32_types)
          list(APPEND _strata_mmq_sources "${_strata_j32_dir}/template-instances/mmq-instance-${_t}.cu")
        endforeach()
        set(_strata_j32_on ON)
        message(STATUS "RDNA3 J=32 MMQ (llama.cpp #31751): overlay in ${_strata_j32_dir}")
      else()
        message(WARNING "STRATA_MMQ_RDNA3_J32_ROLLED is on but the overlay could not be written: the pinned MMQ is used")
      endif()
    endif()
    set_source_files_properties(${_strata_mmq_sources} PROPERTIES LANGUAGE HIP)
    # moe_fused.cu is Strata's own CUDA-shaped source: it takes the HIP compat headers, ggml's MMQ sources do not
    set_source_files_properties(src/prefill/moe_fused.cu src/prefill/moe_fused_iq.cu src/prefill/moe_f16_kq.cu
                                PROPERTIES INCLUDE_DIRECTORIES "${STRATA_HIP_COMPAT_INCLUDE_DIR}")
    # LEADS.md Part U U5 (BENCH ONLY, default empty = nothing changes): the stage-ablation macros of the F16 prompt-expert kernels
    # (src/prefill/moe_f16_ablate.cuh) are defined for these two translation units alone, so a variant build recompiles two files and
    # relinks.  Their results are wrong on purpose; the headers refuse a STRATA_ABL_* macro without STRATA_BENCH_ABLATION.
    #   cmake ... -DSTRATA_BENCH_ABLATION_DEFS="STRATA_ABL_NO_WMMA;STRATA_ABL_NO_EPILOGUE"   (tools/pancake/box_chains/bench-ablate-f16.sh)
    set(STRATA_BENCH_ABLATION_DEFS "" CACHE STRING "BENCH ONLY: STRATA_ABL_* ablation macros for moe_fused_iq.cu and moe_f16_kq.cu (wrong results by design)")
    if(STRATA_BENCH_ABLATION_DEFS)
      message(WARNING "STRATA_BENCH_ABLATION_DEFS=${STRATA_BENCH_ABLATION_DEFS}: the F16 prompt-expert kernels are ablated, this binary computes wrong results on purpose (bench only)")
      set_property(SOURCE src/prefill/moe_fused_iq.cu src/prefill/moe_f16_kq.cu APPEND PROPERTY COMPILE_DEFINITIONS
                   STRATA_BENCH_ABLATION ${STRATA_BENCH_ABLATION_DEFS})
    endif()
    add_library(strata_mmq STATIC ${_strata_mmq_sources})
    target_include_directories(strata_mmq
      PRIVATE "${_strata_gg}/include" "${_strata_gg}/src" "${_strata_mmq}"
      PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    if(_strata_mmq_tq_overlay)
      target_include_directories(strata_mmq BEFORE PRIVATE ${_strata_tq_overlay_dir} ${_strata_tq_overlay_dir}/include)
    endif()
    if(_strata_j32_on)
      target_include_directories(strata_mmq BEFORE PRIVATE ${_strata_j32_dir})   # added last with BEFORE: first on the path
      target_compile_definitions(strata_mmq PRIVATE STRATA_MMQ_RDNA3_J32=1)
    endif()
    target_compile_definitions(strata_mmq PRIVATE GGML_USE_HIP=1)
    if(STRATA_HIP_FAST_MATH)
      # #31625's flag set, verbatim (it cannot be -ffast-math minus two flags: ROCm/llvm-project#5242)
      target_compile_options(strata_mmq PRIVATE
        "$<$<COMPILE_LANGUAGE:HIP>:-funsafe-math-optimizations;-fno-associative-math;-fno-math-errno;-fno-rounding-math;-fgpu-flush-denormals-to-zero;-fsigned-zeros;-fgpu-approx-transcendentals>")
      message(STATUS "HIP fast-math (llama.cpp #31625) on strata_mmq")
    endif()
    if(_strata_hip_extra_items AND STRATA_HIP_EXTRA_FLAGS_SCOPE STREQUAL "mmq")
      foreach(_it IN LISTS _strata_hip_extra_items)
        target_compile_options(strata_mmq PRIVATE "$<$<COMPILE_LANGUAGE:HIP>:${_it}>")
      endforeach()
    endif()
    if(STRATA_MMQ_KQUANTS)
      target_compile_definitions(strata_mmq PRIVATE STRATA_MMQ_KQUANTS=1)
    endif()
    if(STRATA_ORCA_Q4KS_MMQ)
      target_compile_definitions(strata_mmq PRIVATE STRATA_ORCA_Q4KS_MMQ=1)
    endif()
    if(_strata_mmq_tq)
      target_compile_definitions(strata_mmq PRIVATE STRATA_MMQ_TQ=1)
    endif()
    if(_strata_mmq_tqp)
      target_compile_definitions(strata_mmq PRIVATE STRATA_MMQ_TQP=1)
    endif()
    target_link_libraries(strata_mmq PUBLIC ggml-base hip::host roc::hipblas)
    target_link_libraries(strata_prefill PUBLIC strata_mmq)
    target_compile_definitions(strata_prefill PUBLIC STRATA_PREFILL_MMQ=1 STRATA_PREFILL_FUSED=1)
    # Aurora: the gfx11 fused experts against the FP64 reference and MMQ (tests/cuda's test; exit 77 off gfx11)
    add_executable(hip_prefill_fused_moe tests/cuda/prefill_fused_moe_test.cpp)
    target_include_directories(hip_prefill_fused_moe PRIVATE "${_strata_gg}/include")
    target_link_libraries(hip_prefill_fused_moe PRIVATE strata_mmq ggml-base strata_hip_runtime)
    add_test(NAME hip_prefill_fused_moe COMMAND hip_prefill_fused_moe)
    set_tests_properties(hip_prefill_fused_moe PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
    list(APPEND _strata_hip_tests hip_prefill_fused_moe)
    add_executable(hip_prefill_fused_iq tests/cuda/prefill_fused_iq_test.cpp)
    target_include_directories(hip_prefill_fused_iq PRIVATE "${_strata_gg}/include")
    target_link_libraries(hip_prefill_fused_iq PRIVATE strata_mmq ggml-base strata_hip_runtime)
    add_test(NAME hip_prefill_fused_iq COMMAND hip_prefill_fused_iq)
    set_tests_properties(hip_prefill_fused_iq PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
    # the same binary on F16 weights (gfx11: the covered formats take moe_f16_kq.cu / native_f16_kernel; elsewhere it is the default run again)
    add_test(NAME hip_prefill_fused_iq_f16 COMMAND hip_prefill_fused_iq)
    set_tests_properties(hip_prefill_fused_iq_f16 PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600 ENVIRONMENT "STRATA_PF_F16=1;STRATA_PF_F16_KQ=1")
    # the opt-in STRATA_NW_COLSKIP=1 (empty 16-token columns skip their WMMAs in native_w11_kernel; rdna3 1f4b77d72 idea):
    # the same references (the skewed routing has many items of 16 rows or fewer)
    add_test(NAME hip_prefill_fused_iq_colskip COMMAND hip_prefill_fused_iq)
    set_tests_properties(hip_prefill_fused_iq_colskip PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600 ENVIRONMENT "STRATA_NW_COLSKIP=1")
    list(APPEND _strata_hip_tests hip_prefill_fused_iq)

    # Numerical diagnostic: synthetic layouts by default, optional first-expert IQ3_XXS/IQ4_NL check with a pack.
    add_executable(hip_prefill_mmq_parity tests/hip/prefill_mmq_parity.cpp)
    target_include_directories(hip_prefill_mmq_parity PRIVATE "${_strata_gg}/include")
    target_link_libraries(hip_prefill_mmq_parity PRIVATE strata_prefill)
    add_test(NAME hip_prefill_mmq_parity COMMAND hip_prefill_mmq_parity)
    set_tests_properties(hip_prefill_mmq_parity PROPERTIES TIMEOUT 120)
    list(APPEND _strata_hip_tests hip_prefill_mmq_parity)
    # STRATA_MMQ_LINEAR (llama.cpp #31047, host-side form): the split launches against the one launch (exit 77 without a card)
    add_executable(hip_prefill_mmq_linear tests/cuda/prefill_mmq_linear_test.cpp)
    target_include_directories(hip_prefill_mmq_linear PRIVATE "${_strata_gg}/include")
    target_link_libraries(hip_prefill_mmq_linear PRIVATE strata_mmq ggml-base strata_hip_runtime)
    add_test(NAME hip_prefill_mmq_linear COMMAND hip_prefill_mmq_linear)
    set_tests_properties(hip_prefill_mmq_linear PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
    list(APPEND _strata_hip_tests hip_prefill_mmq_linear)
  endif()
  if(STRATA_ENABLE_HIP)
    # Optional real-model diagnostic: pass the GGUF shard containing the native PLE key.
    add_executable(hip_ple_iq4 tests/hip/ple_iq4.cpp)
    target_link_libraries(hip_ple_iq4 PRIVATE strata_kernels strata_hip_runtime ggml-base)
  endif()
  # the NVFP4 AVX-512 and AVX2 rows vs ggml-cpu's vec_dot, and their speed (CPU only; optional arg: a pack's experts.bin)
  add_executable(nvfp4_avx512_parity src/kernels/cpu/nvfp4_avx512_parity.cpp)
  target_link_libraries(nvfp4_avx512_parity PRIVATE strata_kernels_cpu)
  add_test(NAME nvfp4_cpu_parity COMMAND nvfp4_avx512_parity)   # random blocks; the AVX2 rows bit-equal to ggml's
  set_tests_properties(nvfp4_cpu_parity PROPERTIES TIMEOUT 120)
  if(STRATA_ENABLE_CUDA)   # the NVFP4 decode kernels vs ggml's reference
    add_executable(nvfp4_expert_gpu_parity src/kernels/nvfp4_expert_gpu_parity.cpp)
    target_link_libraries(nvfp4_expert_gpu_parity PRIVATE strata_kernels ggml-base CUDA::cudart)
    # the decode experts' weight bandwidth on random blobs of a format pair, and an output hash (bit-for-bit checks)
    add_executable(nvfp4_decode_bench src/kernels/nvfp4_decode_bench.cpp)
    target_link_libraries(nvfp4_decode_bench PRIVATE strata_kernels CUDA::cudart)
  endif()
  if(STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP)
    add_executable(native_expert_parity src/kernels/native_expert_parity.cpp)
    target_include_directories(native_expert_parity PRIVATE ${_strata_gpu_include_directories})
    # strata_engine: the --load-check mode runs the engine's start-up checks (NativeDense, check_experts_gguf)
    target_link_libraries(native_expert_parity PRIVATE strata_engine strata_kernels strata_kernels_cpu strata_artifact ${_strata_gpu_runtime_target})
    add_executable(native_expert_bench src/kernels/native_expert_bench.cpp)
    target_include_directories(native_expert_bench PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(native_expert_bench PRIVATE strata_kernels strata_kernels_cpu strata_artifact ${_strata_gpu_runtime_target})
    if(STRATA_ENABLE_CUDA AND STRATA_EXPERIMENTAL_SM60)
      # STRATA_EXPERT_NIBBLE (include/strata/core/expert_nibble.hpp): the 4-bit gate/up expert slots against the
      # production kernels and the GGUF blobs, bit for bit, on a real model's layers (needs a GP100); --header: the
      # contract's host half, no GPU
      add_executable(iq_nibble_parity src/kernels/iq_nibble_parity.cpp)
      target_include_directories(iq_nibble_parity PRIVATE ${_strata_gpu_include_directories})
      target_link_libraries(iq_nibble_parity PRIVATE strata_kernels strata_kernels_cpu strata_artifact ggml-base ${_strata_gpu_runtime_target})
      if(STRATA_BUILD_TESTS)
        add_test(NAME iq_nibble_parity_header COMMAND iq_nibble_parity --header)
        # the synthetic experts of every gate/up x down format pair, no model (skips with 77 on a card that is not a GP100)
        add_test(NAME iq_nibble_parity_synthetic COMMAND iq_nibble_parity --synthetic-only)
        set_tests_properties(iq_nibble_parity_synthetic PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
      endif()
    endif()
    # MODEL-UPDATE: the dense Q8_0 GEMVs at the engine's shapes against the memory bandwidth (a benchmark, no test)
    add_executable(q8_gemv_bench src/kernels/q8_gemv_bench.cpp)
    target_include_directories(q8_gemv_bench PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(q8_gemv_bench PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    # EXPDEC (docs/EXPERTDEC.md): the grouped experts' default kernels against STRATA_EXPDEC=1 at T = 1..4, bit for bit
    # and in microseconds, on synthetic blobs read cold from DRAM
    add_executable(expdec_bench EXCLUDE_FROM_ALL src/kernels/expdec_bench.cpp)
    target_include_directories(expdec_bench PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(expdec_bench PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    if(STRATA_BUILD_TESTS AND STRATA_ENABLE_CUDA)
      # Unsloth UD-Q4_K_XL's three expert pairs (and Q8_0 alone, its embedding) on synthetic ggml-quantized weights
      # at 2560/640: GPU and CPU experts against the float reference, GPU dequantizers against to_float.
      # q4_K/q5_0 and q5_0/q8_0: a plain llama-quantize "_M" tier GGUF (not Unsloth's dynamic method) commonly
      # puts Q5_0 on down-projections (sometimes gate/up too) where this model's native_experts.txt had no GPU
      # kernel for it before; q5_0/q5_0 (both roles Q5_0) is left out of this list since stacking the same
      # lower-precision format on both roles pushes the GPU path over this test's 3% threshold (quantization
      # noise, not a kernel bug -- see the PR).
      # q4_0/q4_0 and q4_0/q4_1: a plain llama-quantize Q4_0 file (bartowski's Qwen3.8-Flash-Next-Q4_0: gate/up Q4_0,
      # down Q4_0 on 42 layers and Q4_1 on 6)
      # q6_K/q8_0: Unsloth UD-Q6_K_XL gate/up Q6_K with Q8_0 down (docs/UNSLOTH_Q6.md). Layer 2 is q8_0/q8_0, already listed.
      set(_strata_parity_pairs q4_K/q5_1 q4_K/q8_0 q5_K/q8_0 q8_0/q8_0 q4_K/q5_0 q5_0/q8_0 q4_0/q4_0 q4_0/q4_1)
      if(STRATA_Q6K_EXPERTS)
        list(APPEND _strata_parity_pairs q6_K/q8_0)
      else()   # a pair without GPU kernels (Q6_K gate/up) is refused by native_expert_supported, not run
        add_test(NAME native_expert_parity_refuses_q6_K COMMAND native_expert_parity --synthetic q6_K/q8_0)
        set_tests_properties(native_expert_parity_refuses_q6_K PROPERTIES WILL_FAIL TRUE)
      endif()
      foreach(_pair ${_strata_parity_pairs})
        string(REPLACE "/" "_" _name "${_pair}")
        add_test(NAME native_expert_parity_${_name} COMMAND native_expert_parity --synthetic ${_pair})
        set_tests_properties(native_expert_parity_${_name} PROPERTIES TIMEOUT 120)
      endforeach()
      add_test(NAME native_expert_parity_q5_1_min COMMAND native_expert_parity --q5_1-min)
      # Unsloth v3.1 Qwen3.8-Flash-Next sets (UD-IQ1_M .. UD-IQ4_XS, round 0214): every gate/up x down pair their layers use,
      # at the real shapes (hidden 2560, FF 640): gate/up IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ4_XS (+ IQ1_M, the GSQ-RCO packs'),
      # down Q2_0 IQ4_NL Q5_0 Q8_0.  Q5_0 down (UD-IQ4_XS 33 layers, UD-Q3_K_XL 20) had no test on this model before.
      foreach(_gu iq1_m iq2_xxs iq2_xs iq2_s iq3_xxs iq4_xs)
        foreach(_dn q2_0 iq4_nl q5_0 q8_0)
          add_test(NAME native_expert_parity_v31_${_gu}_${_dn} COMMAND native_expert_parity --synthetic ${_gu}/${_dn})
          set_tests_properties(native_expert_parity_v31_${_gu}_${_dn} PROPERTIES TIMEOUT 180)
        endforeach()
      endforeach()
      # the dense projections (Q5_0, Q6_K, Q5_K, Q4_K, Q8_0, IQ4_XS, IQ4_NL ...): decode MMVQ and the prompt's dequantizers
      add_executable(native_dense_parity src/kernels/native_dense_parity.cpp)
      target_include_directories(native_dense_parity PRIVATE ${_strata_gpu_include_directories})
      target_link_libraries(native_dense_parity PRIVATE strata_kernels ggml-base ${_strata_gpu_runtime_target})
      add_test(NAME native_dense_parity COMMAND native_dense_parity)
      set_tests_properties(native_dense_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
      # APR: the trellis expert types and the Hadamard activation rotation, when ggml comes from the agention fork
      # (the only tree with these types; marked by its ggml-cuda/tq.cuh)
      if(STRATA_GGML_DIR AND EXISTS "${STRATA_GGML_DIR}/ggml/src/ggml-cuda/tq.cuh")
        set(_strata_tq_pairs tqk6/tqk7 tq2_t/tq2_t)
        if(EXISTS "${STRATA_GGML_DIR}/ggml/src/ggml-cuda/template-instances/mmq-instance-tqp5.cu")   # Gyro-L's pair trellis
          list(APPEND _strata_tq_pairs tqp5/tqp5 tqp6/tqp6 tqp7/tqp7)
        endif()
        foreach(_pair ${_strata_tq_pairs})
          string(REPLACE "/" "_" _name "${_pair}")
          add_test(NAME native_expert_parity_${_name} COMMAND native_expert_parity --synthetic ${_pair})
          add_test(NAME native_expert_parity_hadamard_${_name} COMMAND native_expert_parity --synthetic-hadamard ${_pair})
          set_tests_properties(native_expert_parity_${_name} native_expert_parity_hadamard_${_name} PROPERTIES TIMEOUT 300)
        endforeach()
      endif()
      # #290: the BF16 token embedding (--embd-gguf) gathered and dequantized bit for bit
      add_test(NAME native_expert_parity_bf16_embd COMMAND native_expert_parity --bf16-embd)
    endif()
  endif()
  # Round 0214 (the new Unsloth Qwen3.8-Flash-Next quants UD-IQ1_M .. UD-IQ4_XS), CUDA and HIP: every expert type pair the
  # sets use at 2560/640 (GPU decode kernels, the CPU pool and the prompt path's dequantizers against ggml), and the dense
  # tensor types (Q5_0, Q6_K, the K-quants, IQ4_NL, IQ4_XS, Q2_0) through native_mmvq.
  if(STRATA_BUILD_TESTS AND (STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP))
    set(_strata_new_gu iq1_m iq2_xxs iq2_xs iq2_s q2_0 iq3_xxs iq4_xs)
    set(_strata_new_dn q2_0 iq4_nl q5_0 q8_0)
    foreach(_g ${_strata_new_gu})
      foreach(_d ${_strata_new_dn})
        add_test(NAME native_expert_parity_new_${_g}_${_d} COMMAND native_expert_parity --synthetic ${_g}/${_d})
        set_tests_properties(native_expert_parity_new_${_g}_${_d} PROPERTIES TIMEOUT 300)
      endforeach()
    endforeach()
    add_executable(native_dense_types_parity src/kernels/native_dense_types_parity.cpp)
    target_include_directories(native_dense_types_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(native_dense_types_parity PRIVATE strata_kernels strata_kernels_cpu ${_strata_gpu_runtime_target})
    add_test(NAME native_dense_types_parity COMMAND native_dense_types_parity)
    set_tests_properties(native_dense_types_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  endif()
  # #296's real-weight checks (OrcaRouter Q4_K_S files; docs/ORCA_Q4_K_S.md) - test programs, not part of a release
  if(STRATA_ENABLE_CUDA AND STRATA_BUILD_TESTS)
    add_executable(ple_q5_parity src/kernels/ple_q5_parity.cpp)
    target_link_libraries(ple_q5_parity PRIVATE strata_kernels strata_artifact ggml-base ${_strata_gpu_runtime_target})
    add_executable(q5_projection_parity src/kernels/q5_projection_parity.cpp)
    target_include_directories(q5_projection_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(q5_projection_parity PRIVATE strata_kernels strata_artifact ggml-base ${_strata_gpu_runtime_target})
    # #291: the FP8 PLE table (tools/ple_fp8_pack.py) through PleTable vs the checkpoint's own values
    add_executable(ple_fp8_parity src/kernels/ple_fp8_parity.cpp)
    target_link_libraries(ple_fp8_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  endif()
endif()

if(STRATA_ENABLE_CUDA AND STRATA_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/micro/hit_cpu_order_parity.cu")
  add_executable(hit_cpu_order_parity bench/micro/hit_cpu_order_parity.cu)
  target_link_libraries(hit_cpu_order_parity PRIVATE strata_kernels strata_kernels_cpu ${_strata_gpu_runtime_target})
endif()

# MOD_PLAN.md section 5 "Probes before ports" probes (tools/pancake/probes/): OFF by default, never part of "all"; each has its build line in
# its header.  q2_rows_bench = 4.2.4 (x86 CPU, no engine), empty_grid_probe = 4.2.1 (HIP build, needs a GPU to run).
option(STRATA_BUILD_PROBES "Add the 4.2 probe targets (q2_rows_bench, empty_grid_probe) to the build graph" OFF)
if(STRATA_BUILD_PROBES)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64|x64|X86")
    add_executable(q2_rows_bench EXCLUDE_FROM_ALL tools/pancake/probes/q2_rows_bench.cpp)
    target_link_libraries(q2_rows_bench PRIVATE strata_kernels_cpu)
  endif()
  if(STRATA_ENABLE_HIP)
    add_executable(empty_grid_probe EXCLUDE_FROM_ALL tools/pancake/probes/empty_grid.hip.cpp)
    set_source_files_properties(tools/pancake/probes/empty_grid.hip.cpp PROPERTIES LANGUAGE HIP)
    target_link_libraries(empty_grid_probe PRIVATE strata_hip_runtime)
    add_executable(retained_replay_probe EXCLUDE_FROM_ALL tools/pancake/probes/retained_replay.hip.cpp)
    set_source_files_properties(tools/pancake/probes/retained_replay.hip.cpp PROPERTIES LANGUAGE HIP)
    target_link_libraries(retained_replay_probe PRIVATE strata_hip_runtime)   # LEADS.md Part P L13: stream / graph / AQL replay cost per node (add -DSTRATA_PROBE_HSA for the AQL arm)
    add_executable(persist_tape_probe EXCLUDE_FROM_ALL tools/pancake/probes/persist_tape.hip.cpp)
    set_source_files_properties(tools/pancake/probes/persist_tape.hip.cpp PROPERTIES LANGUAGE HIP)
    target_include_directories(persist_tape_probe PRIVATE include)
    target_link_libraries(persist_tape_probe PRIVATE strata_hip_runtime)   # LEADS.md Part O O7: one persistent launch vs one launch per stage, needs a gfx11 GPU
    add_executable(persist_layer_parity EXCLUDE_FROM_ALL src/kernels/persist_layer_parity.cu)   # LEADS.md Part O O7: the persistent kernel template with a layer-shaped tape, bit for bit
    set_source_files_properties(src/kernels/persist_layer_parity.cu PROPERTIES LANGUAGE HIP)
    target_include_directories(persist_layer_parity PRIVATE include)
    target_link_libraries(persist_layer_parity PRIVATE strata_hip_runtime)
    add_executable(link_touch_probe EXCLUDE_FROM_ALL tools/pancake/probes/link_touch.hip.cpp)
    set_source_files_properties(tools/pancake/probes/link_touch.hip.cpp PROPERTIES LANGUAGE HIP)
    target_link_libraries(link_touch_probe PRIVATE strata_hip_runtime)   # LEADS.md Part O O5: does a sleeping PCIe link delay the pass end, does a touch keep it awake
    add_executable(act_f16_probe EXCLUDE_FROM_ALL tools/pancake/probes/act_f16.hip.cpp)
    set_source_files_properties(tools/pancake/probes/act_f16.hip.cpp PROPERTIES LANGUAGE HIP)
    target_link_libraries(act_f16_probe PRIVATE strata_hip_runtime)   # LEADS.md Part O O10: fp16-activation matvec against the read-only roofline
    add_executable(wmma_rate_probe EXCLUDE_FROM_ALL tools/pancake/probes/wmma_rate.hip.cpp)
    set_source_files_properties(tools/pancake/probes/wmma_rate.hip.cpp PROPERTIES LANGUAGE HIP)
    target_link_libraries(wmma_rate_probe PRIVATE strata_hip_runtime)   # LEADS.md Part L L2: f16 / iu8 / iu4 WMMA rate, needs a gfx11 GPU
    add_executable(valu_rate_probe EXCLUDE_FROM_ALL tools/pancake/probes/valu_rate.hip.cpp)
    set_source_files_properties(tools/pancake/probes/valu_rate.hip.cpp PROPERTIES LANGUAGE HIP)
    target_link_libraries(valu_rate_probe PRIVATE strata_hip_runtime)   # LEADS.md Part U U4: sudot4 / dot2 / mad24 / VALU / VOPD / LDS / WMMA-f16 rates per CU, needs a gfx11 GPU (tools/pancake/probes/valu_rate_report.py reads the output)
    add_executable(int4_wmma_probe EXCLUDE_FROM_ALL tools/pancake/probes/int4_wmma.hip.cpp)
    set_source_files_properties(tools/pancake/probes/int4_wmma.hip.cpp PROPERTIES LANGUAGE HIP)
    target_include_directories(int4_wmma_probe PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(int4_wmma_probe PRIVATE strata_hip_runtime)   # LEADS.md Part L L3: rotated-INT4 iu4 GEMM parity + bench, needs a gfx11 GPU
    foreach(_pn int4_moe attn_fold raw_buffer)   # LEADS.md Part L L3 / L4 (Q2_0 expert-gather iu4 GEMM), L9 (folded split-KV merge), L11 (buffer loads)
      add_executable(${_pn}_probe EXCLUDE_FROM_ALL tools/pancake/probes/${_pn}.hip.cpp)
      set_source_files_properties(tools/pancake/probes/${_pn}.hip.cpp PROPERTIES LANGUAGE HIP)
      target_include_directories(${_pn}_probe PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
      target_link_libraries(${_pn}_probe PRIVATE strata_hip_runtime)   # needs a gfx11 GPU
    endforeach()
  endif()
endif()

if(STRATA_BUILD_TESTS)
  if(WIN32)
    add_executable(pool_affinity_test src/kernels/cpu/pool_affinity_test.cpp)
    target_link_libraries(pool_affinity_test PRIVATE strata_kernels_cpu)
    add_test(NAME pool_affinity_test COMMAND pool_affinity_test)
  elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(pool_affinity_test src/kernels/cpu/pool_affinity_linux_test.cpp)
    target_link_libraries(pool_affinity_test PRIVATE strata_kernels_cpu)
    add_test(NAME pool_affinity_test COMMAND pool_affinity_test)
  endif()
  # Plan v0.3 P6: one expert applied to several tokens, bitwise vs the single-token kernel (synthetic, CPU only).
  # plan v0.3 P5: the device dequantizers vs the artifact's CPU dequantizers on the real shards (not a ctest: needs
  # the 38 GB model; run it by hand or from tools/gpu_session.py)
  if(STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP)   # #93: it needs the device dequantizers and a GPU runtime
    add_executable(dequant_bf16_test src/kernels/dequant_bf16_test.cpp)
    target_link_libraries(dequant_bf16_test PRIVATE strata_kernels strata_artifact ${_strata_gpu_runtime_target})
  endif()

  add_executable(expert_multi_test src/kernels/cpu/expert_multi_test.cpp)
  target_link_libraries(expert_multi_test PRIVATE strata_kernels_cpu)
  add_test(NAME expert_multi_test COMMAND expert_multi_test)
  set_tests_properties(expert_multi_test PROPERTIES SKIP_RETURN_CODE 77)   # no AVX-512: skipped

  # PR #706: the opt-in AVX-2 Q2_0 bit-plane kernel (STRATA_Q2_BITPLANE=1) against the legacy one, bitwise alone/window
  if(STRATA_BUILD_TESTS AND CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64|x64|X86")
    add_executable(q2_bitplane_parity src/kernels/cpu/q2_bitplane_parity.cpp)
    target_link_libraries(q2_bitplane_parity PRIVATE strata_kernels_cpu)
    add_test(NAME q2_bitplane_parity COMMAND q2_bitplane_parity)
    set_tests_properties(q2_bitplane_parity PROPERTIES ENVIRONMENT "STRATA_Q2_BITPLANE=1")
    # imanu86 c3fc8f34d3: the opt-in fast exact AVX-2 Q2_0 kernel (STRATA_Q2_FAST=1) against the legacy one, bitwise
    add_executable(q2_fast_parity_test tests/core/q2_fast_parity_test.cpp)
    target_link_libraries(q2_fast_parity_test PRIVATE strata_kernels_cpu)
    add_test(NAME q2_fast_parity_test COMMAND q2_fast_parity_test)
    set_tests_properties(q2_fast_parity_test PROPERTIES SKIP_RETURN_CODE 77)   # no AVX2: skipped
    # lead B110: the CPU pool micro pieces (two-chain one-token Q2_0 row, vector-exp SwiGLU) against the originals, tolerance
    add_executable(pool_micro_parity_test tests/core/pool_micro_parity_test.cpp)
    target_link_libraries(pool_micro_parity_test PRIVATE strata_kernels_cpu)
    add_test(NAME pool_micro_parity_test COMMAND pool_micro_parity_test)
    set_tests_properties(pool_micro_parity_test PROPERTIES SKIP_RETURN_CODE 77)
    # STRATA_CPU_IQ_OWN1 (pszeder b2d00855, own code): the one-token IQ2_XXS / IQ2_XS rows bit for bit against the exact rows
    add_executable(iq_own1_parity_test tests/core/iq_own1_parity_test.cpp)
    target_link_libraries(iq_own1_parity_test PRIVATE strata_kernels_cpu)
    add_test(NAME iq_own1_parity_test COMMAND iq_own1_parity_test)
    set_tests_properties(iq_own1_parity_test PROPERTIES SKIP_RETURN_CODE 77)
    # LEADS.md B1/B2: STRATA_CPU_ACT_SPARSE's block mask and the Q2_0 rows with the zero blocks skipped vs the full rows
    add_executable(q2_skip_parity src/kernels/cpu/q2_skip_parity.cpp)
    target_link_libraries(q2_skip_parity PRIVATE strata_kernels_cpu)
    add_test(NAME q2_skip_parity COMMAND q2_skip_parity)
    # LEADS.md SliceMoE: STRATA_SLICE_MISS's 1-bit slice of Q2_0 rows (build, scalar vs reference, AVX2 vs scalar, cache)
    add_executable(q2_hi_parity src/kernels/cpu/q2_hi_parity.cpp)
    target_link_libraries(q2_hi_parity PRIVATE strata_kernels_cpu)
    add_test(NAME q2_hi_parity COMMAND q2_hi_parity)
  endif()
  # MOD_PLAN F12: STRATA_IQ_SIGN_FAST's sign step (iq_signs.hpp) vs llama.cpp's __vcmpne4/__vsub4 form, CUDA semantics
  # and the HIP emulation, every codebook word x every one-bit-per-byte sign word (host only, no GPU)
  add_executable(iq_sign_fast_test tests/core/iq_sign_fast_test.cpp)
  target_include_directories(iq_sign_fast_test PRIVATE include third_party/ggml)
  add_test(NAME iq_sign_fast_test COMMAND iq_sign_fast_test)
  # LEADS.md Part L L1 / L3: host reference of the rotated-INT4 pipeline (rotation, A8 / A4 codes, int4 GEMM), synthetic, header only
  add_executable(int4_rot_test src/kernels/cpu/int4_rot_test.cpp)
  target_include_directories(int4_rot_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  add_test(NAME int4_rot_test COMMAND int4_rot_test)
  # LEADS.md Part L L3 / L4: Q2_0 -> int4 exact, IQ2_XS -> odd int4 levels (error measured), the iu4 tile loop with the expert gather
  # (STRATA_PF_IU4 host side), synthetic, header only
  add_executable(int4_iq2_test src/kernels/cpu/int4_iq2_test.cpp)
  target_include_directories(int4_iq2_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml)
  add_test(NAME int4_iq2_test COMMAND int4_iq2_test)
  # LEADS.md Part L L8 / L9 / L11: the causal block order (bijection + dispatcher model), the fold-the-merge ticket protocol (threads), the
  # buffer-resource descriptor packing; synthetic, header only
  foreach(_t causal_order_test fold_merge_test raw_buffer_test kv_ring_live_test)
    add_executable(${_t} src/kernels/cpu/${_t}.cpp)
    target_include_directories(${_t} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME ${_t} COMMAND ${_t})
  endforeach()
  find_package(Threads REQUIRED)
  target_link_libraries(fold_merge_test PRIVATE Threads::Threads)
  set_tests_properties(fold_merge_test PROPERTIES TIMEOUT 120)

  if(STRATA_NATIVE_EXPERTS)
    # APR port: a Hadamard-folded trellis expert (TQ2_T / TQK6 / TQK7) on the CPU path vs llama.cpp's graph for the
    # same weights (synthetic; needs STRATA_GGML_DIR = a ggml with the trellis types, else it reports and fails)
    add_executable(native_hadamard_test src/kernels/cpu/native_hadamard_test.cpp)
    target_link_libraries(native_hadamard_test PRIVATE strata_kernels_cpu strata_artifact)
    add_test(NAME native_hadamard_test COMMAND native_hadamard_test)
    set_tests_properties(native_hadamard_test PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77)
    # MOD_PLAN 16.5 A27 / F4: the sub-2-bit shadow pack (offline converter) and its read-back through the pack loader
    # and the CPU expert kernels (synthetic, no model)
    add_executable(strata_shadow_pack src/artifact/shadow_pack.cpp)
    target_link_libraries(strata_shadow_pack PRIVATE strata_artifact ggml-base)
    add_executable(shadow_pack_test src/artifact/shadow_pack_test.cpp)
    target_link_libraries(shadow_pack_test PRIVATE strata_kernels_cpu strata_artifact)
    add_test(NAME shadow_pack_test COMMAND shadow_pack_test)
    set_tests_properties(shadow_pack_test PROPERTIES TIMEOUT 300)
    # the CPU trellis kernels (tq_cpu.hpp): AVX2 / AVX-512 vs the scalar kernel bit for bit, vs ggml-cpu's vec_dot
    # and to_float, plain and with the Hadamard rotation; `tq_cpu_parity --bench` is the micro-benchmark
    add_executable(tq_cpu_parity src/kernels/cpu/tq_cpu_parity.cpp)
    target_link_libraries(tq_cpu_parity PRIVATE strata_kernels_cpu)
    add_test(NAME tq_cpu_parity COMMAND tq_cpu_parity)
    add_test(NAME tq_cpu_parity_avx2 COMMAND ${CMAKE_COMMAND} -E env STRATA_FORCE_AVX2=1 $<TARGET_FILE:tq_cpu_parity>)
    set_tests_properties(tq_cpu_parity tq_cpu_parity_avx2 PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77)
    # Gyro-L's pair trellis (types 147-149) and the older trellis rows on synthetic blocks, no ggml and no model: the scalar
    # kernel against a bit-by-bit reference, every ISA bit for bit equal to scalar, the type predicates unchanged
    add_executable(tqp_cpu_test src/kernels/cpu/tqp_cpu_test.cpp)
    target_link_libraries(tqp_cpu_test PRIVATE strata_kernels_cpu)
    add_test(NAME tqp_cpu_test COMMAND tqp_cpu_test)
    add_test(NAME tqp_cpu_test_avx2 COMMAND ${CMAKE_COMMAND} -E env STRATA_FORCE_AVX2=1 $<TARGET_FILE:tqp_cpu_test>)
    set_tests_properties(tqp_cpu_test tqp_cpu_test_avx2 PROPERTIES TIMEOUT 120)
  endif()

  add_executable(expert_parity src/kernels/cpu/expert_parity.cpp)
  target_link_libraries(expert_parity PRIVATE strata_kernels_cpu)
  # The pack is a REQUIRED input, not an optional one: this test compares against a real expert blob, and a
  # missing file would otherwise be reported as a pass by a test that skipped everything.
  strata_add_pack_test(expert_parity pack/full/experts.bin expert_parity --selftest)

  add_executable(pool_test src/kernels/cpu/pool_test.cpp)
  target_link_libraries(pool_test PRIVATE strata_kernels_cpu)
  strata_add_pack_test(pool_test pack/full/experts.bin pool_test --selftest)
  # LEADS.md A29 STRATA_EXPERT_ENTROPY_TIER: the real blobs through the tier's coder and decode pool, then the pool on the decoded copies
  strata_add_pack_test(pool_test_entropy pack/full/experts.bin pool_test --selftest --entropy)
  # where the workers are placed (one per physical core by default) and --pool-cores (real pools, no model)
  add_executable(pool_cores_test src/kernels/cpu/pool_cores_test.cpp)
  target_link_libraries(pool_cores_test PRIVATE strata_kernels_cpu)
  add_test(NAME pool_cores_test COMMAND pool_cores_test)
  # the default CPU expert worker count on mock CPUs (8c/16t, 16c/32t, 64c/128t, 2-socket 128c/256t, ...)
  add_executable(pool_plan_test src/kernels/cpu/pool_plan_test.cpp)
  target_include_directories(pool_plan_test PRIVATE include)
  add_test(NAME pool_plan_test COMMAND pool_plan_test)
  # 0.2.2: when the pool splits per NUMA node by itself (a fake sysfs node folder, mock cores; STRATA_NUMA_POOL=0, one node = unchanged)
  add_executable(numa_pool_test src/kernels/cpu/numa_pool_test.cpp)
  target_include_directories(numa_pool_test PRIVATE include)
  target_compile_features(numa_pool_test PRIVATE cxx_std_17)
  add_test(NAME numa_pool_test COMMAND numa_pool_test)
  # #3204: when the HIP start-up warm-up of hipBLAS may run (pure policy, no GPU)
  add_executable(warm_policy_test src/prefill/warm_policy_test.cpp)
  target_include_directories(warm_policy_test PRIVATE include)
  add_test(NAME warm_policy_test COMMAND warm_policy_test)
  # #4005: which streamed expert copies get a copied event (header-only, CPU)
  add_executable(copy_events_test src/prefill/copy_events_test.cpp)
  target_include_directories(copy_events_test PRIVATE include)
  add_test(NAME copy_events_test COMMAND copy_events_test)
  # issue #29: tiny batches with sleeping workers, as on a big-VRAM card; a hang fails it
  add_executable(pool_stress src/kernels/cpu/pool_stress.cpp)
  target_link_libraries(pool_stress PRIVATE strata_kernels_cpu)
  add_test(NAME pool_stress COMMAND pool_stress 20)

  # #795: nothing an AVX2-only CPU can reach may hold AVX-512 / AVX-VNNI-class instructions.  (1) the linked test binary
  # (every CPU kernel file plus ggml-cpu; on Linux, the kernel library) is disassembled and any function with such instructions must be a kernel of
  # a wide-ISA file, not a weak / COMDAT copy and not a probe or helper that every CPU runs; (2) with -DSTRATA_SDE=<sde>
  # (Intel SDE) the CPU tests run on an emulated AVX2-only Haswell and on an Alder Lake (AVX-VNNI, no AVX-512): SDE stops
  # at the first instruction the chip does not have.
  if(TARGET iq_avx2_parity)
    find_package(Python3 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
      if(MSVC)
        target_link_options(iq_avx2_parity PRIVATE /MAP)
        add_test(NAME isa_guard_check COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/check_isa_guard.py
                 $<TARGET_FILE:iq_avx2_parity> --map $<TARGET_FILE_DIR:iq_avx2_parity>/iq_avx2_parity.map)
      else()
        # the library, not the binary: a Linux source build compiles ggml-cpu for the build machine on purpose
        add_test(NAME isa_guard_check COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/check_isa_guard.py
                 $<TARGET_FILE:strata_kernels_cpu>)
      endif()
      set_tests_properties(isa_guard_check PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
    endif()
  endif()
  set(STRATA_SDE "" CACHE FILEPATH "Intel SDE (sde / sde64): also run the CPU tests on an emulated AVX2-only and an AVX-VNNI-only CPU")
  if(STRATA_SDE AND TARGET iq_avx2_parity)
    foreach(_chip hsw adl)
      foreach(_t iq_avx2_parity q8k_quant_parity router_dot_parity pool_tasks_test q2_bitplane_parity)
        if(TARGET ${_t})
          add_test(NAME sde_${_chip}_${_t} COMMAND ${STRATA_SDE} -${_chip} -- $<TARGET_FILE:${_t}>)
          set_tests_properties(sde_${_chip}_${_t} PROPERTIES TIMEOUT 900)
        endif()
      endforeach()
      if(TARGET q2_bitplane_parity)
        set_tests_properties(sde_${_chip}_q2_bitplane_parity PROPERTIES ENVIRONMENT "STRATA_Q2_BITPLANE=1")
      endif()
    endforeach()
  endif()

  if(UNIX AND NOT APPLE)
    add_executable(direct_file_async_test tests/platform/direct_file_async.cpp src/platform/direct_file.cpp)
    target_include_directories(direct_file_async_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(direct_file_async_test PRIVATE Threads::Threads)
    add_test(NAME direct_file_async_test COMMAND direct_file_async_test)
  endif()
  # --aux-cpus: the CPU-set derivation (pure) and the placement of live threads; header-only, no GPU
  add_executable(aux_cpus_test tests/platform/aux_cpus_test.cpp)
  target_include_directories(aux_cpus_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(aux_cpus_test PRIVATE Threads::Threads)
  add_test(NAME aux_cpus_test COMMAND aux_cpus_test)
endif()

# CUDA release kernels must not spill or keep a per-thread array in local memory: every access there is a round trip
# to device memory in the hottest loops the engine has, and nothing on the build machine says so without -Xptxas -v
# or a GPU.  tools/check_cuda_spills.py reads the resource usage the compiler wrote into the kernel libraries
# (cuobjdump: STACK and LOCAL per entry function and per sm_) and fails on any kernel outside its ALLOWED table, which
# carries the measured allowance of the kernels that hold such an array on purpose.  CUDA only: HIP has no cuobjdump.
if(STRATA_ENABLE_CUDA AND STRATA_BUILD_TESTS AND NOT STRATA_ENABLE_HIP AND NOT STRATA_HIP_GFX906)
  find_package(Python3 QUIET COMPONENTS Interpreter)
  if(Python3_Interpreter_FOUND)
    set(_strata_spill_libs)
    foreach(_t strata_kernels strata_core strata_engine strata_prefill strata_qwen35 strata_mmq strata_mmq_w4a4 strata_kq)
      if(TARGET ${_t})
        list(APPEND _strata_spill_libs $<TARGET_FILE:${_t}>)
      endif()
    endforeach()
    add_test(NAME cuda_spill_guard COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/check_cuda_spills.py
             --cuobjdump ${CUDAToolkit_BIN_DIR}/cuobjdump${CMAKE_EXECUTABLE_SUFFIX} ${_strata_spill_libs})
    set_tests_properties(cuda_spill_guard PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
    if(NOT WIN32)   # its stand-in demanglers are sh scripts
      add_test(NAME check_cuda_spills_unit COMMAND ${Python3_EXECUTABLE} -m unittest tools.test_check_cuda_spills
               WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    endif()
  else()
    message(STATUS "strata: no python3 - the cuda_spill_guard test is NOT registered")
  endif()
endif()

if(STRATA_BUILD_TESTS)
  enable_testing()
  # Model-level checks may be absent from source distributions.
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/CMakeLists.txt")
    add_subdirectory(tests)
  endif()
endif()

# (copied from FastStrata df91582 CMakeLists.txt; pancake-strata port)
# ---- strata-poly: GLM 5.3 Flash (llama.cpp's glm5-next), read from its GGUF ----
#
# A second engine beside `strata`.  It shares the quantized matvec kernels and the GGUF reader, and takes the
# CPU experts' dot products from ggml-cpu.  On HIP it is the same CUDA-shaped code through the hip_compat headers
# (the wave32 RDNA backend; gfx906's wave64 compat layer is not supported here).
if(STRATA_NATIVE_EXPERTS AND (STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP) AND NOT STRATA_HIP_GFX906)
  # The prompt path's quantized products: llama.cpp's MMQ kernels (ggml-cuda, MIT) for the types the model's
  # GGUFs keep their matrices in (the list in src/poly/mmq.cu), from the checkout strata_mmq is compiled from and
  # with the same host symbols.  A library of its own, so that what `strata` multiplies with MMQ stays as it is.
  if(NOT _strata_mmq)   # a HIP build without STRATA_PREFILL_MMQ has not set these up yet
    if(STRATA_GGML_DIR)
      set(_strata_gg ${STRATA_GGML_DIR}/ggml)
    else()
      set(_strata_gg ${strata_llamacpp_SOURCE_DIR}/ggml)
    endif()
    set(_strata_mmq ${_strata_gg}/src/ggml-cuda)
  endif()
  set(_strata_poly_mmq_instances "")
  foreach(_t q4_0 q4_1 q5_0 q5_1 q8_0 q2_k q3_k q4_k q5_k q6_k iq1_s iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_nl
             iq4_xs)
    list(APPEND _strata_poly_mmq_instances ${_strata_mmq}/template-instances/mmq-instance-${_t}.cu)
  endforeach()
  if(STRATA_ENABLE_HIP)
    # CMake does not infer HIP from the .cu suffixes outside src/ (and drops a .cu source it has no language
    # for), and ggml's MMQ sources take its native HIP path (vendors/hip.h) instead of the hip_compat headers,
    # as strata_mmq's does.
    set_source_files_properties(${_strata_mmq}/quantize.cu ${_strata_poly_mmq_instances} PROPERTIES LANGUAGE HIP)
  endif()
  # src/poly/fattn.cu (MOD_PLAN F17): llama.cpp's flash-attention MMA kernel for Qwen3.6's attention (opt-in
  # STRATA_FATTN / STRATA_FDEC); it needs the same ggml-cuda headers and host symbols; on HIP it is stubs
  add_library(strata_poly_mmq STATIC src/poly/mmq.cu src/poly/fattn.cu src/prefill/ggml_cuda_host.cu
              ${_strata_mmq}/quantize.cu ${_strata_poly_mmq_instances})
  target_include_directories(strata_poly_mmq PRIVATE ${_strata_gg}/include ${_strata_gg}/src ${_strata_mmq}
                                                    ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_compile_options(strata_poly_mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)
  if(MSVC)
    target_compile_options(strata_poly_mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
  endif()
  if(STRATA_ENABLE_HIP)
    target_compile_definitions(strata_poly_mmq PRIVATE GGML_USE_HIP=1)
    target_link_libraries(strata_poly_mmq PUBLIC ggml-base hip::host)
  else()
    target_link_libraries(strata_poly_mmq PUBLIC ggml-base ${_strata_gpu_runtime_target})
  endif()

  # the CPU experts' multi-token K-quant rows (--cpu-multi): AVX2, FMA and F16C in this file alone, used behind a
  # CPUID check; ggml-common.h from the ggml the engine links
  if(MSVC)
    set_source_files_properties(src/poly/cpu_kernels_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2"
                                INCLUDE_DIRECTORIES "${_strata_gg}/src")
  else()
    set_source_files_properties(src/poly/cpu_kernels_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c"
                                INCLUDE_DIRECTORIES "${_strata_gg}/src")
  endif()
  add_executable(strata-poly src/poly/main.cpp src/poly/engine.cpp src/poly/glm5next.cpp src/poly/qwen35.cpp
                            src/poly/gemma4.cpp src/poly/deepseek4.cpp src/poly/cpu_experts.cpp
                            src/poly/cpu_kernels_avx2.cpp src/poly/kernels.cu
                            src/poly/kernels_dsv4.cu src/core/conversation_memory.cpp
                            src/poly/conversation_disk.cpp src/core/conversation_file.cpp)
  target_include_directories(strata-poly PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories})
  # the driver's virtual memory calls: the attention caches grow with the conversation; on HIP they are HIP's
  # memory management calls, which the HIP runtime itself provides (hip_compat/cuda.h)
  if(STRATA_ENABLE_HIP)
    set(_strata_poly_driver "")
  else()
    set(_strata_poly_driver CUDA::cuda_driver)
  endif()
  target_link_libraries(strata-poly PRIVATE strata_poly_mmq strata_kernels strata_spec ggml-cpu ggml-base
                                           ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target}
                                           ${_strata_poly_driver}
                                           Threads::Threads)
  # needs the model file, so it is run by hand: poly_expert_parity MODEL.gguf
  add_executable(poly_expert_parity src/poly/expert_parity.cpp src/poly/cpu_experts.cpp src/poly/cpu_kernels_avx2.cpp
                                    src/poly/kernels.cu)
  target_include_directories(poly_expert_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                       ${_strata_gpu_include_directories})
  target_link_libraries(poly_expert_parity PRIVATE strata_poly_mmq strata_kernels ggml-cpu ggml-base
                                                  ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target}
                                                  Threads::Threads)
  # the CPU's experts' GB/s against a plain read of the RAM, no card; needs the model file, so it is run by hand:
  # poly_cpu_experts_bench MODEL.gguf [--threads N] [--profile FILE]
  add_executable(poly_cpu_experts_bench src/poly/cpu_experts_bench.cpp src/poly/cpu_experts.cpp
                                        src/poly/cpu_kernels_avx2.cpp)
  target_include_directories(poly_cpu_experts_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gg}/include)
  target_link_libraries(poly_cpu_experts_bench PRIVATE ggml-cpu ggml-base Threads::Threads)
  if(MSVC)
    set_source_files_properties(src/poly/cpu_experts_bench.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  else()
    set_source_files_properties(src/poly/cpu_experts_bench.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
  endif()
  # a read with the draft block repeats bit for bit; needs the model file, so it is run by hand:
  # poly_draft_race_test MODEL.gguf [RUNS] [LAYER_SPLIT]
  add_executable(poly_draft_race_test src/poly/draft_race_test.cpp src/poly/engine.cpp src/poly/glm5next.cpp
                                      src/poly/qwen35.cpp src/poly/gemma4.cpp src/poly/deepseek4.cpp
                                      src/poly/cpu_experts.cpp src/poly/cpu_kernels_avx2.cpp src/poly/kernels.cu
                                      src/poly/kernels_dsv4.cu
                                      src/core/conversation_memory.cpp)
  target_include_directories(poly_draft_race_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                         ${_strata_gpu_include_directories})
  target_link_libraries(poly_draft_race_test PRIVATE strata_poly_mmq strata_kernels strata_spec ggml-cpu ggml-base
                                                    ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target}
                                                    ${_strata_poly_driver} Threads::Threads)
  # Options::stage_ahead 1024 against 128: the same logits bit for bit on prompts of 500 / 1000 / 1800 tokens; needs the
  # model file (env STRATA_POLY_TEST_MODEL or the argument) and a card, SKIP (3) without
  add_executable(poly_stage_ahead_parity_test src/poly/stage_ahead_parity_test.cpp src/poly/engine.cpp
                                              src/poly/glm5next.cpp src/poly/qwen35.cpp src/poly/gemma4.cpp
                                              src/poly/deepseek4.cpp src/poly/cpu_experts.cpp
                                              src/poly/cpu_kernels_avx2.cpp src/poly/kernels.cu
                                              src/poly/kernels_dsv4.cu src/core/conversation_memory.cpp)
  target_include_directories(poly_stage_ahead_parity_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                 ${_strata_gpu_include_directories})
  target_link_libraries(poly_stage_ahead_parity_test PRIVATE strata_poly_mmq strata_kernels strata_spec ggml-cpu
                                                            ggml-base ${_strata_gpu_blas_target}
                                                            ${_strata_gpu_runtime_target} ${_strata_poly_driver}
                                                            Threads::Threads)
  add_test(NAME poly_stage_ahead_parity_test COMMAND poly_stage_ahead_parity_test)
  set_tests_properties(poly_stage_ahead_parity_test PROPERTIES SKIP_RETURN_CODE 3 TIMEOUT 1500)
  # a prompt batch's routing on the card against the hosts' routing; needs a card, so it is run by hand
  add_executable(poly_route_test src/poly/route_test.cu src/poly/kernels.cu)
  target_include_directories(poly_route_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                    ${_strata_gpu_include_directories})
  target_link_libraries(poly_route_test PRIVATE ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
  # pancake-strata: gdn_step's 2 and 4 columns a warp against one, bit for bit, and their times; needs a card
  add_executable(poly_gdn_cols_test src/poly/gdn_cols_test.cu src/poly/kernels.cu)
  target_include_directories(poly_gdn_cols_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                       ${_strata_gpu_include_directories})
  target_link_libraries(poly_gdn_cols_test PRIVATE ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
  # pancake-strata: gemm_f32's tiled small kernel against the plain one, bit for bit, and their times; needs a card
  add_executable(poly_gemm_small_test src/poly/gemm_small_test.cu src/poly/kernels.cu)
  target_include_directories(poly_gemm_small_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                         ${_strata_gpu_include_directories})
  target_link_libraries(poly_gemm_small_test PRIVATE ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
  # attend() with --attn-split against the other kernels and the host; needs a card, so it is run by hand
  add_executable(poly_attend_split_test src/poly/attend_split_test.cu src/poly/kernels.cu)
  target_include_directories(poly_attend_split_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                           ${_strata_gpu_include_directories})
  target_link_libraries(poly_attend_split_test PRIVATE ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
  # MOD_PLAN F17: fattn_q8() / fattn_f16() (llama.cpp's flash-attention kernel) against attend_batch_q8() /
  # attend_batch(), and with `dec` fdec_q8() / fdec_f16() against attend_q8() / attend() with and without
  # --attn-split; CUDA only (the kernels are stubs on HIP); needs a card, run by hand
  if(NOT STRATA_ENABLE_HIP)
    add_executable(poly_fattn_test src/poly/fattn_test.cu src/poly/kernels.cu)
    target_include_directories(poly_fattn_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                      ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
                                                      ${_strata_gpu_include_directories})
    target_link_libraries(poly_fattn_test PRIVATE strata_poly_mmq ${_strata_gpu_blas_target}
                                                  ${_strata_gpu_runtime_target})
  endif()
  # the --kv-q4 caches: store_q4() against ggml's Q4_0, attend_q4() and attend_batch_q4() against the host; needs a
  # card, so it is run by hand
  add_executable(poly_kv_q4_test src/poly/kv_q4_test.cu src/poly/kernels.cu)
  target_include_directories(poly_kv_q4_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                    ${_strata_gpu_include_directories})
  target_link_libraries(poly_kv_q4_test PRIVATE ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
  # native_mmvq_list() (--graph-experts) against native_mmvq_slots(): the same bits, and the time of each; needs a
  # card, so it is run by hand
  add_executable(poly_expert_list_test src/poly/expert_list_test.cu)
  target_include_directories(poly_expert_list_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                          ${_strata_gpu_include_directories})
  target_link_libraries(poly_expert_list_test PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  # DeepSeek V4's kernels against the same arithmetic on the host; needs a card, so it is run by hand
  add_executable(poly_dsv4_test src/poly/dsv4_test.cu src/poly/kernels_dsv4.cu)
  target_include_directories(poly_dsv4_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                   ${_strata_gpu_include_directories})
  target_link_libraries(poly_dsv4_test PRIVATE ${_strata_gpu_runtime_target})
  # the pool of the CPU experts, without a model
  add_executable(poly_workers_test src/poly/workers_test.cpp src/poly/cpu_experts.cpp src/poly/cpu_kernels_avx2.cpp)
  target_include_directories(poly_workers_test PRIVATE ${_strata_gg}/include)
  target_link_libraries(poly_workers_test PRIVATE ggml-cpu ggml-base Threads::Threads)
  add_test(NAME poly_workers_test COMMAND poly_workers_test)
  # --cpu-multi's rows and cpu_experts() with them against ggml-cpu's bits on random blocks, without a model
  add_executable(poly_cpu_kernels_test src/poly/cpu_kernels_test.cpp src/poly/cpu_experts.cpp
                                       src/poly/cpu_kernels_avx2.cpp)
  target_include_directories(poly_cpu_kernels_test PRIVATE ${_strata_gg}/include)
  target_link_libraries(poly_cpu_kernels_test PRIVATE ggml-cpu ggml-base Threads::Threads)
  add_test(NAME poly_cpu_kernels_test COMMAND poly_cpu_kernels_test)
  # MXFP4 experts converted to Q5_0 at load, against ggml-cpu's arithmetic on random blocks, without a model
  add_executable(poly_mxfp4_test src/poly/mxfp4_test.cpp src/poly/cpu_experts.cpp src/poly/cpu_kernels_avx2.cpp)
  target_include_directories(poly_mxfp4_test PRIVATE ${_strata_gg}/include)
  target_link_libraries(poly_mxfp4_test PRIVATE ggml-cpu ggml-base Threads::Threads)
  add_test(NAME poly_mxfp4_test COMMAND poly_mxfp4_test)
endif()

# ---- HIP gfx906: every CUDA source of the tree (and the ggml-cuda MMQ sources) is compiled as HIP ----
if(STRATA_HIP_GFX906)
  file(GLOB_RECURSE _strata_cu CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cu ${CMAKE_CURRENT_SOURCE_DIR}/bench/micro/*.cu
       ${CMAKE_CURRENT_SOURCE_DIR}/tools/vision/*.cu)
  if(_strata_mmq)
    file(GLOB _strata_mmq_cu ${_strata_mmq}/*.cu ${_strata_mmq}/template-instances/*.cu)
    list(APPEND _strata_cu ${_strata_mmq_cu})
    target_compile_definitions(strata_mmq PRIVATE GGML_USE_HIP)
    # #3172: strata_mmq_w4a4 is built from llama.cpp's headers too; without GGML_USE_HIP its common.cuh took the CUDA vendor header
    # (cuda.h, cuda_bf16.h: not found). Here it only reports that W4A4 (RTX 50's FP4 MMA) is not available.
    if(TARGET strata_mmq_w4a4)
      target_compile_definitions(strata_mmq_w4a4 PRIVATE GGML_USE_HIP)
    endif()
    # #3271: three more link errors of a 0.1.44+ gfx906 build, all sources that strata_mmq lists but the glob above never saw:
    # the trellis overlay's quantize.cu and instances (they are generated into the build tree, so the glob missed them: CMake drops a
    # .cu source whose language is not enabled) and moe_f16_kq.cu, which moe_fused_iq.cu calls (a stub here: no gfx11 device code, so
    # f16kq::covers() answers false and the int8 kernels run, as on every other card)
    if(_strata_mmq_tq_overlay)
      set(_strata_tq_hip ${_strata_tq_overlay_dir}/quantize.cu)
      foreach(_t tq2_t tqk6 tqk7 tqp5 tqp6 tqp7)
        list(APPEND _strata_tq_hip ${_strata_tq_overlay_dir}/template-instances/mmq-instance-${_t}.cu)
      endforeach()
      list(APPEND _strata_cu ${_strata_tq_hip})
    endif()
    target_sources(strata_mmq PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/prefill/moe_f16_kq.cu)
  endif()
  set_source_files_properties(${_strata_cu} PROPERTIES LANGUAGE HIP)
endif()

if(STRATA_HIP_GFX906)
  add_executable(gfx906_qsa_query_swizzle_probe bench/gfx906_qsa_query_swizzle_probe.cpp)
  target_link_libraries(gfx906_qsa_query_swizzle_probe PRIVATE strata_kernels ${_strata_gpu_runtime_target})
endif()

# ---- DeepSeek-V4.1 on a box with no GPU toolkit ------------------------------------------------
# The whole DSV41 block above lives inside if(STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP), so with neither backend on
# -DSTRATA_BUILD_DSV41=ON was silently unused and the host-side benchmark could not be built at all (found on p1004,
# 2026-10-23: the CPU lane is exactly what a box without a usable GPU needs to measure).  This branch builds the one target
# that has no device code, so the CPU-lane A/B runs anywhere.
if(STRATA_BUILD_DSV41 AND NOT STRATA_ENABLE_CUDA AND NOT STRATA_ENABLE_HIP AND NOT STRATA_HIP_GFX906)
  message(STATUS "STRATA_BUILD_DSV41: no GPU backend, building the host-side benchmark only (ds4_gg_bench)")
  if(STRATA_NATIVE_EXPERTS)
    add_executable(ds4_gg_bench tests/dsv41/gg_dot_bench.cpp src/dsv41/ds4_gg_cpu.cpp)
    target_include_directories(ds4_gg_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src/dsv41
                               ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml)
    target_link_libraries(ds4_gg_bench PRIVATE strata_kernels_cpu Threads::Threads)
    target_compile_definitions(ds4_gg_bench PRIVATE STRATA_DSV41_TQ_CPU=1)
  endif()
endif()

# ---- strata-split: the opt-in engine that splits every layer across 2-4 NVIDIA cards (src/split, from sFNX, MIT, John Fink) ----
# OFF by default, Linux + CUDA only, no other target depends on it; see src/split/CMakeLists.txt and docs/SPLIT_ENGINE.md.
option(STRATA_BUILD_SPLIT "Build strata-split: sFNX's split-every-layer engine, host-memory exchange (Linux, CUDA or HIP gfx1201, 2-4 cards)" OFF)
if(STRATA_BUILD_SPLIT)
  add_subdirectory(src/split)
endif()

# ---- MOD_PLAN item 93: test labels and the `strata_tests` target ----
# Every registered test gets exactly one label:
#   cpu    needs no GPU and no model files.  Run with the GPUs hidden (ROCR_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES /
#          CUDA_VISIBLE_DEVICES = -1), so a `cpu` test that starts touching a GPU fails instead of using one.
#   model  needs model files or a model artifact (skips or is unregistered without them).
#   gpu    everything else: needs a GPU.  The default, so a new test lands here until someone lists it as cpu.
#   ctest -L cpu --output-on-failure        (tools/pancake/build_matrix.sh --tests hip-tests runs this)
#   ctest -L gpu --output-on-failure        (on a quiet card, by hand)
# `strata_tests` builds every executable a registered test runs (and nothing else): cmake --build B --target strata_tests
if(STRATA_BUILD_TESTS OR STRATA_BUILD_CONVERSATION_TESTS)
  # The cpu list was measured on a HIP gfx1100 build (2026-11-09): each passed or skipped for a CPU reason (ISA,
  # Windows only, ulimit -l, ggml without trellis types) with every GPU hidden.  Tests that "pass" by printing that
  # there is no GPU (vmm_test, pin_budget_test) stay gpu, so they get real coverage in the GPU run.
  set(_strata_tests_cpu
    batch_telemetry_test logit_bias_test gguf_reader_test gguf_split_test model_family_test batch_read_test
    gguf_geometry_test tuning_header_arch_family_test hipblaslt_policy_test split_rules_test gpu_report_test stage_reserve_test vram_calib_test
    split_walk_test prefill_plan_test share_rules_test qsa_two_pass_test qsa_two_pass_status_test
    routed_stream_test timer_marks_test mmq_ids_margin_test adaptive_range_test promo_chunk_test expert_seed_test mtp_kv_policy_test prompt_tail_test route_prior_scope_test route_prior_auto_test defer_rank_test defer_auto_test think_probe_test run_manifest_test
    host_limits_test io_priority_test exchange_storage_test memory_guard_test mem_pressure_test conversation_disk_tier_test conversation_disk_env_test file_expert_source_test
    switch_report_test
    expert_profile_save_test expert_profile_version_test expert_layout_test grammar_test grammar_schema_test
    grammar_guard_test iq_parity_fixtures platform_memory_test pinned_shared_test ple_reader_selftest
    ple_reader_stress ple_residency_test auto_cache_test qwen35_sampling_test q36_prompt_swaps_test swiglu_skim_test arch_defaults_test
    pcie_share_rule_test calibrate_ratio_test amd_community_test amd_community_test_dot_off gfx12_extra_test nv_defaults_test kva_test
    adapt_async_default_test epoch_bandit_test park_replay_sim_test uma_cache_test suffix_drafter_test suffix_index_test controller_test draft_policy_test window_rule_test window_policy_test disco_test row_miss_test
    recycle_drafts_test
    knob_trial_test
    ckpt_async_plan_test
    ckpt_stride_test
    swap_budget_paired_test swap_grace_test kept_count_test mtp_slots_test
    ple_warm_test
    ple_admit_test
    free_settle_test
    copy_lane_test
    session_keep_root_test
    diag_rules_test
    lookahead_weights_test
    prefetch_prev_test
    copy_batch_test
    pcopy_rest_test
    swap_budget_residency_test
    decode_order_test
    mtp_head_host_test
    qsa_skip_short_test
    route_range_test
    lookahead_skip_test
    lookahead_ctrl_test
    persist_tape_test persist_launch_test qsa_split_test gdn_snap_test gdn_wmma_ck_test act_f16_test
    draft_vocab_test spec_start_test message_boundary_test fork_bugfix_rules_test moe_tile_rule_test split_ring_test conv_cache_test adapt_decay_test tier_policy_score_test tier_stat_policy_test tier_victim_test tier_spec_copy_test tier_protect_test head_shortlist_test head_gather_test tier_miss_budget_test expert_entropy_test
    window_limits_test serve_stop_bound_test stream_watch_test gpu_pause_time_test lookup_default_test window_evict_test draft_kv_plan_test
    coupled_draft_test penalty_window_test slot_history_test spec_prob_test spec_block_test gdn_state_f16_test gdn_snap_blob_test spec_block_dev_test gated_proposal_test
    spec_admission_default spec_admission_pick spec_admission_top spec_admission_exact_top_only draft_cap_test window_canary_test expert_tiers_test ngram_mod_test verify_ecap_test miss_budget_test fragile_recheck_test kv_ring_test
    subfit_trace_test subfit_samples_test subfit_learn_test subfit_ladder_test subfit_apply_host_test subfit_fit_math_test
    bf16_bits_test batch_rows_test batch_groups_test dequant_q5_1_test native_arithmetic_parity
    native_arithmetic_parity_avx native_arithmetic_parity_kq256 native_arithmetic_parity_mt1
    native_arithmetic_parity_no512 native_arithmetic_parity_ggml native_arithmetic_parity_nvfp4_avx2
    native_arithmetic_parity_nvfp4_ggml pool_tasks_test pool_tasks_test_row_split pool_tasks_test_fuse_row_split pool_tasks_test_defer_actq router_dot_parity router_dot_parity_avx
    iq512_gather_parity_scalar iq512_gather_parity_gather iq_avx2_parity iq_avx2_parity_iq3s_mt1 iq_r4_parity iq_avx1_parity
    q8k_quant_parity q8k_quant_parity_avx ggml_tq_overlay nvfp4_cpu_parity pool_affinity_test expert_multi_test
    q2_bitplane_parity q2_fast_parity_test pool_micro_parity_test iq_own1_parity_test q2_skip_parity q2_hi_parity iq_sign_fast_test int4_rot_test int4_iq2_test causal_order_test fold_merge_test raw_buffer_test kv_ring_live_test native_hadamard_test shadow_pack_test tq_cpu_parity tq_cpu_parity_avx2
    tqp_cpu_test tqp_cpu_test_avx2
    expert_parity pool_test pool_test_entropy pool_cores_test pool_plan_test numa_pool_test warm_policy_test copy_events_test
    pool_stress isa_guard_check direct_file_async_test aux_cpus_test poly_workers_test poly_cpu_kernels_test
    poly_mxfp4_test
    gpu_rewrite_parity_test
    bfla_cpu_test
    lqer_test
    # CUDA / conversation-only builds: these hide the GPU themselves (CUDA_VISIBLE_DEVICES=-1) or are CPU-only by design
    conversation_cache_test conversation_split_failure_test conversation_cache_publication_test conversation_memory_test conversation_file_test
    session_save_reclaim_test conversation_validation_test conversation_transfer_test split_lend_complement_test
  )
  # model files: ple_parity reads the Flash-Next Q2_0 GGUF + pack/full + bench/micro fixtures (a hard error when absent,
  # by design); expert_arena_load is registered only where pack/full/experts.bin exists
  set(_strata_tests_model
    ple_parity expert_arena_load
  )
  get_property(_strata_all_tests DIRECTORY PROPERTY TESTS)
  set(_strata_n_cpu 0)
  set(_strata_n_gpu 0)
  set(_strata_n_model 0)
  foreach(_t IN LISTS _strata_all_tests)
    if(_t IN_LIST _strata_tests_model)
      set_property(TEST ${_t} APPEND PROPERTY LABELS model)
      math(EXPR _strata_n_model "${_strata_n_model} + 1")
    elseif(_t IN_LIST _strata_tests_cpu)
      set_property(TEST ${_t} APPEND PROPERTY LABELS cpu)
      set_property(TEST ${_t} APPEND PROPERTY ENVIRONMENT
                   "ROCR_VISIBLE_DEVICES=-1;HIP_VISIBLE_DEVICES=-1;CUDA_VISIBLE_DEVICES=-1")
      math(EXPR _strata_n_cpu "${_strata_n_cpu} + 1")
    else()
      set_property(TEST ${_t} APPEND PROPERTY LABELS gpu)
      math(EXPR _strata_n_gpu "${_strata_n_gpu} + 1")
    endif()
  endforeach()
  # HIP: the hipBLAS / rocBLAS / hipBLASLt libraries sit in the ROCm lib dir, which the binaries carry no RUNPATH to
  # (run-pancake.sh sets LD_LIBRARY_PATH for `strata`); without this 25 hip_* tests could not even be loaded
  if(STRATA_ENABLE_HIP AND NOT WIN32 AND TARGET roc::hipblas AND _strata_all_tests)
    set_property(TEST ${_strata_all_tests} APPEND PROPERTY ENVIRONMENT_MODIFICATION
                 "LD_LIBRARY_PATH=path_list_prepend:$<TARGET_FILE_DIR:roc::hipblas>")
  endif()
  # the iq_parity fixture generator wants gguf-py: take the fetched llama.cpp's when third_party/ has none
  if(TEST iq_parity_fixtures AND DEFINED strata_llamacpp_SOURCE_DIR
     AND NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/gguf-py"
     AND EXISTS "${strata_llamacpp_SOURCE_DIR}/gguf-py")
    set_property(TEST iq_parity_fixtures APPEND PROPERTY ENVIRONMENT_MODIFICATION
                 "PYTHONPATH=path_list_prepend:${strata_llamacpp_SOURCE_DIR}/gguf-py")
  endif()
  get_property(_strata_test_exes GLOBAL PROPERTY STRATA_TEST_EXES)
  list(REMOVE_DUPLICATES _strata_test_exes)
  set(_strata_test_targets "")
  foreach(_e IN LISTS _strata_test_exes)
    if(TARGET ${_e})
      list(APPEND _strata_test_targets ${_e})
    endif()
  endforeach()
  add_custom_target(strata_tests)
  if(_strata_test_targets)
    add_dependencies(strata_tests ${_strata_test_targets})
  endif()
  list(LENGTH _strata_test_targets _strata_n_exes)
  message(STATUS "strata tests: ${_strata_n_cpu} cpu, ${_strata_n_gpu} gpu, ${_strata_n_model} model "
                 "(ctest -L <label>); ${_strata_n_exes} executables in target strata_tests")
endif()
