# cmake/backends/untested_e3.cmake - group E3 (bench/results/2026-12-02-untested-consolidation/fragments/e3.md): untested old-line code
# hand-ported onto the v0.2.23 layout, default off.  Host (CPU) tests only; the GPU wiring of each item is listed in the fragment.
# DISCO (STRATA_DISCO, STRATA_SPEC_CUM): the rule is part of the speculation library, so generate.cpp can use it.
target_sources(strata_spec PRIVATE src/spec/disco.cpp)
if(STRATA_BUILD_TESTS)
  function(strata_untested_e3_test name)
    add_executable(${name} ${ARGN})
    target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME ${name} COMMAND ${name})
  endfunction()
  # DISCO learned MTP chain stop, STRATA_SPEC_CUM, exactness on a mock target
  strata_untested_e3_test(disco_test src/spec/disco_test.cpp)
  target_link_libraries(disco_test PRIVATE strata_spec)
  # A22 per-row CPU misses (core/row_miss.hpp) and the A53 IOMMU start-up note (platform/iommu_note.hpp)
  strata_untested_e3_test(row_miss_test src/core/row_miss_test.cpp)
  # MOD_PLAN 39 / 16b: the old line's automatic conversation disk tier (host side only; v0.2.23's own tier is conversation_spill.hpp)
  find_package(Threads REQUIRED)
  add_executable(conversation_disk_tier_test tests/core/conversation_disk_tier_test.cpp src/core/conversation_disk_tier.cpp
                 src/core/conversation_file.cpp)
  target_include_directories(conversation_disk_tier_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(conversation_disk_tier_test PRIVATE Threads::Threads)
  add_test(NAME conversation_disk_tier_test COMMAND conversation_disk_tier_test)
  set_tests_properties(conversation_disk_tier_test PROPERTIES TIMEOUT 60)
  # (the key audit conversation_disk_env_test is NOT ported: the table engine/src/core/conversation_disk_env.def is the old line's and does not
  #  classify the names v0.2.23 added; classify them before this tier is wired into the serve loop - see fragments/e3.md)
  # "strata switch: NAME acted / will not act" lines (core/switch_report.hpp; tools/pancake/switch_report.py reads them)
  find_package(Threads REQUIRED)
  strata_untested_e3_test(switch_report_test tests/core/switch_report_test.cpp)
  target_link_libraries(switch_report_test PRIVATE Threads::Threads)
  # B3: exactness classes + the one "strata combination: bit-exact against the stock build = yes|NO" line (core/switch_class.hpp), and the check that its table equals the register
  strata_untested_e3_test(switch_class_test tests/core/switch_class_test.cpp)
  target_compile_definitions(switch_class_test PRIVATE STRATA_REGISTER_PATH="${CMAKE_CURRENT_SOURCE_DIR}/../terminal/data/settings-register.json")
  # F14 (STRATA_EXP_MODE=9 / 10, STRATA_EXP9_DOWN): host proof that the Q2_0 down row on 4 lanes keeps its bits, plus a guard that the arithmetic it
  # transcribes is still in iq_kernels.cu
  strata_untested_e3_test(gpu_rewrite_parity_test tests/core/gpu_rewrite_parity_test.cpp)
  target_compile_definitions(gpu_rewrite_parity_test PRIVATE STRATA_SRC_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  # STRATA_DOMAIN_PROFILES / STRATA_SEED_SCALE / STRATA_SEED_HOLD (the conversation work-set half was tested non-positive: left out)
  strata_untested_e3_test(expert_seed_test tests/program/expert_seed_test.cpp)
endif()
# F21 STRATA_WAIT_COPY256 (verify_kernels.cu, opt-in): the plan copy after a host flag, with the default kernels and with the 16-byte kernel
if(STRATA_ENABLE_HIP AND STRATA_BUILD_TESTS AND TARGET strata_kernels AND TARGET strata_hip_runtime)
  add_executable(hip_wait_copy tests/hip/wait_copy.cpp)
  target_link_libraries(hip_wait_copy PRIVATE strata_kernels strata_hip_runtime)
  add_test(NAME hip_wait_copy COMMAND hip_wait_copy)
  add_test(NAME hip_wait_copy_256 COMMAND hip_wait_copy)
  set_tests_properties(hip_wait_copy_256 PROPERTIES ENVIRONMENT "STRATA_WAIT_COPY256=1")
endif()
