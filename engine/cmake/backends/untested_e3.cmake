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
  # STRATA_DOMAIN_PROFILES / STRATA_SEED_SCALE / STRATA_SEED_HOLD (the conversation work-set half was tested non-positive: left out)
  strata_untested_e3_test(expert_seed_test tests/program/expert_seed_test.cpp)
endif()
