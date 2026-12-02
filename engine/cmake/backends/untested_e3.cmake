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
  # STRATA_DOMAIN_PROFILES / STRATA_SEED_SCALE / STRATA_SEED_HOLD (the conversation work-set half was tested non-positive: left out)
  strata_untested_e3_test(expert_seed_test tests/program/expert_seed_test.cpp)
endif()
