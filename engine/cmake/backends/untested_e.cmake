# cmake/backends/untested_e.cmake - host tests of the untested pancake rules recovered from the deleted old-line branches (group E,
# bench/results/2026-12-02-untested-consolidation/fragments/e.md). Every rule is a default-off header; these tests are header-only CPU
# tests (no GPU; conversation_file.cpp is compiled into session_keep_root_test). The engine wiring of each rule is listed in the fragment.
if(STRATA_BUILD_TESTS)
  # (target, sources, comment) - one executable per test, include path engine/include
  function(strata_untested_e_test name)
    add_executable(${name} ${ARGN})
    target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME ${name} COMMAND ${name})
  endfunction()
  # T-602 guard rule, T-613 / T-630 diagnostic lines (STRATA_ENV_DUMP, STRATA_LAUNCH_CHECK_VERBOSE, STRATA_ADAPT_IDLE_COPY_TRACE)
  strata_untested_e_test(diag_rules_test src/core/diag_rules_test.cpp)
  # fragile_recheck_test (HotRod stand-in host headers) dropped: gate 210 / T-961 CLOSED
  # STRATA_ATTN_MERGE_FOLD: the five-rule protocol on the host
  # STRATA_GDN_SNAP_IN_CHUNK: chunk plan, layout, host reference of the recurrence
  # STRATA_STOP_LAYERS
  strata_untested_e_test(stop_rule_test tests/prefill/stop_rule_test.cpp)
  # STRATA_CKPT_ASYNC, STRATA_CKPT_STRIDE
  strata_untested_e_test(ckpt_async_plan_test src/program/ckpt_async_plan_test.cpp)
  # fork bug-fix rules (STRATA_CACHE_ROOT_PAST, CAPTURE_BEAT, CONV_DISK_ONLY / _WANTS, DISK_NO_DRAFT, WINDOW_EVICT_LONG)
  # STRATA_FREE_SETTLE_MS, STRATA_PLE_WARM
  # STRATA_WINDOW_CANARY (debug, default off): pattern guard on the unused rows of the window output staging (verify.cpp hook not ported)
  strata_untested_e_test(window_canary_test src/core/window_canary_test.cpp)
  # STRATA_Q36_EXPERTS_USED (resolve_experts_used; the q36 engine reads it once in load)
  strata_untested_e_test(experts_used_test tests/core/experts_used_test.cpp)
  # STRATA_SESSION_KEEP_ROOT: a session file also keeps the root checkpoint (run with the switch unset and set)
endif()
