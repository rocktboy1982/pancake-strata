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
  # STRATA_FRAGILE_RECHECK / _BRAKE / _K0, STRATA_ROUTE_BUDGET_AUTO, STRATA_STANDIN_LEARN / _APPLY
  strata_untested_e_test(fragile_recheck_test src/core/fragile_recheck_test.cpp)
  # STRATA_ATTN_MERGE_FOLD: the five-rule protocol on the host
  strata_untested_e_test(fold_merge_test src/kernels/cpu/fold_merge_test.cpp)
  # STRATA_GDN_SNAP_IN_CHUNK: chunk plan, layout, host reference of the recurrence
  strata_untested_e_test(gdn_snap_test src/prefill/gdn_snap_test.cpp)
  # STRATA_STOP_LAYERS
  strata_untested_e_test(stop_rule_test tests/prefill/stop_rule_test.cpp)
  # STRATA_CKPT_ASYNC, STRATA_CKPT_STRIDE
  strata_untested_e_test(ckpt_async_plan_test src/program/ckpt_async_plan_test.cpp)
  strata_untested_e_test(ckpt_stride_test src/program/ckpt_stride_test.cpp)
  # fork bug-fix rules (STRATA_CACHE_ROOT_PAST, CAPTURE_BEAT, CONV_DISK_ONLY / _WANTS, DISK_NO_DRAFT, WINDOW_EVICT_LONG)
  strata_untested_e_test(fork_bugfix_rules_test src/program/fork_bugfix_rules_test.cpp)
  # STRATA_FREE_SETTLE_MS, STRATA_PLE_WARM
  strata_untested_e_test(free_settle_test src/program/free_settle_test.cpp)
  strata_untested_e_test(ple_warm_test src/program/ple_warm_test.cpp)
  # STRATA_WINDOW_CANARY (debug, default off): pattern guard on the unused rows of the window output staging (verify.cpp hook not ported)
  strata_untested_e_test(window_canary_test src/core/window_canary_test.cpp)
  # STRATA_Q36_EXPERTS_USED (resolve_experts_used; the q36 engine reads it once in load)
  strata_untested_e_test(experts_used_test tests/core/experts_used_test.cpp)
  # STRATA_SESSION_KEEP_ROOT: a session file also keeps the root checkpoint (run with the switch unset and set)
  strata_untested_e_test(session_keep_root_test src/core/session_keep_root_test.cpp src/core/conversation_file.cpp)
  add_test(NAME session_keep_root_test_on COMMAND session_keep_root_test)
  set_tests_properties(session_keep_root_test_on PROPERTIES ENVIRONMENT "STRATA_SESSION_KEEP_ROOT=1")
endif()
