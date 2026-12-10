# Build options for extra HIP compiler flags (LEADS.md Part S S4 and Part T T8).  Both are default-off: with the defaults
# no flag is added and the compile commands are byte-identical to before.
#   STRATA_HIP_VOPD = default | off | on
#       default: no flag (the compiler's own choice; ROCm 10.2 clang 24 pairs VOPD instructions on gfx1100 by itself)
#       off:     -mllvm -amdgpu-enable-vopd=false   (no VOPD dual-issue pairing on gfx11)
#       on:      -mllvm -amdgpu-enable-vopd=true    (measured the same code as default on gfx1100 with clang 24)
#   STRATA_HIP_EXTRA_FLAGS = "" (default) or a string of amdclang flags, passed as given (one "SHELL:" group).
#       The A/B arms (names checked against ROCm 10.2's clang 24 on 2026-12-10, see docs/AMD_HIP.md):
#         "-mllvm -amdgpu-sched-strategy=max-ilp"            changes the schedule (accepted)
#         "-mllvm -amdgpu-sched-strategy=max-memory-clause"  changes the schedule (accepted)
#         "-mcumode"                                         CU mode instead of WGP mode (accepted; kernel descriptor bit)
#       Caution: an unknown VALUE of -amdgpu-sched-strategy is silently ignored by clang 24 (no diagnostic), only an unknown option NAME is an
#       error; check a flag by its effect (hipflags-probe.v1.sh compares the assembly with the default), never by "it compiled".
#       Not for HIP: --offload-compress (unused argument warning, no effect), -foffload-lto (needs -fgpu-rdc).
#   STRATA_HIP_EXTRA_FLAGS_SCOPE = all (default: every HIP-language source) | mmq (the strata_mmq target only; needs -DSTRATA_MMQ=ON)
# strata_hip_flag_items(<vopd> <extra> <out>) sets <out> to a list of "SHELL:..." items (one per flag group) and fails
# on a bad value.  Usable in cmake -P (cmake/strata_hip_flags_test.cmake).
function(strata_hip_flag_items vopd extra out)
  string(TOLOWER "${vopd}" _v)
  set(_items "")
  if(_v STREQUAL "" OR _v STREQUAL "default")
    # nothing
  elseif(_v STREQUAL "off")
    list(APPEND _items "SHELL:-mllvm -amdgpu-enable-vopd=false")
  elseif(_v STREQUAL "on")
    list(APPEND _items "SHELL:-mllvm -amdgpu-enable-vopd=true")
  else()
    message(FATAL_ERROR "STRATA_HIP_VOPD must be default, off or on (got '${vopd}')")
  endif()
  string(STRIP "${extra}" _e)
  if(NOT _e STREQUAL "")
    if(_e MATCHES "[;$<>`()]")
      message(FATAL_ERROR "STRATA_HIP_EXTRA_FLAGS must be plain compiler flags (no ; $ < > ( ) or backtick): '${extra}'")
    endif()
    list(APPEND _items "SHELL:${_e}")
  endif()
  set(${out} "${_items}" PARENT_SCOPE)
endfunction()
