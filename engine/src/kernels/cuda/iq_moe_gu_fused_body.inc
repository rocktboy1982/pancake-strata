// Body of native_gu_fused_kernel (iq_kernels.cu), included three times: the default kernel (DPP = GW = false: the base's own code, machine-code identical),
// native_gu_fused_d_kernel and native_gu_fused_w_kernel (code lead J: STRATA_GPU_DPP_SHFL / STRATA_GPU_GLOBAL_WEIGHTS / STRATA_GPU_MOE_WAVES).  Needs TG, DPP, GW in scope.
    using F = Fmt<TG>;
    constexpr bool kHasGrid = (TG == 16 || TG == 17 || TG == 18 || TG == 21 || TG == 22);
    // TG == 18 (IQ3_XXS): 256 grid + 256 sign masks = 512 u32s; TG == 21 (IQ3_S): 512 grid + 512 sign masks = 1024 u32s!
    constexpr int kGridN = kHasGrid ? (TG == 22 ? 1024 : TG == 21 ? 1024 : (TG == 17 || TG == 18) ? 512 : 256) : 1;
    using GT = typename std::conditional<(TG == 16 || TG == 17 || TG == 22), uint64_t, uint32_t>::type;
    __shared__ GT sgrid[kGridN];
    __shared__ float res[LDS_NT][64];
    extern __shared__ int sx_raw[];
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if (e0 >= e1) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if constexpr (kHasGrid) {
        const GT* gsrc = GridOf<TG>::src();
        for (int i = tid; i < GridOf<TG>::N; i += 256) sgrid[i] = gsrc[i];
        if constexpr (TG == 18) {
            stage_iq3xxs_masks((uint32_t*) sgrid, tid, 256);
        } else if constexpr (TG == 21) {
            // Fill sign mask tables at [512..767] (low nibble) and [768..1023] (high nibble) for Split<21>::load<true>.
            const uint32_t m_lo = (uint32_t) nib_mask((uint32_t) tid);
            const uint32_t m_hi = (uint32_t) nib_mask((uint32_t) tid >> 4);
            sgrid[512 + tid] = m_lo;
            sgrid[768 + tid] = m_hi;
        }
    }
    const uint8_t* blob = GW ? blob_of<true>(grp_ptr[g]) : STRATA_GBLOB(grp_ptr[g]);
    const float s_gate = (TG == 40 && L.tail_off) ? ld_tail_f32(blob, L.tail_off, 0) : 1.0f;
    const float s_up   = (TG == 40 && L.tail_off) ? ld_tail_f32(blob, L.tail_off, 1) : 1.0f;
    const int nb = (int) (L.n_embd / F::qk), xb = (int) (L.n_embd / 32), hb = (int) (L.n_ff / 32);
    const int r0 = blockIdx.x * 32;
    const block_q8_1* sx = (const block_q8_1*) sx_raw;
    auto wrow = [&](int i) -> const uint8_t* {   // i < 32: gate row r0 + i, else up row r0 + i - 32
        return blob + (i < 32 ? (size_t) 0 : L.up_off) + (size_t) (r0 + (i & 31)) * L.gu_row;
    };
    constexpr bool kStageSplit = (TG == 16 || TG == 17 || TG == 18 || TG == 21 || TG == 22);
    for (int c0 = e0; c0 < e1; c0 += LDS_NT) {
        const int cn = min(LDS_NT, e1 - c0);
        __syncthreads();
        for (int j = 0; j < cn; ++j) {
            const int* src = (const int*) (xq + (size_t) ent_tok[c0 + j] * xb);
            for (int i = tid; i < xb * 9; i += 256) sx_raw[j * xb * 9 + i] = src[i];
        }
        __syncthreads();
        if (kSplit<TG> && (nb * F::ipb == 80)) {
            // 16-lane sub-warp dual-row (gate+up pair): 16 pairs/pass x 2 passes = 64 rows, 100% active lanes (0 idle
            // lanes on k=64..79), halves shared activation reads, bitwise identical addition tree to warp_sum!
            const int sub = tid >> 4;
            const int t16 = tid & 15;
            for (int p = 0; p < 2; ++p) {
                const int i0 = p * 16 + sub;
                const int i1 = 32 + i0;
                const uint8_t* w0 = wrow(i0);
                const uint8_t* w1 = wrow(i1);
                auto pass16 = [&](auto ntc) {
                    constexpr int NTC = decltype(ntc)::value;
                    if constexpr (kSplit<TG>) {
                        int off[NTC];
#pragma unroll
                        for (int j = 0; j < NTC; ++j) off[j] = j * xb;
                        float s0[NTC], s1[NTC];
                        row_dot2_80_sub16<TG, NTC, true, kStageSplit, 80, DPP>(w0, w1, sx, off, NTC, t16, s0, s1,
                                                                           (const uint32_t*) sgrid);
                        if (t16 == 0) {
#pragma unroll
                            for (int j = 0; j < NTC; ++j) { res[j][i0] = s0[j]; res[j][i1] = s1[j]; }
                        }
                    }
                };
                switch (cn) {
                    case 1: pass16(std::integral_constant<int, 1>{}); break;
                    case 2: pass16(std::integral_constant<int, 2>{}); break;
                    case 3: pass16(std::integral_constant<int, 3>{}); break;
                    default: pass16(std::integral_constant<int, 4>{}); break;
                }
            }
        } else {
            for (int p = 0; p < 4; ++p) {
                const int i0 = p * 16 + warp, i1 = i0 + 8;
                const uint8_t* w0 = wrow(i0);
                const uint8_t* w1 = wrow(i1);
                auto pass = [&](auto ntc) {
                    constexpr int NTC = decltype(ntc)::value;
                    float s0[NTC], s1[NTC];
#pragma unroll
                    for (int j = 0; j < NTC; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
                    for (int k = lane; k < nb * F::ipb; k += 32) {
                        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                        if constexpr (kSplit<TG>) {
                            const auto rw0 = Split<TG>::template load<kStageSplit>(w0, kbx, iqs, (const uint32_t*) sgrid);
                            const auto rw1 = Split<TG>::template load<kStageSplit>(w1, kbx, iqs, (const uint32_t*) sgrid);
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                const block_q8_1* xk = sx + (size_t) j * xb + kbx * (F::qk / 32);
                                s0[j] += Split<TG>::apply(rw0, xk, iqs);
                                s1[j] += Split<TG>::apply(rw1, xk, iqs);
                            }
                        } else {
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                const block_q8_1* xk = sx + (size_t) j * xb + kbx * (F::qk / 32);
                                const float a = DotG<TG, 1>::f(w0, xk, kbx, iqs, sgrid);
                                const float b = DotG<TG, 1>::f(w1, xk, kbx, iqs, sgrid);
                                s0[j] += a;
                                s1[j] += b;
                            }
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        const float a = warp_sum(s0[j]), b = warp_sum(s1[j]);
                        if (lane == 0) { res[j][i0] = a; res[j][i1] = b; }
                    }
                };
                switch (cn) {
                    case 1: pass(std::integral_constant<int, 1>{}); break;
                    case 2: pass(std::integral_constant<int, 2>{}); break;
                    case 3: pass(std::integral_constant<int, 3>{}); break;
                    default: pass(std::integral_constant<int, 4>{}); break;
                }
            }
        }
        __syncthreads();
        if (warp < cn) {   // swiglu_entries_kernel + quantize_q8_1_kernel, one block of 32 h values per entry
            const float gg = res[warp][lane] * s_gate, uu = res[warp][32 + lane] * s_up;
#if defined(__HIPCC__)
            const float xi = (gg / (1.0f + __expf(-gg))) * uu;
#else
            const float xi = __fmul_rn(gg / (1.0f + __expf(-gg)), uu);
#endif
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                amax = fmaxf(amax, shfl_xor_v<DPP>(amax, o));
                sum += shfl_xor_v<DPP>(sum, o);
            }
            const float d = q8_1_finite(amax / 127.0f);   // #606, as q8_1_store: finite blocks bit for bit
            const int8_t q = q8_1_quant(xi, d, amax);
            block_q8_1* y = hq + (size_t) (c0 + warp) * hb + blockIdx.x;
            y->qs[lane] = q;
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
    }
