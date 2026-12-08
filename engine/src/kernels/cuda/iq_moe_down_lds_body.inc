// Body of native_down_lds_kernel (iq_kernels.cu), included three times (see iq_moe_gu_fused_body.inc).  Needs TD, DPP, GW in scope.
    using F = Fmt<TD>;
    constexpr bool kStageSplit = (TD == 18 || TD == 21);
    constexpr int kGridN = (TD == 21) ? 1024 : (TD == 18) ? 512 : 1;
    __shared__ uint32_t sgrid[kGridN];
    extern __shared__ int sh_raw[];   // LDS_NT entries x hb blocks of q8_1
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if (e0 >= e1) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if constexpr (TD == 18) {
        sgrid[tid] = iq3xxs_grid[tid];
        stage_iq3xxs_masks(sgrid, tid, 256);
    } else if constexpr (TD == 21) {
        for (int i = tid; i < 512; i += 256) sgrid[i] = iq3s_grid[i];
        sgrid[512 + tid] = (uint32_t) nib_mask((uint32_t) tid);
        sgrid[768 + tid] = (uint32_t) nib_mask((uint32_t) tid >> 4);
    }
    const uint8_t* blob = GW ? blob_of<true>(grp_ptr[g]) : STRATA_GBLOB(grp_ptr[g]);
    const float sd = (TD == 40 && L.tail_off) ? ld_tail_f32(blob, L.tail_off, 2) : 1.0f;
    const int nb = (int) (L.n_ff / F::qk), hb = (int) (L.n_ff / 32);
    const int n_items = nb * F::ipb;
    const int nrow = (int) L.n_embd;
    const block_q8_1* sh = (const block_q8_1*) sh_raw;
    constexpr bool kDownSplit = kSplit<TD> || (TD == 7);
    constexpr bool kCanSub8 = kDownSplit && (TD != 8);
    constexpr bool kCanSub16 = kSplit<TD> && (TD != 40 && TD != 42 && TD != 20);
    const bool use_sub8 = kCanSub8 && (n_items == 40 || n_items == 20 || n_items == 24);
    const bool use_sub16 = kCanSub16 && !use_sub8 && (n_items == 80 || n_items == 16 || n_items == 48);
    for (int c0 = e0; c0 < e1; c0 += LDS_NT) {
        const int cn = min(LDS_NT, e1 - c0);
        __syncthreads();
        {
            const int* src = (const int*) (hq + (size_t) c0 * hb);   // the chunk's entries are contiguous
            for (int i = tid; i < cn * hb * 9; i += 256) sh_raw[i] = src[i];
        }
        __syncthreads();
        if constexpr (kCanSub8) if (use_sub8) {
            // 8-lane sub-warp (4 rows/warp = 32 rows/block in 2 passes of 32 = 64 rows), 100% active lanes + hoisted load!
            const int sub_row = (tid >> 3);   // 0..31 within block
            const int slane = tid & 7;        // 0..7 within sub-warp
            for (int p = 0; p < 2; ++p) {
                const int r = blockIdx.x * LDS_RB + p * 32 + sub_row;
                if (r >= nrow) break;
                const uint8_t* w = blob + L.down_off + (size_t) r * L.d_row;
                auto pass8 = [&](auto ntc) {
                    constexpr int NTC = decltype(ntc)::value;
                    float s[NTC];
                    if constexpr (kSplit<TD> && (TD == 20)) {
                        if (n_items == 40) {
                            int off[NTC];
#pragma unroll
                            for (int j = 0; j < NTC; ++j) off[j] = j * hb;
                            row_dot_40_sub8<TD, NTC, true, kStageSplit, DPP>(w, sh, off, NTC, slane, s, sgrid);
                            if (slane == 0) {
#pragma unroll
                                for (int j = 0; j < NTC; ++j)
                                    out[(size_t) ent_dst[c0 + j] * L.n_embd + r] = s[j];
                            }
                            return;
                        }
                    }
                    if constexpr (kSplit<TD> && (TD == 40 || TD == 42)) {
                        if (n_items == 20) {
                            int off[NTC];
#pragma unroll
                            for (int j = 0; j < NTC; ++j) off[j] = j * hb;
                            row_dot_20_sub8<TD, NTC, true, 20, DPP>(w, sh, off, NTC, slane, s);
                            if (slane == 0) {
#pragma unroll
                                for (int j = 0; j < NTC; ++j) {
                                    float v = s[j];
                                    if constexpr (TD == 40) v *= sd;
                                    out[(size_t) ent_dst[c0 + j] * L.n_embd + r] = v;
                                }
                            }
                            return;
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NTC; ++j) s[j] = 0.0f;
                    for (int k = slane; k < n_items; k += 8) {
                        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                        if constexpr (kSplit<TD>) {
                            const auto rw = Split<TD>::template load<kStageSplit>(w, kbx, iqs, sgrid);
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                const block_q8_1* xk = sh + (size_t) j * hb + kbx * (F::qk / 32);
                                s[j] += Split<TD>::apply(rw, xk, iqs);
                            }
                        } else if constexpr (TD == 7) {
                            const auto rw = S27<7>::load(w, kbx, iqs);
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                const block_q8_1* xk = sh + (size_t) j * hb + kbx * (F::qk / 32);
                                s[j] += S27<7>::apply(rw, xk, iqs);
                            }
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        float v = s[j];
#pragma unroll
                        for (int o = 4; o > 0; o >>= 1) v += shfl_xor_v<DPP>(v, o);
                        if (slane == 0) {
                            if constexpr (TD == 40) v *= sd;
                            out[(size_t) ent_dst[c0 + j] * L.n_embd + r] = v;
                        }
                    }
                };
                switch (cn) {
                    case 1: pass8(std::integral_constant<int, 1>{}); break;
                    case 2: pass8(std::integral_constant<int, 2>{}); break;
                    case 3: pass8(std::integral_constant<int, 3>{}); break;
                    default: pass8(std::integral_constant<int, 4>{}); break;
                }
            }
            continue;
        }
        if constexpr (kCanSub16) if (use_sub16) {
            // 16-lane sub-warp (2 rows/warp = 16 rows/pass x 4 passes = 64 rows), 100% active lanes + hoisted load!
            const int sub_row = (tid >> 4);   // 0..15 within block
            const int t16 = tid & 15;         // 0..15 within sub-warp
            for (int p = 0; p < 4; ++p) {
                const int r = blockIdx.x * LDS_RB + p * 16 + sub_row;
                if (r >= nrow) break;
                const uint8_t* w = blob + L.down_off + (size_t) r * L.d_row;
                auto pass16 = [&](auto ntc) {
                    constexpr int NTC = decltype(ntc)::value;
                    if constexpr (kSplit<TD>) {
                        float s[NTC];
                        if constexpr (TD == 8) {
                            if (n_items == 80) {
                                int off[NTC];
#pragma unroll
                                for (int j = 0; j < NTC; ++j) off[j] = j * hb;
                                row_dot_80_sub16<TD, NTC, true, kStageSplit>(w, sh, off, NTC, t16, s, sgrid);
                                if (t16 == 0) {
#pragma unroll
                                    for (int j = 0; j < NTC; ++j)
                                        out[(size_t) ent_dst[c0 + j] * L.n_embd + r] = s[j];
                                }
                                return;
                            }
                        }
#pragma unroll
                        for (int j = 0; j < NTC; ++j) s[j] = 0.0f;
                        for (int k = t16; k < n_items; k += 16) {
                            const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                            const auto rw = Split<TD>::template load<kStageSplit>(w, kbx, iqs, sgrid);
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                const block_q8_1* xk = sh + (size_t) j * hb + kbx * (F::qk / 32);
                                s[j] += Split<TD>::apply(rw, xk, iqs);
                            }
                        }
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            float v = s[j];
#pragma unroll
                            for (int o = 8; o > 0; o >>= 1) v += shfl_xor_v<DPP>(v, o);
                            if (t16 == 0) {
                                if constexpr (TD == 40) v *= sd;
                                out[(size_t) ent_dst[c0 + j] * L.n_embd + r] = v;
                            }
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
            continue;
        }
        for (int p = 0; p < LDS_RB / 16; ++p) {
            const int r0 = blockIdx.x * LDS_RB + p * 16 + warp, r1 = r0 + 8;
            if (r0 >= nrow) break;
            const bool two = r1 < nrow;
            const uint8_t* w0 = blob + L.down_off + (size_t) r0 * L.d_row;
            const uint8_t* w1 = blob + L.down_off + (size_t) (two ? r1 : r0) * L.d_row;
            auto pass = [&](auto ntc) {
                constexpr int NTC = decltype(ntc)::value;
                float s0[NTC], s1[NTC];
#pragma unroll
                for (int j = 0; j < NTC; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
                for (int k = lane; k < n_items; k += 32) {
                    const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                    if constexpr (kSplit<TD>) {
                        const auto rw0 = Split<TD>::template load<kStageSplit>(w0, kbx, iqs, sgrid);
                        const auto rw1 = Split<TD>::template load<kStageSplit>(w1, kbx, iqs, sgrid);
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const block_q8_1* xk = sh + (size_t) j * hb + kbx * (F::qk / 32);
                            s0[j] += Split<TD>::apply(rw0, xk, iqs);
                            s1[j] += Split<TD>::apply(rw1, xk, iqs);
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const block_q8_1* xk = sh + (size_t) j * hb + kbx * (F::qk / 32);
                            const float a = F::dot(w0, xk, kbx, iqs);
                            const float b = F::dot(w1, xk, kbx, iqs);
                            s0[j] += a;
                            s1[j] += b;
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < NTC; ++j) {
                    const float a = warp_sum(s0[j]) * sd, b = warp_sum(s1[j]) * sd;
                    if (lane == 0) {
                        out[(size_t) ent_dst[c0 + j] * L.n_embd + r0] = a;
                        if (two) out[(size_t) ent_dst[c0 + j] * L.n_embd + r1] = b;
                    }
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
