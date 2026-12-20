# SPDX-License-Identifier: Apache-2.0
"""Fused Metal kernels for Mistral Large 5 wide residuals, norms, and activations."""

from collections.abc import Callable
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from .. import row_exact_gemv
from ..deepseek_v4.verify_qmv import exact_rows_qmv
from ..qwen35_verify_qmm import is_row_exact_armed


def project(layer: Callable[[mx.array], mx.array], x: mx.array) -> mx.array:
    """Use single-token accumulation for bias-free verification and FP32 routing."""
    rows = x.shape[1]
    if rows == 1 and x.dtype != mx.float32:
        return layer(x)
    if rows > 1 and not is_row_exact_armed():
        return layer(x)
    if (
        type(layer) is nn.QuantizedLinear
        and layer.mode == "mxfp8"
        and x.dtype == mx.bfloat16
        and x.shape[0] == 1
        and 2 <= rows <= row_exact_gemv.MAX_ROWS
        and x.shape[-1] % 256 == 0
        and layer.weight.shape[0] % 8 == 0
        and "bias" not in layer
        and mx.default_device() == mx.gpu
    ):
        # Longer context copies spill registers if each lane holds all inputs.
        held = rows <= 5
        y = exact_rows_qmv(
            x[0],
            layer.weight,
            layer.scales,
            None,
            group_size=layer.group_size,
            mxfp8=True,
            rps=2 if held else 1,
            held=held,
        )
        return y[None]
    if type(layer) is not nn.Linear:
        return layer(x)
    result = row_exact_gemv.linear(layer.weight, x)
    if result is not None:
        return result
    if rows == 1:
        return layer(x)
    return mx.concatenate(
        [layer(row) for row in mx.split(x, x.shape[1], axis=1)], axis=1
    )


_WIDE_READ_RMS_SOURCE = """
    // Grid: (256, N, 1), threadgroup: (256, 1, 1)
    // streams: [N, S, D], read_logit: [S], weight: [D] -> out: [N, D]
    const uint tid = thread_position_in_threadgroup.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint N = streams_shape[0];
    const uint S = streams_shape[1];
    const uint D = streams_shape[2];
    if (row >= N) return;

    float factors[8];
    for (uint s = 0; s < S; ++s) {
        float rl = read_logit[s];
        factors[s] = float(T_IO(1.0f / (1.0f + exp(-rl))));
    }

    const uint base = row * S * D;
    float sum_sq = 0.0f;
    for (uint col = tid; col < D; col += 256) {
        float mix = 0.0f;
        for (uint s = 0; s < S; ++s) {
            mix = fma(factors[s], float(streams[base + s * D + col]), mix);
        }
        float m_cast = float(T_IO(mix));
        sum_sq = fma(m_cast, m_cast, sum_sq);
    }

    threadgroup float sg_sums[8];
    float sg_sum = simd_sum(sum_sq);
    if ((tid & 31) == 0) {
        sg_sums[tid >> 5] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = 0.0f;
    if (tid < 8) {
        total = sg_sums[tid];
    }
    total = simd_sum(total);
    if (tid == 0) {
        sg_sums[0] = rsqrt(total / float(D) + eps[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sums[0];

    const uint out_base = row * D;
    for (uint col = tid; col < D; col += 256) {
        float mix = 0.0f;
        for (uint s = 0; s < S; ++s) {
            mix = fma(factors[s], float(streams[base + s * D + col]), mix);
        }
        float m_cast = float(T_IO(mix));
        out[out_base + col] = T_IO(m_cast * inv_rms * float(weight[col]));
    }
"""

_WIDE_READ_RMS_1PASS_SOURCE = """
    // Single-pass register-cached wide read + RMSNorm for D <= 4096 (<=16 elems/thread).
    // Grid: (256, N, 1), threadgroup: (256, 1, 1)
    const uint tid = thread_position_in_threadgroup.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint N = streams_shape[0];
    const uint S = streams_shape[1];
    const uint D = streams_shape[2];
    if (row >= N) return;

    float factors[8];
    for (uint s = 0; s < S; ++s) {
        float rl = read_logit[s];
        factors[s] = float(T_IO(1.0f / (1.0f + exp(-rl))));
    }

    const uint base = row * S * D;
    float m_buf[16];
    float sum_sq = 0.0f;
    uint k = 0;
    for (uint col = tid; col < D; col += 256, ++k) {
        float mix = 0.0f;
        for (uint s = 0; s < S; ++s) {
            mix = fma(factors[s], float(streams[base + s * D + col]), mix);
        }
        float m_cast = float(T_IO(mix));
        m_buf[k] = m_cast;
        sum_sq = fma(m_cast, m_cast, sum_sq);
    }

    threadgroup float sg_sums[8];
    float sg_sum = simd_sum(sum_sq);
    if ((tid & 31) == 0) {
        sg_sums[tid >> 5] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = (tid < 8) ? sg_sums[tid] : 0.0f;
    total = simd_sum(total);
    if (tid == 0) {
        sg_sums[0] = rsqrt(total / float(D) + eps[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sums[0];

    const uint out_base = row * D;
    k = 0;
    for (uint col = tid; col < D; col += 256, ++k) {
        out[out_base + col] = T_IO(m_buf[k] * inv_rms * float(weight[col]));
    }
"""

_WIDE_READ2_RMS_SOURCE = """
    // Grid: (256, N, 1), threadgroup: (256, 1, 1)
    // Reads streams ONCE to produce two wide-read + RMSNorm outputs (mixer_in, shortcut_in).
    const uint tid = thread_position_in_threadgroup.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint N = streams_shape[0];
    const uint S = streams_shape[1];
    const uint D = streams_shape[2];
    if (row >= N) return;

    float f1[8];
    float f2[8];
    for (uint s = 0; s < S; ++s) {
        f1[s] = float(T_IO(1.0f / (1.0f + exp(-read_logit1[s]))));
        f2[s] = float(T_IO(1.0f / (1.0f + exp(-read_logit2[s]))));
    }

    const uint base = row * S * D;
    float sum_sq1 = 0.0f;
    float sum_sq2 = 0.0f;
    for (uint col = tid; col < D; col += 256) {
        float m1 = 0.0f;
        float m2 = 0.0f;
        for (uint s = 0; s < S; ++s) {
            float xv = float(streams[base + s * D + col]);
            m1 = fma(f1[s], xv, m1);
            m2 = fma(f2[s], xv, m2);
        }
        float c1 = float(T_IO(m1));
        float c2 = float(T_IO(m2));
        sum_sq1 = fma(c1, c1, sum_sq1);
        sum_sq2 = fma(c2, c2, sum_sq2);
    }

    threadgroup float sg1[8];
    threadgroup float sg2[8];
    float s1 = simd_sum(sum_sq1);
    float s2 = simd_sum(sum_sq2);
    if ((tid & 31) == 0) {
        sg1[tid >> 5] = s1;
        sg2[tid >> 5] = s2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot1 = (tid < 8) ? sg1[tid] : 0.0f;
    float tot2 = (tid < 8) ? sg2[tid] : 0.0f;
    tot1 = simd_sum(tot1);
    tot2 = simd_sum(tot2);
    if (tid == 0) {
        sg1[0] = rsqrt(tot1 / float(D) + eps[0]);
        sg2[0] = rsqrt(tot2 / float(D) + eps[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv1 = sg1[0];
    float inv2 = sg2[0];

    const uint out_base = row * D;
    for (uint col = tid; col < D; col += 256) {
        float m1 = 0.0f;
        float m2 = 0.0f;
        for (uint s = 0; s < S; ++s) {
            float xv = float(streams[base + s * D + col]);
            m1 = fma(f1[s], xv, m1);
            m2 = fma(f2[s], xv, m2);
        }
        out1[out_base + col] = T_IO(float(T_IO(m1)) * inv1 * float(weight1[col]));
        out2[out_base + col] = T_IO(float(T_IO(m2)) * inv2 * float(weight2[col]));
    }
"""

_WIDE_READ2_RMS_1PASS_SOURCE = """
    // Single-pass register-cached dual wide read + RMSNorm for D <= 4096.
    // Grid: (256, N, 1), threadgroup: (256, 1, 1)
    const uint tid = thread_position_in_threadgroup.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint N = streams_shape[0];
    const uint S = streams_shape[1];
    const uint D = streams_shape[2];
    if (row >= N) return;

    float f1[8];
    float f2[8];
    for (uint s = 0; s < S; ++s) {
        f1[s] = float(T_IO(1.0f / (1.0f + exp(-read_logit1[s]))));
        f2[s] = float(T_IO(1.0f / (1.0f + exp(-read_logit2[s]))));
    }

    const uint base = row * S * D;
    float m1_buf[16];
    float m2_buf[16];
    float sum_sq1 = 0.0f;
    float sum_sq2 = 0.0f;
    uint k = 0;
    for (uint col = tid; col < D; col += 256, ++k) {
        float m1 = 0.0f;
        float m2 = 0.0f;
        for (uint s = 0; s < S; ++s) {
            float xv = float(streams[base + s * D + col]);
            m1 = fma(f1[s], xv, m1);
            m2 = fma(f2[s], xv, m2);
        }
        float c1 = float(T_IO(m1));
        float c2 = float(T_IO(m2));
        m1_buf[k] = c1;
        m2_buf[k] = c2;
        sum_sq1 = fma(c1, c1, sum_sq1);
        sum_sq2 = fma(c2, c2, sum_sq2);
    }

    threadgroup float sg1[8];
    threadgroup float sg2[8];
    float s1 = simd_sum(sum_sq1);
    float s2 = simd_sum(sum_sq2);
    if ((tid & 31) == 0) {
        sg1[tid >> 5] = s1;
        sg2[tid >> 5] = s2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot1 = (tid < 8) ? sg1[tid] : 0.0f;
    float tot2 = (tid < 8) ? sg2[tid] : 0.0f;
    tot1 = simd_sum(tot1);
    tot2 = simd_sum(tot2);
    if (tid == 0) {
        sg1[0] = rsqrt(tot1 / float(D) + eps[0]);
        sg2[0] = rsqrt(tot2 / float(D) + eps[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv1 = sg1[0];
    float inv2 = sg2[0];

    const uint out_base = row * D;
    k = 0;
    for (uint col = tid; col < D; col += 256, ++k) {
        out1[out_base + col] = T_IO(m1_buf[k] * inv1 * float(weight1[col]));
        out2[out_base + col] = T_IO(m2_buf[k] * inv2 * float(weight2[col]));
    }
"""

_WIDE_WRITE_SOURCE = """
    // Grid: (D, N, 1), threadgroup: (256, 1, 1)
    // streams: [N, S, D], update: [N, D] -> out: [N, S, D]
    const uint tid = thread_position_in_threadgroup.x;
    const uint col = thread_position_in_grid.x;
    const uint row = thread_position_in_grid.y;
    const uint N = streams_shape[0];
    const uint S = streams_shape[1];
    const uint D = streams_shape[2];

    threadgroup float w_sh[8];
    threadgroup float ret_sh[8];
    if (tid < S && S <= 8) {
        const float mf = max_forget[0];
        w_sh[tid] = 2.0f / (1.0f + exp(-write_logit[tid]));
        ret_sh[tid] = 1.0f - mf / (1.0f + exp(retention_logit[tid]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (row >= N || col >= D) return;

    const float u = float(update[row * D + col]);
    const uint base = row * S * D + col;
    if (S <= 8) {
        for (uint s = 0; s < S; ++s) {
            float x = float(streams[base + s * D]);
            out[base + s * D] = T_IO(fma(u, w_sh[s], x * ret_sh[s]));
        }
    } else {
        const float mf = max_forget[0];
        for (uint s = 0; s < S; ++s) {
            float w = 2.0f / (1.0f + exp(-write_logit[s]));
            float ret = 1.0f - mf / (1.0f + exp(retention_logit[s]));
            float x = float(streams[base + s * D]);
            out[base + s * D] = T_IO(fma(u, w, x * ret));
        }
    }
"""

_INDEXER_SCORES_H4_D128_SOURCE = """
    // Fused NoPE DSA indexer score kernel for H=4, D=128 (decode, MTP verify & non-NAX).
    // Grid: (32, ceil(kv_len / 16), B * L), threadgroup: (32, 1, 1).
    // q: [B, L, 4, 128], k: [B, kv_len, 128], w: [B, L, 4] (fp32), meta: [q_offset, sentinel_mode]
    // out: [B, L, kv_len] (T_OUT)
    const uint lane = thread_position_in_threadgroup.x; // 0..31
    const uint tile = threadgroup_position_in_grid.y;
    const uint bl = threadgroup_position_in_grid.z;

    const uint B = q_shape[0];
    const uint L = q_shape[1];
    const uint kv_len = k_shape[1];
    if (bl >= B * L) return;

    const uint b = bl / L;
    const uint l = bl % L;
    const uint k_start = tile * 16;
    if (k_start >= kv_len) return;

    const uint q_pos = uint(q_offset[0]) + l;

    // Load all 4 heads of q[b, l, :, lane*4..lane*4+3] and w[b, l, :] into registers.
    float q0[4], q1[4], q2[4], q3[4];
    const uint q_base = (bl * 4) * 128 + lane * 4;
    for (uint i = 0; i < 4; ++i) {
        q0[i] = float(q[q_base + 0 * 128 + i]);
        q1[i] = float(q[q_base + 1 * 128 + i]);
        q2[i] = float(q[q_base + 2 * 128 + i]);
        q3[i] = float(q[q_base + 3 * 128 + i]);
    }
    const float w0 = w[bl * 4 + 0];
    const float w1 = w[bl * 4 + 1];
    const float w2 = w[bl * 4 + 2];
    const float w3 = w[bl * 4 + 3];

    const uint k_end = min(k_start + 16, kv_len);
    const uint k_batch_base = b * kv_len * 128;
    const uint out_base = bl * kv_len;

    for (uint kp = k_start; kp < k_end; ++kp) {
        if (kp > q_pos) {
            if (lane == 0) {
                out[out_base + kp] = T_OUT(sentinel[0]);
            }
            continue;
        }
        const uint k_off = k_batch_base + kp * 128 + lane * 4;
        float k0 = float(k[k_off + 0]);
        float k1 = float(k[k_off + 1]);
        float k2 = float(k[k_off + 2]);
        float k3 = float(k[k_off + 3]);

        float d0 = fma(q0[0], k0, fma(q0[1], k1, fma(q0[2], k2, q0[3] * k3)));
        float d1 = fma(q1[0], k0, fma(q1[1], k1, fma(q1[2], k2, q1[3] * k3)));
        float d2 = fma(q2[0], k0, fma(q2[1], k1, fma(q2[2], k2, q2[3] * k3)));
        float d3 = fma(q3[0], k0, fma(q3[1], k1, fma(q3[2], k2, q3[3] * k3)));

        d0 = simd_sum(d0);
        d1 = simd_sum(d1);
        d2 = simd_sum(d2);
        d3 = simd_sum(d3);

        if (lane == 0) {
            float sc = (d0 > 0.0f ? d0 : 0.0f) * w0
                     + (d1 > 0.0f ? d1 : 0.0f) * w1
                     + (d2 > 0.0f ? d2 : 0.0f) * w2
                     + (d3 > 0.0f ? d3 : 0.0f) * w3;
            out[out_base + kp] = T_OUT(sc);
        }
    }
"""

_RMS_NORM_GATED_64_SOURCE = """
    // Grid: (32, G, N), threadgroup: (32, 4, 1)
    // x, gate: [N, G, 64], weight: [G * 64] -> out: [N, G, 64]
    const uint lane = thread_position_in_grid.x;
    const uint g = thread_position_in_grid.y;
    const uint row = thread_position_in_grid.z;
    const uint N = x_shape[0];
    const uint G = x_shape[1];
    if (row >= N || g >= G) return;

    const uint base = (row * G + g) * 64;
    const uint wbase = g * 64;

    float x0 = float(x[base + lane]);
    float g0 = float(gate[base + lane]);
    float v0 = x0 * (g0 / (1.0f + exp(-g0)));

    float x1 = float(x[base + lane + 32]);
    float g1 = float(gate[base + lane + 32]);
    float v1 = x1 * (g1 / (1.0f + exp(-g1)));

    float sq = simd_sum(v0 * v0 + v1 * v1);
    float inv_rms = rsqrt(sq * (1.0f / 64.0f) + eps[0]);

    out[base + lane] = T_IO(v0 * inv_rms * float(weight[wbase + lane]));
    out[base + lane + 32] = T_IO(v1 * inv_rms * float(weight[wbase + lane + 32]));
"""

_CLAMPED_RELU2_SOURCE = """
    const uint idx = thread_position_in_grid.x;
    const uint total = x_shape[0];
    if (idx >= total) return;

    const float sc = clamp_scale[0];
    float xv = float(x[idx]);
    float clamped = sc * tanh(xv / sc);
    if constexpr (ROUTED) clamped = float(T_IO(clamped));
    float r = clamped > 0.0f ? clamped : 0.0f;
    out[idx] = T_IO(r * r);
"""

_ROUTE_TOPK_SOURCE = """
    // Grid: (TG, M, 1), threadgroup: (TG, 1, 1). logits: [M, E] -> inds, weights: [M, K]
    constexpr uint PER = (E + TG - 1) / TG;
    constexpr uint NSG = TG / 32;
    const uint tid = thread_position_in_threadgroup.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup float red_v[NSG];
    threadgroup uint red_i[NSG];
    threadgroup uint winner[1];
    threadgroup float sel_score[K];
    threadgroup uint sel_idx[K];

    float logit[PER];
    float score[PER];
    float key[PER];
    bool taken[PER];
    float local_max = -INFINITY;
    for (uint j = 0; j < PER; ++j) {
        const uint e = tid + j * TG;
        logit[j] = e < E ? float(logits[row * E + e]) : -INFINITY;
        taken[j] = e >= E;
        local_max = max(local_max, logit[j]);
    }
    if (SOFTMAX) {
        float m = simd_max(local_max);
        if (lane == 0) red_v[sg] = m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        m = red_v[0];
        for (uint s = 1; s < NSG; ++s) m = max(m, red_v[s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float local_sum = 0.0f;
        for (uint j = 0; j < PER; ++j) {
            score[j] = taken[j] ? 0.0f : exp(logit[j] - m);
            local_sum += score[j];
        }
        const float s_sum = simd_sum(local_sum);
        if (lane == 0) red_v[sg] = s_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = 0.0f;
        for (uint s = 0; s < NSG; ++s) total += red_v[s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; j < PER; ++j) score[j] = score[j] / total;
    } else {
        for (uint j = 0; j < PER; ++j) score[j] = 1.0f / (1.0f + exp(-logit[j]));
    }
    for (uint j = 0; j < PER; ++j) {
        const uint e = tid + j * TG;
        if (taken[j]) {
            key[j] = -INFINITY;
        } else if (BIAS_MODE == 1) {
            key[j] = logit[j] + bias[e];
        } else if (BIAS_MODE == 2) {
            key[j] = score[j] + bias[e];
        } else {
            key[j] = score[j];
        }
        if (isnan(key[j])) key[j] = -INFINITY;
    }

    // K rounds of threadgroup argmax; equal keys resolve to the lowest expert index.
    // Any untaken expert stays a candidate so every round selects a valid index.
    for (uint k = 0; k < K; ++k) {
        float best = -INFINITY;
        uint best_i = 0xFFFFFFFFu;
        for (uint j = 0; j < PER; ++j) {
            if (!taken[j] && (key[j] > best || best_i == 0xFFFFFFFFu)) {
                best = key[j];
                best_i = tid + j * TG;
            }
        }
        const float m = simd_max(best);
        const uint mi = simd_min(best == m ? best_i : 0xFFFFFFFFu);
        if (lane == 0) {
            red_v[sg] = m;
            red_i[sg] = mi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            const float v = lane < NSG ? red_v[lane] : -INFINITY;
            const uint vi = lane < NSG ? red_i[lane] : 0xFFFFFFFFu;
            const float m2 = simd_max(v);
            const uint w = simd_min(v == m2 ? vi : 0xFFFFFFFFu);
            if (lane == 0) winner[0] = w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint w = winner[0];
        if (w % TG == tid) {
            taken[w / TG] = true;
            sel_score[k] = score[w / TG];
            sel_idx[k] = w;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < K) {
        float wv = sel_score[tid];
        if (NORM) {
            float s = 0.0f;
            for (uint i = 0; i < K; ++i) s += sel_score[i];
            wv = wv / max(s, 1e-20f);
        }
        inds[row * K + tid] = sel_idx[tid];
        weights[row * K + tid] = wv * scale[0];
    }
"""

_MXFP4_HEADER = """
constant float ML5_FP4[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                              -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

// Dot of 8 E2M1 values (low nibble first) with x[0..7]. A table lookup beats
// bit-decoding the nibbles here.
inline float ml5_fp4_dot8(uint32_t packed, thread const float* x) {
    float acc = 0.0f;
    for (uint j = 0; j < 8; ++j) {
        acc = fma(ML5_FP4[(packed >> (4 * j)) & 0xF], x[j], acc);
    }
    return acc;
}

inline float ml5_e8m0(uint8_t s) {
    return as_type<float>(uint(s) << 23);
}
"""

_MXFP4_EXPERT_UP_ACT_SOURCE = """
    // Grid: (32, N / R, P), threadgroup: (32, SG, 1).
    // x: [M, IN], inds: [P = M * K] -> h: [P, N] = clamped_relu2(W1[inds[p]] @ x[p / K])
    constexpr uint WROW = IN / 8;
    constexpr uint SROW = IN / 32;
    constexpr uint PACKS = (WROW + 31) / 32;
    const uint lane = thread_index_in_simdgroup;
    const uint pair = threadgroup_position_in_grid.z;
    const uint row0 = (threadgroup_position_in_grid.y * SG + simdgroup_index_in_threadgroup) * R;
    const uint e = inds[pair];
    const device T_IO* xr = x + size_t(pair / K) * IN;

    float xv[PACKS * 8];
    for (uint i = 0; i < PACKS; ++i) {
        const uint u = lane + i * 32;
        for (uint j = 0; j < 8; ++j) {
            xv[i * 8 + j] = u < WROW ? float(xr[u * 8 + j]) : 0.0f;
        }
    }
    float acc[R];
    for (uint r = 0; r < R; ++r) acc[r] = 0.0f;
    for (uint i = 0; i < PACKS; ++i) {
        const uint u = lane + i * 32;
        if (u >= WROW) continue;
        for (uint r = 0; r < R; ++r) {
            const size_t row = size_t(e) * N + row0 + r;
            const float part = ml5_fp4_dot8(w[row * WROW + u], xv + i * 8);
            acc[r] = fma(part, ml5_e8m0(s[row * SROW + u / 4]), acc[r]);
        }
    }
    const float cs = clamp_scale[0];
    for (uint r = 0; r < R; ++r) {
        const float d = simd_sum(acc[r]);
        if (lane == 0) {
            const float c = float(T_IO(cs * tanh(float(T_IO(d)) / cs)));
            const float relu = c > 0.0f ? c : 0.0f;
            h[size_t(pair) * N + row0 + r] = T_IO(relu * relu);
        }
    }
"""

_MXFP4_EXPERT_DOWN_COMBINE_SOURCE = """
    // Grid: (32, K * L / R, M), threadgroup: (32, K, 1).
    // h: [M * K, IN], inds/weights: [M * K] -> y: [M, L] = sum_k weights[k] * (W2[inds[k]] @ h[k])
    constexpr uint WROW = IN / 8;
    constexpr uint SROW = IN / 32;
    constexpr uint GROUPS = (SROW + 31) / 32;
    const uint lane = thread_index_in_simdgroup;
    const uint k = simdgroup_index_in_threadgroup;
    const uint m = threadgroup_position_in_grid.z;
    const uint row0 = threadgroup_position_in_grid.y * R;
    const uint pair = m * K + k;
    const uint e = inds[pair];
    const device T_IO* hr = h + size_t(pair) * IN;
    threadgroup float partial[K * R];

    float acc[R];
    for (uint r = 0; r < R; ++r) acc[r] = 0.0f;
    for (uint i = 0; i < GROUPS; ++i) {
        const uint g = lane + i * 32;
        if (g >= SROW) continue;
        float xv[32];
        for (uint j = 0; j < 32; ++j) xv[j] = float(hr[g * 32 + j]);
        for (uint r = 0; r < R; ++r) {
            const size_t row = size_t(e) * L + row0 + r;
            const uint4 wv = ((const device uint4*)(w + row * WROW))[g];
            const float part = ml5_fp4_dot8(wv.x, xv) + ml5_fp4_dot8(wv.y, xv + 8)
                + ml5_fp4_dot8(wv.z, xv + 16) + ml5_fp4_dot8(wv.w, xv + 24);
            acc[r] = fma(part, ml5_e8m0(s[row * SROW + g]), acc[r]);
        }
    }
    for (uint r = 0; r < R; ++r) {
        const float t = simd_sum(acc[r]);
        if (lane == 0) partial[k * R + r] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Round like gather_qmm output * bf16 weight, then sum the K experts in float.
    if (k == 0 && lane < R) {
        float total = 0.0f;
        for (uint kk = 0; kk < K; ++kk) {
            const float wk = float(T_IO(weights[m * K + kk]));
            total += float(T_IO(wk * float(T_IO(partial[kk * R + lane]))));
        }
        y[size_t(m) * L + row0 + lane] = T_IO(total);
    }
"""

_KERNELS: dict[str, Any] = {}


def _get_kernel(
    name: str, inputs: list[str], outputs: list[str], source: str, header: str = ""
) -> Any:
    k = _KERNELS.get(name)
    if k is None:
        k = mx.fast.metal_kernel(
            name=name,
            input_names=inputs,
            output_names=outputs,
            source=source,
            header=header,
        )
        _KERNELS[name] = k
    return k


def wide_read_rms_norm(
    streams: mx.array, read_logit: mx.array, weight: mx.array, eps: float
) -> mx.array:
    """Fused wide-residual stream readout + RMSNorm."""
    orig_shape = streams.shape
    num_rows = orig_shape[0] * orig_shape[1]
    num_streams, hidden = orig_shape[2], orig_shape[3]
    if mx.default_device() != mx.gpu or num_streams > 8 or num_rows == 0:
        factors = mx.sigmoid(read_logit.astype(mx.float32)).astype(streams.dtype)
        mix = mx.sum(
            streams.astype(mx.float32)
            * factors.astype(mx.float32)[None, None, :, None],
            axis=-2,
        ).astype(streams.dtype)
        return mx.fast.rms_norm(mix, weight.astype(mx.float32), eps).astype(mix.dtype)

    use_1pass = hidden <= 4096
    kernel = _get_kernel(
        "ml5_wide_read_rms_1p" if use_1pass else "ml5_wide_read_rms",
        ["streams", "read_logit", "weight", "eps"],
        ["out"],
        _WIDE_READ_RMS_1PASS_SOURCE if use_1pass else _WIDE_READ_RMS_SOURCE,
    )
    flat = mx.contiguous(streams.reshape(num_rows, num_streams, hidden))
    (out,) = kernel(
        inputs=[
            flat,
            mx.contiguous(read_logit.astype(mx.float32)),
            mx.contiguous(weight),
            mx.array([eps], dtype=mx.float32),
        ],
        template=[("T_IO", streams.dtype)],
        grid=(256, num_rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(num_rows, hidden)],
        output_dtypes=[streams.dtype],
    )
    return out.reshape(orig_shape[0], orig_shape[1], hidden)


def wide_read2_rms_norm(
    streams: mx.array,
    read_logit1: mx.array,
    weight1: mx.array,
    read_logit2: mx.array,
    weight2: mx.array,
    eps: float,
) -> tuple[mx.array, mx.array]:
    """Fused dual wide-residual readout + RMSNorm (mixer + MoE shortcut in one pass)."""
    orig_shape = streams.shape
    num_rows = orig_shape[0] * orig_shape[1]
    num_streams, hidden = orig_shape[2], orig_shape[3]
    if mx.default_device() != mx.gpu or num_streams > 8 or num_rows == 0:
        return (
            wide_read_rms_norm(streams, read_logit1, weight1, eps),
            wide_read_rms_norm(streams, read_logit2, weight2, eps),
        )

    use_1pass = hidden <= 4096
    kernel = _get_kernel(
        "ml5_wide_read2_rms_1p" if use_1pass else "ml5_wide_read2_rms",
        ["streams", "read_logit1", "weight1", "read_logit2", "weight2", "eps"],
        ["out1", "out2"],
        _WIDE_READ2_RMS_1PASS_SOURCE if use_1pass else _WIDE_READ2_RMS_SOURCE,
    )
    flat = mx.contiguous(streams.reshape(num_rows, num_streams, hidden))
    out1, out2 = kernel(
        inputs=[
            flat,
            mx.contiguous(read_logit1.astype(mx.float32)),
            mx.contiguous(weight1),
            mx.contiguous(read_logit2.astype(mx.float32)),
            mx.contiguous(weight2),
            mx.array([eps], dtype=mx.float32),
        ],
        template=[("T_IO", streams.dtype)],
        grid=(256, num_rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(num_rows, hidden), (num_rows, hidden)],
        output_dtypes=[streams.dtype, streams.dtype],
    )
    out_shape = (orig_shape[0], orig_shape[1], hidden)
    return out1.reshape(out_shape), out2.reshape(out_shape)


def wide_write(
    streams: mx.array,
    update: mx.array,
    write_logit: mx.array,
    retention_logit: mx.array,
    max_forget: float,
) -> mx.array:
    """Fused retention-discounted wide-residual stream write."""
    orig_shape = streams.shape
    num_rows = orig_shape[0] * orig_shape[1]
    num_streams, hidden = orig_shape[2], orig_shape[3]
    if mx.default_device() != mx.gpu or num_rows == 0:
        write_w = 2.0 * mx.sigmoid(write_logit.astype(mx.float32))
        retention = 1.0 - max_forget * mx.sigmoid(-retention_logit.astype(mx.float32))
        out = (
            streams.astype(mx.float32) * retention[None, None, :, None]
            + update.astype(mx.float32)[:, :, None, :] * write_w[None, None, :, None]
        )
        return out.astype(streams.dtype)

    kernel = _get_kernel(
        "ml5_wide_write",
        ["streams", "update", "write_logit", "retention_logit", "max_forget"],
        ["out"],
        _WIDE_WRITE_SOURCE,
    )
    flat_s = mx.contiguous(streams.reshape(num_rows, num_streams, hidden))
    flat_u = mx.contiguous(update.reshape(num_rows, hidden))
    tg_x = min(256, hidden)
    grid_x = ((hidden + tg_x - 1) // tg_x) * tg_x
    (out,) = kernel(
        inputs=[
            flat_s,
            flat_u,
            mx.contiguous(write_logit.astype(mx.float32)),
            mx.contiguous(retention_logit.astype(mx.float32)),
            mx.array([max_forget], dtype=mx.float32),
        ],
        template=[("T_IO", streams.dtype)],
        grid=(grid_x, num_rows, 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(num_rows, num_streams, hidden)],
        output_dtypes=[streams.dtype],
    )
    return out.reshape(orig_shape)


def rms_norm_gated_64(
    x: mx.array, gate: mx.array, weight: mx.array, eps: float
) -> mx.array:
    """Fused Mamba2-order grouped RMSNorm (group_size=64): rms_norm(x * silu(gate)) * w."""
    orig_shape = x.shape
    dim = orig_shape[-1]
    num_groups = dim // 64
    num_rows = x.size // dim
    if mx.default_device() != mx.gpu or dim % 64 != 0 or num_rows == 0:
        xf = x.astype(mx.float32) * (
            gate.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))
        )
        xg = xf.reshape(*orig_shape[:-1], -1, 64)
        var = mx.mean(xg * xg, axis=-1, keepdims=True)
        normed = (xg * mx.rsqrt(var + eps)).reshape(orig_shape)
        return (normed * weight.astype(mx.float32)).astype(x.dtype)

    kernel = _get_kernel(
        "ml5_rms_norm_gated_64",
        ["x", "gate", "weight", "eps"],
        ["out"],
        _RMS_NORM_GATED_64_SOURCE,
    )
    x_3d = mx.contiguous(x.reshape(num_rows, num_groups, 64))
    g_3d = mx.contiguous(gate.reshape(num_rows, num_groups, 64))
    tg_y = min(4, num_groups)
    grid_y = ((num_groups + tg_y - 1) // tg_y) * tg_y
    (out,) = kernel(
        inputs=[
            x_3d,
            g_3d,
            mx.contiguous(weight),
            mx.array([eps], dtype=mx.float32),
        ],
        template=[("T_IO", x.dtype)],
        grid=(32, grid_y, num_rows),
        threadgroup=(32, tg_y, 1),
        output_shapes=[(num_rows, num_groups, 64)],
        output_dtypes=[x.dtype],
    )
    return out.reshape(orig_shape)


_MXFP4_RELU2 = """
    const uint lane = thread_position_in_grid.x % 32;
    const uint slot = thread_position_in_grid.y;
    const uint base = thread_position_in_grid.x / 32 * 4;
    const uint row = uint(indices[slot]) * 4096 + base;
    float acc[4] = {};
    for (uint p = lane; p < 96; p += 32) {
        float a[8];
        for (uint i = 0; i < 8; ++i)
            a[i] = float(x[slot / 10 * 768 + p * 8 + i]);
        for (uint r = 0; r < 4; ++r) {
            uint word = weight[(row + r) * 96 + p];
            uint e = scales[(row + r) * 24 + p / 4];
            // E8M0 encodes 2^-127 at zero and NaN at 255.
            float scale = as_type<float>(e == 0 ? 0x400000u :
                                         (e == 255 ? 0x7fc00000u : e << 23));
            float d[8];
            for (uint i = 0; i < 8; ++i) {
                uint bits = word >> (4 * i);
                ushort h = ushort(((bits & 7) << 9) | ((bits & 8) << 12));
                d[i] = float(as_type<half>(h) * half(16384));
            }
            float dot = (a[0]*d[0] + a[1]*d[1] + a[2]*d[2] + a[3]*d[3])
                      + (a[4]*d[4] + a[5]*d[5] + a[6]*d[6] + a[7]*d[7]);
            acc[r] += dot * scale;
        }
    }
    for (uint r = 0; r < 4; ++r) {
        float value = simd_sum(acc[r]);
        if (lane == 0) {
            // Both the projection and tanh clamp round before the square.
            float z = float(bfloat(value));
            z = float(bfloat(limit[0] * tanh(z / limit[0])));
            z = z > 0.0f ? z : 0.0f;
            out[slot * 4096 + base + r] = bfloat(z * z);
        }
    }
"""


def mxfp4_relu2(
    x: mx.array, weight: mx.array, scales: mx.array, indices: mx.array, limit: float
) -> mx.array:
    """Project ten selected 768-wide expert inputs and apply clamped ReLU2."""
    kernel = _get_kernel(
        "ml5_mxfp4_relu2",
        ["x", "weight", "scales", "indices", "limit"],
        ["out"],
        _MXFP4_RELU2,
    )
    return kernel(
        inputs=[x, weight, scales, indices, mx.array([limit], dtype=mx.float32)],
        grid=(4096 // 4 * 32, indices.size, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(*indices.shape, 1, 4096)],
        output_dtypes=[mx.bfloat16],
    )[0]


# mlx: one-row qmv adds bias * sum(x); wider qmv dequantizes first, 8-lane sums.
_AFFINE_HEAD = """
    const uint tid = thread_position_in_grid.x;
    const device uint2 *packed = (const device uint2 *)weight;
    if constexpr (M == 1) {
        const uint lane = tid % 32;
        const uint base = tid / 32 * 2;
        float acc[2] = {};
        for (uint p = lane; p < 384; p += 32) {
            float a[8], sum = 0;
            for (uint j = 0; j < 8; ++j) {
                a[j] = x[p * 8 + j];
                sum += a[j];
            }
            for (uint r = 0; r < 2; ++r) {
                uint offset = (base + r) * 384 + p;
                uint2 u = packed[offset];
                float dot = 0;
                for (uint j = 0; j < 8; ++j)
                    dot += a[j] * float((u[j/4] >> (8*(j%4))) & 255);
                acc[r] += float(scales[offset/8]) * dot + float(biases[offset/8]) * sum;
            }
        }
        for (uint r = 0; r < 2; ++r) {
            float value = simd_sum(acc[r]);
            if (!lane) out[base + r] = value;
        }
    } else {
        const uint lane = tid % 8;
        const uint row = tid / 8;
        float acc[M] = {};
        for (uint g = lane; g < 48; g += 8) {
            uint offset = row * 48 + g;
            float scale = float(scales[offset]), bias = float(biases[offset]);
            for (uint p = 0; p < 8; ++p) {
                uint2 u = packed[offset * 8 + p];
                float d[8];
                for (uint j = 0; j < 8; ++j)
                    d[j] = scale * float((u[j/4] >> (8*(j%4))) & 255) + bias;
                for (uint m = 0; m < M; ++m) {
                    float dot = 0;
                    for (uint j = 0; j < 8; ++j)
                        dot += x[m * 3072 + g * 64 + p * 8 + j] * d[j];
                    acc[m] += dot;
                }
            }
        }
        for (uint m = 0; m < M; ++m) {
            for (uint i = 4; i > 0; i /= 2)
                acc[m] += simd_shuffle_down(acc[m], i);
            if (!lane) out[m * weight_shape[0] + row] = acc[m];
        }
    }
"""


def affine_decode_head(
    x: mx.array, weight: mx.array, scales: mx.array, biases: mx.array
) -> mx.array:
    """Project one decode block with BF16 metadata and FP32 accumulation."""
    rows, vocab = x.shape[1], weight.shape[0]
    kernel = _get_kernel(
        "ml5_affine_head", ["x", "weight", "scales", "biases"], ["out"], _AFFINE_HEAD
    )
    return kernel(
        inputs=[x, weight, scales, biases],
        template=[("M", rows)],
        grid=(vocab * (16 if rows == 1 else 8), 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(1, rows, vocab)],
        output_dtypes=[mx.float32],
    )[0]


def clamped_relu2_fast(
    x: mx.array, clamp_scale: float, *, routed: bool = True
) -> mx.array:
    """Only Humming's routed experts round the clamp before squaring."""
    total = x.size
    if mx.default_device() != mx.gpu or total == 0:
        clamped = clamp_scale * mx.tanh(x.astype(mx.float32) / clamp_scale)
        if routed:
            clamped = clamped.astype(x.dtype)
        relu = mx.maximum(clamped, 0)
        return (relu * relu).astype(x.dtype)

    kernel = _get_kernel(
        "ml5_clamped_relu2",
        ["x", "clamp_scale"],
        ["out"],
        _CLAMPED_RELU2_SOURCE,
    )
    tg = 256
    grid_x = ((total + tg - 1) // tg) * tg
    (out,) = kernel(
        inputs=[
            mx.contiguous(x.reshape(-1)),
            mx.array([clamp_scale], dtype=mx.float32),
        ],
        template=[("T_IO", x.dtype), ("ROUTED", routed)],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(total,)],
        output_dtypes=[x.dtype],
    )
    return out.reshape(x.shape)


def route_topk(
    logits: mx.array,
    bias: mx.array | None,
    *,
    top_k: int,
    softmax: bool,
    bias_in_logits: bool,
    normalize: bool,
    scale: float,
) -> tuple[mx.array, mx.array]:
    """Fused router scoring, biased top-k selection and weight normalization.

    Returns uint32 expert indices and float32 weights, both ``(..., top_k)``,
    in descending selection-key order.
    """
    num_experts = logits.shape[-1]
    rows = logits.size // num_experts
    if bias is None:
        bias_mode = 0
        bias = mx.zeros((1,), dtype=mx.float32)
    else:
        bias_mode = 1 if bias_in_logits else 2
    kernel = _get_kernel(
        "ml5_route_topk",
        ["logits", "bias", "scale"],
        ["inds", "weights"],
        _ROUTE_TOPK_SOURCE,
    )
    tg = 256
    inds, weights = kernel(
        inputs=[
            logits.reshape(rows, num_experts),
            bias.astype(mx.float32),
            mx.array([scale], dtype=mx.float32),
        ],
        template=[
            ("E", num_experts),
            ("K", top_k),
            ("TG", tg),
            ("SOFTMAX", softmax),
            ("BIAS_MODE", bias_mode),
            ("NORM", normalize),
        ],
        grid=(tg, rows, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(rows, top_k), (rows, top_k)],
        output_dtypes=[mx.uint32, mx.float32],
    )
    lead = logits.shape[:-1]
    return inds.reshape(*lead, top_k), weights.reshape(*lead, top_k)


def mxfp4_switch_mlp(
    x: mx.array,
    indices: mx.array,
    weights: mx.array,
    w1: mx.array,
    s1: mx.array,
    w2: mx.array,
    s2: mx.array,
    clamp_scale: float,
) -> mx.array:
    """Router-weighted sum of MXFP4 clamped-ReLU2 experts, for a few tokens.

    ``x`` is ``(..., D)``, ``indices`` and ``weights`` are ``(..., K)`` with
    ``K <= 32``. ``w1``/``s1`` hold the packed ``(E, N, D)`` up projection and
    ``w2``/``s2`` the ``(E, D, N)`` down projection. Returns ``(..., D)``.
    """
    dim = x.shape[-1]
    top_k = indices.shape[-1]
    rows = x.size // dim
    pairs = rows * top_k
    hidden = w1.shape[1]
    flat_inds = indices.reshape(pairs).astype(mx.uint32)

    up = _get_kernel(
        "ml5_mxfp4_expert_up_act",
        ["x", "inds", "w", "s", "clamp_scale"],
        ["h"],
        _MXFP4_EXPERT_UP_ACT_SOURCE,
        _MXFP4_HEADER,
    )
    up_rows, up_simdgroups = 2, 8
    (h,) = up(
        inputs=[
            x.reshape(rows, dim),
            flat_inds,
            w1,
            s1,
            mx.array([clamp_scale], dtype=mx.float32),
        ],
        template=[
            ("T_IO", x.dtype),
            ("IN", dim),
            ("N", hidden),
            ("K", top_k),
            ("R", up_rows),
            ("SG", up_simdgroups),
        ],
        grid=(32, hidden // up_rows, pairs),
        threadgroup=(32, up_simdgroups, 1),
        output_shapes=[(pairs, hidden)],
        output_dtypes=[x.dtype],
    )

    down = _get_kernel(
        "ml5_mxfp4_expert_down_combine",
        ["h", "inds", "weights", "w", "s"],
        ["y"],
        _MXFP4_EXPERT_DOWN_COMBINE_SOURCE,
        _MXFP4_HEADER,
    )
    down_rows = 4
    combined: list[mx.array] = down(
        inputs=[h, flat_inds, weights.reshape(pairs), w2, s2],
        template=[
            ("T_IO", x.dtype),
            ("IN", hidden),
            ("L", dim),
            ("K", top_k),
            ("R", down_rows),
        ],
        grid=(32, top_k * dim // down_rows, rows),
        threadgroup=(32, top_k, 1),
        output_shapes=[(rows, dim)],
        output_dtypes=[x.dtype],
    )
    return combined[0].reshape(x.shape)


def indexer_scores_h4_d128(
    q_chunk: mx.array,
    k: mx.array,
    w_chunk: mx.array,
    q_offset: int,
    *,
    out_dtype: mx.Dtype,
    sentinel: float,
) -> mx.array:
    """Fused NoPE DSA indexer score kernel for H=4, D=128.

    Args:
        q_chunk: [B, lc, 4, 128]
        k: [B, 1, kv_len, 128]
        w_chunk: [B, lc, 4] (float32)
        q_offset: causal starting position of q_chunk[:, 0]
        out_dtype: bfloat16/float16 (for native topk) or float32
        sentinel: causal mask fill value (-1e30 for bf16/fp16, -inf for fp32)
    """
    batch, lc, n_heads, head_dim = q_chunk.shape
    kv_len = k.shape[2]
    assert n_heads == 4 and head_dim == 128
    kernel = _get_kernel(
        "ml5_indexer_scores_h4_d128",
        ["q", "k", "w", "q_offset", "sentinel"],
        ["out"],
        _INDEXER_SCORES_H4_D128_SOURCE,
    )
    n_tiles = (kv_len + 15) // 16
    (out,) = kernel(
        inputs=[
            mx.contiguous(q_chunk),
            mx.contiguous(k.squeeze(1)),
            mx.contiguous(w_chunk.astype(mx.float32)),
            mx.array([q_offset], dtype=mx.int32),
            mx.array([sentinel], dtype=mx.float32),
        ],
        template=[("T_IO", q_chunk.dtype), ("T_OUT", out_dtype)],
        grid=(32, n_tiles, batch * lc),
        threadgroup=(32, 1, 1),
        output_shapes=[(batch, lc, kv_len)],
        output_dtypes=[out_dtype],
    )
    return out
