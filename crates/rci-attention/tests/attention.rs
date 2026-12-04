//! Tests for rci-attention: RoPE fixtures, attention vs a naive
//! reference, causality, GQA head mapping, and KV cache behaviour.

use rci_attention::{
    KvCache, OnlineSoftmax, PagedKvCache, apply_rope, attend, attend_blocked, attend_blocked_into,
};

/// Max absolute difference between two slices.
fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

/// Deterministic xorshift64 PRNG (test-only; no extra dependency).
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    /// Uniform float in [-1, 1).
    fn next_f32(&mut self) -> f32 {
        let bits = self.next_u64() >> 40; // top 24 bits
        (bits as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    }
}

/// Naive attention reference: a separate code path from `attend`
/// (full score matrix, then softmax, then weighted sum).
fn naive_attend(
    q: &[f32],
    keys: &[f32],
    values: &[f32],
    positions: usize,
    head_dim: usize,
) -> Vec<f32> {
    let scale = 1.0 / (head_dim as f32).sqrt();
    // Full score matrix (one row: one query, so a Vec of scores).
    let mut scores: Vec<f32> = (0..positions)
        .map(|p| {
            let mut s = 0.0_f32;
            for j in 0..head_dim {
                s += q[j] * keys[p * head_dim + j];
            }
            s * scale
        })
        .collect();
    let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0_f32;
    for s in scores.iter_mut() {
        *s = (*s - max).exp();
        sum += *s;
    }
    let mut out = vec![0.0_f32; head_dim];
    for p in 0..positions {
        let w = scores[p] / sum;
        for j in 0..head_dim {
            out[j] += w * values[p * head_dim + j];
        }
    }
    out
}

// ---------------------------------------------------------------- RoPE

#[test]
fn rope_hand_computed_head_dim_4_pos_1() {
    // theta = 10000, head_dim = 4, pos = 1.
    // Pair 0: angle = 1 * 10000^0 = 1 rad.
    //   cos(1) = 0.5403023058681398, sin(1) = 0.8414709848078965.
    // Pair 1: angle = 1 * 10000^(-2/4) = 0.01 rad.
    //   cos(0.01) = 0.9999500004166653, sin(0.01) = 0.009999833334166664.
    // q = [1, 2, 3, 4]:
    //   pair 0: (1*cos1 - 2*sin1, 1*sin1 + 2*cos1)
    //   pair 1: (3*cos0.01 - 4*sin0.01, 3*sin0.01 + 4*cos0.01)
    // k = [0.5, -1, 2, 0]: same angles.
    let mut q = [1.0_f32, 2.0, 3.0, 4.0];
    let mut k = [0.5_f32, -1.0, 2.0, 0.0];
    apply_rope(&mut q, &mut k, 1, 10000.0, 4).unwrap();
    let expected_q = [-1.1426397_f32, 1.9220756, 2.9598507, 4.0297995];
    let expected_k = [1.1116221_f32, -0.11956681, 1.9999, 0.019999667];
    assert!(max_abs_diff(&q, &expected_q) <= 1e-6, "q = {q:?}");
    assert!(max_abs_diff(&k, &expected_k) <= 1e-6, "k = {k:?}");
}

#[test]
fn rope_pos_0_is_identity() {
    let mut q = [1.0_f32, -2.0, 0.5, 3.25, -0.75, 2.5];
    let mut k = [-0.5_f32, 4.0, 1.5, -1.25, 0.25, -3.0];
    let q_before = q;
    let k_before = k;
    apply_rope(&mut q, &mut k, 0, 10000.0, 6).unwrap();
    assert_eq!(q, q_before);
    assert_eq!(k, k_before);
}

#[test]
fn rope_successive_pos_1_equals_pos_2() {
    // RoPE at pos p rotates by p * angle, so two pos-1 rotations
    // equal one pos-2 rotation (relative-angle property).
    let mut q_twice = [0.7_f32, -1.3, 2.1, 0.4];
    let mut k_twice = [1.9_f32, 0.2, -0.8, 1.1];
    let mut q_once = q_twice;
    let mut k_once = k_twice;
    apply_rope(&mut q_twice, &mut k_twice, 1, 10000.0, 4).unwrap();
    apply_rope(&mut q_twice, &mut k_twice, 1, 10000.0, 4).unwrap();
    apply_rope(&mut q_once, &mut k_once, 2, 10000.0, 4).unwrap();
    assert!(
        max_abs_diff(&q_twice, &q_once) <= 1e-6,
        "q {q_twice:?} vs {q_once:?}"
    );
    assert!(
        max_abs_diff(&k_twice, &k_once) <= 1e-6,
        "k {k_twice:?} vs {k_once:?}"
    );
}

#[test]
fn rope_preserves_pair_norms() {
    // A rotation preserves each pair's squared norm.
    let mut q = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let mut k = [0.5_f32; 8];
    apply_rope(&mut q, &mut k, 7, 10000.0, 8).unwrap();
    for i in 0..4 {
        let n = q[2 * i] * q[2 * i] + q[2 * i + 1] * q[2 * i + 1];
        let expected = [5.0_f32, 25.0, 61.0, 113.0][i];
        assert!((n - expected).abs() <= 1e-4, "pair {i} norm^2 = {n}");
    }
}

#[test]
fn rope_rejects_bad_inputs() {
    let mut q = [1.0_f32, 2.0, 3.0];
    let mut k = [1.0_f32, 2.0, 3.0];
    // Odd head_dim.
    assert!(apply_rope(&mut q, &mut k, 1, 10000.0, 3).is_err());
    // Zero head_dim.
    let mut empty_q: [f32; 0] = [];
    let mut empty_k: [f32; 0] = [];
    assert!(apply_rope(&mut empty_q, &mut empty_k, 1, 10000.0, 0).is_err());
    // Length mismatch with head_dim.
    let mut q4 = [1.0_f32; 4];
    let mut k2 = [1.0_f32; 2];
    assert!(apply_rope(&mut q4, &mut k2, 1, 10000.0, 4).is_err());
    // Non-positive / non-finite theta.
    let mut q4b = [1.0_f32; 4];
    let mut k4b = [1.0_f32; 4];
    assert!(apply_rope(&mut q4b, &mut k4b, 1, 0.0, 4).is_err());
    assert!(apply_rope(&mut q4b, &mut k4b, 1, -10000.0, 4).is_err());
    assert!(apply_rope(&mut q4b, &mut k4b, 1, f32::INFINITY, 4).is_err());
}

// ---------------------------------------------------------------- attend

#[test]
fn attend_matches_naive_reference() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    for (positions, head_dim) in [(1, 4), (3, 8), (5, 16), (9, 64), (16, 32)] {
        let q: Vec<f32> = (0..head_dim).map(|_| rng.next_f32()).collect();
        let keys: Vec<f32> = (0..positions * head_dim).map(|_| rng.next_f32()).collect();
        let values: Vec<f32> = (0..positions * head_dim).map(|_| rng.next_f32()).collect();
        let mut out = vec![0.0_f32; head_dim];
        attend(&q, &keys, &values, positions, head_dim, &mut out).unwrap();
        let expected = naive_attend(&q, &keys, &values, positions, head_dim);
        assert!(
            max_abs_diff(&out, &expected) <= 1e-5,
            "positions={positions} head_dim={head_dim}: max diff {}",
            max_abs_diff(&out, &expected)
        );
    }
}

#[test]
fn attend_single_position_returns_value_row() {
    // Softmax over one score is 1, so out must equal values[0].
    let q = [0.3_f32, -0.7, 1.2, 0.9];
    let keys = [2.0_f32, -1.0, 0.5, 0.25];
    let values = [0.1_f32, 0.2, 0.3, 0.4];
    let mut out = [0.0_f32; 4];
    attend(&q, &keys, &values, 1, 4, &mut out).unwrap();
    assert!(max_abs_diff(&out, &values) <= 1e-6);
}

#[test]
fn attend_is_causal_future_rows_ignored() {
    // Future positions present in the KV cache but not passed to
    // `attend` (only rows 0..=pos are gathered) must give the same
    // result as a cache holding only the past rows.
    let mut rng = Rng(0x1234_5678_ABCD_EF01);
    let head_dim = 8;
    let past = 3;
    let total = 6;
    let q: Vec<f32> = (0..head_dim).map(|_| rng.next_f32()).collect();

    // Cache with future positions present.
    let mut full = KvCache::new(1, total, 1, head_dim).unwrap();
    // Cache with only the past positions.
    let mut trunc = KvCache::new(1, total, 1, head_dim).unwrap();
    for p in 0..total {
        let k: Vec<f32> = (0..head_dim).map(|_| rng.next_f32()).collect();
        let v: Vec<f32> = (0..head_dim).map(|_| rng.next_f32()).collect();
        full.append(0, p, &k, &v).unwrap();
        if p < past {
            trunc.append(0, p, &k, &v).unwrap();
        }
    }
    let gather = |cache: &KvCache, rows: usize| -> (Vec<f32>, Vec<f32>) {
        let mut keys = Vec::with_capacity(rows * head_dim);
        let mut values = Vec::with_capacity(rows * head_dim);
        for p in 0..rows {
            keys.extend_from_slice(cache.k_row(0, p, 0).unwrap());
            values.extend_from_slice(cache.v_row(0, p, 0).unwrap());
        }
        (keys, values)
    };
    let (keys_full, values_full) = gather(&full, past);
    let (keys_trunc, values_trunc) = gather(&trunc, past);
    assert_eq!(keys_full, keys_trunc);
    assert_eq!(values_full, values_trunc);
    let mut out_full = vec![0.0_f32; head_dim];
    attend(&q, &keys_full, &values_full, past, head_dim, &mut out_full).unwrap();
    let mut out_trunc = vec![0.0_f32; head_dim];
    attend(
        &q,
        &keys_trunc,
        &values_trunc,
        past,
        head_dim,
        &mut out_trunc,
    )
    .unwrap();
    assert_eq!(out_full, out_trunc);
    // Sanity: the future rows really are in the full cache.
    assert_eq!(full.positions(0), total);
    assert!(full.k_row(0, total - 1, 0).is_some());
}

// ------------------------------------------------- attend_blocked (M5 Slice 4)

/// Contiguous K/V, block by block: `attend_blocked` must
/// match `attend` (the oracle) for every block size,
/// including block 1 (one position per block) and block
/// sizes larger than the sequence.
#[test]
fn attend_blocked_matches_attend_for_every_block_size() {
    let mut rng = Rng(0xB10C_0001_5EED_0001);
    for (positions, head_dim) in [(1, 4), (3, 8), (17, 64), (65, 32), (129, 64)] {
        let q: Vec<f32> = (0..head_dim).map(|_| rng.next_f32()).collect();
        let keys: Vec<f32> = (0..positions * head_dim).map(|_| rng.next_f32()).collect();
        let values: Vec<f32> = (0..positions * head_dim).map(|_| rng.next_f32()).collect();
        let mut want = vec![0.0_f32; head_dim];
        attend(&q, &keys, &values, positions, head_dim, &mut want).unwrap();
        for block in [1, 2, 8, 64, 129, 512] {
            let mut out = vec![0.0_f32; head_dim];
            attend_blocked(
                &q, &keys, 0, &values, 0, head_dim, positions, head_dim, block, &mut out,
            )
            .unwrap();
            assert!(
                max_abs_diff(&out, &want) <= 1e-5,
                "positions={positions} head_dim={head_dim} block={block}: max diff {}",
                max_abs_diff(&out, &want)
            );
        }
    }
}

/// Strided K/V (the KV-cache layout: 4 KV heads, head 2's
/// rows strided by `kv_heads * head_dim`) must match the
/// gathered contiguous form, and the future positions in
/// the same store must not affect the result.
#[test]
fn attend_blocked_matches_attend_strided_cache_layout() {
    let mut rng = Rng(0xB10C_0002_5EED_0002);
    let (kv_heads, head_dim, total) = (4_usize, 64_usize, 40_usize);
    let past = 17_usize;
    let mut cache = KvCache::new(1, total, kv_heads, head_dim).unwrap();
    for p in 0..total {
        let k: Vec<f32> = (0..kv_heads * head_dim).map(|_| rng.next_f32()).collect();
        let v: Vec<f32> = (0..kv_heads * head_dim).map(|_| rng.next_f32()).collect();
        cache.append(0, p, &k, &v).unwrap();
    }
    let q: Vec<f32> = (0..head_dim).map(|_| rng.next_f32()).collect();
    // Head 2, strided straight from the cache.
    let k_layer = cache.k_layer(0).unwrap();
    let v_layer = cache.v_layer(0).unwrap();
    let stride = kv_heads * head_dim;
    let start = 2 * head_dim;
    let mut blocked = vec![0.0_f32; head_dim];
    attend_blocked(
        &q,
        k_layer,
        start,
        v_layer,
        start,
        stride,
        past,
        head_dim,
        8,
        &mut blocked,
    )
    .unwrap();
    // Same head, gathered contiguously, through `attend`.
    let mut keys = Vec::with_capacity(past * head_dim);
    let mut values = Vec::with_capacity(past * head_dim);
    for p in 0..past {
        keys.extend_from_slice(cache.k_row(0, p, 2).unwrap());
        values.extend_from_slice(cache.v_row(0, p, 2).unwrap());
    }
    let mut want = vec![0.0_f32; head_dim];
    attend(&q, &keys, &values, past, head_dim, &mut want).unwrap();
    assert!(
        max_abs_diff(&blocked, &want) <= 1e-5,
        "strided vs gathered max diff {}",
        max_abs_diff(&blocked, &want)
    );
    // Deterministic: a second call gives identical output.
    let mut again = vec![0.0_f32; head_dim];
    attend_blocked(
        &q, k_layer, start, v_layer, start, stride, past, head_dim, 8, &mut again,
    )
    .unwrap();
    assert_eq!(blocked, again);
}

/// Large scores must not overflow the softmax: a query and
/// keys scaled by 50 give scores in the hundreds, where a
/// naive exp would overflow. The blocked form must match
/// `attend` there too.
#[test]
fn attend_blocked_matches_attend_large_scores() {
    let mut rng = Rng(0xB10C_0003_5EED_0003);
    let (positions, head_dim) = (33_usize, 64_usize);
    let q: Vec<f32> = (0..head_dim).map(|_| rng.next_f32() * 50.0).collect();
    let keys: Vec<f32> = (0..positions * head_dim)
        .map(|_| rng.next_f32() * 50.0)
        .collect();
    let values: Vec<f32> = (0..positions * head_dim).map(|_| rng.next_f32()).collect();
    let mut want = vec![0.0_f32; head_dim];
    attend(&q, &keys, &values, positions, head_dim, &mut want).unwrap();
    assert!(want.iter().all(|v| v.is_finite()));
    let mut out = vec![0.0_f32; head_dim];
    attend_blocked(
        &q, &keys, 0, &values, 0, head_dim, positions, head_dim, 8, &mut out,
    )
    .unwrap();
    assert!(out.iter().all(|v| v.is_finite()));
    assert!(
        max_abs_diff(&out, &want) <= 1e-4,
        "large-score max diff {}",
        max_abs_diff(&out, &want)
    );
}

#[test]
fn attend_blocked_rejects_bad_inputs() {
    let q = [1.0_f32; 4];
    let keys = [1.0_f32; 12];
    let values = [1.0_f32; 12];
    let mut out = [0.0_f32; 4];
    // Zero positions / head_dim / block.
    assert!(attend_blocked(&q, &keys, 0, &values, 0, 4, 0, 4, 8, &mut out).is_err());
    assert!(attend_blocked(&q, &[], 0, &[], 0, 4, 1, 0, 8, &mut []).is_err());
    assert!(attend_blocked(&q, &keys, 0, &values, 0, 4, 3, 4, 0, &mut out).is_err());
    // Stride smaller than head_dim (rows would overlap).
    assert!(attend_blocked(&q, &keys, 0, &values, 0, 2, 3, 4, 8, &mut out).is_err());
    // q / out wrong length.
    assert!(attend_blocked(&[1.0_f32; 3], &keys, 0, &values, 0, 4, 3, 4, 8, &mut out).is_err());
    assert!(attend_blocked(&q, &keys, 0, &values, 0, 4, 3, 4, 8, &mut [0.0_f32; 3]).is_err());
    // Store too short for the strided rows.
    assert!(attend_blocked(&q, &keys, 4, &values, 0, 4, 3, 4, 8, &mut out).is_err());
    assert!(attend_blocked(&q, &keys, 0, &values, 0, 4, 4, 4, 8, &mut out).is_err());
}

#[test]
fn attend_rejects_bad_inputs() {
    let q = [1.0_f32; 4];
    let keys = [1.0_f32; 12];
    let values = [1.0_f32; 12];
    let mut out = [0.0_f32; 4];
    // Zero positions.
    assert!(attend(&q, &keys, &values, 0, 4, &mut out).is_err());
    // Zero head_dim.
    assert!(attend(&[], &[], &[], 1, 0, &mut []).is_err());
    // q / out wrong length.
    assert!(attend(&[1.0_f32; 3], &keys, &values, 3, 4, &mut out).is_err());
    assert!(attend(&q, &keys, &values, 3, 4, &mut [0.0_f32; 3]).is_err());
    // keys / values wrong length.
    assert!(attend(&q, &[1.0_f32; 11], &values, 3, 4, &mut out).is_err());
    assert!(attend(&q, &keys, &[1.0_f32; 8], 3, 4, &mut out).is_err());
}

// ---------------------------------------------------------------- KvCache

#[test]
fn kv_cache_append_get_round_trip() {
    let mut cache = KvCache::new(2, 4, 2, 3).unwrap();
    assert_eq!(cache.layers(), 2);
    assert_eq!(cache.max_seq(), 4);
    assert_eq!(cache.kv_heads(), 2);
    assert_eq!(cache.head_dim(), 3);
    assert_eq!(cache.positions(0), 0);
    assert_eq!(cache.positions(1), 0);

    // Layer 0, pos 0: k = [1..6], v = [10..15]; head 0 is the
    // first 3 elements, head 1 the next 3.
    cache
        .append(
            0,
            0,
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            &[10.0, 11.0, 12.0, 13.0, 14.0, 15.0],
        )
        .unwrap();
    assert_eq!(cache.positions(0), 1);
    assert_eq!(cache.positions(1), 0);
    assert_eq!(cache.k_row(0, 0, 0), Some(&[1.0, 2.0, 3.0][..]));
    assert_eq!(cache.k_row(0, 0, 1), Some(&[4.0, 5.0, 6.0][..]));
    assert_eq!(cache.v_row(0, 0, 0), Some(&[10.0, 11.0, 12.0][..]));
    assert_eq!(cache.v_row(0, 0, 1), Some(&[13.0, 14.0, 15.0][..]));
    // Not-yet-appended position returns None.
    assert_eq!(cache.k_row(0, 1, 0), None);
    assert_eq!(cache.v_row(0, 1, 0), None);

    // Layer 1 is independent: its own position counter.
    cache.append(1, 0, &[7.0; 6], &[8.0; 6]).unwrap();
    assert_eq!(cache.positions(1), 1);
    assert_eq!(cache.k_row(1, 0, 1), Some(&[7.0, 7.0, 7.0][..]));
    // Layer 0 untouched by the layer-1 append.
    assert_eq!(cache.k_row(0, 0, 0), Some(&[1.0, 2.0, 3.0][..]));
}

#[test]
fn kv_cache_gqa_head_mapping_distinct_slices() {
    // 4 KV heads: each head's row must be a different slice of
    // the appended data (GQA head mapping reads via k_row/v_row).
    let mut cache = KvCache::new(1, 2, 4, 2).unwrap();
    let k: Vec<f32> = (0..8).map(|i| i as f32).collect();
    let v: Vec<f32> = (0..8).map(|i| 100.0 + i as f32).collect();
    cache.append(0, 0, &k, &v).unwrap();
    for h in 0..4 {
        assert_eq!(
            cache.k_row(0, 0, h),
            Some(&[(2 * h) as f32, (2 * h + 1) as f32][..])
        );
        assert_eq!(
            cache.v_row(0, 0, h),
            Some(&[100.0 + (2 * h) as f32, 101.0 + (2 * h) as f32][..])
        );
    }
    // Out-of-range head returns None.
    assert_eq!(cache.k_row(0, 0, 4), None);
    assert_eq!(cache.k_row(1, 0, 0), None);
}

#[test]
fn kv_cache_reset_clears() {
    let mut cache = KvCache::new(1, 4, 1, 2).unwrap();
    cache.append(0, 0, &[1.0, 2.0], &[3.0, 4.0]).unwrap();
    cache.append(0, 1, &[5.0, 6.0], &[7.0, 8.0]).unwrap();
    assert_eq!(cache.positions(0), 2);
    cache.reset();
    assert_eq!(cache.positions(0), 0);
    assert_eq!(cache.k_row(0, 0, 0), None);
    assert_eq!(cache.v_row(0, 0, 0), None);
    // Appendable again from position 0 after reset.
    cache.append(0, 0, &[9.0, 10.0], &[11.0, 12.0]).unwrap();
    assert_eq!(cache.k_row(0, 0, 0), Some(&[9.0, 10.0][..]));
}

#[test]
fn kv_cache_rejects_overflow_and_bad_appends() {
    let mut cache = KvCache::new(2, 2, 1, 2).unwrap();
    // Layer out of range.
    assert!(cache.append(2, 0, &[1.0, 2.0], &[3.0, 4.0]).is_err());
    // Wrong k/v lengths.
    assert!(cache.append(0, 0, &[1.0], &[3.0, 4.0]).is_err());
    assert!(cache.append(0, 0, &[1.0, 2.0], &[3.0]).is_err());
    // Gap: pos 1 before pos 0.
    assert!(cache.append(0, 1, &[1.0, 2.0], &[3.0, 4.0]).is_err());
    // Fill to capacity, then one more is an error (never silent
    // truncation).
    cache.append(0, 0, &[1.0, 2.0], &[3.0, 4.0]).unwrap();
    cache.append(0, 1, &[5.0, 6.0], &[7.0, 8.0]).unwrap();
    assert_eq!(cache.positions(0), 2);
    assert!(cache.append(0, 2, &[9.0, 10.0], &[11.0, 12.0]).is_err());
    // Re-appending an already-filled position is out of order.
    assert!(cache.append(0, 0, &[1.0, 2.0], &[3.0, 4.0]).is_err());
    // The filled rows are intact after the failed appends.
    assert_eq!(cache.k_row(0, 1, 0), Some(&[5.0, 6.0][..]));
}

#[test]
fn kv_cache_rejects_zero_dimensions() {
    assert!(KvCache::new(0, 4, 2, 3).is_err());
    assert!(KvCache::new(1, 0, 2, 3).is_err());
    assert!(KvCache::new(1, 4, 0, 3).is_err());
    assert!(KvCache::new(1, 4, 2, 0).is_err());
}

#[test]
fn kv_cache_rejects_capacity_overflow_without_allocating() {
    // Checked arithmetic must fail before any allocation attempt.
    assert!(KvCache::new(usize::MAX, 2, 1, 1).is_err());
    assert!(KvCache::new(1, usize::MAX, 2, 1).is_err());
    assert!(KvCache::new(1, usize::MAX / 2 + 1, 2, 2).is_err());
}

// ---------------------------------------------------------------- OnlineSoftmax / attend_blocked_into (M6 Slice 1)

#[test]
fn attend_blocked_into_matches_attend_across_chunks() {
    // One state, resumed across uneven chunks of positions,
    // equals `attend` over the whole sequence.
    let mut rng = Rng(0x6d36_3132_3334);
    for (positions, head_dim) in [(1, 4), (17, 8), (37, 64), (65, 32)] {
        let q: Vec<f32> = (0..head_dim).map(|_| rng.next_f32()).collect();
        let keys: Vec<f32> = (0..positions * head_dim).map(|_| rng.next_f32()).collect();
        let values: Vec<f32> = (0..positions * head_dim).map(|_| rng.next_f32()).collect();
        let mut expected = vec![0.0_f32; head_dim];
        attend(&q, &keys, &values, positions, head_dim, &mut expected).unwrap();

        // Chunks of 5, then 7, then the rest (covers a
        // mid-block resume and a final partial chunk).
        let mut state = OnlineSoftmax::new(head_dim);
        let mut done = 0;
        for chunk in [5, 7, usize::MAX] {
            let take = (positions - done).min(chunk);
            if take == 0 {
                break;
            }
            let k_off = done * head_dim;
            let v_off = done * head_dim;
            attend_blocked_into(
                &q,
                &keys[k_off..],
                0,
                &values[v_off..],
                0,
                head_dim,
                take,
                head_dim,
                4,
                &mut state,
            )
            .unwrap();
            done += take;
        }
        let mut out = vec![0.0_f32; head_dim];
        state.finish(&mut out).unwrap();
        assert!(
            max_abs_diff(&out, &expected) < 1e-5,
            "chunked resume differs for positions={positions} head_dim={head_dim}: {}",
            max_abs_diff(&out, &expected)
        );
    }
}

#[test]
fn attend_blocked_into_rejects_bad_inputs() {
    let q = [1.0_f32; 4];
    let keys = [1.0_f32; 12];
    let values = [1.0_f32; 12];
    let mut out = [0.0_f32; 4];
    // State created for the wrong head_dim.
    let mut wrong = OnlineSoftmax::new(8);
    assert!(attend_blocked_into(&q, &keys, 0, &values, 0, 4, 3, 4, 8, &mut wrong).is_err());
    // finish() on an empty state (no positions processed).
    let empty = OnlineSoftmax::new(4);
    assert!(empty.finish(&mut out).is_err());
    // finish() with the wrong output length.
    let mut state = OnlineSoftmax::new(4);
    attend_blocked_into(&q, &keys, 0, &values, 0, 4, 3, 4, 8, &mut state).unwrap();
    assert!(state.finish(&mut [0.0_f32; 3]).is_err());
    // Zero positions / block / head_dim, as in attend_blocked.
    let mut state = OnlineSoftmax::new(4);
    assert!(attend_blocked_into(&q, &keys, 0, &values, 0, 4, 0, 4, 8, &mut state).is_err());
    assert!(attend_blocked_into(&q, &keys, 0, &values, 0, 4, 3, 4, 0, &mut state).is_err());
}

// ---------------------------------------------------------------- PagedKvCache (M6 Slice 1)

/// Fill one layer of a dense and a paged cache with the same
/// deterministic rows, positions `0..count`.
fn fill_both(
    dense: &mut KvCache,
    paged: &mut PagedKvCache,
    layer: usize,
    count: usize,
    kv_heads: usize,
    head_dim: usize,
) {
    let mut rng = Rng(0x6d36_3536_3738 + layer as u64);
    let row = kv_heads * head_dim;
    for pos in 0..count {
        let k: Vec<f32> = (0..row).map(|_| rng.next_f32()).collect();
        let v: Vec<f32> = (0..row).map(|_| rng.next_f32()).collect();
        dense.append(layer, pos, &k, &v).unwrap();
        paged.append(layer, pos, &k, &v).unwrap();
    }
}

#[test]
fn paged_cache_matches_dense_cache_across_blocks() {
    // 37 positions cross the 16-position block boundary
    // twice (16, 32); 2 layers, 4 KV heads, head_dim 8.
    let (layers, max_seq, kv_heads, head_dim) = (2, 64, 4, 8);
    let mut dense = KvCache::new(layers, max_seq, kv_heads, head_dim).unwrap();
    let worst = layers * max_seq.div_ceil(16) * 2;
    let mut paged = PagedKvCache::new(layers, max_seq, kv_heads, head_dim, worst).unwrap();
    assert_eq!(paged.worst_case_blocks(), Some(worst));
    for layer in 0..layers {
        fill_both(&mut dense, &mut paged, layer, 37, kv_heads, head_dim);
        assert_eq!(paged.positions(layer), 37);
        assert_eq!(paged.block_positions(layer, 0), 16);
        assert_eq!(paged.block_positions(layer, 1), 16);
        assert_eq!(paged.block_positions(layer, 2), 5);
        assert_eq!(paged.block_positions(layer, 3), 0);
        for pos in 0..37 {
            for h in 0..kv_heads {
                assert_eq!(paged.k_row(layer, pos, h), dense.k_row(layer, pos, h));
                assert_eq!(paged.v_row(layer, pos, h), dense.v_row(layer, pos, h));
            }
        }
    }
    // 37 positions × 2 layers × 2 (K+V) = 12 blocks (3 per
    // layer per store: 16 + 16 + 5), not the 16 a dense cache
    // holds for the same two layers.
    assert_eq!(paged.allocated_blocks(), 12);
    assert_eq!(paged.peak_blocks(), 12);
    // Not-yet-appended positions and bad heads return None.
    assert_eq!(paged.k_row(0, 37, 0), None);
    assert_eq!(paged.k_row(0, 0, kv_heads), None);
    assert_eq!(paged.k_row(layers, 0, 0), None);
}

#[test]
fn paged_cache_attention_matches_attend() {
    // The model path: one OnlineSoftmax resumed across the
    // paged blocks, vs `attend` on gathered rows.
    let (layer, max_seq, kv_heads, head_dim) = (0, 64, 2, 8);
    let mut dense = KvCache::new(1, max_seq, kv_heads, head_dim).unwrap();
    let mut paged = PagedKvCache::new(1, max_seq, kv_heads, head_dim, 8).unwrap();
    fill_both(&mut dense, &mut paged, layer, 37, kv_heads, head_dim);
    let mut rng = Rng(0x6d36_3939_3131);
    let q: Vec<f32> = (0..head_dim).map(|_| rng.next_f32()).collect();
    // Gathered oracle: head 1's rows, positions 0..=36.
    let mut keys = Vec::with_capacity(37 * head_dim);
    let mut values = Vec::with_capacity(37 * head_dim);
    for pos in 0..37 {
        keys.extend_from_slice(dense.k_row(layer, pos, 1).unwrap());
        values.extend_from_slice(dense.v_row(layer, pos, 1).unwrap());
    }
    let mut expected = vec![0.0_f32; head_dim];
    attend(&q, &keys, &values, 37, head_dim, &mut expected).unwrap();

    let mut state = OnlineSoftmax::new(head_dim);
    let stride = kv_heads * head_dim;
    for b in 0..3 {
        let in_block = paged.block_positions(layer, b);
        let k_block = paged.k_block(layer, b).unwrap();
        let v_block = paged.v_block(layer, b).unwrap();
        attend_blocked_into(
            &q, k_block, head_dim, // kv_head 1
            v_block, head_dim, stride, in_block, head_dim, 64, &mut state,
        )
        .unwrap();
    }
    let mut out = vec![0.0_f32; head_dim];
    state.finish(&mut out).unwrap();
    assert!(
        max_abs_diff(&out, &expected) < 1e-5,
        "paged attention differs: {}",
        max_abs_diff(&out, &expected)
    );
}

#[test]
fn paged_cache_exhaustion_is_controlled() {
    // 1 layer, max_seq 64: 16 positions need 2 blocks (K+V).
    // Capacity 2 means position 16 has nowhere to go.
    let mut paged = PagedKvCache::new(1, 64, 2, 4, 2).unwrap();
    for pos in 0..16 {
        paged.append(0, pos, &[1.0; 8], &[2.0; 8]).unwrap();
    }
    assert_eq!(paged.allocated_blocks(), 2);
    let err = paged.append(0, 16, &[1.0; 8], &[2.0; 8]);
    assert!(err.is_err(), "append past pool capacity must fail");
    // The cache is still consistent: 16 positions, rows
    // readable, and the failed append left no half-state.
    assert_eq!(paged.positions(0), 16);
    assert_eq!(paged.k_row(0, 15, 1), Some(&[1.0; 4][..]));
    // Retrying after freeing (reset) works.
    paged.reset();
    assert_eq!(paged.allocated_blocks(), 0);
    assert_eq!(paged.positions(0), 0);
    paged.append(0, 0, &[3.0; 8], &[4.0; 8]).unwrap();
    assert_eq!(paged.k_row(0, 0, 0), Some(&[3.0; 4][..]));
}

#[test]
fn paged_cache_rejects_bad_inputs() {
    assert!(PagedKvCache::new(0, 64, 2, 4, 8).is_err());
    assert!(PagedKvCache::new(1, 0, 2, 4, 8).is_err());
    assert!(PagedKvCache::new(1, 64, 0, 4, 8).is_err());
    assert!(PagedKvCache::new(1, 64, 2, 0, 8).is_err());
    assert!(PagedKvCache::new(1, 64, 2, 4, 0).is_err());
    let mut paged = PagedKvCache::new(1, 64, 2, 4, 8).unwrap();
    // Out-of-order, gap, past max_seq, wrong row length.
    paged.append(0, 0, &[1.0; 8], &[2.0; 8]).unwrap();
    assert!(paged.append(0, 0, &[1.0; 8], &[2.0; 8]).is_err());
    assert!(paged.append(0, 2, &[1.0; 8], &[2.0; 8]).is_err());
    assert!(paged.append(0, 64, &[1.0; 8], &[2.0; 8]).is_err());
    assert!(paged.append(1, 1, &[1.0; 8], &[2.0; 8]).is_err());
    assert!(paged.append(0, 1, &[1.0; 4], &[2.0; 8]).is_err());
    assert!(paged.append(0, 1, &[1.0; 8], &[2.0; 4]).is_err());
}
