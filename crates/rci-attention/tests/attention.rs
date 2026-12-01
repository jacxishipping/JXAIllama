//! Tests for rci-attention: RoPE fixtures, attention vs a naive
//! reference, causality, GQA head mapping, and KV cache behaviour.

use rci_attention::{KvCache, apply_rope, attend};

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
