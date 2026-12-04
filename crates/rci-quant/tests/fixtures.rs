//! Decode fixtures from an independent Python reference.
//!
//! `tests/fixtures/q8_0.json` and `q4_0.json` were generated
//! by `tests/fixtures/generate.py`, an implementation of the
//! ggml block layouts written from the GGML spec — not from
//! the Rust code. Each case is one 32-element block with the
//! exact IEEE-754 F32 result for every element (bit patterns
//! as hex, or `"nan"` where the result is NaN, e.g. an
//! infinite scale times a zero value). The Rust decoders
//! must match bit-for-bit.
//!
//! Regenerate with: `python3 tests/fixtures/generate.py`
//! (run from `crates/rci-quant`).

use rci_quant::{dequantize_q4_0, dequantize_q8_0};
use serde_json::Value;

fn hex_bytes(hex: &str) -> Vec<u8> {
    assert_eq!(hex.len() % 2, 0, "odd-length hex string");
    let mut out = Vec::with_capacity(hex.len() / 2);
    for pair in hex.as_bytes().chunks(2) {
        let hi = (pair[0] as char).to_digit(16).expect("hex digit");
        let lo = (pair[1] as char).to_digit(16).expect("hex digit");
        out.push(((hi << 4) | lo) as u8);
    }
    out
}

fn check_case(dtype: &str, case: &Value) {
    let label = case["label"].as_str().unwrap_or("?");
    let data = hex_bytes(case["data_hex"].as_str().expect("data_hex"));
    let expected = case["expected"].as_array().expect("expected");
    assert_eq!(expected.len(), 32, "{dtype} {label}: expected 32 values");
    let mut out = vec![0.0_f32; 32];
    match dtype {
        "Q8_0" => dequantize_q8_0(&data, &mut out).expect("decode Q8_0"),
        "Q4_0" => dequantize_q4_0(&data, &mut out).expect("decode Q4_0"),
        other => panic!("unknown fixture dtype {other}"),
    }
    for (i, want) in expected.iter().enumerate() {
        let want = want.as_str().expect("expected entry");
        if want == "nan" {
            assert!(
                out[i].is_nan(),
                "{dtype} {label}: element {i}: expected NaN, got {}",
                out[i]
            );
        } else {
            let bits = u32::from_str_radix(want.trim_start_matches("0x"), 16)
                .expect("expected F32 bit pattern");
            assert_eq!(
                out[i].to_bits(),
                bits,
                "{dtype} {label}: element {i}: got {:#010x}, expected {want}",
                out[i].to_bits()
            );
        }
    }
}

#[test]
fn q8_0_matches_python_reference() {
    let doc: Value =
        serde_json::from_str(include_str!("fixtures/q8_0.json")).expect("parse q8_0 fixtures");
    assert_eq!(doc["format"], 1);
    assert_eq!(doc["dtype"], "Q8_0");
    let cases = doc["cases"].as_array().expect("cases");
    assert!(!cases.is_empty(), "no Q8_0 fixture cases");
    for case in cases {
        check_case("Q8_0", case);
    }
}

#[test]
fn q4_0_matches_python_reference() {
    let doc: Value =
        serde_json::from_str(include_str!("fixtures/q4_0.json")).expect("parse q4_0 fixtures");
    assert_eq!(doc["format"], 1);
    assert_eq!(doc["dtype"], "Q4_0");
    let cases = doc["cases"].as_array().expect("cases");
    assert!(!cases.is_empty(), "no Q4_0 fixture cases");
    for case in cases {
        check_case("Q4_0", case);
    }
}
