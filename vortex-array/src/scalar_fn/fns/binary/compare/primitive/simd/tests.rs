// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt::Debug;

use half::f16;

use super::DenseComparison;
use super::DetectedSimd;
use super::PrimitiveInput;
use super::SimdCompare;
use super::SimdLevel;
use super::compare_into_words;
use crate::dtype::NativePType;
use crate::scalar_fn::fns::operators::CompareOperator;

const OPS: [CompareOperator; 6] = [
    CompareOperator::Eq,
    CompareOperator::NotEq,
    CompareOperator::Gt,
    CompareOperator::Gte,
    CompareOperator::Lt,
    CompareOperator::Lte,
];

#[cfg(feature = "_test-harness")]
#[test]
fn test_benchmark_dispatch_uses_compiled_features() {
    let expected_i64 = if cfg!(target_feature = "avx512f") {
        Some(SimdLevel::Avx512)
    } else if cfg!(target_feature = "avx2") {
        Some(SimdLevel::Avx2)
    } else {
        None
    };
    let expected_i8 = if cfg!(target_feature = "avx512f") && cfg!(target_feature = "avx512bw") {
        Some(SimdLevel::Avx512)
    } else if cfg!(target_feature = "avx2") {
        Some(SimdLevel::Avx2)
    } else {
        None
    };

    assert_eq!(
        DetectedSimd::detect::<i64>().map(|detected| detected.0),
        expected_i64
    );
    assert_eq!(
        DetectedSimd::detect::<i8>().map(|detected| detected.0),
        expected_i8
    );
}

fn input_at<T: NativePType>(input: PrimitiveInput<'_, T>, index: usize) -> T {
    match input {
        PrimitiveInput::Slice(values) => values[index],
        PrimitiveInput::Constant(value) => value,
    }
}

fn apply_reference<T: NativePType>(lhs: T, rhs: T, op: CompareOperator) -> bool {
    match op {
        CompareOperator::Eq => lhs.is_eq(rhs),
        CompareOperator::NotEq => !lhs.is_eq(rhs),
        CompareOperator::Gt => lhs.is_gt(rhs),
        CompareOperator::Gte => lhs.is_ge(rhs),
        CompareOperator::Lt => lhs.is_lt(rhs),
        CompareOperator::Lte => lhs.is_le(rhs),
    }
}

fn expected_word<T: NativePType>(
    lhs: PrimitiveInput<'_, T>,
    rhs: PrimitiveInput<'_, T>,
    op: CompareOperator,
) -> u64 {
    (0..64).fold(0, |word, bit| {
        let lhs = input_at(lhs, bit);
        let rhs = input_at(rhs, bit);

        word | ((apply_reference(lhs, rhs, op) as u64) << bit)
    })
}

fn assert_simd_matches_scalar<T>(lhs: &[T; 64], rhs: &[T; 64])
where
    T: SimdCompare + Debug,
{
    let shapes = [
        (
            "array-array",
            PrimitiveInput::Slice(lhs),
            PrimitiveInput::Slice(rhs),
        ),
        (
            "array-constant",
            PrimitiveInput::Slice(lhs),
            PrimitiveInput::Constant(rhs[7]),
        ),
        (
            "constant-array",
            PrimitiveInput::Constant(lhs[11]),
            PrimitiveInput::Slice(rhs),
        ),
    ];

    for op in OPS {
        for (shape, lhs, rhs) in shapes {
            let expected = expected_word(lhs, rhs, op);
            let comparison = DenseComparison::new(lhs, rhs, op);
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: runtime detection proves AVX2 support, and the inputs cover 64 rows.
                let mut actual = [0];
                unsafe { T::compare_words_avx2(comparison, &mut actual) };
                assert_eq!(actual[0], expected, "AVX2 shape={shape} op={op:?}");
            }
            if std::arch::is_x86_feature_detected!("avx512f")
                && (!T::REQUIRES_AVX512BW || std::arch::is_x86_feature_detected!("avx512bw"))
            {
                // SAFETY: runtime detection proves the type's required AVX-512 features, and
                // the inputs cover 64 rows.
                let mut actual = [0];
                unsafe { T::compare_words_avx512(comparison, &mut actual) };
                assert_eq!(actual[0], expected, "AVX-512 shape={shape} op={op:?}");
            }
        }
    }

    assert_word_loop_matches_scalar(lhs, rhs);
}

fn assert_word_loop_matches_scalar<T>(lhs_seed: &[T; 64], rhs_seed: &[T; 64])
where
    T: SimdCompare + Debug,
{
    let Some(detected) = DetectedSimd::detect_runtime::<T>() else {
        return;
    };

    for len in [
        0,   // Empty input.
        1,   // One scalar tail lane.
        7,   // One lane before an eight-row mask chunk.
        8,   // One complete eight-row mask chunk.
        9,   // One lane after an eight-row mask chunk.
        63,  // One lane before a complete bitmap word.
        64,  // One complete bitmap word.
        65,  // One lane after a complete bitmap word.
        129, // Two complete bitmap words and one tail lane.
    ] {
        let lhs_values = lhs_seed
            .iter()
            .copied()
            .cycle()
            .take(len)
            .collect::<Vec<_>>();
        let rhs_values = rhs_seed
            .iter()
            .copied()
            .cycle()
            .take(len)
            .collect::<Vec<_>>();
        let shapes = [
            (
                "array-array",
                PrimitiveInput::Slice(lhs_values.as_slice()),
                PrimitiveInput::Slice(rhs_values.as_slice()),
            ),
            (
                "array-constant",
                PrimitiveInput::Slice(lhs_values.as_slice()),
                PrimitiveInput::Constant(rhs_seed[7]),
            ),
            (
                "constant-array",
                PrimitiveInput::Constant(lhs_seed[11]),
                PrimitiveInput::Slice(rhs_values.as_slice()),
            ),
        ];

        for op in OPS {
            for (shape, lhs, rhs) in shapes {
                let mut actual = vec![u64::MAX; len.div_ceil(64)];
                compare_into_words(detected, lhs, rhs, op, len, &mut actual);

                let mut expected = vec![0; len.div_ceil(64)];
                for index in 0..len {
                    let lhs = input_at(lhs, index);
                    let rhs = input_at(rhs, index);
                    expected[index / 64] |= (apply_reference(lhs, rhs, op) as u64) << (index % 64);
                }

                assert_eq!(
                    actual, expected,
                    "word loop ISA={:?} shape={shape} len={len} op={op:?}",
                    detected.0
                );
            }
        }
    }
}

#[test]
fn test_u8_masks_match_scalar() {
    let lhs = std::array::from_fn(|index| (index as u8).wrapping_mul(37));
    let rhs = std::array::from_fn(|index| (index as u8).wrapping_mul(19).wrapping_add(127));
    assert_simd_matches_scalar(&lhs, &rhs);
}

#[test]
fn test_i8_masks_match_scalar() {
    let lhs = std::array::from_fn(|index| (index as i8).wrapping_mul(37));
    let rhs = std::array::from_fn(|index| (index as i8).wrapping_mul(-19).wrapping_add(63));
    assert_simd_matches_scalar(&lhs, &rhs);
}

#[test]
fn test_signed_16_masks_match_scalar() {
    let lhs = std::array::from_fn(|index| (index as i16).wrapping_mul(i16::MAX / 31));
    let rhs = std::array::from_fn(|index| (index as i16).wrapping_mul(i16::MIN / 29));
    assert_simd_matches_scalar(&lhs, &rhs);
}

#[test]
fn test_unsigned_16_masks_match_scalar() {
    let lhs = std::array::from_fn(|index| (index as u16).wrapping_mul(u16::MAX / 31));
    let rhs = std::array::from_fn(|index| (index as u16).wrapping_mul(u16::MAX / 29));
    assert_simd_matches_scalar(&lhs, &rhs);
}

#[test]
fn test_signed_32_masks_match_scalar() {
    let lhs = std::array::from_fn(|index| (index as i32).wrapping_mul(i32::MAX / 31));
    let rhs = std::array::from_fn(|index| (index as i32).wrapping_mul(i32::MIN / 29));
    assert_simd_matches_scalar(&lhs, &rhs);
}

#[test]
fn test_unsigned_32_masks_match_scalar() {
    let lhs = std::array::from_fn(|index| (index as u32).wrapping_mul(u32::MAX / 31));
    let rhs = std::array::from_fn(|index| (index as u32).wrapping_mul(u32::MAX / 29));
    assert_simd_matches_scalar(&lhs, &rhs);
}

#[test]
fn test_signed_64_masks_match_scalar() {
    let lhs = std::array::from_fn(|index| (index as i64).wrapping_mul(i64::MAX / 31));
    let rhs = std::array::from_fn(|index| (index as i64).wrapping_mul(i64::MIN / 29));
    assert_simd_matches_scalar(&lhs, &rhs);
}

#[test]
fn test_unsigned_64_masks_match_scalar() {
    let lhs = std::array::from_fn(|index| (index as u64).wrapping_mul(u64::MAX / 31));
    let rhs = std::array::from_fn(|index| (index as u64).wrapping_mul(u64::MAX / 29));
    assert_simd_matches_scalar(&lhs, &rhs);
}

#[test]
fn test_float_64_total_order_masks_match_scalar() {
    const BITS: [u64; 16] = [
        0xfff8_0000_0000_0001, // Negative quiet NaN with a payload.
        0xfff0_0000_0000_0000, // Negative infinity.
        0xbff0_0000_0000_0000, // Negative one.
        0x8000_0000_0000_0001, // Negative minimum subnormal.
        0x8000_0000_0000_0000, // Negative zero.
        0x0000_0000_0000_0000, // Positive zero.
        0x0000_0000_0000_0001, // Positive minimum subnormal.
        0x3ff0_0000_0000_0000, // Positive one.
        0x7ff0_0000_0000_0000, // Positive infinity.
        0x7ff8_0000_0000_0000, // Positive quiet NaN.
        0x7ff8_0000_0000_0001, // Positive quiet NaN with a payload.
        0x7fff_ffff_ffff_ffff, // Positive NaN with the maximum payload.
        0xfff8_0000_0000_0000, // Negative quiet NaN.
        0x4000_0000_0000_0000, // Positive two.
        0xc000_0000_0000_0000, // Negative two.
        0x3fe0_0000_0000_0000, // Positive one half.
    ];
    let lhs = std::array::from_fn(|index| f64::from_bits(BITS[index % BITS.len()]));
    let rhs = std::array::from_fn(|index| f64::from_bits(BITS[(index * 7 + 3) % BITS.len()]));
    assert_simd_matches_scalar(&lhs, &rhs);
}

#[test]
fn test_float_16_total_order_masks_match_scalar() {
    const BITS: [u16; 16] = [
        0xfe01, // Negative quiet NaN with a payload.
        0xfc00, // Negative infinity.
        0xbc00, // Negative one.
        0x8001, // Negative minimum subnormal.
        0x8000, // Negative zero.
        0x0000, // Positive zero.
        0x0001, // Positive minimum subnormal.
        0x3c00, // Positive one.
        0x7c00, // Positive infinity.
        0x7e00, // Positive quiet NaN.
        0x7e01, // Positive quiet NaN with a payload.
        0x7fff, // Positive NaN with the maximum payload.
        0xfe00, // Negative quiet NaN.
        0x4000, // Positive two.
        0xc000, // Negative two.
        0x3800, // Positive one half.
    ];
    let lhs = std::array::from_fn(|index| f16::from_bits(BITS[index % BITS.len()]));
    let rhs = std::array::from_fn(|index| f16::from_bits(BITS[(index * 7 + 3) % BITS.len()]));
    assert_simd_matches_scalar(&lhs, &rhs);
}

#[test]
fn test_float_32_total_order_masks_match_scalar() {
    const BITS: [u32; 16] = [
        0xffc0_0001, // Negative quiet NaN with a payload.
        0xff80_0000, // Negative infinity.
        0xbf80_0000, // Negative one.
        0x8000_0001, // Negative minimum subnormal.
        0x8000_0000, // Negative zero.
        0x0000_0000, // Positive zero.
        0x0000_0001, // Positive minimum subnormal.
        0x3f80_0000, // Positive one.
        0x7f80_0000, // Positive infinity.
        0x7fc0_0000, // Positive quiet NaN.
        0x7fc0_0001, // Positive quiet NaN with a payload.
        0x7fff_ffff, // Positive NaN with the maximum payload.
        0xffc0_0000, // Negative quiet NaN.
        0x4000_0000, // Positive two.
        0xc000_0000, // Negative two.
        0x3f00_0000, // Positive one half.
    ];
    let lhs = std::array::from_fn(|index| f32::from_bits(BITS[index % BITS.len()]));
    let rhs = std::array::from_fn(|index| f32::from_bits(BITS[(index * 7 + 3) % BITS.len()]));
    assert_simd_matches_scalar(&lhs, &rhs);
}
