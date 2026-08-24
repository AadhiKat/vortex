// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::arch::x86_64::*;

use half::f16;

use super::super::DenseComparison;
use super::super::DenseComparisonKind;
use super::super::SimdCompare;
use super::float_order::float_key_16;
use super::float_order::float_key_16_avx512;
use super::shared::ToSignedBits;
use super::shared::compact_even_bits;

const GREATER_THAN: i32 = _MM_CMPINT_NLE;

macro_rules! impl_16 {
    ($t:ty, $unsigned:expr, $float:expr) => {
        #[allow(clippy::cast_possible_truncation)]
        impl SimdCompare for $t {
            const REQUIRES_AVX512BW: bool = true;

            #[target_feature(enable = "avx2")]
            unsafe fn compare_words_avx2(
                comparison: DenseComparison<'_, Self>,
                words: &mut [u64],
            ) {
                macro_rules! compare {
                    (
                        lhs: $lhs:expr,
                        rhs: $rhs:expr,
                        lhs_constant: $lhs_constant:literal,
                        rhs_constant: $rhs_constant:literal,
                        equal: $eq:literal,
                        invert: $invert:expr,
                        words: $words:expr,
                    ) => {{
                        let output = $words.as_mut_ptr().cast::<u16>();
                        for chunk in 0..($words.len() * 4) {
                            let offset = chunk * 16;
                            let lhs = load_or_broadcast!(
                                $lhs,
                                offset,
                                $lhs_constant,
                                _mm256_loadu_si256,
                                _mm256_set1_epi16,
                                __m256i
                            );
                            let rhs = load_or_broadcast!(
                                $rhs,
                                offset,
                                $rhs_constant,
                                _mm256_loadu_si256,
                                _mm256_set1_epi16,
                                __m256i
                            );
                            let mask = if $eq {
                                compact_even_bits(
                                    _mm256_movemask_epi8(_mm256_cmpeq_epi16(lhs, rhs)) as u32,
                                ) as u16
                            } else {
                                let (lhs, rhs) = if $float {
                                    // SAFETY: this method's target-feature contract includes
                                    // AVX2.
                                    unsafe { (float_key_16(lhs), float_key_16(rhs)) }
                                } else if $unsigned {
                                    let sign = _mm256_set1_epi16(i16::MIN);
                                    (
                                        _mm256_xor_si256(lhs, sign),
                                        _mm256_xor_si256(rhs, sign),
                                    )
                                } else {
                                    (lhs, rhs)
                                };
                                compact_even_bits(
                                    _mm256_movemask_epi8(_mm256_cmpgt_epi16(lhs, rhs)) as u32,
                                ) as u16
                            };

                            // SAFETY: each output value represents 16 rows. The caller
                            // provides four values for each complete 64-row output word.
                            unsafe { output.add(chunk).write(mask ^ ($invert as u16)) };
                        }
                    }};
                }

                dispatch_comparison!(comparison, words, compare);
            }

            #[target_feature(enable = "avx512f,avx512bw")]
            unsafe fn compare_words_avx512(
                comparison: DenseComparison<'_, Self>,
                words: &mut [u64],
            ) {
                macro_rules! compare {
                    (
                        lhs: $lhs:expr,
                        rhs: $rhs:expr,
                        lhs_constant: $lhs_constant:literal,
                        rhs_constant: $rhs_constant:literal,
                        equal: $eq:literal,
                        invert: $invert:expr,
                        words: $words:expr,
                    ) => {{
                        let output = $words.as_mut_ptr().cast::<u32>();
                        for chunk in 0..($words.len() * 2) {
                            let offset = chunk * 32;
                            let lhs = load_or_broadcast!(
                                $lhs,
                                offset,
                                $lhs_constant,
                                _mm512_loadu_si512,
                                _mm512_set1_epi16,
                                __m512i
                            );
                            let rhs = load_or_broadcast!(
                                $rhs,
                                offset,
                                $rhs_constant,
                                _mm512_loadu_si512,
                                _mm512_set1_epi16,
                                __m512i
                            );
                            let mask = if $eq {
                                _mm512_cmpeq_epi16_mask(lhs, rhs)
                            } else {
                                let (lhs, rhs) = if $float {
                                    // SAFETY: this method's target-feature contract includes
                                    // AVX-512BW.
                                    unsafe {
                                        (
                                            float_key_16_avx512(lhs),
                                            float_key_16_avx512(rhs),
                                        )
                                    }
                                } else {
                                    (lhs, rhs)
                                };
                                if $unsigned {
                                    _mm512_cmp_epu16_mask::<GREATER_THAN>(lhs, rhs)
                                } else {
                                    _mm512_cmp_epi16_mask::<GREATER_THAN>(lhs, rhs)
                                }
                            };

                            // SAFETY: each output value represents 32 rows. The caller
                            // provides two values for each complete 64-row output word.
                            unsafe { output.add(chunk).write(mask ^ ($invert as u32)) };
                        }
                    }};
                }

                dispatch_comparison!(comparison, words, compare);
            }
        }
    };
}

impl_16!(i16, false, false);
impl_16!(u16, true, false);
impl_16!(f16, false, true);
