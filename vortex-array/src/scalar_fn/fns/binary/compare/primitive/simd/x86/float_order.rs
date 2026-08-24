// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::arch::x86_64::*;

/// Convert f16 bits into signed integer keys with the same total ordering.
///
/// # Safety
///
/// The current CPU must support AVX2. Calling this function without AVX2 support causes
/// undefined behavior.
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn float_key_16(bits: __m256i) -> __m256i {
    let negative = _mm256_srai_epi16::<15>(bits);
    _mm256_xor_si256(bits, _mm256_srli_epi16::<1>(negative))
}

/// Convert f16 bits into signed integer keys with the same total ordering.
///
/// # Safety
///
/// The current CPU must support AVX-512F and AVX-512BW. Calling this function without both
/// features causes undefined behavior.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
pub(super) unsafe fn float_key_16_avx512(bits: __m512i) -> __m512i {
    let negative = _mm512_srai_epi16::<15>(bits);
    _mm512_xor_si512(bits, _mm512_srli_epi16::<1>(negative))
}

/// Convert f32 bits into signed integer keys with the same total ordering.
///
/// # Safety
///
/// The current CPU must support AVX2. Calling this function without AVX2 support causes
/// undefined behavior.
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn float_key_32(bits: __m256i) -> __m256i {
    let negative = _mm256_srai_epi32::<31>(bits);
    _mm256_xor_si256(bits, _mm256_srli_epi32::<1>(negative))
}

/// Convert f32 bits into signed integer keys with the same total ordering.
///
/// # Safety
///
/// The current CPU must support AVX-512F. Calling this function without AVX-512F support
/// causes undefined behavior.
#[target_feature(enable = "avx512f")]
#[inline]
pub(super) unsafe fn float_key_32_avx512(bits: __m512i) -> __m512i {
    let negative = _mm512_srai_epi32::<31>(bits);
    _mm512_xor_si512(bits, _mm512_srli_epi32::<1>(negative))
}

/// Convert f64 bits into signed integer keys with the same total ordering.
///
/// # Safety
///
/// The current CPU must support AVX2. Calling this function without AVX2 support causes
/// undefined behavior.
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn float_key_64(bits: __m256i) -> __m256i {
    let negative = _mm256_cmpgt_epi64(_mm256_setzero_si256(), bits);
    _mm256_xor_si256(bits, _mm256_srli_epi64::<1>(negative))
}

/// Convert f64 bits into signed integer keys with the same total ordering.
///
/// # Safety
///
/// The current CPU must support AVX-512F. Calling this function without AVX-512F support
/// causes undefined behavior.
#[target_feature(enable = "avx512f")]
#[inline]
pub(super) unsafe fn float_key_64_avx512(bits: __m512i) -> __m512i {
    let negative = _mm512_srai_epi64::<63>(bits);
    _mm512_xor_si512(bits, _mm512_srli_epi64::<1>(negative))
}
