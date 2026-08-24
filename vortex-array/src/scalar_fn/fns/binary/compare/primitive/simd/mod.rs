// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Explicit SIMD primitive comparison kernels that write bitmap words directly.
//!
//! Safe entry points validate input and output bounds before invoking AVX2 or AVX-512. The
//! explicit kernels handle complete bitmap words, while a scalar tail handles remaining rows.
//! Other architectures and x86-64 CPUs without AVX2 return to the caller's portable fallback.

#[cfg(not(target_arch = "x86_64"))]
mod portable;
#[cfg(target_arch = "x86_64")]
mod x86;

use vortex_buffer::BitBuffer;
#[cfg(target_arch = "x86_64")]
use vortex_buffer::BufferMut;

use crate::dtype::NativePType;
#[cfg(target_arch = "x86_64")]
use crate::scalar_fn::fns::binary::compare::bit_buffer_from_words;
use crate::scalar_fn::fns::operators::CompareOperator;

/// Compare two slices with the widest available explicit SIMD kernel.
///
/// Returns `None` outside x86-64 and when the current x86-64 CPU does not support AVX2.
#[cfg(target_arch = "x86_64")]
pub(super) fn try_compare_slices<T: SimdCompare>(
    lhs: &[T],
    rhs: &[T],
    op: CompareOperator,
) -> Option<BitBuffer> {
    assert!(
        lhs.len() == rhs.len(),
        "primitive comparison inputs must have equal lengths, got {} and {}",
        lhs.len(),
        rhs.len()
    );

    try_compare_inputs(
        PrimitiveInput::Slice(lhs),
        PrimitiveInput::Slice(rhs),
        op,
        lhs.len(),
    )
}

#[cfg(not(target_arch = "x86_64"))]
/// Return control to the portable primitive comparison path outside x86-64.
pub(super) fn try_compare_slices<T: SimdCompare>(
    _lhs: &[T],
    _rhs: &[T],
    _op: CompareOperator,
) -> Option<BitBuffer> {
    None
}

/// Compare a slice with a constant using the widest available explicit SIMD kernel.
///
/// Returns `None` outside x86-64 and when the current x86-64 CPU does not support AVX2.
#[cfg(target_arch = "x86_64")]
pub(super) fn try_compare_slice_constant<T: SimdCompare>(
    values: &[T],
    constant: T,
    op: CompareOperator,
) -> Option<BitBuffer> {
    try_compare_inputs(
        PrimitiveInput::Slice(values),
        PrimitiveInput::Constant(constant),
        op,
        values.len(),
    )
}

#[cfg(not(target_arch = "x86_64"))]
/// Return control to the portable primitive comparison path outside x86-64.
pub(super) fn try_compare_slice_constant<T: SimdCompare>(
    _values: &[T],
    _constant: T,
    _op: CompareOperator,
) -> Option<BitBuffer> {
    None
}

#[cfg(target_arch = "x86_64")]
fn try_compare_inputs<T: SimdCompare>(
    lhs: PrimitiveInput<'_, T>,
    rhs: PrimitiveInput<'_, T>,
    op: CompareOperator,
    row_count: usize,
) -> Option<BitBuffer> {
    let detected = DetectedSimd::detect::<T>()?;
    let mut words = BufferMut::<u64>::zeroed(row_count.div_ceil(64));

    compare_into_words(detected, lhs, rhs, op, row_count, words.as_mut_slice());

    Some(bit_buffer_from_words(words, row_count))
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
enum PrimitiveInput<'a, T> {
    Slice(&'a [T]),
    Constant(T),
}

#[cfg(target_arch = "x86_64")]
impl<'a, T: NativePType> PrimitiveInput<'a, T> {
    fn assert_addresses_rows(self, side: &str, row_count: usize) {
        if let Self::Slice(values) = self {
            assert!(
                values.len() >= row_count,
                "{side} primitive comparison input must cover {row_count} rows, got {}",
                values.len()
            );
        }
    }

    /// Read one logical input row without checking its index.
    ///
    /// # Safety
    ///
    /// For [`Self::Slice`], `index` must be less than the slice length. A constant accepts every
    /// logical row index. Violating the slice requirement causes undefined behavior.
    unsafe fn get_unchecked(self, index: usize) -> T {
        match self {
            // SAFETY: forwarded from this method's contract.
            Self::Slice(values) => unsafe { *values.get_unchecked(index) },
            Self::Constant(value) => value,
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn compare_into_words<T: SimdCompare>(
    detected: DetectedSimd,
    lhs: PrimitiveInput<'_, T>,
    rhs: PrimitiveInput<'_, T>,
    op: CompareOperator,
    row_count: usize,
    words: &mut [u64],
) {
    let required_words = row_count.div_ceil(64);
    assert!(
        words.len() >= required_words,
        "primitive comparison output must contain {required_words} words, got {}",
        words.len()
    );
    lhs.assert_addresses_rows("left", row_count);
    rhs.assert_addresses_rows("right", row_count);

    let full_words = row_count / 64;
    let comparison = DenseComparison::new(lhs, rhs, op);
    detected.compare(comparison, &mut words[..full_words]);

    let remainder = row_count % 64;
    if remainder != 0 {
        let base = full_words * 64;
        words[full_words] = (0..remainder).fold(0, |packed, bit| {
            // SAFETY: `base + bit < row_count` for every tail lane.
            let lhs = unsafe { lhs.get_unchecked(base + bit) };
            // SAFETY: `base + bit < row_count` for every tail lane.
            let rhs = unsafe { rhs.get_unchecked(base + bit) };
            packed | ((super::apply_op(lhs, rhs, op) as u64) << bit)
        });
    }
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SimdLevel {
    /// AVX-512F, plus AVX-512BW when the physical type requires it.
    Avx512,

    /// AVX2.
    Avx2,
}

/// Proof that the current CPU supports one explicit SIMD implementation for a physical type.
///
/// Only the detection methods construct this token. An AVX-512 token also proves AVX-512BW support
/// when [`SimdCompare::REQUIRES_AVX512BW`] is true.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct DetectedSimd(SimdLevel);

#[cfg(target_arch = "x86_64")]
impl DetectedSimd {
    fn detect<T: SimdCompare>() -> Option<Self> {
        // Benchmark builds select from compile-time target features so the selected ISA is visible
        // to LLVM. Production builds retain runtime detection before any target-feature call.
        #[cfg(feature = "_test-harness")]
        let avx512_available = cfg!(target_feature = "avx512f")
            && (!T::REQUIRES_AVX512BW || cfg!(target_feature = "avx512bw"));
        #[cfg(not(feature = "_test-harness"))]
        let avx512_available = std::arch::is_x86_feature_detected!("avx512f")
            && (!T::REQUIRES_AVX512BW || std::arch::is_x86_feature_detected!("avx512bw"));

        if avx512_available {
            return Some(Self(SimdLevel::Avx512));
        }

        #[cfg(feature = "_test-harness")]
        let avx2_available = cfg!(target_feature = "avx2");
        #[cfg(not(feature = "_test-harness"))]
        let avx2_available = std::arch::is_x86_feature_detected!("avx2");

        avx2_available.then_some(Self(SimdLevel::Avx2))
    }

    #[cfg(test)]
    fn detect_runtime<T: SimdCompare>() -> Option<Self> {
        let avx512_available = std::arch::is_x86_feature_detected!("avx512f")
            && (!T::REQUIRES_AVX512BW || std::arch::is_x86_feature_detected!("avx512bw"));
        if avx512_available {
            return Some(Self(SimdLevel::Avx512));
        }

        std::arch::is_x86_feature_detected!("avx2").then_some(Self(SimdLevel::Avx2))
    }

    fn compare<T: SimdCompare>(self, comparison: DenseComparison<'_, T>, words: &mut [u64]) {
        match self.0 {
            SimdLevel::Avx512 => {
                // SAFETY: the detection methods prove the type's required AVX-512 features.
                // `compare_into_words` proves every slice covers these words.
                unsafe { T::compare_words_avx512(comparison, words) }
            }
            SimdLevel::Avx2 => {
                // SAFETY: the detection methods prove AVX2 support.
                // `compare_into_words` proves every slice covers these words.
                unsafe { T::compare_words_avx2(comparison, words) }
            }
        }
    }
}

/// An opaque, normalized comparison shape for explicit SIMD kernels.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
pub(super) struct DenseComparison<'a, T> {
    kind: DenseComparisonKind<'a, T>,
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
enum DenseComparisonKind<'a, T> {
    EqualArrays {
        lhs: &'a [T],
        rhs: &'a [T],
        invert: bool,
    },
    GreaterArrays {
        lhs: &'a [T],
        rhs: &'a [T],
        invert: bool,
    },
    EqualArrayConstant {
        values: &'a [T],
        constant: T,
        invert: bool,
    },
    GreaterArrayConstant {
        values: &'a [T],
        constant: T,
        invert: bool,
    },
    GreaterConstantArray {
        constant: T,
        values: &'a [T],
        invert: bool,
    },
}

#[cfg(target_arch = "x86_64")]
impl<'a, T: NativePType> DenseComparison<'a, T> {
    fn new(lhs: PrimitiveInput<'a, T>, rhs: PrimitiveInput<'a, T>, op: CompareOperator) -> Self {
        if let (PrimitiveInput::Constant(lhs), PrimitiveInput::Slice(rhs)) = (lhs, rhs) {
            return Self::new(
                PrimitiveInput::Slice(rhs),
                PrimitiveInput::Constant(lhs),
                op.swap(),
            );
        }

        let kind = match (lhs, rhs, op) {
            (PrimitiveInput::Slice(lhs), PrimitiveInput::Slice(rhs), CompareOperator::Eq) => {
                DenseComparisonKind::EqualArrays {
                    lhs,
                    rhs,
                    invert: false,
                }
            }
            (PrimitiveInput::Slice(lhs), PrimitiveInput::Slice(rhs), CompareOperator::NotEq) => {
                DenseComparisonKind::EqualArrays {
                    lhs,
                    rhs,
                    invert: true,
                }
            }
            (PrimitiveInput::Slice(lhs), PrimitiveInput::Slice(rhs), CompareOperator::Gt) => {
                DenseComparisonKind::GreaterArrays {
                    lhs,
                    rhs,
                    invert: false,
                }
            }
            (PrimitiveInput::Slice(lhs), PrimitiveInput::Slice(rhs), CompareOperator::Gte) => {
                DenseComparisonKind::GreaterArrays {
                    lhs: rhs,
                    rhs: lhs,
                    invert: true,
                }
            }
            (PrimitiveInput::Slice(lhs), PrimitiveInput::Slice(rhs), CompareOperator::Lt) => {
                DenseComparisonKind::GreaterArrays {
                    lhs: rhs,
                    rhs: lhs,
                    invert: false,
                }
            }
            (PrimitiveInput::Slice(lhs), PrimitiveInput::Slice(rhs), CompareOperator::Lte) => {
                DenseComparisonKind::GreaterArrays {
                    lhs,
                    rhs,
                    invert: true,
                }
            }
            (
                PrimitiveInput::Slice(values),
                PrimitiveInput::Constant(constant),
                CompareOperator::Eq,
            ) => DenseComparisonKind::EqualArrayConstant {
                values,
                constant,
                invert: false,
            },
            (
                PrimitiveInput::Slice(values),
                PrimitiveInput::Constant(constant),
                CompareOperator::NotEq,
            ) => DenseComparisonKind::EqualArrayConstant {
                values,
                constant,
                invert: true,
            },
            (
                PrimitiveInput::Slice(values),
                PrimitiveInput::Constant(constant),
                CompareOperator::Gt,
            ) => DenseComparisonKind::GreaterArrayConstant {
                values,
                constant,
                invert: false,
            },
            (
                PrimitiveInput::Slice(values),
                PrimitiveInput::Constant(constant),
                CompareOperator::Gte,
            ) => DenseComparisonKind::GreaterConstantArray {
                constant,
                values,
                invert: true,
            },
            (
                PrimitiveInput::Slice(values),
                PrimitiveInput::Constant(constant),
                CompareOperator::Lt,
            ) => DenseComparisonKind::GreaterConstantArray {
                constant,
                values,
                invert: false,
            },
            (
                PrimitiveInput::Slice(values),
                PrimitiveInput::Constant(constant),
                CompareOperator::Lte,
            ) => DenseComparisonKind::GreaterArrayConstant {
                values,
                constant,
                invert: true,
            },
            (PrimitiveInput::Constant(_), PrimitiveInput::Constant(_), _) => unreachable!(),
            (PrimitiveInput::Constant(_), PrimitiveInput::Slice(_), _) => unreachable!(),
        };

        Self { kind }
    }
}

/// Primitive types supported by explicit x86-64 kernels or the portable fallback.
pub(super) trait SimdCompare: NativePType {
    /// Whether this type's AVX-512 implementation also requires AVX-512BW.
    #[cfg(target_arch = "x86_64")]
    const REQUIRES_AVX512BW: bool;

    /// Compare complete 64-row chunks with AVX2 and write one bitmap word per chunk.
    ///
    /// # Safety
    ///
    /// The current CPU must support AVX2. Every slice in `comparison` must contain at least
    /// `words.len() * 64` elements. Violating either requirement causes undefined behavior.
    #[cfg(target_arch = "x86_64")]
    unsafe fn compare_words_avx2(comparison: DenseComparison<'_, Self>, words: &mut [u64]);

    /// Compare complete 64-row chunks with AVX-512 and write one bitmap word per chunk.
    ///
    /// # Safety
    ///
    /// The current CPU must support AVX-512F and, when [`Self::REQUIRES_AVX512BW`] is true,
    /// AVX-512BW. Every slice in `comparison` must contain at least `words.len() * 64` elements.
    /// Violating any requirement causes undefined behavior.
    #[cfg(target_arch = "x86_64")]
    unsafe fn compare_words_avx512(comparison: DenseComparison<'_, Self>, words: &mut [u64]);
}

#[cfg(all(test, target_arch = "x86_64"))]
#[allow(clippy::cast_possible_truncation)]
mod tests;
