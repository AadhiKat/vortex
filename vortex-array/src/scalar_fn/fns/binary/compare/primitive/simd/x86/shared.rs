// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use half::f16;

pub(super) trait ToSignedBits {
    fn to_signed_bits(self) -> i64;
}

macro_rules! impl_integer_to_signed_bits {
    ($($t:ty),+ $(,)?) => {
        $(
            impl ToSignedBits for $t {
                fn to_signed_bits(self) -> i64 {
                    self as i64
                }
            }
        )+
    };
}

impl_integer_to_signed_bits!(i8, u8, i16, u16, i32, u32, i64, u64);

impl ToSignedBits for f16 {
    fn to_signed_bits(self) -> i64 {
        i64::from(self.to_bits())
    }
}

impl ToSignedBits for f32 {
    fn to_signed_bits(self) -> i64 {
        i64::from(self.to_bits())
    }
}

impl ToSignedBits for f64 {
    fn to_signed_bits(self) -> i64 {
        self.to_bits() as i64
    }
}

/// Pack the even bits of a 32-bit mask into the low 16 bits.
///
/// AVX2 produces one sign bit for each byte. A 16-bit comparison repeats each lane result in two
/// adjacent bytes, so the masks successively merge groups of 1, 2, 4, and 8 even-positioned bits.
#[inline(always)]
pub(super) fn compact_even_bits(mut mask: u32) -> u64 {
    mask &= 0x5555_5555;
    mask = (mask | (mask >> 1)) & 0x3333_3333;
    mask = (mask | (mask >> 2)) & 0x0f0f_0f0f;
    mask = (mask | (mask >> 4)) & 0x00ff_00ff;
    ((mask | (mask >> 8)) & 0x0000_ffff) as u64
}

macro_rules! load_or_broadcast {
    ($input:expr, $base:expr, $constant:literal, $load:ident, $set:ident, $vec:ty) => {{
        if $constant {
            // SAFETY: `dispatch_comparison` passes a pointer to a live local constant and consumes
            // it within the same macro expansion.
            $set(unsafe { *$input }.to_signed_bits() as _)
        } else {
            // SAFETY: each input covers `words.len() * 64` rows. The 8-, 16-, 32-, and 64-bit lane
            // loops stop before the loaded vector's last lane reaches that row count.
            unsafe { $load($input.add($base).cast::<$vec>()) }
        }
    }};
}

macro_rules! dispatch_comparison {
    ($comparison:expr, $words:expr, $compare:ident) => {
        match $comparison.kind {
            DenseComparisonKind::EqualArrays { lhs, rhs, invert } => {
                let invert = u64::from(invert).wrapping_neg();
                $compare!(
                    lhs: lhs.as_ptr(),
                    rhs: rhs.as_ptr(),
                    lhs_constant: false,
                    rhs_constant: false,
                    equal: true,
                    invert: invert,
                    words: $words,
                )
            }
            DenseComparisonKind::GreaterArrays { lhs, rhs, invert } => {
                let invert = u64::from(invert).wrapping_neg();
                $compare!(
                    lhs: lhs.as_ptr(),
                    rhs: rhs.as_ptr(),
                    lhs_constant: false,
                    rhs_constant: false,
                    equal: false,
                    invert: invert,
                    words: $words,
                )
            }
            DenseComparisonKind::EqualArrayConstant {
                values,
                constant,
                invert,
            } => {
                let invert = u64::from(invert).wrapping_neg();
                $compare!(
                    lhs: values.as_ptr(),
                    rhs: std::ptr::from_ref(&constant),
                    lhs_constant: false,
                    rhs_constant: true,
                    equal: true,
                    invert: invert,
                    words: $words,
                )
            }
            DenseComparisonKind::GreaterArrayConstant {
                values,
                constant,
                invert,
            } => {
                let invert = u64::from(invert).wrapping_neg();
                $compare!(
                    lhs: values.as_ptr(),
                    rhs: std::ptr::from_ref(&constant),
                    lhs_constant: false,
                    rhs_constant: true,
                    equal: false,
                    invert: invert,
                    words: $words,
                )
            }
            DenseComparisonKind::GreaterConstantArray {
                constant,
                values,
                invert,
            } => {
                let invert = u64::from(invert).wrapping_neg();
                $compare!(
                    lhs: std::ptr::from_ref(&constant),
                    rhs: values.as_ptr(),
                    lhs_constant: true,
                    rhs_constant: false,
                    equal: false,
                    invert: invert,
                    words: $words,
                )
            }
        }
    };
}

#[cfg(test)]
mod tests {
    use super::compact_even_bits;

    #[test]
    fn test_compact_even_bits_matches_scalar_reference() {
        for mask in [
            0,           // No bits are set.
            u32::MAX,    // All bits are set.
            0x5555_5555, // Every even bit is set.
            0xaaaa_aaaa, // Every odd bit is set.
            0xdead_beef, // An arbitrary mixture is set.
        ] {
            let expected =
                (0..16).fold(0, |packed, bit| packed | (((mask >> (bit * 2)) & 1) << bit));

            assert_eq!(
                compact_even_bits(mask),
                u64::from(expected),
                "mask={mask:#x}"
            );
        }
    }
}
