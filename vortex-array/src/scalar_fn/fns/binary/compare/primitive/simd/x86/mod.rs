// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! x86-64 primitive comparison kernels grouped by physical lane width.
//!
//! Each lane module keeps a primitive type's AVX2 and AVX-512 implementations together because
//! both methods belong to one [`SimdCompare`] implementation. [`shared`] owns the load, broadcast,
//! and normalized-comparison macros used by every width. [`float_order`] owns the transformations
//! from IEEE bit patterns to signed integer keys with Vortex's total ordering.
//! Each kernel writes its mask instruction's natural chunk directly into LSB-first bitmap storage.
//!
//! [`SimdCompare`]: super::SimdCompare

#[macro_use]
mod shared;

mod float_order;

mod lanes_16;
mod lanes_32;
mod lanes_64;
mod lanes_8;
