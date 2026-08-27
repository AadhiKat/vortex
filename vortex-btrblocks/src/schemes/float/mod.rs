// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Float compression schemes.

mod alp;
mod alprd;
mod quant_v2;
mod rle;
mod sparse;

#[cfg(feature = "pco")]
mod pco;

pub use alp::ALPScheme;
pub use alprd::ALPRDScheme;
#[cfg(feature = "pco")]
pub use pco::PcoScheme;
pub use quant_v2::FloatQuantV2;
pub use quant_v2::FloatQuantV2Array;
pub use quant_v2::FloatQuantV2Scheme;
pub use quant_v2::FloatQuantV2Slots;
pub use quant_v2::QuantMode;
pub use quant_v2::float_quant_v2_encode;
pub use quant_v2::float_quant_v2_encode_counts;
pub use rle::FloatRLEScheme;
pub use sparse::NullDominatedSparseScheme;
// Re-export builtin schemes from vortex-compressor.
pub use vortex_compressor::builtins::FloatDictScheme;
pub use vortex_compressor::stats::FloatStats;

#[cfg(test)]
mod scheme_selection_tests;
#[cfg(test)]
mod tests;
