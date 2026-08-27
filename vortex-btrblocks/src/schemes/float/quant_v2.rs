// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Float quantization with sparse combine-mode [`PatchesV2`] exceptions.
//!
//! `FloatQuantV2` splits each float's raw bits at a chosen bit position `k` and stores only one
//! side densely; the other side is zero for most elements and the exceptions are patched back in
//! with a combine-mode [`PatchesV2`] set:
//!
//! - [`PatchMode::CombineLow`]: the dense `primary` child holds `bits >> k` (an integer that
//!   compresses well); elements whose low `k` bits are non-zero store them as patch values that
//!   are bitwise-ORed in after the primary is shifted back up. This wins on decimal-style floats
//!   whose mantissas end in zero bits (the FloatQuant split from the pco-adjacent encodings PR).
//! - [`PatchMode::CombineHigh`]: the dense `primary` child holds `bits & ((1 << k) - 1)`
//!   (bitpackable to `k` bits); elements with any bits above `k` store `bits >> k` as patch
//!   values ORed back in shifted left by `k`. This wins on columns dominated by `0.0` with sparse
//!   outliers (the block-residual high-bit split).
//!
//! This is a prototype encoding co-located with its compression scheme; it has no slice or
//! serde-registry integration yet and exists to measure the combine-mode patch layouts on real
//! data.

use std::fmt::Display;
use std::fmt::Formatter;
use std::hash::Hash;
use std::hash::Hasher;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

use num_traits::PrimInt as NumPrimInt;
use vortex_array::Array;
use vortex_array::ArrayEq;
use vortex_array::ArrayHash;
use vortex_array::ArrayId;
use vortex_array::ArrayParts;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::Canonical;
use vortex_array::EqMode;
use vortex_array::ExecutionCtx;
use vortex_array::ExecutionResult;
use vortex_array::IntoArray;
use vortex_array::VTable;
use vortex_array::array_slots;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::primitive::PrimitiveArrayExt;
use vortex_array::buffer::BufferHandle;
use vortex_array::dtype::DType;
use vortex_array::dtype::NativePType;
use vortex_array::dtype::Nullability::NonNullable;
use vortex_array::dtype::PType;
use vortex_array::patches::PATCH_CHUNK_SIZE;
use vortex_array::patches_v2::PatchMode;
use vortex_array::patches_v2::PatchesV2;
use vortex_array::scalar::Scalar;
use vortex_array::serde::ArrayChildren;
use vortex_array::smallvec::smallvec;
use vortex_array::validity::Validity;
use vortex_array::vtable::OperationsVTable;
use vortex_array::vtable::ValidityChild;
use vortex_array::vtable::ValidityVTableFromChild;
use vortex_buffer::Buffer;
use vortex_buffer::BufferMut;
use vortex_compressor::scheme::CompressionEstimate;
use vortex_compressor::scheme::DeferredEstimate;
use vortex_compressor::scheme::EstimateVerdict;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_panic;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use crate::ArrayAndStats;
use crate::CascadingCompressor;
use crate::CompressorContext;
use crate::Scheme;

static LOW_ENCODES: AtomicU64 = AtomicU64::new(0);
static HIGH_ENCODES: AtomicU64 = AtomicU64::new(0);

/// Returns how many arrays were encoded per split: `(combine_low, combine_high)`.
pub fn float_quant_v2_encode_counts() -> (u64, u64) {
    (
        LOW_ENCODES.load(Ordering::Relaxed),
        HIGH_ENCODES.load(Ordering::Relaxed),
    )
}

/// A [`FloatQuantV2`]-encoded Vortex array.
pub type FloatQuantV2Array = Array<FloatQuantV2>;

/// Marker type for the FloatQuantV2 encoding.
#[derive(Clone, Debug)]
pub struct FloatQuantV2;

/// Child slots of a [`FloatQuantV2Array`].
#[array_slots(FloatQuantV2)]
pub struct FloatQuantV2Slots {
    /// The dense side of the split: `bits >> k` (low mode) or `bits & ((1 << k) - 1)` (high
    /// mode), as unsigned integers carrying the float's validity.
    #[slot(0)]
    pub primary: ArrayRef,
    /// Chunk-local `u16` patch indices.
    #[slot(1)]
    pub patch_indices: ArrayRef,
    /// Patch values: the missing low or high bits per exception.
    #[slot(2)]
    pub patch_values: ArrayRef,
    /// `u32` prefix patch counts per chunk with a leading zero.
    #[slot(3)]
    pub patch_chunk_offsets: ArrayRef,
}

/// Which side of the bit split the sparse patches carry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QuantMode {
    /// Primary stores `bits >> k`; patches OR the low `k` bits back in.
    Low,
    /// Primary stores the low `k` bits; patches OR `bits >> k` back in shifted by `k`.
    High,
}

#[derive(Clone, Debug)]
pub struct FloatQuantV2Data {
    mode: QuantMode,
    k: u8,
}

impl Display for FloatQuantV2Data {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        let mode = match self.mode {
            QuantMode::Low => "low",
            QuantMode::High => "high",
        };
        write!(f, "mode: {mode}, k: {}", self.k)
    }
}

impl ArrayHash for FloatQuantV2Data {
    fn array_hash<H: Hasher>(&self, state: &mut H, _accuracy: EqMode) {
        self.mode.hash(state);
        self.k.hash(state);
    }
}

impl ArrayEq for FloatQuantV2Data {
    fn array_eq(&self, other: &Self, _accuracy: EqMode) -> bool {
        self.mode == other.mode && self.k == other.k
    }
}

impl FloatQuantV2 {
    /// Construct a new array from the split components.
    pub fn try_new(
        primary: ArrayRef,
        patch_indices: ArrayRef,
        patch_values: ArrayRef,
        patch_chunk_offsets: ArrayRef,
        mode: QuantMode,
        k: u8,
    ) -> VortexResult<FloatQuantV2Array> {
        let dtype = logical_dtype(primary.dtype())?;
        let len = primary.len();
        vortex_ensure!(
            patch_indices.len() == patch_values.len(),
            "FloatQuantV2 patch indices and values must have the same length"
        );
        vortex_ensure!(!patch_indices.is_empty(), "FloatQuantV2 requires patches");
        let data = FloatQuantV2Data { mode, k };
        let slots = smallvec![
            Some(primary),
            Some(patch_indices),
            Some(patch_values),
            Some(patch_chunk_offsets),
        ];
        Ok(unsafe {
            Array::from_parts_unchecked(
                ArrayParts::new(FloatQuantV2, dtype, len, data).with_slots(slots),
            )
        })
    }
}

fn logical_dtype(primary_dtype: &DType) -> VortexResult<DType> {
    match primary_dtype {
        DType::Primitive(PType::U32, n) => Ok(DType::Primitive(PType::F32, *n)),
        DType::Primitive(PType::U64, n) => Ok(DType::Primitive(PType::F64, *n)),
        d => vortex_bail!(MismatchedTypes: "u32 or u64", d),
    }
}

/// Rebuild the combine-mode patch set from the array's children.
fn patches(array: ArrayView<'_, FloatQuantV2>) -> PatchesV2 {
    let mode = match array.mode {
        QuantMode::Low => PatchMode::CombineLow,
        QuantMode::High => PatchMode::CombineHigh { shift: array.k },
    };
    // SAFETY: The encoder builds valid chunk-local components and the array is immutable.
    unsafe {
        PatchesV2::new_unchecked(
            array.as_ref().len(),
            0,
            array.patch_indices().clone(),
            array.patch_values().clone(),
            array.patch_chunk_offsets().clone(),
        )
    }
    .with_mode(mode)
}

impl VTable for FloatQuantV2 {
    type TypedArrayData = FloatQuantV2Data;

    type OperationsVTable = Self;
    type ValidityVTable = ValidityVTableFromChild;

    fn id(&self) -> ArrayId {
        static ID: CachedId = CachedId::new("vortex.float_quant_v2");
        *ID
    }

    fn validate(
        &self,
        data: &FloatQuantV2Data,
        dtype: &DType,
        len: usize,
        slots: &[Option<ArrayRef>],
    ) -> VortexResult<()> {
        let view = FloatQuantV2SlotsView::from_slots(slots);
        let expected = logical_dtype(view.primary.dtype())?;
        vortex_ensure!(dtype == &expected, "expected dtype {expected}, got {dtype}");
        vortex_ensure!(
            view.primary.len() == len,
            "expected len {len}, got {}",
            view.primary.len()
        );
        vortex_ensure!(
            view.patch_indices.dtype() == &DType::Primitive(PType::U16, NonNullable),
            "FloatQuantV2 patch indices must be non-nullable u16"
        );
        vortex_ensure!(
            view.patch_chunk_offsets.len() == len.div_ceil(PATCH_CHUNK_SIZE) + 1,
            "FloatQuantV2 chunk offsets have the wrong length"
        );
        let width = u8::try_from(view.primary.dtype().as_ptype().bit_width())?;
        vortex_ensure!(
            data.k > 0 && data.k < width,
            "FloatQuantV2 split position {} out of range for {width}-bit floats",
            data.k
        );
        Ok(())
    }

    fn nbuffers(_array: ArrayView<'_, Self>) -> usize {
        0
    }

    fn buffer(_array: ArrayView<'_, Self>, idx: usize) -> BufferHandle {
        vortex_panic!("FloatQuantV2 buffer index {idx} out of bounds")
    }

    fn buffer_name(_array: ArrayView<'_, Self>, _idx: usize) -> Option<String> {
        None
    }

    fn with_buffers(
        &self,
        array: ArrayView<'_, Self>,
        buffers: &[BufferHandle],
    ) -> VortexResult<ArrayParts<Self>> {
        vortex_array::vtable::with_empty_buffers(self, array, buffers)
    }

    fn serialize(
        array: ArrayView<'_, Self>,
        _session: &VortexSession,
    ) -> VortexResult<Option<Vec<u8>>> {
        let mode = match array.mode {
            QuantMode::Low => 0u8,
            QuantMode::High => 1u8,
        };
        Ok(Some(vec![mode, array.k]))
    }

    fn deserialize(
        &self,
        dtype: &DType,
        len: usize,
        metadata: &[u8],
        _buffers: &[BufferHandle],
        children: &dyn ArrayChildren,
        _session: &VortexSession,
    ) -> VortexResult<ArrayParts<Self>> {
        vortex_ensure!(
            metadata.len() == 2,
            "FloatQuantV2 expects 2 metadata bytes, got {}",
            metadata.len()
        );
        let mode = match metadata[0] {
            0 => QuantMode::Low,
            1 => QuantMode::High,
            other => vortex_bail!("invalid FloatQuantV2 mode {other}"),
        };
        let k = metadata[1];
        let primary_dtype = match dtype {
            DType::Primitive(PType::F32, n) => DType::Primitive(PType::U32, *n),
            DType::Primitive(PType::F64, n) => DType::Primitive(PType::U64, *n),
            d => vortex_bail!(MismatchedTypes: "f32 or f64", d),
        };
        let value_dtype = DType::Primitive(primary_dtype.as_ptype(), NonNullable);
        let primary = children.get(0, &primary_dtype, len)?;
        let patch_len = children
            .get(1, &DType::Primitive(PType::U16, NonNullable), 0)?
            .len();
        let patch_indices =
            children.get(1, &DType::Primitive(PType::U16, NonNullable), patch_len)?;
        let patch_values = children.get(2, &value_dtype, patch_len)?;
        let patch_chunk_offsets = children.get(
            3,
            &DType::Primitive(PType::U32, NonNullable),
            len.div_ceil(PATCH_CHUNK_SIZE) + 1,
        )?;
        let slots = smallvec![
            Some(primary),
            Some(patch_indices),
            Some(patch_values),
            Some(patch_chunk_offsets),
        ];
        Ok(ArrayParts::new(
            self.clone(),
            dtype.clone(),
            len,
            FloatQuantV2Data { mode, k },
        )
        .with_slots(slots))
    }

    fn slot_name(_array: ArrayView<'_, Self>, idx: usize) -> String {
        FloatQuantV2Slots::NAMES[idx].to_string()
    }

    fn execute(array: Array<Self>, ctx: &mut ExecutionCtx) -> VortexResult<ExecutionResult> {
        let primary = array.primary().clone().execute::<PrimitiveArray>(ctx)?;
        let validity = primary.validity()?;
        let patches = patches(array.as_view());
        let k = usize::from(array.k);
        let decoded = match primary.ptype() {
            PType::U32 => decode::<u32>(&primary, &patches, array.mode, k, validity, ctx)?,
            PType::U64 => decode::<u64>(&primary, &patches, array.mode, k, validity, ctx)?,
            p => vortex_bail!("invalid FloatQuantV2 primary ptype {p}"),
        };
        Ok(ExecutionResult::done(decoded.into_array()))
    }
}

fn decode<U: NativePType + NumPrimInt>(
    primary: &PrimitiveArray,
    patches: &PatchesV2,
    mode: QuantMode,
    k: usize,
    validity: Validity,
    ctx: &mut ExecutionCtx,
) -> VortexResult<PrimitiveArray> {
    let mut bits = BufferMut::<U>::with_capacity(primary.len());
    match mode {
        QuantMode::Low => bits.extend(primary.as_slice::<U>().iter().map(|&p| p << k)),
        QuantMode::High => bits.extend_from_slice(primary.as_slice::<U>()),
    }
    patches.apply_into(bits.as_mut_slice(), ctx)?;
    let float_ptype = match U::PTYPE {
        PType::U32 => PType::F32,
        PType::U64 => PType::F64,
        p => vortex_bail!("invalid FloatQuantV2 primary ptype {p}"),
    };
    Ok(PrimitiveArray::new(bits.freeze(), validity).reinterpret_cast(float_ptype))
}

impl OperationsVTable<FloatQuantV2> for FloatQuantV2 {
    fn scalar_at(
        array: ArrayView<'_, FloatQuantV2>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        let primary = array.primary().execute_scalar(index, ctx)?;
        if primary.is_null() {
            return Ok(Scalar::null(array.dtype().clone()));
        }
        let k = u32::from(array.k);
        let mut bits = primary
            .as_primitive()
            .as_::<u64>()
            .vortex_expect("non-null primary");
        if array.mode == QuantMode::Low {
            bits <<= k;
        }
        let patch_set = patches(array);
        if let Some(ordinal) = patch_set.search_index(index, ctx)?.to_found() {
            let patch = array
                .patch_values()
                .execute_scalar(ordinal, ctx)?
                .as_primitive()
                .as_::<u64>()
                .vortex_expect("non-null patch value");
            bits |= match array.mode {
                QuantMode::Low => patch,
                QuantMode::High => patch << k,
            };
        }
        Ok(match array.dtype().as_ptype() {
            PType::F32 => Scalar::primitive(
                f32::from_bits(u32::try_from(bits)?),
                array.dtype().nullability(),
            ),
            PType::F64 => Scalar::primitive(f64::from_bits(bits), array.dtype().nullability()),
            p => vortex_bail!("invalid FloatQuantV2 ptype {p}"),
        })
    }
}

impl ValidityChild<FloatQuantV2> for FloatQuantV2 {
    fn validity_child(array: ArrayView<'_, FloatQuantV2>) -> ArrayRef {
        array.primary().clone()
    }
}

/// One candidate split: mode, split position, and estimated encoded size in bits.
#[derive(Clone, Copy)]
struct Split {
    mode: QuantMode,
    k: u8,
    exceptions: usize,
    cost_bits: u128,
}

/// Encode a float array, returning `None` when no bit split beats storing the raw bits.
pub fn float_quant_v2_encode(
    array: ArrayView<'_, vortex_array::arrays::Primitive>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<FloatQuantV2Array>> {
    let _ = ctx;
    match array.ptype() {
        PType::F32 => encode_typed::<u32>(array, 32),
        PType::F64 => encode_typed::<u64>(array, 64),
        _ => Ok(None),
    }
}

fn encode_typed<U: NativePType + NumPrimInt>(
    array: ArrayView<'_, vortex_array::arrays::Primitive>,
    width: u32,
) -> VortexResult<Option<FloatQuantV2Array>> {
    let bits_array = array.reinterpret_cast(U::PTYPE);
    let bits = bits_array.as_slice::<U>();
    let len = bits.len();
    if len < PATCH_CHUNK_SIZE {
        return Ok(None);
    }

    // Histogram trailing zeros and bit lengths in one pass. `tz` of zero is `width`.
    let word_bits = width as usize;
    let mut tz_hist = vec![0usize; word_bits + 1];
    let mut bl_hist = vec![0usize; word_bits + 1];
    for &b in bits {
        let tz = b.trailing_zeros().min(width) as usize;
        let bl = (width - b.leading_zeros().min(width)) as usize;
        tz_hist[tz] += 1;
        bl_hist[bl] += 1;
    }
    // Suffix sums: elements with at least k trailing zeros / at most k significant bits.
    let mut tz_at_least = vec![0usize; word_bits + 2];
    for k in (0..=word_bits).rev() {
        tz_at_least[k] = tz_at_least[k + 1] + tz_hist[k];
    }
    let mut bl_at_most = vec![0usize; word_bits + 1];
    let mut acc = 0usize;
    for k in 0..=word_bits {
        acc += bl_hist[k];
        bl_at_most[k] = acc;
    }

    let chunk_bits = (len.div_ceil(PATCH_CHUNK_SIZE) + 1) as u128 * 32;
    let patch_bits = 16 + width as u128;
    let max_exceptions = len / 16;
    let mut best: Option<Split> = None;
    for k in 1..word_bits {
        for (mode, exceptions, dense_bits) in [
            (
                QuantMode::Low,
                len - tz_at_least[k],
                (word_bits - k) as u128,
            ),
            (QuantMode::High, len - bl_at_most[k], k as u128),
        ] {
            if exceptions == 0 || exceptions > max_exceptions {
                continue;
            }
            let cost_bits = len as u128 * dense_bits + exceptions as u128 * patch_bits + chunk_bits;
            if best.is_none_or(|b| cost_bits < b.cost_bits) {
                best = Some(Split {
                    mode,
                    k: u8::try_from(k)?,
                    exceptions,
                    cost_bits,
                });
            }
        }
    }
    let Some(split) = best else {
        return Ok(None);
    };
    // Require a real win over the raw bits before taking on the split.
    if split.cost_bits * 16 >= len as u128 * width as u128 * 15 {
        return Ok(None);
    }

    let k = usize::from(split.k);
    let low_mask = (U::one() << k) - U::one();
    let mut primary = BufferMut::<U>::with_capacity(len);
    let mut locals = BufferMut::<u16>::with_capacity(split.exceptions);
    let mut values = BufferMut::<U>::with_capacity(split.exceptions);
    let mut chunk_offsets = vec![0u32; len.div_ceil(PATCH_CHUNK_SIZE) + 1];
    for (i, &b) in bits.iter().enumerate() {
        let (dense, patch) = match split.mode {
            QuantMode::Low => (b >> k, b & low_mask),
            QuantMode::High => (b & low_mask, b >> k),
        };
        primary.push(dense);
        if patch != U::zero() {
            locals.push(u16::try_from(i % PATCH_CHUNK_SIZE)?);
            values.push(patch);
            chunk_offsets[i / PATCH_CHUNK_SIZE + 1] += 1;
        }
    }
    for chunk in 0..chunk_offsets.len() - 1 {
        chunk_offsets[chunk + 1] += chunk_offsets[chunk];
    }
    if locals.is_empty() {
        return Ok(None);
    }
    match split.mode {
        QuantMode::Low => LOW_ENCODES.fetch_add(1, Ordering::Relaxed),
        QuantMode::High => HIGH_ENCODES.fetch_add(1, Ordering::Relaxed),
    };

    let validity = array.validity()?;
    Some(FloatQuantV2::try_new(
        PrimitiveArray::new(primary.freeze(), validity).into_array(),
        PrimitiveArray::new(locals.freeze(), Validity::NonNullable).into_array(),
        PrimitiveArray::new(values.freeze(), Validity::NonNullable).into_array(),
        PrimitiveArray::new(Buffer::from(chunk_offsets), Validity::NonNullable).into_array(),
        split.mode,
        split.k,
    ))
    .transpose()
}

/// Float quantization with sparse combine-mode patches.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct FloatQuantV2Scheme;

impl Scheme for FloatQuantV2Scheme {
    fn scheme_name(&self) -> &'static str {
        "vortex.float.quant_v2"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        matches!(
            canonical.dtype(),
            DType::Primitive(PType::F32 | PType::F64, _)
        )
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        vec![FloatQuantV2.id()]
    }

    /// Children: primary=0.
    fn num_children(&self) -> usize {
        1
    }

    fn expected_compression_ratio(
        &self,
        _data: &ArrayAndStats,
        compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        // The dense primary is the same size as the input until integer compression shrinks it.
        if compress_ctx.finished_cascading() {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }
        CompressionEstimate::Deferred(DeferredEstimate::Sample)
    }

    fn compress(
        &self,
        compressor: &CascadingCompressor,
        data: &ArrayAndStats,
        compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let Some(encoded) = float_quant_v2_encode(data.array_as_primitive(), exec_ctx)? else {
            // No viable split: hand back the input so sampling never selects this scheme.
            return Ok(data.array_as_primitive().array().clone());
        };
        let compressed_primary = compressor.compress_child(
            encoded.primary(),
            &compress_ctx,
            crate::SchemeExt::id(self),
            0,
            exec_ctx,
        )?;
        Ok(FloatQuantV2::try_new(
            compressed_primary,
            encoded.patch_indices().clone(),
            encoded.patch_values().clone(),
            encoded.patch_chunk_offsets().clone(),
            encoded.mode,
            encoded.k,
        )?
        .into_array())
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use vortex_array::VortexSessionExecute;
    use vortex_array::array_session;
    use vortex_array::assert_arrays_eq;

    use super::*;

    #[test]
    fn low_split_roundtrip() -> VortexResult<()> {
        let mut ctx = array_session().create_execution_ctx();
        // Decimal-style doubles with zero low mantissa bits, plus sparse full-precision values.
        let values: Vec<f64> = (0..4096)
            .map(|i| {
                if i % 700 == 3 {
                    PI + i as f64
                } else {
                    (i / 4) as f64 + 0.5
                }
            })
            .collect();
        let array = PrimitiveArray::from_iter(values);
        let encoded =
            float_quant_v2_encode(array.as_view(), &mut ctx)?.vortex_expect("split found");
        assert_eq!(encoded.mode, QuantMode::Low);
        let decoded = encoded.into_array().execute::<PrimitiveArray>(&mut ctx)?;
        assert_arrays_eq!(array.into_array(), decoded.into_array(), &mut ctx);
        Ok(())
    }

    #[test]
    fn high_split_roundtrip() -> VortexResult<()> {
        let mut ctx = array_session().create_execution_ctx();
        // Mostly zeros with sparse arbitrary doubles: the high bits are patched back in.
        let values: Vec<f64> = (0..4096)
            .map(|i| if i % 900 == 7 { 1.75 + i as f64 } else { 0.0 })
            .collect();
        let array = PrimitiveArray::from_iter(values);
        let encoded =
            float_quant_v2_encode(array.as_view(), &mut ctx)?.vortex_expect("split found");
        assert_eq!(encoded.mode, QuantMode::High);
        let decoded = encoded
            .clone()
            .into_array()
            .execute::<PrimitiveArray>(&mut ctx)?;
        assert_arrays_eq!(array.clone().into_array(), decoded.into_array(), &mut ctx);

        // scalar_at agrees with the decoded values.
        for index in [0, 7, 907, 4095] {
            assert_eq!(
                encoded.as_view().array().execute_scalar(index, &mut ctx)?,
                Scalar::primitive(array.as_slice::<f64>()[index], NonNullable)
            );
        }
        Ok(())
    }
}
