// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Snapshot tests tracing how TPC-H style scan operations reduce and execute over
//! BtrBlocks-compressed lineitem columns.
//!
//! The lineitem table (SF 0.001, deterministic) compresses to the same encodings a real
//! file scan would see: bitpacked integers, `decimal_byte_parts` decimals with dictionary
//! or bitpacked byte parts, `ext(date)` over FoR + bitpacking, dictionary-of-FSST for
//! low-cardinality strings, and FSST for comments. The tests below pin down which reduce
//! rules and execute kernels fire for the scan operations TPC-H queries perform over those
//! encodings.

use std::sync::LazyLock;

use arrow_array::RecordBatch;
use tpchgen::distribution::Distributions;
use tpchgen::generators::LineItemGenerator;
use tpchgen::text::TextPool;
use tpchgen_arrow::LineItemArrow;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::FilterArray;
use vortex_array::arrays::Patched;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::Struct;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::patched::use_experimental_patches;
use vortex_array::arrays::struct_::StructArrayExt;
use vortex_array::assert_arrays_eq;
use vortex_array::dtype::DType;
use vortex_array::dtype::DecimalDType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_array::scalar::DecimalValue;
use vortex_array::scalar::PValue;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::fns::binary::Binary;
use vortex_array::scalar_fn::fns::like::Like;
use vortex_array::scalar_fn::fns::like::LikeOptions;
use vortex_array::scalar_fn::fns::operators::Operator;
use vortex_array::session::ArraySession;
use vortex_array::session::ArraySessionExt;
use vortex_array::test_harness::trace::Traced;
use vortex_array::test_harness::trace::trace_op;
use vortex_arrow::ArrowSessionExt;
use vortex_error::VortexResult;
use vortex_mask::Mask;
use vortex_session::VortexSession;

use crate::BtrBlocksCompressor;

/// A session with the default Vortex encodings registered.
///
/// Reduce-parent and execute-parent kernels live in the session registry, so an encoding whose
/// `initialize` was never called still decodes correctly but silently contributes none of its
/// pushdown kernels — the traces below would degrade to plain canonicalization without failing
/// any value assertion.
///
/// This mirrors `vortex_file::register_default_encodings`, copied rather than called so that
/// `vortex-btrblocks` does not depend on `vortex-file` (which depends on this crate). Keep the
/// two in step when encodings are added. `bytebool` and `tensor` are the only entries omitted:
/// this crate does not depend on them, so the compressor cannot emit them.
fn trace_session() -> VortexSession {
    let session = VortexSession::empty().with::<ArraySession>();

    vortex_fsst::initialize(&session);
    #[cfg(feature = "unstable_encodings")]
    vortex_onpair::initialize(&session);
    vortex_zigzag::initialize(&session);

    {
        let arrays = session.arrays();
        #[cfg(feature = "pco")]
        arrays.register(vortex_pco::Pco);
        #[cfg(feature = "zstd")]
        arrays.register(vortex_zstd::Zstd);
        #[cfg(all(feature = "zstd", feature = "unstable_encodings"))]
        arrays.register(vortex_zstd::ZstdBuffers);
        if use_experimental_patches() {
            arrays.register(Patched);
        }
    }

    vortex_alp::initialize(&session);
    vortex_datetime_parts::initialize(&session);
    vortex_decimal_byte_parts::initialize(&session);
    vortex_fastlanes::initialize(&session);
    vortex_runend::initialize(&session);
    vortex_sequence::initialize(&session);
    vortex_sparse::initialize(&session);

    session
}

fn execution_ctx() -> ExecutionCtx {
    ExecutionCtx::new(trace_session())
}

/// A 1MiB TPC-H text pool. The spec-default 300MiB pool takes several seconds to initialize in
/// debug builds; a smaller pool keeps the same text distribution and is deterministic.
static TEXT_POOL: LazyLock<TextPool> =
    LazyLock::new(|| TextPool::new(1 << 20, Distributions::static_default()));

/// The first 4096 rows of TPC-H lineitem at scale factor 0.001. Both tpchgen and the
/// compressor (fixed sampling seed) are deterministic, so the resulting encodings are stable.
fn lineitem() -> VortexResult<ArrayRef> {
    let generator = LineItemGenerator::new_with_distributions_and_text_pool(
        0.001,
        1,
        1,
        Distributions::static_default(),
        &TEXT_POOL,
    );
    let batch: RecordBatch = LineItemArrow::new(generator)
        .with_batch_size(1 << 12)
        .next()
        .expect("at least one batch");
    let schema = batch.schema();
    trace_session()
        .arrow()
        .from_arrow_record_batch(batch, &schema)
}

fn compressed_lineitem() -> VortexResult<ArrayRef> {
    BtrBlocksCompressor::default().compress(&lineitem()?, &mut execution_ctx())
}

fn field(array: &ArrayRef, name: &str) -> VortexResult<ArrayRef> {
    Ok(array.as_::<Struct>().unmasked_field_by_name(name)?.clone())
}

/// Trace the optimize pass and then the execution of `array`, asserting that the canonical
/// result matches running the same operation over the uncompressed column.
fn optimize_then_execute(
    array: ArrayRef,
    expected: &ArrayRef,
) -> VortexResult<[Traced<ArrayRef>; 2]> {
    let optimized = trace_op(|| array.optimize())?;
    let optimized_output = optimized.output.clone();
    let executed = trace_op(|| {
        optimized_output
            .execute::<Canonical>(&mut execution_ctx())
            .map(IntoArray::into_array)
    })?;
    let expected = expected
        .clone()
        .execute::<Canonical>(&mut execution_ctx())?
        .into_array();
    assert_arrays_eq!(executed.output, expected, &mut execution_ctx());
    Ok([
        Traced {
            output: optimized.output,
            trace: optimized.trace,
        },
        executed,
    ])
}

/// Q6-style predicate over the shipdate column: `l_shipdate >= DATE '1994-01-01'`.
///
/// The column compresses to `ext(date) -> for -> bitpacked`.
fn shipdate_predicate(column: ArrayRef, len: usize) -> VortexResult<ArrayRef> {
    let DType::Extension(ext) = column.dtype().clone() else {
        panic!("expected extension dtype for l_shipdate")
    };
    // 8766 days since the epoch = 1994-01-01.
    let cutoff = Scalar::extension_ref(
        ext,
        Scalar::primitive_value(PValue::I32(8766), PType::I32, Nullability::NonNullable),
    );
    Binary::try_new(
        column,
        ConstantArray::new(cutoff, len).into_array(),
        Operator::Gte,
    )
    .map(IntoArray::into_array)
}

#[test]
fn trace_scan_compare_on_compressed_shipdate() -> VortexResult<()> {
    let compressed = compressed_lineitem()?;
    let len = compressed.len();

    let lazy = shipdate_predicate(field(&compressed, "l_shipdate")?, len)?;
    let expected = shipdate_predicate(field(&lineitem()?, "l_shipdate")?, len)?;
    let [optimized, executed] = optimize_then_execute(lazy, &expected)?;

    // No reduce rule rewrites a comparison over the extension array; the extension compare
    // kernel handles it at execution time by comparing the underlying storage.
    insta::assert_snapshot!(optimized.trace.to_string(), @"");
    insta::assert_snapshot!(executed.trace.to_string(), @"
    execute_until target=AnyCanonical root=vortex.binary(bool, len=4096)
      iter 0 current=vortex.binary(bool, len=4096) builder_active=false
        child_execute_parent session[0]:execute_parent_fn slot=0 parent=vortex.binary(bool, len=4096) child=vortex.ext(vortex.date[days](i32), len=4096) -> vortex.binary(bool, len=4096)
      iter 1 current=vortex.binary(bool, len=4096) builder_active=false
    execute_until target=AnyCanonical root=fastlanes.for(i32, len=4096)
      iter 0 current=fastlanes.for(i32, len=4096) builder_active=false
    execute_until target=AnyCanonical root=fastlanes.bitpacked(i32, len=4096)
      iter 0 current=fastlanes.bitpacked(i32, len=4096) builder_active=false
        Done array=vortex.primitive(i32, len=4096)
      iter 1 current=vortex.primitive(i32, len=4096) builder_active=false
      return output=vortex.primitive(i32, len=4096)
        Done array=vortex.primitive(i32, len=4096)
      iter 1 current=vortex.primitive(i32, len=4096) builder_active=false
      return output=vortex.primitive(i32, len=4096)
        Done array=vortex.bool(bool, len=4096)
      iter 2 current=vortex.bool(bool, len=4096) builder_active=false
      return output=vortex.bool(bool, len=4096)
    ");

    Ok(())
}

/// Q6-style predicate over the quantity column: `l_quantity < 24`.
///
/// The column compresses to `decimal_byte_parts -> dict -> bitpacked/sequence`.
fn quantity_predicate(column: ArrayRef, len: usize) -> VortexResult<ArrayRef> {
    let cutoff = Scalar::decimal(
        DecimalValue::I128(2400),
        DecimalDType::new(15, 2),
        Nullability::NonNullable,
    );
    Binary::try_new(
        column,
        ConstantArray::new(cutoff, len).into_array(),
        Operator::Lt,
    )
    .map(IntoArray::into_array)
}

#[test]
fn trace_scan_compare_on_compressed_quantity() -> VortexResult<()> {
    let compressed = compressed_lineitem()?;
    let len = compressed.len();

    let lazy = quantity_predicate(field(&compressed, "l_quantity")?, len)?;
    let expected = quantity_predicate(field(&lineitem()?, "l_quantity")?, len)?;
    let [optimized, executed] = optimize_then_execute(lazy, &expected)?;

    // No reduce rule rewrites a comparison over decimal_byte_parts; its compare kernel fires
    // at execution time and pushes the comparison into the byte-parts dictionary, whose values
    // are then compared and decoded.
    insta::assert_snapshot!(optimized.trace.to_string(), @"");
    insta::assert_snapshot!(executed.trace.to_string(), @"
    execute_until target=AnyCanonical root=vortex.binary(bool, len=4096)
      iter 0 current=vortex.binary(bool, len=4096) builder_active=false
    optimize root=vortex.binary(bool, len=4096) session=false
      reduce_parent static:DictionaryScalarFnValuesPushDownRule slot=0 parent=vortex.binary(bool, len=4096) child=vortex.dict(i16, len=4096) -> vortex.dict(bool, len=4096)
      done output=vortex.dict(bool, len=4096)
        child_execute_parent session[0]:execute_parent_fn slot=0 parent=vortex.binary(bool, len=4096) child=vortex.decimal_byte_parts(decimal(15,2), len=4096) -> vortex.dict(bool, len=4096)
      iter 1 current=vortex.dict(bool, len=4096) builder_active=false
        ExecuteSlot slot=0 parent=vortex.dict(bool, len=4096) child=fastlanes.bitpacked(u8, len=4096)
      iter 2 current=fastlanes.bitpacked(u8, len=4096) stack_parent=vortex.dict(bool, len=4096) slot=0 builder_active=false
        Done array=vortex.primitive(u8, len=4096)
      iter 3 current=vortex.primitive(u8, len=4096) stack_parent=vortex.dict(bool, len=4096) slot=0 builder_active=false
        pop_frame slot=0 output=vortex.dict(bool, len=4096)
      iter 4 current=vortex.dict(bool, len=4096) builder_active=false
        ExecuteSlot slot=1 parent=vortex.dict(bool, len=4096) child=vortex.binary(bool, len=50)
      iter 5 current=vortex.binary(bool, len=50) stack_parent=vortex.dict(bool, len=4096) slot=1 builder_active=false
    execute_until target=AnyCanonical root=vortex.sequence(i16, len=50)
      iter 0 current=vortex.sequence(i16, len=50) builder_active=false
        Done array=vortex.primitive(i16, len=50)
      iter 1 current=vortex.primitive(i16, len=50) builder_active=false
      return output=vortex.primitive(i16, len=50)
        Done array=vortex.bool(bool, len=50)
      iter 6 current=vortex.bool(bool, len=50) stack_parent=vortex.dict(bool, len=4096) slot=1 builder_active=false
        pop_frame slot=1 output=vortex.dict(bool, len=4096)
      iter 7 current=vortex.dict(bool, len=4096) builder_active=false
        child_execute_parent session[0]:execute_parent_fn slot=1 parent=vortex.dict(bool, len=4096) child=vortex.bool(bool, len=50) -> vortex.bool(bool, len=4096)
      iter 8 current=vortex.bool(bool, len=4096) builder_active=false
      return output=vortex.bool(bool, len=4096)
    ");

    Ok(())
}

/// Q12-style predicate over the shipmode column: `l_shipmode = 'AIR'`.
///
/// The column compresses to `dict -> {bitpacked codes, fsst values}`.
fn shipmode_predicate(column: ArrayRef, len: usize) -> VortexResult<ArrayRef> {
    Binary::try_new(
        column,
        ConstantArray::new(Scalar::from("AIR"), len).into_array(),
        Operator::Eq,
    )
    .map(IntoArray::into_array)
}

#[test]
fn trace_scan_compare_on_compressed_shipmode() -> VortexResult<()> {
    let compressed = compressed_lineitem()?;
    let len = compressed.len();

    let lazy = shipmode_predicate(field(&compressed, "l_shipmode")?, len)?;
    let expected = shipmode_predicate(field(&lineitem()?, "l_shipmode")?, len)?;
    let [optimized, executed] = optimize_then_execute(lazy, &expected)?;

    insta::assert_snapshot!(optimized.trace.to_string(), @"
    optimize root=vortex.binary(bool, len=4096) session=false
      reduce_parent static:DictionaryScalarFnValuesPushDownRule slot=0 parent=vortex.binary(bool, len=4096) child=vortex.dict(utf8, len=4096) -> vortex.dict(bool, len=4096)
      done output=vortex.dict(bool, len=4096)
    ");
    insta::assert_snapshot!(executed.trace.to_string(), @"
    execute_until target=AnyCanonical root=vortex.dict(bool, len=4096)
      iter 0 current=vortex.dict(bool, len=4096) builder_active=false
        ExecuteSlot slot=0 parent=vortex.dict(bool, len=4096) child=fastlanes.bitpacked(u8, len=4096)
      iter 1 current=fastlanes.bitpacked(u8, len=4096) stack_parent=vortex.dict(bool, len=4096) slot=0 builder_active=false
        Done array=vortex.primitive(u8, len=4096)
      iter 2 current=vortex.primitive(u8, len=4096) stack_parent=vortex.dict(bool, len=4096) slot=0 builder_active=false
        pop_frame slot=0 output=vortex.dict(bool, len=4096)
      iter 3 current=vortex.dict(bool, len=4096) builder_active=false
        ExecuteSlot slot=1 parent=vortex.dict(bool, len=4096) child=vortex.binary(bool, len=7)
      iter 4 current=vortex.binary(bool, len=7) stack_parent=vortex.dict(bool, len=4096) slot=1 builder_active=false
        child_execute_parent session[0]:execute_parent_fn slot=0 parent=vortex.binary(bool, len=7) child=vortex.fsst(utf8, len=7) -> vortex.binary(bool, len=7)
      iter 5 current=vortex.binary(bool, len=7) stack_parent=vortex.dict(bool, len=4096) slot=1 builder_active=false
        child_execute_parent session[0]:execute_parent_fn slot=0 parent=vortex.binary(bool, len=7) child=vortex.varbin(binary, len=7) -> vortex.bool(bool, len=7)
      iter 6 current=vortex.bool(bool, len=7) stack_parent=vortex.dict(bool, len=4096) slot=1 builder_active=false
        pop_frame slot=1 output=vortex.dict(bool, len=4096)
      iter 7 current=vortex.dict(bool, len=4096) builder_active=false
        child_execute_parent session[0]:execute_parent_fn slot=1 parent=vortex.dict(bool, len=4096) child=vortex.bool(bool, len=7) -> vortex.bool(bool, len=4096)
      iter 8 current=vortex.bool(bool, len=4096) builder_active=false
      return output=vortex.bool(bool, len=4096)
    ");

    Ok(())
}

/// Q13-style predicate over the comment column: `l_comment LIKE '%special%'`.
///
/// The column compresses to `fsst -> bitpacked lengths/offsets`, or to `fsst -> delta offsets`
/// (with bitpacked residuals) when `unstable_encodings` makes Delta available.
fn comment_predicate(column: ArrayRef, len: usize) -> VortexResult<ArrayRef> {
    Like::try_new(
        column,
        ConstantArray::new(Scalar::from("%special%"), len).into_array(),
        LikeOptions {
            negated: false,
            case_insensitive: false,
        },
    )
    .map(IntoArray::into_array)
}

#[test]
fn trace_scan_like_on_compressed_comment() -> VortexResult<()> {
    let compressed = compressed_lineitem()?;
    let len = compressed.len();

    let lazy = comment_predicate(field(&compressed, "l_comment")?, len)?;
    let expected = comment_predicate(field(&lineitem()?, "l_comment")?, len)?;
    let [optimized, executed] = optimize_then_execute(lazy, &expected)?;

    // No reduce rule rewrites a like over FSST; the FSST like kernel compiles the pattern and
    // matches in compressed space at execution time.
    insta::assert_snapshot!(optimized.trace.to_string(), @"");
    // Delta is only registered under `unstable_encodings`. Without it the offsets stay bitpacked
    // and canonicalize inside the FSST kernel, so the scan has no extra children to execute.
    #[cfg(not(feature = "unstable_encodings"))]
    insta::assert_snapshot!(executed.trace.to_string(), @"
    execute_until target=AnyCanonical root=vortex.like(bool, len=4096)
      iter 0 current=vortex.like(bool, len=4096) builder_active=false
        child_execute_parent session[0]:execute_parent_fn slot=0 parent=vortex.like(bool, len=4096) child=vortex.fsst(utf8, len=4096) -> vortex.bool(bool, len=4096)
      iter 1 current=vortex.bool(bool, len=4096) builder_active=false
      return output=vortex.bool(bool, len=4096)
    ");
    #[cfg(feature = "unstable_encodings")]
    insta::assert_snapshot!(executed.trace.to_string(), @"
    execute_until target=AnyCanonical root=vortex.like(bool, len=4096)
      iter 0 current=vortex.like(bool, len=4096) builder_active=false
    execute_until target=AnyCanonical root=fastlanes.delta(u16, len=4097)
      iter 0 current=fastlanes.delta(u16, len=4097) builder_active=false
    execute_until target=AnyCanonical root=fastlanes.bitpacked(u16, len=5120)
      iter 0 current=fastlanes.bitpacked(u16, len=5120) builder_active=false
        Done array=vortex.primitive(u16, len=5120)
      iter 1 current=vortex.primitive(u16, len=5120) builder_active=false
      return output=vortex.primitive(u16, len=5120)
        Done array=vortex.primitive(u16, len=4097)
      iter 1 current=vortex.primitive(u16, len=4097) builder_active=false
      return output=vortex.primitive(u16, len=4097)
        child_execute_parent session[0]:execute_parent_fn slot=0 parent=vortex.like(bool, len=4096) child=vortex.fsst(utf8, len=4096) -> vortex.bool(bool, len=4096)
      iter 1 current=vortex.bool(bool, len=4096) builder_active=false
      return output=vortex.bool(bool, len=4096)
    ");

    Ok(())
}

/// A narrowed projection of lineitem with one column per interesting compressed encoding:
/// decimal_byte_parts, ext-over-FoR dates, and dict-of-FSST strings.
fn project(table: &ArrayRef) -> VortexResult<ArrayRef> {
    Ok(StructArray::from_fields(&[
        ("l_quantity", field(table, "l_quantity")?),
        ("l_shipdate", field(table, "l_shipdate")?),
        ("l_shipmode", field(table, "l_shipmode")?),
    ])?
    .into_array())
}

#[test]
fn trace_scan_filter_on_compressed_table() -> VortexResult<()> {
    let compressed = project(&compressed_lineitem()?)?;
    let len = compressed.len();
    let mask = Mask::from_iter((0..len).map(|i| i % 97 == 0));

    let lazy = FilterArray::try_new(compressed, mask.clone())?.into_array();
    let expected = FilterArray::try_new(project(&lineitem()?)?, mask)?.into_array();
    let [optimized, executed] = optimize_then_execute(lazy, &expected)?;

    insta::assert_snapshot!(optimized.trace.to_string(), @"
    optimize root=vortex.filter({l_quantity=decimal(15,2), l_shipdate=vortex.date[days](i32), l_shipmode=utf8}, len=43) session=false
      optimize root=vortex.filter(decimal(15,2), len=43) session=false
        optimize root=vortex.filter(i16, len=43) session=false
          reduce_parent static:FilterReduceAdaptor(Dict) slot=0 parent=vortex.filter(i16, len=43) child=vortex.dict(i16, len=4096) -> vortex.dict(i16, len=43)
          done output=vortex.dict(i16, len=43)
        reduce_parent static:DecimalBytePartsFilterPushDownRule slot=0 parent=vortex.filter(decimal(15,2), len=43) child=vortex.decimal_byte_parts(decimal(15,2), len=4096) -> vortex.decimal_byte_parts(decimal(15,2), len=43)
        done output=vortex.decimal_byte_parts(decimal(15,2), len=43)
      optimize root=vortex.filter(vortex.date[days](i32), len=43) session=false
        optimize root=vortex.filter(i32, len=43) session=false
          reduce_parent static:FoRFilterPushDownRule slot=0 parent=vortex.filter(i32, len=43) child=fastlanes.for(i32, len=4096) -> fastlanes.for(i32, len=43)
          done output=fastlanes.for(i32, len=43)
        reduce_parent static:ExtensionFilterPushDownRule slot=0 parent=vortex.filter(vortex.date[days](i32), len=43) child=vortex.ext(vortex.date[days](i32), len=4096) -> vortex.ext(vortex.date[days](i32), len=43)
        done output=vortex.ext(vortex.date[days](i32), len=43)
      optimize root=vortex.filter(utf8, len=43) session=false
        reduce_parent static:FilterReduceAdaptor(Dict) slot=0 parent=vortex.filter(utf8, len=43) child=vortex.dict(utf8, len=4096) -> vortex.dict(utf8, len=43)
        done output=vortex.dict(utf8, len=43)
      reduce FilterStructRule: vortex.filter({l_quantity=decimal(15,2), l_shipdate=vortex.date[days](i32), l_shipmode=utf8}, len=43) -> vortex.struct({l_quantity=decimal(15,2), l_shipdate=vortex.date[days](i32), l_shipmode=utf8}, len=43)
      done output=vortex.struct({l_quantity=decimal(15,2), l_shipdate=vortex.date[days](i32), l_shipmode=utf8}, len=43)
    ");
    insta::assert_snapshot!(executed.trace.to_string(), @"
    execute_until target=AnyCanonical root=vortex.struct({l_quantity=decimal(15,2), l_shipdate=vortex.date[days](i32), l_shipmode=utf8}, len=43)
      iter 0 current=vortex.struct({l_quantity=decimal(15,2), l_shipdate=vortex.date[days](i32), l_shipmode=utf8}, len=43) builder_active=false
      return output=vortex.struct({l_quantity=decimal(15,2), l_shipdate=vortex.date[days](i32), l_shipmode=utf8}, len=43)
    ");

    Ok(())
}

#[test]
fn trace_scan_take_on_compressed_table() -> VortexResult<()> {
    let compressed = project(&compressed_lineitem()?)?;
    let len = compressed.len() as u64;
    // A take is expressed as a `DictArray` whose codes are the take indices.
    let indices = PrimitiveArray::from_iter((0..64u64).map(|i| (i * 941) % len)).into_array();

    let lazy = DictArray::try_new(indices.clone(), compressed)?.into_array();
    let expected = DictArray::try_new(indices, project(&lineitem()?)?)?.into_array();
    let [optimized, executed] = optimize_then_execute(lazy, &expected)?;

    insta::assert_snapshot!(optimized.trace.to_string(), @"
    optimize root=vortex.dict({l_quantity=decimal(15,2), l_shipdate=vortex.date[days](i32), l_shipmode=utf8}, len=64) session=false
      optimize root=vortex.dict(vortex.date[days](i32), len=64) session=false
        reduce_parent static:TakeReduceAdaptor(Extension) slot=1 parent=vortex.dict(vortex.date[days](i32), len=64) child=vortex.ext(vortex.date[days](i32), len=4096) -> vortex.ext(vortex.date[days](i32), len=64)
        done output=vortex.ext(vortex.date[days](i32), len=64)
      reduce_parent static:TakeReduceAdaptor(Struct) slot=1 parent=vortex.dict({l_quantity=decimal(15,2), l_shipdate=vortex.date[days](i32), l_shipmode=utf8}, len=64) child=vortex.struct({l_quantity=decimal(15,2), l_shipdate=vortex.date[days](i32), l_shipmode=utf8}, len=4096) -> vortex.struct({l_quantity=decimal(15,2), l_shipdate=vortex.date[days](i32), l_shipmode=utf8}, len=64)
      done output=vortex.struct({l_quantity=decimal(15,2), l_shipdate=vortex.date[days](i32), l_shipmode=utf8}, len=64)
    ");
    insta::assert_snapshot!(executed.trace.to_string(), @"
    execute_until target=AnyCanonical root=vortex.struct({l_quantity=decimal(15,2), l_shipdate=vortex.date[days](i32), l_shipmode=utf8}, len=64)
      iter 0 current=vortex.struct({l_quantity=decimal(15,2), l_shipdate=vortex.date[days](i32), l_shipmode=utf8}, len=64) builder_active=false
      return output=vortex.struct({l_quantity=decimal(15,2), l_shipdate=vortex.date[days](i32), l_shipmode=utf8}, len=64)
    ");

    Ok(())
}

/// Compress `batches` lineitem batches at `scale_factor` and decompress them, returning how many
/// scatters went through the chunk-local `PatchesV2` path.
fn count_patches_v2_applies(scale_factor: f64, batch_size: usize) -> VortexResult<u64> {
    use tpchgen::generators::OrderGenerator;
    use tpchgen::generators::PartSuppGenerator;
    use tpchgen_arrow::OrderArrow;
    use tpchgen_arrow::PartSuppArrow;
    use vortex_fastlanes::bitpack_decompress::force_patches_v2_scatter;
    use vortex_fastlanes::bitpack_decompress::patches_v2_apply_count;

    force_patches_v2_scatter(true);
    let before = patches_v2_apply_count();
    let mut ctx = execution_ctx();
    let session = trace_session();
    let mut roundtrip = |batch: RecordBatch| -> VortexResult<()> {
        let schema = batch.schema();
        let array = session.arrow().from_arrow_record_batch(batch, &schema)?;
        let compressed = BtrBlocksCompressor::default().compress(&array, &mut ctx)?;
        // A canonical struct keeps compressed children, so decode each column explicitly.
        let columns: Vec<ArrayRef> = compressed
            .as_::<Struct>()
            .iter_unmasked_fields()
            .cloned()
            .collect();
        for column in columns {
            let decoded = column.execute::<Canonical>(&mut ctx)?.into_array();
            assert_eq!(decoded.len(), array.len());
        }
        Ok(())
    };

    let lineitem = LineItemGenerator::new_with_distributions_and_text_pool(
        scale_factor,
        1,
        1,
        Distributions::static_default(),
        &TEXT_POOL,
    );
    for batch in LineItemArrow::new(lineitem).with_batch_size(batch_size) {
        roundtrip(batch)?;
    }
    let orders = OrderGenerator::new_with_distributions_and_text_pool(
        scale_factor,
        1,
        1,
        Distributions::static_default(),
        &TEXT_POOL,
    );
    for batch in OrderArrow::new(orders).with_batch_size(batch_size) {
        roundtrip(batch)?;
    }
    let partsupp = PartSuppGenerator::new_with_text_pool(scale_factor, 1, 1, &TEXT_POOL);
    for batch in PartSuppArrow::new(partsupp).with_batch_size(batch_size) {
        roundtrip(batch)?;
    }
    Ok(patches_v2_apply_count() - before)
}

/// Lineitem compression produces bit-packed columns with patches, and decompressing them goes
/// through the chunk-local `PatchesV2` scatter.
#[test]
fn lineitem_decompress_uses_patches_v2() -> VortexResult<()> {
    let applies = count_patches_v2_applies(0.01, 1 << 14)?;
    assert!(
        applies > 0,
        "expected decompression to scatter patches through PatchesV2"
    );
    Ok(())
}

/// The full TPC-H scale-factor-1 lineitem validation. Run manually:
/// `TPCH_SF=1 cargo test --release -p vortex-btrblocks lineitem_decompress -- --ignored --nocapture`
#[test]
#[ignore = "generates and compresses six million lineitem rows"]
fn lineitem_sf1_decompress_uses_patches_v2() -> VortexResult<()> {
    let scale_factor = std::env::var("TPCH_SF")
        .ok()
        .and_then(|sf| sf.parse().ok())
        .unwrap_or(1.0);
    let applies = count_patches_v2_applies(scale_factor, 1 << 16)?;
    println!("PatchesV2 scatters at SF {scale_factor}: {applies}");
    assert!(
        applies > 0,
        "expected decompression to scatter patches through PatchesV2"
    );
    Ok(())
}

/// Per-table TPC-H report: compress every table at the given scale factor, decode every column,
/// and report how many patched arrays each table produced and how many scattered through
/// `PatchesV2`. Run manually:
/// `cargo test --release -p vortex-btrblocks tpch_per_table -- --ignored --nocapture`
#[test]
#[ignore = "generates and compresses all TPC-H tables at scale factor one"]
fn tpch_per_table_patches_v2_report() -> VortexResult<()> {
    use tpchgen::generators::CustomerGenerator;
    use tpchgen::generators::NationGenerator;
    use tpchgen::generators::OrderGenerator;
    use tpchgen::generators::PartGenerator;
    use tpchgen::generators::PartSuppGenerator;
    use tpchgen::generators::RegionGenerator;
    use tpchgen::generators::SupplierGenerator;
    use tpchgen_arrow::CustomerArrow;
    use tpchgen_arrow::NationArrow;
    use tpchgen_arrow::OrderArrow;
    use tpchgen_arrow::PartArrow;
    use tpchgen_arrow::PartSuppArrow;
    use tpchgen_arrow::RegionArrow;
    use tpchgen_arrow::SupplierArrow;
    use vortex_fastlanes::bitpack_decompress::force_patches_v2_scatter;
    use vortex_fastlanes::bitpack_decompress::patches_v2_apply_count;

    force_patches_v2_scatter(true);
    let scale_factor: f64 = std::env::var("TPCH_SF")
        .ok()
        .and_then(|sf| sf.parse().ok())
        .unwrap_or(1.0);
    let batch_size = 1 << 16;
    let mut ctx = execution_ctx();
    let session = trace_session();

    let mut report = |table: &str,
                      batches: &mut dyn Iterator<Item = RecordBatch>|
     -> VortexResult<()> {
        let before = patches_v2_apply_count();
        let mut rows = 0usize;
        let mut patched_arrays = 0usize;
        let mut bitpacked_arrays = 0usize;
        for batch in batches {
            let schema = batch.schema();
            let array = session.arrow().from_arrow_record_batch(batch, &schema)?;
            rows += array.len();
            let compressed = BtrBlocksCompressor::default().compress(&array, &mut ctx)?;
            let tree = compressed.display_tree().to_string();
            patched_arrays += tree.matches("patch_indices").count();
            bitpacked_arrays += tree.matches("fastlanes.bitpacked").count();
            let columns: Vec<(String, ArrayRef)> = compressed
                .as_::<Struct>()
                .iter_unmasked_fields()
                .cloned()
                .enumerate()
                .map(|(idx, column)| (format!("column{idx}"), column))
                .collect();
            for (name, column) in columns {
                let column_tree = column.display_tree().to_string();
                let column_patched = column_tree.matches("patch_indices").count();
                let column_before = patches_v2_apply_count();
                column.execute::<Canonical>(&mut ctx)?;
                let column_applies = patches_v2_apply_count() - column_before;
                if column_patched > 0 && std::env::var("TPCH_COLUMN_DEBUG").is_ok() {
                    let root = column_tree.lines().next().unwrap_or("").trim().to_string();
                    println!(
                        "  {table} {name}: patched={column_patched} scatters={column_applies} root={root}"
                    );
                    if column_applies == 0 && std::env::var("TPCH_TREE_DEBUG").is_ok() {
                        println!("{column_tree}");
                    }
                }
            }
        }
        let applies = patches_v2_apply_count() - before;
        println!(
            "{table:<10} rows={rows:<8} bitpacked_arrays={bitpacked_arrays:<4} \
             patched_arrays={patched_arrays:<4} patches_v2_scatters={applies}"
        );
        Ok(())
    };

    let lineitem = LineItemGenerator::new_with_distributions_and_text_pool(
        scale_factor,
        1,
        1,
        Distributions::static_default(),
        &TEXT_POOL,
    );
    report(
        "lineitem",
        &mut LineItemArrow::new(lineitem).with_batch_size(batch_size),
    )?;
    let orders = OrderGenerator::new_with_distributions_and_text_pool(
        scale_factor,
        1,
        1,
        Distributions::static_default(),
        &TEXT_POOL,
    );
    report(
        "orders",
        &mut OrderArrow::new(orders).with_batch_size(batch_size),
    )?;
    let partsupp = PartSuppGenerator::new_with_text_pool(scale_factor, 1, 1, &TEXT_POOL);
    report(
        "partsupp",
        &mut PartSuppArrow::new(partsupp).with_batch_size(batch_size),
    )?;
    let customer = CustomerGenerator::new_with_distributions_and_text_pool(
        scale_factor,
        1,
        1,
        Distributions::static_default(),
        &TEXT_POOL,
    );
    report(
        "customer",
        &mut CustomerArrow::new(customer).with_batch_size(batch_size),
    )?;
    let part = PartGenerator::new_with_distributions_and_text_pool(
        scale_factor,
        1,
        1,
        Distributions::static_default(),
        &TEXT_POOL,
    );
    report(
        "part",
        &mut PartArrow::new(part).with_batch_size(batch_size),
    )?;
    let supplier = SupplierGenerator::new_with_distributions_and_text_pool(
        scale_factor,
        1,
        1,
        Distributions::static_default(),
        &TEXT_POOL,
    );
    report(
        "supplier",
        &mut SupplierArrow::new(supplier).with_batch_size(batch_size),
    )?;
    report(
        "nation",
        &mut NationArrow::new(NationGenerator::default()).with_batch_size(batch_size),
    )?;
    report(
        "region",
        &mut RegionArrow::new(RegionGenerator::default()).with_batch_size(batch_size),
    )?;
    Ok(())
}

/// Reports compressed sizes with and without bitpacked patch index children, per TPC-H table.
///
/// Run with `TPCH_SF=1` in release for the report the PR quotes:
/// `TPCH_SF=1 cargo test -p vortex-btrblocks --release tpch_patch_index_compression_report -- --ignored --nocapture`
#[test]
#[ignore = "slow: generates TPC-H tables; run explicitly with --ignored"]
fn tpch_patch_index_compression_report() -> VortexResult<()> {
    use tpchgen::generators::OrderGenerator;
    use tpchgen::generators::PartSuppGenerator;
    use tpchgen_arrow::OrderArrow;
    use tpchgen_arrow::PartSuppArrow;

    use crate::force_patch_index_bitpack;

    let scale_factor: f64 = std::env::var("TPCH_SF")
        .ok()
        .and_then(|sf| sf.parse().ok())
        .unwrap_or(0.1);
    let batch_size = 1 << 16;
    let mut ctx = execution_ctx();
    let session = trace_session();

    let mut report =
        |table: &str, batches: &mut dyn Iterator<Item = RecordBatch>| -> VortexResult<()> {
            let mut raw = 0u64;
            let mut packed = 0u64;
            let mut verified = false;
            for batch in batches {
                let schema = batch.schema();
                let array = session.arrow().from_arrow_record_batch(batch, &schema)?;

                force_patch_index_bitpack(false);
                let plain = BtrBlocksCompressor::default().compress(&array, &mut ctx)?;
                force_patch_index_bitpack(true);
                let bitpacked = BtrBlocksCompressor::default().compress(&array, &mut ctx)?;
                raw += plain.nbytes();
                packed += bitpacked.nbytes();

                // Prove the bitpacked patch indices decode losslessly, once per table.
                if !verified {
                    let expected = plain.clone().execute::<Canonical>(&mut ctx)?.into_array();
                    let actual = bitpacked
                        .clone()
                        .execute::<Canonical>(&mut ctx)?
                        .into_array();
                    assert_arrays_eq!(expected, actual, &mut ctx);
                    verified = true;
                }
            }
            let delta = raw as i64 - packed as i64;
            println!(
                "{table:<10} plain={raw:<12} bitpacked_patch_indices={packed:<12} saved={delta} \
             ({:.3}%)",
                delta as f64 * 100.0 / raw as f64
            );
            Ok(())
        };

    let lineitem = LineItemGenerator::new_with_distributions_and_text_pool(
        scale_factor,
        1,
        1,
        Distributions::static_default(),
        &TEXT_POOL,
    );
    report(
        "lineitem",
        &mut LineItemArrow::new(lineitem).with_batch_size(batch_size),
    )?;
    let orders = OrderGenerator::new_with_distributions_and_text_pool(
        scale_factor,
        1,
        1,
        Distributions::static_default(),
        &TEXT_POOL,
    );
    report(
        "orders",
        &mut OrderArrow::new(orders).with_batch_size(batch_size),
    )?;
    let partsupp = PartSuppGenerator::new_with_text_pool(scale_factor, 1, 1, &TEXT_POOL);
    report(
        "partsupp",
        &mut PartSuppArrow::new(partsupp).with_batch_size(batch_size),
    )?;
    force_patch_index_bitpack(true);
    Ok(())
}
