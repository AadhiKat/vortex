// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::path::PathBuf;

use anyhow::Result;
use async_trait::async_trait;
use tokio::fs::File as TokioFile;
use tokio::io::AsyncWriteExt;
use vortex::array::ArrayRef;
use vortex::array::ExecutionCtx;
use vortex::array::IntoArray;
use vortex::array::stream::ArrayStreamExt;
use vortex::file::OpenOptionsSessionExt;
use vortex::file::WriteOptionsSessionExt;

use crate::CompactionStrategy;
use crate::Format;
use crate::IdempotentPath;
use crate::SESSION;
use crate::conversions::parquet_to_vortex_chunks;
use crate::datasets::Dataset;
use crate::datasets::data_downloads::download_data;
use crate::idempotent_async;
use crate::random_access::BenchDataset;

/// Dataset identifier used for data path generation.
pub const DATASET: &str = "taxi";

/// Total number of rows in the taxi dataset.
pub const ROW_COUNT: u64 = 3_339_715;

pub struct TaxiData;

#[async_trait]
impl Dataset for TaxiData {
    fn name(&self) -> &str {
        "taxi"
    }

    async fn to_vortex_array(&self, _ctx: &mut ExecutionCtx) -> Result<ArrayRef> {
        fetch_taxi_data().await
    }

    async fn to_parquet_path(&self) -> Result<PathBuf> {
        taxi_data_parquet().await
    }
}

#[async_trait]
impl BenchDataset for TaxiData {
    fn name(&self) -> &str {
        "taxi"
    }

    fn row_count(&self) -> u64 {
        ROW_COUNT
    }

    async fn path(&self, format: Format) -> Result<PathBuf> {
        match format {
            Format::OnDiskVortex => taxi_data_vortex().await,
            Format::VortexCompact => taxi_data_vortex_compact().await,
            Format::Parquet => taxi_data_parquet().await,
            other => unimplemented!("Random access bench not implemented for {other}"),
        }
    }
}

pub async fn taxi_data_parquet() -> Result<PathBuf> {
    let taxi_parquet_fpath = "taxi/taxi.parquet".to_data_path();
    let taxi_data_url =
        "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2023-11.parquet";
    download_data(taxi_parquet_fpath, taxi_data_url).await
}

pub async fn fetch_taxi_data() -> Result<ArrayRef> {
    let vortex_data = taxi_data_vortex().await?;
    Ok(SESSION
        .open_options()
        .open_path(vortex_data)
        .await?
        .scan()?
        .into_array_stream()?
        .read_all()
        .await?)
}

pub async fn taxi_data_vortex() -> Result<PathBuf> {
    idempotent_async("taxi/taxi.vortex", |output_fname| async move {
        let buf = output_fname.to_path_buf();
        let mut output_file = TokioFile::create(output_fname).await?;

        let data = parquet_to_vortex_chunks(taxi_data_parquet().await?).await?;

        SESSION
            .write_options()
            .write(&mut output_file, data.into_array().to_array_stream())
            .await?;
        output_file.flush().await?;
        Ok(buf)
    })
    .await
}

pub async fn taxi_data_vortex_compact() -> Result<PathBuf> {
    idempotent_async("taxi/taxi-compact.vortex", |output_fname| async move {
        let buf = output_fname.to_path_buf();
        let mut output_file = TokioFile::create(output_fname).await?;

        // This is the only difference to `taxi_data_vortex`.
        let write_options = CompactionStrategy::Compact.apply_options(SESSION.write_options());

        let data = parquet_to_vortex_chunks(taxi_data_parquet().await?).await?;

        write_options
            .write(&mut output_file, data.into_array().to_array_stream())
            .await?;

        output_file.flush().await?;
        Ok(buf)
    })
    .await
}

#[cfg(test)]
mod tests {
    use vortex::array::ArrayEq;
    use vortex::array::Canonical;
    use vortex::array::EqMode;
    use vortex::array::VortexSessionExecute;
    use vortex::array::arrays::Struct;
    use vortex::array::arrays::chunked::ChunkedArrayExt;
    use vortex::array::arrays::struct_::StructArrayExt;
    use vortex::array::patches_v2::patches_v2_mode_applies;
    use vortex::compressor::BtrBlocksCompressorBuilder;
    use vortex::compressor::FloatQuantV2Scheme;
    use vortex::compressor::SchemeExt;
    use vortex::compressor::float_quant_v2_encode_counts;

    use super::*;
    use crate::conversions::parquet_to_vortex_chunks;

    /// Compress the taxi dataset with the default schemes (FloatQuantV2 enabled), decode it back,
    /// and report which patch combine modes were exercised.
    ///
    /// Every column is also compressed by a control compressor with FloatQuantV2 excluded, so a
    /// column that fails equality under both compressors points at the comparison or another
    /// scheme, not at FloatQuantV2.
    ///
    /// Ignored: downloads the taxi parquet file. Run with:
    /// `cargo test -p vortex-bench --release taxi_float_quant -- --ignored --nocapture`
    #[tokio::test(flavor = "multi_thread")]
    #[ignore]
    async fn taxi_float_quant_v2_report() -> Result<()> {
        let chunks = parquet_to_vortex_chunks(taxi_data_parquet().await?).await?;
        let compressor = BtrBlocksCompressorBuilder::default().build();
        let control_compressor = BtrBlocksCompressorBuilder::default()
            .exclude_schemes([FloatQuantV2Scheme.id()])
            .build();
        let mut ctx = SESSION.create_execution_ctx();

        let mut plain_bytes = 0u64;
        let mut compressed_bytes = 0u64;
        let mut control_bytes = 0u64;
        let mut quant_nodes = 0usize;
        for idx in 0..chunks.nchunks() {
            let chunk = chunks.chunk(idx);
            let compressed = compressor.compress(chunk, &mut ctx)?;
            let control_compressed = control_compressor.compress(chunk, &mut ctx)?;
            plain_bytes += chunk.nbytes() as u64;
            compressed_bytes += compressed.nbytes() as u64;
            control_bytes += control_compressed.nbytes() as u64;
            quant_nodes += compressed
                .tree_display()
                .to_string()
                .matches("float_quant_v2")
                .count();

            let expected = chunk.clone().execute::<Canonical>(&mut ctx)?.into_array();
            let decoded = compressed.execute::<Canonical>(&mut ctx)?.into_array();
            let control_decoded = control_compressed
                .execute::<Canonical>(&mut ctx)?
                .into_array();
            let expected = expected.as_::<Struct>();
            let decoded = decoded.as_::<Struct>();
            let control_decoded = control_decoded.as_::<Struct>();
            for (field_idx, name) in expected.names().iter().enumerate() {
                // Struct canonicalization is shallow: execute each field so encoded children
                // (including FloatQuantV2) actually decode.
                let exp = expected
                    .unmasked_field(field_idx)
                    .clone()
                    .execute::<Canonical>(&mut ctx)?
                    .into_array();
                let quant = decoded
                    .unmasked_field(field_idx)
                    .clone()
                    .execute::<Canonical>(&mut ctx)?
                    .into_array();
                let control = control_decoded
                    .unmasked_field(field_idx)
                    .clone()
                    .execute::<Canonical>(&mut ctx)?
                    .into_array();
                let quant_eq = exp.array_eq(&quant, EqMode::Value);
                let control_eq = exp.array_eq(&control, EqMode::Value);
                if quant_eq != control_eq {
                    println!(
                        "chunk {idx} field {name}: quant_eq={quant_eq} control_eq={control_eq}"
                    );
                }
                assert!(
                    quant_eq || !control_eq,
                    "chunk {idx} field {name} mismatches only with FloatQuantV2 enabled"
                );
            }
        }

        let (low_encodes, high_encodes) = float_quant_v2_encode_counts();
        let (replace_applies, low_applies, high_applies) = patches_v2_mode_applies();
        println!("taxi: plain={plain_bytes} quant={compressed_bytes} control={control_bytes}");
        println!("float_quant_v2 nodes selected: {quant_nodes}");
        println!("float_quant_v2 encodes: combine_low={low_encodes} combine_high={high_encodes}");
        println!(
            "patches_v2 applies: replace={replace_applies} combine_low={low_applies} \
             combine_high={high_applies}"
        );
        Ok(())
    }
}
