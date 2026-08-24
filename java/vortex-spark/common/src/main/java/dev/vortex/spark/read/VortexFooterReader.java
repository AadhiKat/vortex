// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

package dev.vortex.spark.read;

import dev.vortex.api.DataSource;
import dev.vortex.api.Session;
import dev.vortex.arrow.ArrowAllocation;
import dev.vortex.io.NativeReadable;
import dev.vortex.spark.ArrowUtils;
import dev.vortex.spark.VortexSparkSession;
import dev.vortex.spark.io.VortexFile;
import dev.vortex.spark.io.VortexIo;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.OptionalLong;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import org.apache.hadoop.fs.FileStatus;
import org.apache.spark.sql.types.Metadata;
import org.apache.spark.sql.types.StructField;
import org.apache.spark.sql.types.StructType;

/** Reads schema and row-count metadata from individual Vortex file footers. */
public final class VortexFooterReader {
    /** Option bounding how many footers scan statistics may read; {@code 0} removes the bound. */
    public static final String MAX_FILES_OPTION = "vortex.stats.maxFiles";

    private static final int DEFAULT_MAX_PARALLELISM = 8;
    private static final int DEFAULT_MAX_FILES = 1000;

    private VortexFooterReader() {}

    /**
     * Infers a data schema from the first Vortex file, or returns null when the listing is empty.
     *
     * @throws IllegalArgumentException if the listing holds files but none of them is a Vortex file
     */
    public static StructType inferSchema(List<FileStatus> files, VortexIo io, Map<String, String> formatOptions) {
        boolean sawFile = false;
        for (FileStatus status : files) {
            if (!status.isFile()) {
                continue;
            }
            sawFile = true;
            if (VortexFile.hasVortexExtension(status.getPath().getName())) {
                VortexFile file = new VortexFile(status.getPath().toString(), status.getLen());
                return withDataSource(file, io, formatOptions, source -> {
                    StructField[] fields = source.arrowSchema(ArrowAllocation.rootAllocator()).getFields().stream()
                            .map(field -> new StructField(
                                    field.getName(),
                                    ArrowUtils.fromArrowField(field),
                                    field.isNullable(),
                                    Metadata.empty()))
                            .toArray(StructField[]::new);
                    return new StructType(fields);
                });
            }
        }
        if (sawFile) {
            throw new IllegalArgumentException(
                    "No Vortex file found to infer a schema from: every file in a Vortex dataset must end with "
                            + VortexFile.EXTENSION);
        }
        return null;
    }

    /** Returns the footer row count for one file. */
    public static OptionalLong rowCount(VortexFile file, VortexIo io, Map<String, String> formatOptions) {
        return withDataSource(
                file, io, formatOptions, source -> source.rowCount().asOptional());
    }

    /**
     * Sums footer row counts in a bounded pool.
     *
     * <p>Returns empty if any footer has no estimate, or if the dataset holds more files than
     * {@value #MAX_FILES_OPTION} allows. Each footer costs a read against storage on the driver, so a large dataset
     * would otherwise pay for the whole listing before the job starts.
     */
    public static OptionalLong sumRowCounts(List<VortexFile> files, VortexIo io, Map<String, String> formatOptions) {
        if (files.isEmpty()) {
            return OptionalLong.of(0);
        }
        int maxFiles =
                Integer.parseInt(formatOptions.getOrDefault(MAX_FILES_OPTION, Integer.toString(DEFAULT_MAX_FILES)));
        if (maxFiles > 0 && files.size() > maxFiles) {
            return OptionalLong.empty();
        }
        int configured = Integer.parseInt(
                formatOptions.getOrDefault("vortex.stats.parallelism", Integer.toString(DEFAULT_MAX_PARALLELISM)));
        if (configured < 1) {
            throw new IllegalArgumentException("vortex.stats.parallelism must be at least 1");
        }
        int parallelism = Math.min(configured, files.size());
        ExecutorService executor = Executors.newFixedThreadPool(parallelism);
        try {
            List<Future<OptionalLong>> futures = new ArrayList<>(files.size());
            for (VortexFile file : files) {
                futures.add(executor.submit(() -> rowCount(file, io, formatOptions)));
            }
            long total = 0;
            for (Future<OptionalLong> future : futures) {
                OptionalLong count = future.get();
                if (count.isEmpty()) {
                    return OptionalLong.empty();
                }
                total = Math.addExact(total, count.getAsLong());
            }
            return OptionalLong.of(total);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new RuntimeException("Interrupted while reading Vortex footer statistics", e);
        } catch (ExecutionException e) {
            Throwable cause = e.getCause();
            if (cause instanceof RuntimeException runtimeException) {
                throw runtimeException;
            }
            throw new RuntimeException("Failed to read Vortex footer statistics", cause);
        } finally {
            executor.shutdownNow();
        }
    }

    private static <T> T withDataSource(
            VortexFile file, VortexIo io, Map<String, String> formatOptions, DataSourceFunction<T> function) {
        Session session = VortexSparkSession.get(formatOptions);
        NativeReadable readable = null;
        Throwable failure = null;
        try {
            readable = io.openReadable(file);
            DataSource source = DataSource.open(session, List.of(readable), io.readConcurrency());
            return function.apply(source);
        } catch (RuntimeException | Error e) {
            failure = e;
            throw e;
        } finally {
            if (readable != null) {
                try {
                    readable.close();
                } catch (IOException e) {
                    UncheckedIOException closeFailure =
                            new UncheckedIOException("Failed to close footer readable for " + file.path(), e);
                    if (failure != null) {
                        failure.addSuppressed(closeFailure);
                    } else {
                        throw closeFailure;
                    }
                }
            }
        }
    }

    @FunctionalInterface
    private interface DataSourceFunction<T> {
        T apply(DataSource source);
    }
}
