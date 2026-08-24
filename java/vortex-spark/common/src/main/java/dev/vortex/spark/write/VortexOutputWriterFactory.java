// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

package dev.vortex.spark.write;

import com.google.common.collect.ImmutableMap;
import dev.vortex.spark.io.HadoopWritable;
import java.util.Map;
import org.apache.hadoop.mapreduce.TaskAttemptContext;
import org.apache.spark.sql.execution.datasources.OutputWriter;
import org.apache.spark.sql.execution.datasources.OutputWriterFactory;
import org.apache.spark.sql.types.StructType;
import org.apache.spark.sql.util.CaseInsensitiveStringMap;

/** Creates Vortex output writers at paths assigned by Spark's file commit protocol. */
public final class VortexOutputWriterFactory extends OutputWriterFactory {
    private static final long serialVersionUID = 1L;

    private final StructType schema;
    private final ImmutableMap<String, String> options;

    public VortexOutputWriterFactory(StructType schema, Map<String, String> options) {
        this.schema = schema;
        this.options = ImmutableMap.copyOf(options);
    }

    @Override
    public String getFileExtension(TaskAttemptContext context) {
        return ".vortex";
    }

    @Override
    public OutputWriter newInstance(String path, StructType dataSchema, TaskAttemptContext context) {
        return new VortexOutputWriter(
                path,
                schema,
                new CaseInsensitiveStringMap(options),
                HadoopWritable.create(context.getConfiguration(), path));
    }
}
