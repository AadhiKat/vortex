// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

package dev.vortex.spark.io;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.ObjectInputStream;
import java.io.ObjectOutputStream;
import java.util.Map;
import org.apache.hadoop.conf.Configuration;
import org.junit.jupiter.api.Test;

final class VortexIoTest {
    @Test
    void readConcurrencyDefaultsToNativeDefault() {
        VortexIo io = VortexIo.create(Map.of(), new Configuration());

        assertEquals(0, io.readConcurrency());
    }

    @Test
    void readConcurrencyIsParsedAndValidated() {
        Configuration conf = new Configuration();

        assertEquals(
                8,
                VortexIo.create(Map.of(VortexIo.READ_CONCURRENCY_OPTION, "8"), conf)
                        .readConcurrency());
        assertThrows(
                IllegalArgumentException.class,
                () -> VortexIo.create(Map.of(VortexIo.READ_CONCURRENCY_OPTION, "-1"), conf));
        assertThrows(
                NumberFormatException.class,
                () -> VortexIo.create(Map.of(VortexIo.READ_CONCURRENCY_OPTION, "many"), conf));
    }

    @Test
    void settingsAndConfigurationSurviveSerialization() throws IOException, ClassNotFoundException {
        Configuration conf = new Configuration();
        conf.set("fs.s3a.endpoint", "https://storage.example");
        VortexIo io = VortexIo.create(Map.of(VortexIo.READ_CONCURRENCY_OPTION, "4"), conf);

        VortexIo shipped = roundTrip(io);

        assertEquals(4, shipped.readConcurrency());
        assertEquals("https://storage.example", shipped.hadoopConf().get("fs.s3a.endpoint"));
    }

    private static VortexIo roundTrip(VortexIo io) throws IOException, ClassNotFoundException {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        try (ObjectOutputStream out = new ObjectOutputStream(bytes)) {
            out.writeObject(io);
        }
        try (ObjectInputStream in = new ObjectInputStream(new ByteArrayInputStream(bytes.toByteArray()))) {
            return (VortexIo) in.readObject();
        }
    }
}
