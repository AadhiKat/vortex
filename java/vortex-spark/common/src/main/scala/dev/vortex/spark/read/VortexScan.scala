// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

package dev.vortex.spark.read

import java.util.OptionalLong

import scala.collection.JavaConverters._

import org.apache.hadoop.fs.Path

import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.catalyst.FileSourceOptions
import org.apache.spark.sql.catalyst.expressions.Expression
import org.apache.spark.sql.connector.expressions.aggregate.Aggregation
import org.apache.spark.sql.connector.read.{PartitionReaderFactory, Statistics}
import org.apache.spark.sql.execution.datasources.{
  AggregatePushDownUtils,
  PartitioningAwareFileIndex
}
import org.apache.spark.sql.execution.datasources.v2.FileScan
import org.apache.spark.sql.sources.Filter
import org.apache.spark.sql.types.StructType
import org.apache.spark.sql.util.CaseInsensitiveStringMap

import dev.vortex.spark.io.{VortexFile, VortexIo}

/** A Vortex scan planned by Spark's file source framework. */
final class VortexScan(
    override val sparkSession: SparkSession,
    override val fileIndex: PartitioningAwareFileIndex,
    override val dataSchema: StructType,
    override val readDataSchema: StructType,
    override val readPartitionSchema: StructType,
    val options: CaseInsensitiveStringMap,
    val pushedFilters: Array[Filter],
    val pushedAggregation: Option[Aggregation],
    override val partitionFilters: Seq[Expression],
    override val dataFilters: Seq[Expression]
) extends FileScan {

  private val optionMap = options.asCaseSensitiveMap
  private val hadoopConf =
    sparkSession.sessionState.newHadoopConfWithOptions(optionMap.asScala.toMap)
  private val io = VortexIo.create(optionMap, hadoopConf)

  override def isSplitable(path: Path): Boolean = false

  override def readSchema(): StructType =
    if (pushedAggregation.nonEmpty) readDataSchema else super.readSchema()

  override def createReaderFactory(): PartitionReaderFactory = {
    val fileOptions = new FileSourceOptions(optionMap.asScala.toMap)
    pushedAggregation match {
      case Some(aggregation) =>
        new VortexAggregateReaderFactory(
          fileOptions,
          io,
          optionMap,
          readDataSchema,
          readPartitionSchema,
          aggregation
        )
      case None =>
        new VortexPartitionReaderFactory(
          fileOptions,
          io,
          optionMap,
          dataSchema,
          readDataSchema,
          readPartitionSchema,
          pushedFilters
        )
    }
  }

  override def estimateStatistics(): Statistics = cachedStatistics

  private lazy val cachedStatistics: Statistics = {
    val base = super.estimateStatistics()
    val rows =
      if (optionMap.getOrDefault("vortex.stats.rowCount", "true").toBoolean) {
        // Count over the same file set the scan will read, so statistics and execution cannot
        // disagree about what belongs to the dataset.
        val files = partitions
          .flatMap(_.files)
          .map(file => new VortexFile(file.toPath.toString, file.fileSize))
        VortexFooterReader.sumRowCounts(files.asJava, io, optionMap)
      } else {
        OptionalLong.empty()
      }
    new Statistics {
      override def sizeInBytes(): OptionalLong = base.sizeInBytes()
      override def numRows(): OptionalLong = rows
    }
  }

  override def equals(other: Any): Boolean = other match {
    case scan: VortexScan =>
      val aggregationsEqual =
        (pushedAggregation, scan.pushedAggregation) match {
          case (Some(left), Some(right)) =>
            AggregatePushDownUtils.equivalentAggregations(left, right)
          case (None, None) => true
          case _            => false
        }
      super.equals(
        scan
      ) && dataSchema == scan.dataSchema && options == scan.options &&
      equivalentFilters(pushedFilters, scan.pushedFilters) && aggregationsEqual
    case _ => false
  }

  override def hashCode(): Int = getClass.hashCode()

  override def getMetaData(): Map[String, String] = {
    val aggregation = pushedAggregation
      .map(value => seqToString(value.aggregateExpressions().toSeq))
      .getOrElse("[]")
    val groupBy = pushedAggregation
      .map(value => seqToString(value.groupByExpressions().toSeq))
      .getOrElse("[]")
    super.getMetaData() ++ Map(
      "PushedFilters" -> seqToString(pushedFilters.toSeq),
      "PushedAggregation" -> aggregation,
      "PushedGroupBy" -> groupBy
    )
  }
}
