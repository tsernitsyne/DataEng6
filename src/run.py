"""Run the full homework locally against the original vacancy CSV."""

import argparse
import hashlib
import json
import os
import sys
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import pyiceberg
from pyspark.sql import SparkSession, functions as F

from lake import ingest_bronze, make_archive, open_catalog, spark_scan, write_gold, write_silver
from model import evaluate_model
from stages import clean_silver, exchange_rates, stack_statistics, with_threshold
from verification import archive_summary, compare_hw3, compare_snapshots, show_history, top_frequency


ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


def make_spark(master, temp_dir):
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    spark = (SparkSession.builder.appName("DataEng6 PHP Lakehouse").master(master)
             .config("spark.driver.memory", "3g")
             .config("spark.ui.showConsoleProgress", "false")
             .config("spark.sql.shuffle.partitions", 12)
             .config("spark.sql.session.timeZone", "Europe/Moscow")
             .config("spark.ui.enabled", "false")
             .config("spark.local.dir", temp_dir.as_posix())
             .config("spark.hadoop.fs.file.impl", "org.apache.hadoop.fs.RawLocalFileSystem")
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")
    return spark


def run(input_file, lake_root, results, master, as_of):
    with input_file.open("rb") as stream:
        sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    reference = json.loads((ROOT / "reference/hw3_top.json").read_text(encoding="utf-8"))
    if sha256 != reference["raw_sha256"]:
        raise ValueError(f"Expected the original HW3 input (SHA-256 {reference['raw_sha256']}), got {sha256}")
    lake_root.mkdir(parents=True, exist_ok=False)
    results.mkdir(parents=True, exist_ok=True)
    catalog = open_catalog(lake_root)
    bronze, bronze_count = ingest_bronze(catalog, input_file)
    assert bronze.scan().count() == bronze_count
    assert bronze_count == reference["raw_rows"]
    print(f"Bronze: {bronze_count} rows, {len(bronze.schema().fields)} string columns", flush=True)

    spark = make_spark(master, lake_root / "spark-local")
    try:
        raw = spark_scan(spark, bronze)
        rates = exchange_rates(spark, ROOT / "reference/cbr_rates.csv")
        cleaned, quality, cached_checks = clean_silver(raw, rates, as_of)
        silver = write_silver(catalog, cleaned)
        cached_checks.unpersist()
        typed = spark_scan(spark, silver)
        counts = typed.agg(F.count("*").alias("rows"), F.count("salary_net_rub").alias("with_net_salary"),
                           F.count("legacy_salary_rub").alias("with_legacy_salary"),
                           F.count(F.when(F.size("skills") > 0, 1)).alias("with_skills"),
                           F.count(F.when(F.col("salary_net_rub").isNotNull() & F.col("gross"), 1))
                           .alias("valid_converted_gross"),
                           F.count(F.when(F.col("salary_net_rub").isNotNull() & ~F.col("currency").isin("RUR", "RUB"), 1))
                           .alias("valid_non_ruble")).first().asDict()
        months = {row.month: row["count"] for row in typed.groupBy(
            F.date_format("published_at", "yyyy-MM").alias("month")).count().orderBy("month").collect()}
        print(f"Silver: {counts}; {len(months)} months", flush=True)

        statistics = stack_statistics(typed).cache()
        gold = write_gold(catalog, with_threshold(statistics, 30).toArrow())
        top = compare_hw3(statistics, reference["top_frequency"], top_frequency(gold.scan().to_arrow()))
        gold.manage_snapshots().create_tag(gold.current_snapshot().snapshot_id, "hw3").commit()
        gold.overwrite(with_threshold(statistics, 10).toArrow(),
                       snapshot_properties={"salary-min-count": "10"})
        summary, examples = compare_snapshots(spark, gold)
        statistics.unpersist()
        report = show_history(gold)
        (results / "snapshots.txt").write_text(report, encoding="utf-8")
        write_json(results / "hw3_comparison.json", top)
        write_json(results / "snapshot_comparison.json", {"summary": summary, "examples": examples})
        print(report, end="", flush=True)

        model = evaluate_model(raw)
        write_json(results / "spark_ml.json", model)
        print(f"Spark ML: PR AUC {model['auprc']:.4f}, F1 {model['f1']:.4f}", flush=True)
        write_json(results / "layers.json", {
            "spark": spark.version, "pyiceberg": pyiceberg.__version__, "master": master, "as_of": as_of,
            "bronze": {"rows": bronze_count, "columns": len(bronze.schema().fields),
                       "files": len(list(bronze.scan().plan_files())), "bytes": input_file.stat().st_size,
                       "sha256": sha256},
            "silver": {**counts, "rows_by_month": months, "quality": quality},
        })
    finally:
        spark.stop()

    archive_path = results / "iceberg.zip"
    make_archive(lake_root, archive_path)
    with TemporaryDirectory(prefix="iceberg-archive-", dir=lake_root.parent) as temp:
        extracted = Path(temp)
        with ZipFile(archive_path) as archive:
            archive.extractall(extracted)
        verification = archive_summary(extracted)
    assert verification == archive_summary(lake_root)
    write_json(results / "archive_check.json", verification)
    print(f"Verified both snapshots and Silver after extracting {archive_path.name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--lake", type=Path, default=ROOT / "lake")
    parser.add_argument("--results", type=Path, help="output directory (defaults to results inside --lake)")
    parser.add_argument("--master", default="local[4]")
    parser.add_argument("--as-of", type=date.fromisoformat, default=date.today())
    args = parser.parse_args()
    results = args.results if args.results is not None else args.lake / "results"
    run(args.csv.resolve(), args.lake.resolve(), results.resolve(), args.master, args.as_of)
