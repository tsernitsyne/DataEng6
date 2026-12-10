"""Compare published evidence and query both persisted Gold versions."""

from datetime import datetime
from zoneinfo import ZoneInfo

from lake import GOLD, SILVER, open_catalog


def compare_hw3(statistics, reference, displayed_top):
    from pyspark.sql import Window, functions as F

    ranked = Window.partitionBy("stack_size").orderBy(F.desc("vacancy_count"), "stack")
    rows = (statistics.withColumn("rank", F.row_number().over(ranked)).where("rank <= 10")
            .orderBy("stack_size", "rank").collect())
    actual = {(row["stack_size"], tuple(row["stack"])): row for row in displayed_top}
    checked = []
    for row in rows:
        key = (row.stack_size, tuple(row.stack))
        original = reference[str(row.stack_size)][row.rank - 1]
        assert row.stack == original["skills"] and row.vacancy_count == original["n"]
        assert row.legacy_salary_count == original["salary_n"] and row.legacy_median == original["median"]
        shown = actual[key]
        assert shown["vacancy_count"] == row.vacancy_count
        checked.append({"rank": row.rank, **shown, "hw3_median_rub": original["median"],
                        "hw3_salary_count": original["salary_n"]})
    assert len(checked) == 30
    return checked


def snapshot_rows(table):
    old = table.scan().use_ref("hw3").to_arrow()
    new = table.scan().to_arrow()
    return old, new


def top_frequency(data):
    rows = data.to_pylist()
    return [row for k in (1, 2, 3) for row in sorted(
        (row for row in rows if row["stack_size"] == k),
        key=lambda row: (-row["vacancy_count"], row["stack"]),
    )[:10]]


def compare_snapshots(spark, table):
    from pyspark.sql import Window, functions as F

    old, new = snapshot_rows(table)
    keys = ["stack_size", "stack", "vacancy_count", "salary_count"]
    joined = (spark.createDataFrame(old).withColumnRenamed("median_salary_rub", "previous")
              .join(spark.createDataFrame(new).withColumnRenamed("median_salary_rub", "current"),
                    keys, "full").cache())
    assert joined.count() == len(old) == len(new)
    assert joined.where("""(salary_count >= 30 AND (previous IS NULL OR NOT(previous <=> current)))
        OR (salary_count >= 10 AND current IS NULL) OR (salary_count < 30 AND previous IS NOT NULL)
        OR (salary_count < 10 AND current IS NOT NULL)""").count() == 0
    summary = joined.groupBy("stack_size").agg(
        F.count("*").alias("stacks"), F.count("previous").alias("medians_30"),
        F.count("current").alias("medians_10"),
        F.count(F.when(F.col("previous").isNull() & F.col("current").isNotNull(), 1)).alias("new_medians"),
    ).orderBy("stack_size").collect()
    ranks = Window.partitionBy("stack_size").orderBy(F.desc("salary_count"), F.desc("vacancy_count"), "stack")
    examples = (joined.where("previous IS NULL AND current IS NOT NULL")
                .withColumn("rank", F.row_number().over(ranks)).where("rank <= 2")
                .orderBy("stack_size", "rank").collect())
    joined.unpersist()
    return [r.asDict() for r in summary], [r.asDict() for r in examples]


def show_history(table):
    active = table.current_snapshot().snapshot_id
    tagged = table.snapshot_by_name("hw3").snapshot_id
    lines = ["version  snapshot_id          parent               operation  threshold  Moscow time"]
    for snapshot in table.metadata.snapshots:
        label = "hw3" if snapshot.snapshot_id == tagged else "current" if snapshot.snapshot_id == active else "-"
        summary = snapshot.summary
        timestamp = datetime.fromtimestamp(snapshot.timestamp_ms / 1000, ZoneInfo("Europe/Moscow"))
        lines.append(f"{label:7}  {snapshot.snapshot_id:<19}  {str(snapshot.parent_snapshot_id or '-'):19}  "
                     f"{summary.operation.value:9}  {summary.get('salary-min-count', '-'):9}  {timestamp:%Y-%m-%d %H:%M:%S}")
    return "\n".join(lines) + "\n"


def archive_summary(root):
    catalog = open_catalog(root)
    try:
        return summarize_tables(catalog, root)
    finally:
        catalog.engine.dispose()


def summarize_tables(catalog, root):
    silver = catalog.load_table(SILVER)
    silver_rows = len(silver.scan().to_arrow())
    gold = catalog.load_table(GOLD)
    old, new = snapshot_rows(gold)
    months = []
    for row in silver.inspect.partitions().to_pylist():
        year, month = divmod(row["partition"]["published_month"], 12)
        months.append(f"{1970 + year:04d}-{month + 1:02d}")
    if (root / "archive.json").exists():
        for table in (silver, gold):
            assert table.io.new_input(table.metadata_location).location.startswith(root.resolve().as_uri() + "/")
    return {"silver_rows": silver_rows, "gold_hw3_rows": len(old), "gold_current_rows": len(new),
            "gold_hw3_medians": len(old) - old["median_salary_rub"].null_count,
            "gold_current_medians": len(new) - new["median_salary_rub"].null_count,
            "partition_transform": str(silver.spec().fields[0].transform),
            "silver_partitions": sorted(months),
            "hw3_id": gold.snapshot_by_name("hw3").snapshot_id,
            "current_id": gold.current_snapshot().snapshot_id}
