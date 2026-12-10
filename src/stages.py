"""Spark transformations for the PHP segment and exact salary statistics."""

import csv
from datetime import date
from decimal import Decimal

import pyarrow as pa
from pyspark.sql import Window, functions as F


PHP_TOKEN = r"(?U)(?<!\w)php(?!\w)"


def php_variant():
    role = F.lower(F.regexp_replace("role", r"(?U)^\s+|\s+$", ""))
    title = F.lower("name")
    return F.coalesce((role == "программист, разработчик") & title.rlike(PHP_TOKEN), F.lit(False))


def exchange_rates(spark, rate_path):
    with rate_path.open(encoding="utf-8", newline="") as stream:
        rows = [{"published_at": date.fromisoformat(row["published_at"]),
                 "fx_currency": row["fx_currency"], "rub_per_unit": Decimal(row["rub_per_unit"])}
                for row in csv.DictReader(stream)]
    schema = pa.schema([("published_at", pa.date32()), ("fx_currency", pa.string()),
                        ("rub_per_unit", pa.decimal128(18, 8))])
    return spark.createDataFrame(pa.Table.from_pylist(rows, schema=schema))


def positive(bound):
    return F.when((bound > 0) & (bound < float("inf")), bound)


def ordered_midpoint(lower, upper):
    return F.when(lower <= upper, (lower + upper) / 2).otherwise(
        F.when(lower.isNull() | upper.isNull(), F.coalesce(lower, upper))
    )


def clean_silver(bronze, rates, as_of):
    selected = bronze.filter(php_variant())
    tokens = F.transform(F.split(F.coalesce(F.col("key_skills"), F.lit("")), ";"),
                         lambda s: F.lower(F.regexp_replace(s, r"^[ \t\r\n]+|[ \t\r\n]+$", "")))
    tokens = F.filter(tokens, lambda s: s != "")
    raw_lower = positive(F.col("salary_from").try_cast("double"))
    raw_upper = positive(F.col("salary_to").try_cast("double"))
    typed_lower = raw_lower.try_cast("decimal(18,4)")
    typed_upper = raw_upper.try_cast("decimal(18,4)")
    legacy_salary = F.when(
        F.upper("currency").isin("RUR", "RUB") & (F.lower("gross") == "false"),
        ordered_midpoint(raw_lower, raw_upper),
    )
    typed = selected.withColumns({
        "_tokens": tokens,
        "skills": F.array_sort(F.array_distinct(tokens)),
        "published_at": F.when(F.col("published_at").rlike(r"^\d{4}-\d{2}-\d{2}$"),
                               F.col("published_at").try_cast("date")),
        "snapshot_date": F.col("snapshot_date").try_cast("date"),
        "legacy_salary_rub": legacy_salary,
        "_bad_bound": ((F.trim("salary_from") != "") & typed_lower.isNull())
                      | ((F.trim("salary_to") != "") & typed_upper.isNull()),
        "salary_from": typed_lower,
        "salary_to": typed_upper,
        "currency": F.upper(F.trim("currency")),
        "gross": F.when(F.lower(F.trim("gross")) == "true", True)
                  .when(F.lower(F.trim("gross")) == "false", False),
    }).withColumn("fx_currency", F.when(F.col("currency") == "BYR", "BYN")
                 .otherwise(F.col("currency")))
    typed = typed.join(F.broadcast(rates), ["published_at", "fx_currency"], "left")
    rub_rate = F.when(F.col("currency").isin("RUR", "RUB"), F.lit(Decimal("1.0")))
    typed = typed.withColumn("rub_per_unit", F.coalesce(rub_rate, F.col("rub_per_unit")))
    typed = typed.withColumn("_monthly_rub", ordered_midpoint(F.col("salary_from"),
                                                             F.col("salary_to"))
                             * F.col("rub_per_unit"))
    # Estimate monthly take-home pay for a Russian tax resident in 2023/2024.
    annual_gross = F.col("_monthly_rub") * 12
    cutoff = F.lit(5_000_000)
    annual_tax = (F.least(annual_gross, cutoff) * F.lit(Decimal("0.13"))
                  + F.greatest(annual_gross - cutoff, F.lit(0)) * F.lit(Decimal("0.15")))
    net = F.when(F.col("gross"), F.col("_monthly_rub") - annual_tax / 12).otherwise(F.col("_monthly_rub"))
    typed = typed.withColumn("_net", F.round(net, 2).cast("decimal(18,2)"))
    identity = Window.partitionBy("source", "vacancy_id")

    row_checks = {
        # A missing or whitespace-only ID cannot identify a vacancy. The title and role establish the segment.
        "missing_required": ~F.coalesce(F.forall(F.array("source", "vacancy_id", "name", "role"),
                                                 lambda x: F.coalesce(x.rlike(r"(?U)\S"), F.lit(False))),
                                        F.lit(False)),
        # Reject incomplete and invalid dates, and dates later than the date of the run.
        "invalid_publication": F.col("published_at").isNull() | (F.col("published_at") > F.lit(as_of)),
        # A repeated source and ID would count one vacancy more than once for the same stack.
        "duplicate_identity": F.count("*").over(identity) > 1,
        # Cleaning may collapse duplicates but must preserve every nonblank token once.
        "invalid_skills": (F.size("skills") != F.size(F.array_distinct("skills")))
                          | (F.size(F.array_except("_tokens", "skills")) > 0)
                          | (F.size(F.array_except("skills", "_tokens")) > 0)
                          | ~F.forall("skills", lambda skill: skill.isNotNull() & (skill != "")),
    }
    salary_present = F.col("salary_from").isNotNull() | F.col("salary_to").isNotNull()
    checked = typed.withColumns(row_checks).withColumn(
        "salary_status",
        # Keep each vacancy for counts. Invalid salaries must not enter the median sample.
        F.when(F.col("_bad_bound") | (F.col("salary_from") > F.col("salary_to")), "invalid_bounds")
         .when(~salary_present, "missing")
         # With no gross/net flag, the amount may be taxed twice or left before tax.
         .when(F.col("gross").isNull(), "unknown_gross")
         # A missing exchange rate would mix currencies or silently drop a foreign value.
         .when(F.col("rub_per_unit").isNull(), "missing_fx")
         # Check plausible monthly net amounts after currency conversion and tax.
         .when(F.col("_net").isNull() | ~F.col("_net").between(10_000, 2_000_000), "outside_range")
         .otherwise("valid"),
    ).withColumn("salary_net_rub", F.when(F.col("salary_status") == "valid", F.col("_net"))).cache()
    counts = checked.agg(F.count("*").alias("segment_rows"), *(
        F.count(F.when(F.col(check), 1)).alias(check) for check in row_checks
    )).first().asDict()
    counts["salary_status"] = {row.salary_status: row["count"] for row in
                               checked.groupBy("salary_status").count().collect()}
    silver = checked.filter(~F.exists(F.array(*row_checks.keys()), lambda bad: bad)).drop(
        *row_checks.keys(), "_bad_bound", "_tokens", "_monthly_rub", "_net"
    )
    return silver, counts, checked


def stack_statistics(silver):
    columns = ["skills", "legacy_salary_rub", "salary_net_rub"]
    positions = silver.select(*columns, F.posexplode("skills").alias("i", "first"))
    singles = positions.select(F.array("first").alias("stack"), *columns[1:])
    pairs = positions.select("*", F.posexplode("skills").alias("j", "second")).where("i < j")
    pair_rows = pairs.select(F.array("first", "second").alias("stack"), *columns[1:])
    triples = pairs.select("*", F.posexplode("skills").alias("k", "third")).where("j < k")
    triple_rows = triples.select(F.array("first", "second", "third").alias("stack"), *columns[1:])
    return singles.unionByName(pair_rows).unionByName(triple_rows).groupBy("stack").agg(
        F.count("*").alias("vacancy_count"),
        F.count("salary_net_rub").alias("salary_count"),
        F.median("salary_net_rub").cast("decimal(18,3)").alias("net_median"),
        F.count("legacy_salary_rub").alias("legacy_salary_count"),
        F.median("legacy_salary_rub").alias("legacy_median"),
    ).withColumn("stack_size", F.size("stack"))


def with_threshold(statistics, threshold):
    return statistics.select("stack_size", "stack", "vacancy_count", "salary_count",
        F.when(F.col("salary_count") >= threshold, F.col("net_median")).alias("median_salary_rub"))
