"""SQLite catalog, PyIceberg writes and local Spark scans."""

import csv
import json
import sqlite3
from contextlib import closing
from itertools import islice
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import url2pathname
from zipfile import ZIP_DEFLATED, ZipFile

import pyarrow as pa
from pyiceberg.catalog.sql import SqlCatalog
from pyiceberg.io.pyarrow import PyArrowFileIO
from pyiceberg.transforms import MonthTransform


BRONZE = "bronze.vacancies"
SILVER = "silver.php_vacancies"
GOLD = "gold.skill_salary"


class LocalFileIO(PyArrowFileIO):
    """Support local file URIs and relocate reads when opening a copy of the lake."""

    @staticmethod
    def parse_location(location, properties=None):
        uri = urlsplit(location)
        if uri.scheme == "file" and not uri.netloc:
            return "file", "", Path(url2pathname(uri.path)).as_posix()
        return PyArrowFileIO.parse_location(location, properties or {})

    def new_input(self, location):
        original = self.properties.get("archive.original-root")
        if original:
            if not location.startswith(original + "/"):
                raise ValueError(f"File is outside the Iceberg archive: {location}")
            location = self.properties["archive.extracted-root"] + location.removeprefix(original)
        return super().new_input(location)


def open_catalog(root):
    root = root.resolve()
    properties = {
        "uri": f"sqlite:///{(root / 'catalog.sqlite').as_posix()}",
        "warehouse": (root / "warehouse").as_uri(),
        "py-io-impl": "lake.LocalFileIO",
    }
    archive = root / "archive.json"
    if archive.is_file():
        properties.update({
            "archive.original-root": json.loads(archive.read_text(encoding="utf-8"))["original_root"],
            "archive.extracted-root": root.as_uri(),
        })
    return SqlCatalog("local", **properties)


def ingest_bronze(catalog, input_file, batch_size=12_000):
    csv.field_size_limit(20_000_000)
    catalog.create_namespace("bronze")
    row_count = 0
    with input_file.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader)
        schema = pa.schema([(name, pa.string()) for name in header])
        table = catalog.create_table(BRONZE, schema=schema)
        with table.transaction() as transaction:
            for rows in iter(lambda: list(islice(reader, batch_size)), []):
                if any(len(row) != len(header) for row in rows):
                    raise ValueError(f"CSV has a nonrectangular row after record {row_count}")
                columns = [pa.array(column, type=pa.string()) for column in zip(*rows)]
                transaction.append(pa.Table.from_arrays(columns, schema=schema))
                row_count += len(rows)
    return catalog.load_table(BRONZE), row_count


def spark_scan(spark, table):
    # Iceberg plans the live data files. This direct Parquet bridge assumes no row deletes.
    tasks = list(table.scan().plan_files())
    if any(task.delete_files for task in tasks):
        raise ValueError("The local Spark bridge only supports snapshots without delete files")
    # Hadoop Path encodes the supplied path itself. Passing %20 in a file URI makes it seek a literal %20.
    paths = [LocalFileIO.parse_location(table.io.new_input(task.file.file_path).location)[2]
             for task in tasks]
    return spark.read.parquet(*paths)


def write_silver(catalog, frame):
    catalog.create_namespace("silver")
    data = frame.toArrow()
    with catalog.create_table_transaction(SILVER, schema=data.schema) as transaction:
        with transaction.update_spec() as update:
            update.add_field("published_at", MonthTransform(), "published_month")
        transaction.append(data)
    return catalog.load_table(SILVER)


def write_gold(catalog, data):
    catalog.create_namespace("gold")
    with catalog.create_table_transaction(GOLD, schema=data.schema) as transaction:
        transaction.append(data, snapshot_properties={"salary-min-count": "30"})
    return catalog.load_table(GOLD)


def make_archive(root, output):
    """Include Iceberg files for Silver and Gold and a catalog for those tables."""
    sqlite_copy = output.with_suffix(".sqlite.tmp")
    with closing(sqlite3.connect(root / "catalog.sqlite")) as source, closing(sqlite3.connect(sqlite_copy)) as target, target:
        source.backup(target)
        target.execute("DELETE FROM iceberg_tables WHERE table_namespace = 'bronze'")
        target.execute("DELETE FROM iceberg_namespace_properties WHERE namespace = 'bronze'")
    try:
        with ZipFile(output, "w", ZIP_DEFLATED, compresslevel=3) as archive:
            archive.write(sqlite_copy, "catalog.sqlite")
            archive.writestr("archive.json", json.dumps({"original_root": root.as_uri()}) + "\n")
            for layer in ("silver", "gold"):
                for file in sorted((root / "warehouse" / layer).rglob("*")):
                    if file.is_file():
                        archive.write(file, file.relative_to(root).as_posix())
    finally:
        sqlite_copy.unlink()
