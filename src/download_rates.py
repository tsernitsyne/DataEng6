"""Save the official CBR rates used by the 2023-12 through 2024-09 dataset."""

import csv
import io
import subprocess
import sys
from datetime import date, datetime, timedelta
from decimal import Decimal
from urllib.parse import urlencode
from xml.etree import ElementTree as ET


CURRENCIES = {"BYN": "R01090B", "EUR": "R01239", "KZT": "R01335",
              "USD": "R01235", "UZS": "R01717"}


def main(output):
    rows = []
    for code, cbr_id in CURRENCIES.items():
        params = urlencode({"date_req1": "01/11/2023", "date_req2": "30/09/2024",
                            "VAL_NM_RQ": cbr_id})
        url = f"https://www.cbr.ru/scripts/XML_dynamic.asp?{params}"
        raw_xml = subprocess.check_output(["curl", "--fail", "--silent", "--show-error", url])
        records = ET.fromstring(raw_xml.decode("cp1251")).findall("Record")
        change_dates = {
            datetime.strptime(record.attrib["Date"], "%d.%m.%Y").date(): (
                Decimal(record.findtext("Value").replace(",", "."))
                / int(record.findtext("Nominal"))
            ) for record in records
        }
        current_date = min(change_dates)
        assert current_date < date(2023, 12, 1)
        while current_date <= date(2024, 9, 30):
            if current_date in change_dates:
                quoted_date = current_date
                rub_per_unit = change_dates[current_date]
            if current_date >= date(2023, 12, 1):
                rows.append((current_date, code, rub_per_unit, quoted_date))
            current_date += timedelta(days=1)

    with open(output, "w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("published_at", "fx_currency", "rub_per_unit", "cbr_effective_date"))
        writer.writerows(sorted(rows))


if __name__ == "__main__":
    main(sys.argv[1])
