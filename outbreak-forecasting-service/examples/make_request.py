"""Write a synthetic 77-day example, or convert a backend daily aggregate CSV."""

import argparse
import csv
from datetime import datetime, timedelta
import json
from pathlib import Path
from zoneinfo import ZoneInfo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="CSV with the four observation columns")
    parser.add_argument("--model", choices=("auto", "prophet"), help="Model to request for every disease")
    parser.add_argument("--output", type=Path, default=Path("request.json"))
    args = parser.parse_args()
    if args.csv:
        with args.csv.open(newline="", encoding="utf-8-sig") as stream:
            rows = [{"date": row["date"], "disease_label": row["disease_label"],
                     "post_count": int(row["post_count"]), "eligible_post_count": int(row["eligible_post_count"])}
                    for row in csv.DictReader(stream)]
    else:
        end = datetime.now(ZoneInfo("Asia/Manila")).date() - timedelta(days=1)
        rows = [{"date": (end - timedelta(days=76 - index)).isoformat(), "disease_label": label,
                 "post_count": index % 7 + 1, "eligible_post_count": 100}
                for label in ("AURI", "PN", "TB", "COVID") for index in range(77)]
    request = {"observations": rows}
    if args.model:
        request["model"] = args.model
    args.output.write_text(json.dumps(request, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
