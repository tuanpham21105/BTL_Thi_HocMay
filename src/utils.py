import csv
import json
import sys
from pathlib import Path


def save_json_file(data, file_path):
    output_path = Path(file_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open(mode="w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)

    return output_path


def pack_to_json_file(data, result_path, file_name):
    output_path = Path(str(result_path)) / file_name
    return save_json_file(data, output_path)


def read_records_from_json_file(json_file_path):
    file_path = Path(json_file_path)
    with file_path.open(mode="r", encoding="utf-8") as f:
        records = json.load(f)

    return records


def read_raw_csv_data(raw_data_path):
    csv_path = Path(raw_data_path)
    if not csv_path.is_file() or csv_path.suffix.lower() != ".csv":
        print("thiếu data")
        sys.exit(1)

    with csv_path.open(mode="r", encoding="utf-8", newline="") as f:
        raw_data_rows = list(csv.reader(f))

    return raw_data_rows


def get_parent_dir_path(file_path):
    parent_str = str(Path(file_path).parent)
    if parent_str == ".":
        return ""
    return parent_str + "/"
