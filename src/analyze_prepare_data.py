from pathlib import Path
from data_processing import evaluate_data
from utils import read_records_from_json_file

BASE_DIR = Path(__file__).resolve().parent.parent
PREPARE_DATA_PATH = BASE_DIR / "results" / "processed" / "prepare_data.json"

records = read_records_from_json_file(PREPARE_DATA_PATH)
stats = evaluate_data(records)

for col, values_dict in stats.items():
    print(col)
    for val, info in values_dict.items():
        print(f"\t|\t{val}\t|\tcount={info['count']}\t|\tratio={info['ratio']}\t|")
