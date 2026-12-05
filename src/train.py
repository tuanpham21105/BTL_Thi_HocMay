from pathlib import Path
import id3
import naive_bayes
from data_processing import partitioning_data, processing_data
from feature_engineering import add_new_features
from utils import read_raw_csv_data, save_json_file

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = BASE_DIR / "data" / "car_evaluation.csv"

PREPARE_DATA_PATH = BASE_DIR / "results" / "processed" / "prepare_data.json"
PROCESSED_TRAIN_PATH = BASE_DIR / "results" / "processed" / "train_data.json"
PROCESSED_VAL_PATH = BASE_DIR / "results" / "processed" / "val_data.json"
PROCESSED_TEST_PATH = BASE_DIR / "results" / "processed" / "test_data.json"

FEATURED_TRAIN_PATH = BASE_DIR / "results" / "featured" / "train_data.json"
FEATURED_VAL_PATH = BASE_DIR / "results" / "featured" / "val_data.json"
FEATURED_TEST_PATH = BASE_DIR / "results" / "featured" / "test_data.json"

ID3_MODEL_PATH = BASE_DIR / "results" / "models" / "id3_model.json"
NAIVE_BAYES_MODEL_PATH = BASE_DIR / "results" / "models" / "naive_bayes_model.json"

USE_FEATURE_ENGINEERING = True

raw_data_rows = read_raw_csv_data(RAW_DATA_PATH)
prepare_records = processing_data(raw_data_rows)
save_json_file(prepare_records, PREPARE_DATA_PATH)

train_records, val_records, test_records = partitioning_data(prepare_records)
save_json_file(train_records, PROCESSED_TRAIN_PATH)
save_json_file(val_records, PROCESSED_VAL_PATH)
save_json_file(test_records, PROCESSED_TEST_PATH)

if USE_FEATURE_ENGINEERING:
    train_records, val_records, test_records = add_new_features(train_records, val_records, test_records)
    save_json_file(train_records, FEATURED_TRAIN_PATH)
    save_json_file(val_records, FEATURED_VAL_PATH)
    save_json_file(test_records, FEATURED_TEST_PATH)

id3_model = id3.fit(train_records)
save_json_file(id3_model, ID3_MODEL_PATH)
print("ID3 model saved at:", ID3_MODEL_PATH)

naive_bayes_model = naive_bayes.fit(train_records, val_records)
save_json_file(naive_bayes_model, NAIVE_BAYES_MODEL_PATH)
print("Naive Bayes model saved at:", NAIVE_BAYES_MODEL_PATH)
