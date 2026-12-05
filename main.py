import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR / "src"))

import id3
import metrics
import naive_bayes
from data_processing import partitioning_data, processing_data, remove_records_class
from feature_engineering import add_new_features
from utils import read_raw_csv_data, save_json_file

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

ID3_PREDICT_PATH = BASE_DIR / "predict" / "id3_predict_data.json"
NAIVE_BAYES_PREDICT_PATH = BASE_DIR / "predict" / "naive_bayes_predict_data.json"

USE_FEATURE_ENGINEERING = True


def print_scores(model_name, scores):
    print(f"=== {model_name} ===")
    print(f"Precision : {scores['precision']:.4f}")
    print(f"Recall    : {scores['recall']:.4f}")
    print(f"F1        : {scores['f1']:.4f}")
    print(f"Accuracy  : {scores['accuracy']:.4f}")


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

naive_bayes_model = naive_bayes.fit(train_records, val_records)
save_json_file(naive_bayes_model, NAIVE_BAYES_MODEL_PATH)

non_class_test_records = remove_records_class(test_records)

id3_predictions = id3.predict(non_class_test_records, id3_model)
save_json_file(id3_predictions, ID3_PREDICT_PATH)
print_scores("ID3", metrics.measure(id3_predictions, test_records))

naive_bayes_predictions = naive_bayes.predict(non_class_test_records, naive_bayes_model)
save_json_file(naive_bayes_predictions, NAIVE_BAYES_PREDICT_PATH)
print_scores("Naive Bayes", metrics.measure(naive_bayes_predictions, test_records))
