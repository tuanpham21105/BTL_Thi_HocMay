from pathlib import Path
import metrics
from utils import read_records_from_json_file

BASE_DIR = Path(__file__).resolve().parent.parent

GROUND_TRUTH_PATH = BASE_DIR / "results" / "featured" / "test_data.json"

ID3_PREDICT_PATH = BASE_DIR / "predict" / "id3_predict_data.json"
NAIVE_BAYES_PREDICT_PATH = BASE_DIR / "predict" / "naive_bayes_predict_data.json"


def print_scores(model_name, scores):
    print(f"=== {model_name} ===")
    print(f"Precision : {scores['precision']:.4f}")
    print(f"Recall    : {scores['recall']:.4f}")
    print(f"F1        : {scores['f1']:.4f}")
    print(f"Accuracy  : {scores['accuracy']:.4f}")


def evaluate_prediction_file(model_name, predict_path, ground_truth_records):
    if not predict_path.is_file():
        print(f"=== {model_name} ===")
        print("Chưa có file dự đoán:", predict_path)
        return

    predicted_records = read_records_from_json_file(predict_path)
    scores = metrics.measure(predicted_records, ground_truth_records)
    print_scores(model_name, scores)


ground_truth_records = read_records_from_json_file(GROUND_TRUTH_PATH)

evaluate_prediction_file("ID3", ID3_PREDICT_PATH, ground_truth_records)
evaluate_prediction_file("Naive Bayes", NAIVE_BAYES_PREDICT_PATH, ground_truth_records)
