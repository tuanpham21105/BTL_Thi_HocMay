from pathlib import Path
import id3
import naive_bayes
from data_processing import remove_records_class
from utils import read_records_from_json_file, save_json_file

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_DATA_PATH = BASE_DIR / "results" / "featured" / "test_data.json"

ID3_MODEL_PATH = BASE_DIR / "results" / "models" / "id3_model.json"
NAIVE_BAYES_MODEL_PATH = BASE_DIR / "results" / "models" / "naive_bayes_model.json"

ID3_PREDICT_PATH = BASE_DIR / "predict" / "id3_predict_data.json"
NAIVE_BAYES_PREDICT_PATH = BASE_DIR / "predict" / "naive_bayes_predict_data.json"

input_records = read_records_from_json_file(INPUT_DATA_PATH)
non_class_records = remove_records_class(input_records)

if ID3_MODEL_PATH.is_file():
    id3_model = read_records_from_json_file(ID3_MODEL_PATH)
    id3_predictions = id3.predict(non_class_records, id3_model)
    save_json_file(id3_predictions, ID3_PREDICT_PATH)
    print("ID3 predictions saved at:", ID3_PREDICT_PATH)

if NAIVE_BAYES_MODEL_PATH.is_file():
    naive_bayes_model = read_records_from_json_file(NAIVE_BAYES_MODEL_PATH)
    naive_bayes_predictions = naive_bayes.predict(non_class_records, naive_bayes_model)
    save_json_file(naive_bayes_predictions, NAIVE_BAYES_PREDICT_PATH)
    print("Naive Bayes predictions saved at:", NAIVE_BAYES_PREDICT_PATH)
