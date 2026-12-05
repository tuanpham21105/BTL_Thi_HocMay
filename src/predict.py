from pathlib import Path
import id3
import naive_bayes
from data_processing import (
    features_name,
    features_valid_values,
    is_valid_record,
    remove_records_class,
)
from feature_engineering import add_new_features_to_data
from utils import read_records_from_json_file, save_json_file

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_DATA_PATH = BASE_DIR / "results" / "featured" / "test_data.json"

ID3_MODEL_PATH = BASE_DIR / "results" / "models" / "id3_model.json"
NAIVE_BAYES_MODEL_PATH = BASE_DIR / "results" / "models" / "naive_bayes_model.json"

ID3_PREDICT_PATH = BASE_DIR / "predict" / "id3_predict_data.json"
NAIVE_BAYES_PREDICT_PATH = BASE_DIR / "predict" / "naive_bayes_predict_data.json"

IS_PREDICT_A_RECORD = True


def prepare_record_for_model(record, model):
    if "comfort" in model["attributes"]:
        return add_new_features_to_data([record])[0]
    return record


if not IS_PREDICT_A_RECORD:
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
else:
    buying = input("buying (vhigh, high, med, low): ").strip()
    maint = input("maint (vhigh, high, med, low): ").strip()
    doors = input("doors (2, 3, 4, 5more): ").strip()
    persons = input("persons (2, 4, more): ").strip()
    lug_boot = input("lug_boot (small, med, big): ").strip()
    safety = input("safety (low, med, high): ").strip()

    record = {
        "buying": buying,
        "maint": maint,
        "doors": doors,
        "persons": persons,
        "lug_boot": lug_boot,
        "safety": safety,
    }

    input_attributes = [attr for attr in features_name if attr != "class"]
    if not is_valid_record(record, input_attributes, features_valid_values):
        print("Dữ liệu đầu vào không hợp lệ.")
    else:
        if ID3_MODEL_PATH.is_file():
            id3_model = read_records_from_json_file(ID3_MODEL_PATH)
            id3_record = prepare_record_for_model(record, id3_model)
            id3_prediction = id3.predict_for_a_record(id3_record, id3_model["tree"])
            print("ID3 prediction:", id3_prediction)

        if NAIVE_BAYES_MODEL_PATH.is_file():
            naive_bayes_model = read_records_from_json_file(NAIVE_BAYES_MODEL_PATH)
            nb_record = prepare_record_for_model(record, naive_bayes_model)
            nb_prediction = naive_bayes.predict_for_a_record(nb_record, naive_bayes_model)
            print("Naive Bayes prediction:", nb_prediction)
