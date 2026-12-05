import naive_bayes
from data_processing import remove_records_class
from metrics import measure

DEFAULT_M_VALUES = [1.0, 0.5, 2.0, 3.0, 5.0, 10.0]


def tune_m(training_set, validation_records, candidate_m_values=None, metric_name="f1"):
    results = evaluate_all_m_values(
        training_set,
        validation_records,
        candidate_m_values=candidate_m_values,
        metric_name=metric_name,
    )

    best_model = None
    best_score = -1.0

    for item in results:
        if item["score"] > best_score:
            best_score = item["score"]
            best_model = item["model"]

    return best_model


def evaluate_all_m_values(training_set, validation_records, candidate_m_values=None, metric_name="f1"):
    if candidate_m_values is None:
        candidate_m_values = DEFAULT_M_VALUES

    non_class_validation_records = remove_records_class(validation_records)
    results = []

    for m_value in candidate_m_values:
        candidate_model, scores = evaluate_m_value(
            training_set,
            non_class_validation_records,
            validation_records,
            m_value,
        )
        if candidate_model is not None:
            results.append({
                "m": m_value,
                "score": scores[metric_name],
                "scores": scores,
                "model": candidate_model,
            })

    return results


def evaluate_m_value(training_set, non_class_validation_records, validation_records, m_value):
    candidate_model = naive_bayes.train_model(training_set, m=m_value)
    if candidate_model is None:
        return None, {}

    predicted_records = naive_bayes.predict(non_class_validation_records, candidate_model)
    scores = measure(predicted_records, validation_records)
    return candidate_model, scores
