import math
import naive_bayes_tuning
from data_processing import (
    get_attribute_values,
    get_attributes,
    get_class_labels,
    validate_record_attributes_and_attributes_values,
)


def fit(training_set, validation_records):
    if len(training_set) == 0:
        return None

    best_model = naive_bayes_tuning.tune_m(training_set, validation_records)
    return best_model


def train_model(training_set, m=1.0):
    if len(training_set) == 0:
        return None

    attributes = get_attributes(training_set)
    class_labels = get_class_labels(training_set)
    attribute_values = get_attribute_values(training_set, attributes)

    class_counts = count_examples_per_class(training_set, class_labels)
    priors = calculate_prior_probabilities(class_counts, len(training_set))
    likelihoods = calculate_conditional_probabilities(
        training_set,
        class_labels,
        attributes,
        attribute_values,
        class_counts,
        m,
    )

    return {
        "class_labels": class_labels,
        "attributes": attributes,
        "attributes_values": attribute_values,
        "m": m,
        "priors": priors,
        "likelihoods": likelihoods,
    }


def count_examples_per_class(training_set, class_labels):
    class_counts = {}
    for label in class_labels:
        class_counts[label] = 0

    for record in training_set:
        label = record["class"]
        class_counts[label] = class_counts.get(label, 0) + 1

    return class_counts


def calculate_prior_probabilities(class_counts, total_examples):
    priors = {}
    for label, count in class_counts.items():
        priors[label] = count / total_examples

    return priors


def calculate_conditional_probabilities(
    training_set,
    class_labels,
    attributes,
    attribute_values,
    class_counts,
    m,
):
    likelihoods = {}

    for class_label in class_labels:
        likelihoods[class_label] = {}
        class_count = class_counts[class_label]

        for attribute in attributes:
            possible_values = attribute_values[attribute]
            value_counts = count_attribute_values_for_class(
                training_set,
                class_label,
                attribute,
                possible_values,
            )
            likelihoods[class_label][attribute] = calculate_attribute_probabilities(
                value_counts,
                possible_values,
                class_count,
                m,
            )

    return likelihoods


def count_attribute_values_for_class(training_set, class_label, attribute, possible_values):
    value_counts = {}
    for value in possible_values:
        value_counts[value] = 0

    for record in training_set:
        if record["class"] == class_label:
            value = record[attribute]
            value_counts[value] = value_counts.get(value, 0) + 1

    return value_counts


def calculate_attribute_probabilities(value_counts, possible_values, class_count, m):
    probabilities = {}
    p = 1.0 / len(possible_values)

    for value in possible_values:
        match_count = value_counts[value]
        probabilities[value] = calculate_m_estimate(match_count, class_count, m, p)

    return probabilities


def calculate_m_estimate(match_count, class_count, m, p):
    numerator = match_count + (m * p)
    denominator = class_count + m
    if denominator == 0:
        return 0.0
    return numerator / denominator


def predict(records, naive_bayes_model):
    valid_attributes = naive_bayes_model["attributes"]
    valid_attributes_values = naive_bayes_model["attributes_values"]

    if not validate_record_attributes_and_attributes_values(records, valid_attributes, valid_attributes_values):
        raise ValueError("Dữ liệu đầu vào không hợp lệ.")

    predicted_records = []
    for record in records:
        predicted_record = record.copy()
        predicted_record["class"] = predict_for_a_record(predicted_record, naive_bayes_model)
        predicted_records.append(predicted_record)

    return predicted_records


def predict_for_a_record(record, naive_bayes_model):
    best_class = None
    best_score = float("-inf")

    for class_label in naive_bayes_model["class_labels"]:
        score = calculate_class_log_score(record, class_label, naive_bayes_model)
        if score > best_score:
            best_score = score
            best_class = class_label

    return best_class


def calculate_class_log_score(record, class_label, naive_bayes_model):
    prior = naive_bayes_model["priors"][class_label]
    if prior <= 0:
        return float("-inf")

    log_score = math.log(prior)

    for attribute in naive_bayes_model["attributes"]:
        value = record[attribute]
        conditional_prob = naive_bayes_model["likelihoods"][class_label][attribute][value]
        if conditional_prob <= 0:
            return float("-inf")
        log_score += math.log(conditional_prob)

    return log_score
