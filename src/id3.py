import math
from data_processing import (
    get_attribute_values,
    get_attributes,
    get_class_labels,
    validate_record_attributes_and_attributes_values,
)


def fit(training_set):
    attributes = get_attributes(training_set)
    class_labels = get_class_labels(training_set)
    attribute_values = get_attribute_values(training_set, attributes)

    root = id3_alg(training_set, class_labels, attributes, attribute_values)

    return {
        "class_labels": class_labels,
        "attributes": attributes,
        "attributes_values": attribute_values,
        "tree": root,
    }


def id3_alg(training_set, class_labels, attributes, attribute_values):
    if len(training_set) == 0:
        return None

    if all_same_class(training_set):
        return {
            "is_leaf": True,
            "class_label": training_set[0]["class"],
        }

    majority_label = find_majority_class_label(training_set, class_labels)

    if len(attributes) == 0:
        return {
            "is_leaf": True,
            "class_label": majority_label,
        }

    best_attribute = choose_best_attribute(training_set, attributes, attribute_values)
    remaining_attributes = get_remaining_attributes(best_attribute, attributes)

    branches = {}
    for best_attribute_value in attribute_values[best_attribute]:
        sub_training_set = create_subset_for_attribute_value(training_set, best_attribute, best_attribute_value)

        if len(sub_training_set) == 0:
            branches[best_attribute_value] = {
                "is_leaf": True,
                "class_label": majority_label,
            }
        else:
            branches[best_attribute_value] = id3_alg(
                sub_training_set,
                class_labels,
                remaining_attributes,
                attribute_values,
            )

    return {
        "is_leaf": False,
        "node_attribute": best_attribute,
        "majority_class": majority_label,
        "branches": branches,
    }


def all_same_class(training_set):
    first_class = training_set[0]["class"]
    for record in training_set:
        if record["class"] != first_class:
            return False
    return True


def find_majority_class_label(training_set, class_labels):
    counts = {}
    for label in class_labels:
        counts[label] = 0

    for record in training_set:
        label = record["class"]
        counts[label] = counts.get(label, 0) + 1

    best_label = None
    best_count = -1
    for label, count in counts.items():
        if count > best_count:
            best_count = count
            best_label = label

    return best_label


def choose_best_attribute(training_set, attributes, attributes_values):
    best_attribute = None
    best_gain = -1.0

    for attribute in attributes:
        attribute_infor_gain = information_gain(training_set, attribute, attributes_values[attribute])
        if attribute_infor_gain > best_gain:
            best_gain = attribute_infor_gain
            best_attribute = attribute

    return best_attribute


def information_gain(training_set, attribute, attribute_values):
    total = len(training_set)
    if total == 0:
        return 0.0

    parent_entropy = entropy(training_set)
    attribute_entropy = 0.0

    for value in attribute_values:
        subset = create_subset_for_attribute_value(training_set, attribute, value)
        if len(subset) > 0:
            attribute_entropy += (len(subset) / total) * entropy(subset)

    return parent_entropy - attribute_entropy


def entropy(training_set):
    total = len(training_set)
    if total == 0:
        return 0.0

    class_counts = {}
    for record in training_set:
        label = record["class"]
        class_counts[label] = class_counts.get(label, 0) + 1

    entropy_value = 0.0
    for count in class_counts.values():
        if count > 0:
            entropy_value -= count / total * math.log2(count / total)

    return entropy_value


def get_remaining_attributes(best_attribute, attributes):
    remaining_attributes = []

    for attribute in attributes:
        if attribute != best_attribute:
            remaining_attributes.append(attribute)

    return remaining_attributes


def create_subset_for_attribute_value(training_set, attribute, attribute_value):
    sub_training_set = []

    for record in training_set:
        if record[attribute] == attribute_value:
            sub_training_set.append(record)

    return sub_training_set


def predict(records, id3_model):
    valid_attributes = id3_model["attributes"]
    valid_attributes_values = id3_model["attributes_values"]

    if not validate_record_attributes_and_attributes_values(records, valid_attributes, valid_attributes_values):
        raise ValueError("Dữ liệu đầu vào không hợp lệ.")

    tree = id3_model["tree"]

    predicted_records = []
    for record in records:
        predicted_record = record.copy()
        predicted_record["class"] = predict_for_a_record(predicted_record, tree)
        predicted_records.append(predicted_record)

    return predicted_records


def predict_for_a_record(record, tree):
    current_node = tree
    while not current_node["is_leaf"]:
        attr = current_node["node_attribute"]
        value = record.get(attr)
        branches = current_node["branches"]
        if value not in branches:
            return current_node["majority_class"]
        current_node = branches[value]
    return current_node["class_label"]
