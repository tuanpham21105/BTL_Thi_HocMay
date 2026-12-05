def measure(predicted_records, ground_truth_records):
    predicted_labels = extract_records_class_labels(predicted_records)
    ground_truth_labels = extract_records_class_labels(ground_truth_records)

    if not validate_records_class_labels_length(predicted_labels, ground_truth_labels):
        raise ValueError("Số lượng nhãn dự đoán và nhãn thực tế không khớp nhau.")

    class_labels = get_all_class_labels(predicted_labels, ground_truth_labels)

    confusion_matrix_per_class = build_confusion_matrix_per_class(predicted_labels, ground_truth_labels, class_labels)

    metrics_per_class = calculate_metrics_per_class(confusion_matrix_per_class, class_labels)

    precision = calculate_macro_average(metrics_per_class, class_labels, "precision")
    recall = calculate_macro_average(metrics_per_class, class_labels, "recall")
    f1 = calculate_macro_average(metrics_per_class, class_labels, "f1")
    accuracy = calculate_accuracy(predicted_labels, ground_truth_labels)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
    }


def extract_records_class_labels(records):
    labels = []
    for record in records:
        if isinstance(record, dict):
            labels.append(record["class"])
        else:
            labels.append(record)
    return labels


def validate_records_class_labels_length(predicted_labels, ground_truth_labels):
    if len(predicted_labels) != len(ground_truth_labels):
        return False
    return True


def get_all_class_labels(predicted_labels, ground_truth_labels):
    labels = set()
    for label in ground_truth_labels:
        labels.add(label)
    for label in predicted_labels:
        labels.add(label)
    return sorted(labels)


def build_confusion_matrix_per_class(predicted_labels, ground_truth_labels, class_labels):
    confusion_matrix_per_class = {}
    for target_class in class_labels:
        confusion_matrix_per_class[target_class] = calculate_confusion_for_one_class(predicted_labels, ground_truth_labels, target_class)
    return confusion_matrix_per_class


def calculate_confusion_for_one_class(predicted_labels, ground_truth_labels, target_class):
    tp = 0
    tn = 0
    fp = 0
    fn = 0

    for predicted, actual in zip(predicted_labels, ground_truth_labels):
        if actual == target_class and predicted == target_class:
            tp += 1
        elif actual != target_class and predicted != target_class:
            tn += 1
        elif actual != target_class and predicted == target_class:
            fp += 1
        else:
            fn += 1

    return {
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
    }


def calculate_metrics_per_class(confusion_matrix_per_class, class_labels):
    metrics_per_class = {}
    for label in class_labels:
        counts = confusion_matrix_per_class[label]
        precision = calculate_precision(counts["TP"], counts["FP"])
        recall = calculate_recall(counts["TP"], counts["FN"])
        f1 = calculate_f1(precision, recall)
        metrics_per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    return metrics_per_class


def calculate_precision(tp, fp):
    denominator = tp + fp
    if denominator == 0:
        return 0.0
    return tp / denominator


def calculate_recall(tp, fn):
    denominator = tp + fn
    if denominator == 0:
        return 0.0
    return tp / denominator


def calculate_f1(precision, recall):
    denominator = precision + recall
    if denominator == 0:
        return 0.0
    return (2 * precision * recall) / denominator


def calculate_accuracy(predicted_labels, ground_truth_labels):
    total = len(ground_truth_labels)
    if total == 0:
        return 0.0

    correct_count = 0
    for predicted, actual in zip(predicted_labels, ground_truth_labels):
        if predicted == actual:
            correct_count += 1

    return correct_count / total


def calculate_macro_average(metrics_per_class, class_labels, metric_name):
    total_classes = len(class_labels)
    if total_classes == 0:
        return 0.0

    total_score = 0.0
    for label in class_labels:
        total_score += metrics_per_class[label][metric_name]

    return total_score / total_classes
