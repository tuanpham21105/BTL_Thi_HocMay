import random

DATASET_SHUFFLE_SEED = 199

features_name = ["buying", "maint", "doors", "persons", "lug_boot", "safety", "class"]

features_valid_values = {
    "buying": {"vhigh", "high", "med", "low"},
    "maint": {"vhigh", "high", "med", "low"},
    "doors": {"2", "3", "4", "5more"},
    "persons": {"2", "4", "more"},
    "lug_boot": {"small", "med", "big"},
    "safety": {"low", "med", "high"},
    "class": {"unacc", "acc", "good", "vgood"},
}

features_and_values = {
    "buying": ["vhigh", "high", "med", "low"],
    "maint": ["vhigh", "high", "med", "low"],
    "doors": ["2", "3", "4", "5more"],
    "persons": ["2", "4", "more"],
    "lug_boot": ["small", "med", "big"],
    "safety": ["low", "med", "high"],
    "class": ["unacc", "acc", "good", "vgood"],
}


def processing_data(raw_data_rows):
    records = features_column_naming(raw_data_rows)
    clean_records = clean_invalid_record(records)
    return clean_records


def features_column_naming(rows):
    records = []

    for row in rows:
        if len(row) == len(features_name):
            records.append(dict(zip(features_name, row)))

    return records


def clean_invalid_record(records):
    clean_records = []

    for record in records:
        is_valid = True
        for feature_name, valid_values in features_valid_values.items():
            record_feature_value = record.get(feature_name, "").strip()
            if record_feature_value not in valid_values:
                is_valid = False
                break

        if is_valid:
            clean_records.append(record)

    return clean_records


def partitioning_data(records):
    class_groups = classify_records_to_class_group(records)
    train_records, val_records, test_records = stratified_split_3way(class_groups)
    return train_records, val_records, test_records


def classify_records_to_class_group(records):
    class_groups = {"unacc": [], "acc": [], "good": [], "vgood": []}

    for record in records:
        record_class = record["class"]
        class_groups[record_class].append(record)

    return class_groups


def stratified_split_3way(class_groups, train_ratio=0.7, val_ratio=0.15):
    random.seed(DATASET_SHUFFLE_SEED)

    train_records = []
    val_records = []
    test_records = []

    for cls in class_groups.keys():
        group = list(class_groups[cls])

        random.shuffle(group)

        n = len(group)
        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))

        train_records.extend(group[:train_end])
        val_records.extend(group[train_end:val_end])
        test_records.extend(group[val_end:])

    random.shuffle(train_records)
    random.shuffle(val_records)
    random.shuffle(test_records)

    return train_records, val_records, test_records


def evaluate_data(records):
    ratio = init_ratio()
    ratio = count_values(records, ratio)
    ratio = cal_ratio(records, ratio)
    return ratio


def init_ratio():
    ratio = {}
    for feature, values in features_and_values.items():
        ratio[feature] = {}
        for val in values:
            ratio[feature][val] = {"count": 0, "ratio": 0.0}

    return ratio


def count_values(records, ratio):
    for record in records:
        for feature in features_and_values:
            val = record.get(feature)
            if val in ratio[feature]:
                ratio[feature][val]["count"] += 1

    return ratio


def cal_ratio(records, ratio):
    total = len(records)
    if total > 0:
        for col, values in ratio.items():
            for val, stats in values.items():
                stats["ratio"] = round(stats["count"] / total, 4)

    return ratio


def get_attributes(records):
    attributes_name = []
    if not records:
        return attributes_name

    for attribute_name in records[0].keys():
        if attribute_name != "class":
            attributes_name.append(attribute_name)

    return attributes_name


def get_class_labels(records):
    labels = set()
    for record in records:
        labels.add(record["class"])
    return sorted(labels)


def get_attribute_values(records, attributes):
    attribute_values = {}
    for attr in attributes:
        values = set()
        for record in records:
            values.add(record[attr])
        attribute_values[attr] = sorted(values)
    return attribute_values


def remove_records_class(records):
    non_class_records = []

    for record in records:
        non_class_record = record.copy()
        if "class" in non_class_record:
            del non_class_record["class"]
        non_class_records.append(non_class_record)

    return non_class_records


def validate_record_attributes_and_attributes_values(records, valid_attributes, valid_attributes_values):
    if not records:
        return False

    for record in records:
        if not is_valid_record(record, valid_attributes, valid_attributes_values):
            return False

    return True


def is_valid_record(record, valid_attributes, valid_attributes_values):
    for attribute in valid_attributes:
        if attribute not in record:
            return False

        value = record[attribute]
        if value not in valid_attributes_values[attribute]:
            return False

    return True
