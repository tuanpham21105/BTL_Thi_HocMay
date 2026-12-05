def add_new_features(train_records, val_records, test_records):
    featured_train_records = add_new_features_to_data(train_records)
    featured_val_records = add_new_features_to_data(val_records)
    featured_test_records = add_new_features_to_data(test_records)

    return featured_train_records, featured_val_records, featured_test_records


def add_new_features_to_data(records):
    new_records = []

    for r in records:
        new_record = add_price_feature(r)
        new_record = add_comfort_feature(new_record)
        new_records.append(new_record)

    return new_records


def add_price_feature(record):
    price_map = {"low": 1, "med": 2, "high": 3, "vhigh": 4}

    new_record = record.copy()

    price_score = price_map[record["buying"]] + price_map[record["maint"]]

    if price_score <= 3:
        new_record["price"] = "low"
    elif price_score <= 6:
        new_record["price"] = "med"
    else:
        new_record["price"] = "high"

    return new_record


def add_comfort_feature(record):
    doors_map = {"2": 1, "3": 2, "4": 3, "5more": 3}
    persons_map = {"2": 1, "4": 2, "more": 3}
    lug_map = {"small": 1, "med": 2, "big": 3}

    new_record = record.copy()

    comfort_score = doors_map[record["doors"]] + persons_map[record["persons"]] + lug_map[record["lug_boot"]]

    if comfort_score <= 4:
        new_record["comfort"] = "low"
    elif comfort_score <= 7:
        new_record["comfort"] = "med"
    else:
        new_record["comfort"] = "high"

    return new_record
