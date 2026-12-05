# Dự Án Học Máy: Phân Lớp Đánh Giá Xe (Car Evaluation)

## 1. Tổng quan dự án

Dự án xây dựng một hệ thống học máy (Machine Learning) hoàn chỉnh bằng **Python thuần** (chỉ sử dụng thư viện chuẩn, không dùng thư viện ngoài như `scikit-learn`) nhằm giải quyết bài toán **phân lớp mức độ chấp nhận của một chiếc xe ô tô** dựa trên bộ dữ liệu **Car Evaluation**.

- **Nguồn dữ liệu:** [Car Evaluation Data Set – Kaggle](https://www.kaggle.com/datasets/elikplim/car-evaluation-data-set?resource=download) (`data/car_evaluation.csv`).
- **Quy mô dữ liệu:** **1.728 mẫu**, mỗi mẫu gồm **6 thuộc tính đầu vào gốc** (`buying`, `maint`, `doors`, `persons`, `lug_boot`, `safety`) và **1 nhãn đầu ra (`class`)** thuộc 4 mức đánh giá:
  - `unacc` (không đạt)
  - `acc` (chấp nhận được)
  - `good` (tốt)
  - `vgood` (rất tốt)
- **Các thuật toán sử dụng:**
  1. **ID3 (Iterative Dichotomiser 3):** Thuật toán cây quyết định phân nhánh dựa trên *Entropy* và *Information Gain*.
  2. **Naïve Bayes:** Thuật toán phân lớp theo xác suất có điều kiện với kỹ thuật làm trơn *m-estimate*, tính điểm bằng *log probability*, và tích hợp sẵn bước **tuning** để tự động tìm tham số `m` tối ưu trên tập Validation.

### Cấu trúc thư mục & Kiến trúc tổng thể

```text
BT_Thi/
├── main.py                          # Chạy khép kín toàn bộ quy trình từ đọc CSV đến chấm điểm
├── README.md                        # Tài liệu mô tả và hướng dẫn sử dụng dự án
├── data/
│   └── car_evaluation.csv           # Dữ liệu gốc (1.728 dòng, không có dòng tiêu đề)
├── results/
│   ├── processed/                   # Dữ liệu sau tiền xử lý & chia tập 70% / 15% / 15%
│   │   ├── prepare_data.json        # 1.728 mẫu đã gắn tên cột và làm sạch
│   │   ├── train_data.json          # 1.208 mẫu (~70%) dùng để huấn luyện
│   │   ├── val_data.json            # 259 mẫu (~15%) dùng để tuning tham số m
│   │   └── test_data.json           # 261 mẫu (~15%) dùng để đánh giá cuối cùng
│   ├── featured/                    # Dữ liệu sau Feature Engineering (thêm price, comfort)
│   │   ├── train_data.json          # 1.208 mẫu (8 thuộc tính + class)
│   │   ├── val_data.json            # 259 mẫu (8 thuộc tính + class)
│   │   └── test_data.json           # 261 mẫu (8 thuộc tính + class)
│   └── models/                      # Mô hình đã huấn luyện được lưu thành file JSON
│       ├── id3_model.json
│       └── naive_bayes_model.json
├── predict/                         # Kết quả dự đoán trên tập kiểm tra
│   ├── id3_predict_data.json
│   └── naive_bayes_predict_data.json
└── src/
    ├── utils.py                     # Tiện ích đọc/ghi file CSV và JSON
    ├── data_processing.py           # Tiền xử lý, làm sạch, chia tập phân tầng, thống kê dữ liệu
    ├── feature_engineering.py       # Tạo thêm đặc trưng tổng hợp (price, comfort)
    ├── id3.py                       # Cài đặt thuật toán cây quyết định ID3
    ├── naive_bayes.py               # Cài đặt thuật toán Naïve Bayes
    ├── naive_bayes_tuning.py        # Tìm tham số m tối ưu cho Naïve Bayes trên tập Validation
    ├── metrics.py                   # Đo lường Precision, Recall, F1, Accuracy
    ├── train.py                     # Luồng chạy riêng bước xử lý dữ liệu và huấn luyện
    ├── analyze_prepare_data.py      # Luồng chạy riêng bước thống kê phân bố dữ liệu
    ├── predict.py                   # Luồng chạy riêng bước dự đoán từ model đã lưu
    └── evaluate_predict.py          # Luồng chạy riêng bước đánh giá file dự đoán
```

Dự án được tổ chức theo **2 tầng tách biệt**:
- **Tầng xử lý lõi (trong RAM):** `data_processing.py`, `feature_engineering.py`, `id3.py`, `naive_bayes.py`, `naive_bayes_tuning.py`, `metrics.py`. Các file này chỉ nhận dữ liệu dạng `list`/`dict` và trả về kết quả, không trực tiếp đọc/ghi file.
- **Tầng điều phối luồng & đọc/ghi file:** `main.py`, `train.py`, `analyze_prepare_data.py`, `predict.py`, `evaluate_predict.py` (sử dụng `utils.py`).

### Sơ đồ luồng dữ liệu tổng thể

```mermaid
flowchart TD
    CSV["data/car_evaluation.csv"] -->|"read_raw_csv_data()"| DP["Tiền xử lý: processing_data()"]
    DP --> PREP["results/processed/prepare_data.json"]
    PREP -->|"analyze_prepare_data.py"| STATS["Thống kê phân bố thuộc tính & lớp"]
    DP -->|"partitioning_data() (70/15/15)"| SPLIT["results/processed/ train, val, test"]
    SPLIT -->|"USE_FEATURE_ENGINEERING = True"| FE["Tạo đặc trưng: add_new_features() -> results/featured/"]
    SPLIT -->|"USE_FEATURE_ENGINEERING = False"| TRAIN_DATA["Dùng trực tiếp tập dữ liệu gốc (6 thuộc tính)"]
    FE --> TRAIN_DATA

    TRAIN_DATA -->|"id3.fit(train)"| M_ID3["results/models/id3_model.json"]
    TRAIN_DATA -->|"naive_bayes.fit(train, val) -> tune_m()"| M_NB["results/models/naive_bayes_model.json"]

    TRAIN_DATA -->|"remove_records_class(test)"| TEST_NC["Tập Test đã ẩn nhãn class"]
    TEST_NC -->|"id3.predict() / naive_bayes.predict()"| PRED["predict/id3_predict_data.json & naive_bayes_predict_data.json"]
    M_ID3 --> PRED
    M_NB --> PRED

    PRED -->|"metrics.measure()"| EVAL["Kết quả Precision, Recall, F1, Accuracy"]
    TRAIN_DATA -->|"Nhãn thật từ tập Test"| EVAL
```

---

## 2. Chi tiết 4 thành phần chính và luồng hoạt động

Phần này giải thích luồng hoạt động của 4 thành phần cốt lõi trong dự án. Mỗi bước đều gắn với **tên hàm trong code**, giải thích **hàm đó làm gì** và **tại sao cần làm như vậy**.

---

### 2.1. Xử lý, phân tích dữ liệu và tạo đặc trưng

Liên quan đến các file: `src/utils.py`, `src/data_processing.py`, `src/analyze_prepare_data.py`, `src/feature_engineering.py`.

#### Bước 1: Đọc dữ liệu thô & Tiền xử lý (`src/utils.py`, `src/data_processing.py`)

1. **`read_raw_csv_data(raw_data_path)` (`utils.py`):**
   - **Làm gì:** Kiểm tra xem file đầu vào có tồn tại và đúng định dạng `.csv` hay không, sau đó đọc từng dòng thành danh sách các hàng.
   - **Để làm gì:** Đảm bảo chương trình dừng sớm với thông báo rõ ràng nếu thiếu file dữ liệu.
2. **`processing_data(raw_data_rows)` (`data_processing.py`):** Gọi lần lượt 2 hàm con:
   - **`features_column_naming(rows)`:** Gắn tên 7 cột (`buying`, `maint`, `doors`, `persons`, `lug_boot`, `safety`, `class`) cho những dòng có đúng 7 giá trị, chuyển mỗi dòng từ dạng mảng (`["vhigh", "vhigh", ...]`) thành từ điển (`{"buying": "vhigh", "maint": "vhigh", ...}`).
     - *Để làm gì:* File CSV gốc không có dòng tiêu đề; việc chuyển sang `dict` giúp toàn bộ chương trình gọi đúng tên thuộc tính thay vì phải nhớ vị trí cột.
   - **`clean_invalid_record(records)`:** Loại bỏ khoảng trắng thừa (`.strip()`) và kiểm tra từng giá trị trong bản ghi có nằm trong danh sách giá trị hợp lệ `features_valid_values` hay không; bản ghi nào sai hoặc thiếu sẽ bị loại.
     - *Để làm gì:* Dữ liệu bẩn hoặc sai chính tả sẽ làm thuật toán đếm sai tần suất hoặc không tìm được nhánh khi suy diễn.

#### Bước 2: Phân tích phân bố dữ liệu (`src/analyze_prepare_data.py`, `src/data_processing.py`)

- **`evaluate_data(records)`** (được gọi trong `src/analyze_prepare_data.py` trên file `prepare_data.json`) chạy qua 3 bước:
  1. **`init_ratio()`:** Tạo bảng đếm ban đầu với `count = 0`, `ratio = 0.0` cho mọi giá trị hợp lệ của 6 thuộc tính gốc và cột `class`.
  2. **`count_values(records, ratio)`:** Duyệt qua 1.728 mẫu và cộng dồn số lần xuất hiện của từng giá trị.
  3. **`cal_ratio(records, ratio)`:** Chia số lượng cho tổng số mẫu (`1728`) để tính tỷ lệ phần trăm (làm tròn 4 chữ số thập phân).
- **Để làm gì:** Giúp người làm mô hình nhìn thấy bức tranh dữ liệu trước khi huấn luyện. Kết quả phân tích trên `prepare_data.json` cho thấy:
  - 6 thuộc tính đầu vào được phân bố rất đều (`25%` hoặc `33,33%` cho mỗi giá trị).
  - Tuy nhiên, nhãn đầu ra **`class` bị mất cân bằng nghiêm trọng**: `unacc` chiếm **70,02%** (1.210 mẫu), `acc` chiếm **22,22%** (384 mẫu), `good` chỉ **3,99%** (69 mẫu) và `vgood` chỉ **3,76%** (65 mẫu). Đây là lý do ở bước đánh giá ta phải dùng thêm Precision, Recall, F1 chứ không chỉ nhìn mỗi Accuracy.

#### Bước 3: Chia tập dữ liệu phân tầng (`src/data_processing.py`)

- **`partitioning_data(records)`** chia dữ liệu thành 3 tập riêng biệt thông qua 2 hàm:
  1. **`classify_records_to_class_group(records)`:** Gom toàn bộ bản ghi vào 4 nhóm tương ứng 4 nhãn (`unacc`, `acc`, `good`, `vgood`).
  2. **`stratified_split_3way(class_groups, train_ratio=0.7, val_ratio=0.15, seed=50)`:**
     - **Làm gì:** Thiết lập hạt giống ngẫu nhiên `random.seed(seed)` để kết quả chia có thể lặp lại; xáo trộn từng nhóm nhãn, rồi cắt mỗi nhóm theo đúng tỷ lệ **70% Train / 15% Validation / 15% Test** (`1.208` / `259` / `261` mẫu), sau đó xáo trộn lại thứ tự mẫu trong từng tập.
     - **Để làm gì:**
       - *Tại sao chia phân tầng (Stratified)?* Vì nhóm `good` và `vgood` rất ít (~4%), nếu bốc ngẫu nhiên cả bảng thì tập Test có thể bị thiếu hẳn xe `vgood`. Chia theo từng nhóm đảm bảo cả Train, Validation và Test đều giữ nguyên tỷ lệ các lớp như dữ liệu gốc.
       - *Tại sao chia 3 tập thay vì 2 tập?* Tập **Train** dùng để mô hình học quy luật; tập **Validation** dùng để thử và chọn tham số `m` cho Naïve Bayes; tập **Test** được giữ kín hoàn toàn đến cuối cùng để đo lường khả năng làm việc trên dữ liệu mới.

#### Bước 4: Tạo đặc trưng mới – Feature Engineering (`src/feature_engineering.py`)

Bước này được bật/tắt bằng biến `USE_FEATURE_ENGINEERING` (`True` hoặc `False`) trong `main.py` và `src/train.py`.

- **`add_new_features(train_records, val_records, test_records)`** gọi **`add_new_features_to_data(records)`** cho cả 3 tập, tạo thêm 2 thuộc tính mới cho mỗi chiếc xe:
  1. **`add_price_feature(record)` → thuộc tính `price`:**
     - **Làm gì:** Quy đổi `buying` và `maint` thành điểm số (`low=1`, `med=2`, `high=3`, `vhigh=4`), cộng lại thành `price_score` rồi phân thành 3 mức: `low` (`<= 3`), `med` (`4..6`), `high` (`> 6`).
     - **Để làm gì:** Gộp chi phí mua xe và chi phí bảo dưỡng thành một khái niệm tổng quát về "mức độ tốn kém" của chiếc xe.
  2. **`add_comfort_feature(record)` → thuộc tính `comfort`:**
     - **Làm gì:** Quy đổi `doors` (`2→1, 3→2, 4→3, 5more→3`), `persons` (`2→1, 4→2, more→3`), `lug_boot` (`small→1, med→2, big→3`), cộng lại thành `comfort_score` rồi phân thành 3 mức: `low` (`<= 4`), `med` (`5..7`), `high` (`> 7`).
     - **Để làm gì:** Tổng hợp số cửa, số chỗ ngồi và kích thước cốp thành chỉ số "độ rộng rãi/tiện nghi". Các đặc trưng tổng hợp theo hiểu biết thực tế (domain knowledge) giúp mô hình — đặc biệt là Naïve Bayes vốn giả định các cột độc lập nhau — có thêm tín hiệu kết hợp hữu ích.

#### Bước 5: Chuẩn bị dữ liệu trước khi dự đoán (`src/data_processing.py`)

- **`remove_records_class(records)`:** Tạo bản sao các bản ghi và xóa bỏ cột `"class"`.
  - *Để làm gì:* Khi đưa dữ liệu kiểm tra vào mô hình dự đoán, mô hình không được phép nhìn thấy đáp án `"class"` trước.
- **`validate_record_attributes_and_attributes_values(...)` & `is_valid_record(...)`:** Kiểm tra các bản ghi đưa vào dự đoán có đủ thuộc tính mô hình đã học và không chứa giá trị lạ hay không.

---

### 2.2. Thuật toán ID3 (`src/id3.py`)

#### Ý tưởng cốt lõi (dành cho người mới)

Hãy tưởng tượng bạn cần phân loại một chiếc xe vào 1 trong 4 nhãn (`unacc`, `acc`, `good`, `vgood`) bằng cách đặt lần lượt các câu hỏi về đặc điểm của xe (giống trò chơi đoán đồ vật). **ID3** tự động xây dựng một **Cây quyết định (Decision Tree)** sao cho câu hỏi quan trọng nhất (giúp phân tách rõ ràng các nhãn nhất) được đặt ở trên cùng, rồi chia nhỏ dần cho đến khi nhóm xe nào cũng chỉ còn một nhãn duy nhất.

Để chọn "câu hỏi tốt nhất", ID3 dùng 2 thước đo:
- **Entropy (`entropy`):** Đo độ "lẫn lộn" của nhãn trong một tập dữ liệu. Nếu 100% xe trong nhóm đều là `unacc`, độ hỗn loạn `Entropy = 0`. Nếu các nhãn chia đều lẫn lộn, `Entropy` sẽ cao.
- **Information Gain (`information_gain`):** Đo *mức độ giảm hỗn loạn* sau khi ta chia tập dữ liệu theo một thuộc tính (ví dụ chia theo `safety = low / med / high`). Thuộc tính nào giúp giảm hỗn loạn nhiều nhất (Information Gain cao nhất) sẽ được chọn để rẽ nhánh trước.

#### Luồng huấn luyện (`id3.fit(training_set)`)

```mermaid
flowchart TD
    FIT["fit(training_set)"] --> PREP_META["Lấy attributes, class_labels, attribute_values"]
    PREP_META --> ALG["Gọi đệ quy id3_alg()"]
    ALG --> C1{"Tập dữ liệu rỗng?"}
    C1 -- "Có" --> R1["Trả về None"]
    C1 -- "Không" --> C2{"all_same_class(): tất cả cùng 1 nhãn?"}
    C2 -- "Có" --> R2["Tạo nút lá (is_leaf=True, class_label)"]
    C2 -- "Không" --> C3{"Hết thuộc tính để chia?"}
    C3 -- "Có" --> R3["Tạo nút lá với nhãn đa số find_majority_class_label()"]
    C3 -- "Không" --> BEST["choose_best_attribute() -> tính information_gain() & entropy()"]
    BEST --> SPLIT["Chia nhánh cho từng giá trị của best_attribute"]
    SPLIT --> C4{"Nhánh con rỗng?"}
    C4 -- "Có" --> R4["Gắn nút lá mang majority_class của nút cha"]
    C4 -- "Không" --> REC["Gọi tiếp id3_alg() với remaining_attributes"]
```

Chi tiết từng bước trong `src/id3.py`:

1. **`fit(training_set)`:**
   - Gọi `get_attributes`, `get_class_labels`, `get_attribute_values` để lấy danh sách thuộc tính, danh sách nhãn lớp và các giá trị có thể có của từng thuộc tính.
   - Gọi `id3_alg(...)` để dựng cây từ nút gốc, rồi trả về `dict` mô hình chứa thông tin metadata và cấu trúc cây `tree`.
2. **`id3_alg(training_set, class_labels, attributes, attribute_values)`:** Thực hiện đệ quy xây từng nút của cây:
   - **Điều kiện dừng 1:** Nếu `training_set` rỗng → trả về `None`.
   - **Điều kiện dừng 2 – `all_same_class(training_set)`:** Kiểm tra xem tất cả mẫu trong nhóm hiện tại có cùng 1 nhãn hay không. Nếu có → trả về **nút lá** (`"is_leaf": True`) mang nhãn đó (nhóm đã thuần nhất, không cần hỏi thêm).
   - **Tính nhãn dự phòng – `find_majority_class_label(training_set, class_labels)`:** Đếm xem nhãn nào xuất hiện nhiều nhất ở nút hiện tại.
   - **Điều kiện dừng 3:** Nếu đã dùng hết thuộc tính (`len(attributes) == 0`) mà các mẫu vẫn còn lẫn nhãn → trả về **nút lá** mang nhãn đa số `majority_label`.
   - **Chọn thuộc tính chia tốt nhất – `choose_best_attribute(training_set, attributes, attributes_values)`:**
     - Duyệt từng thuộc tính còn lại, gọi **`information_gain(training_set, attribute, attribute_values)`**.
     - Bên trong `information_gain`, hàm tính **`entropy(training_set)`** trước khi chia (`parent_entropy`), rồi với mỗi giá trị của thuộc tính, gọi **`create_subset_for_attribute_value`** để lọc ra tập con tương ứng, tính Entropy của từng tập con nhân với tỷ lệ số mẫu, cộng lại thành `attribute_entropy`. Hiệu `parent_entropy - attribute_entropy` chính là Information Gain.
     - Trả về thuộc tính cho Information Gain cao nhất (`best_attribute`).
   - **Tạo nhánh đệ quy:**
     - Gọi **`get_remaining_attributes(best_attribute, attributes)`** để loại `best_attribute` ra khỏi danh sách (mỗi thuộc tính chỉ hỏi tối đa 1 lần trên một đường đi từ gốc xuống lá).
     - Với từng giá trị có thể có của `best_attribute`, lọc tập con bằng `create_subset_for_attribute_value`:
       - Nếu tập con rỗng (tổ hợp thuộc tính này không gặp trong tập Train) → gắn luôn nút lá mang `majority_label` của nút cha.
       - Nếu tập con có dữ liệu → gọi đệ quy `id3_alg` để tiếp tục dựng cây con cho nhánh đó.

#### Luồng dự đoán (`id3.predict(records, id3_model)`)

1. **`predict(records, id3_model)`:** Kiểm tra tính hợp lệ của dữ liệu đầu vào qua `validate_record_attributes_and_attributes_values`, sau đó dự đoán từng bản ghi bằng `predict_for_a_record` và gán kết quả vào trường `"class"`.
2. **`predict_for_a_record(record, tree)`:**
   - Bắt đầu từ nút gốc `tree`, lặp chừng nào nút hiện tại chưa phải nút lá (`not current_node["is_leaf"]`).
   - Xem thuộc tính cần hỏi tại nút hiện tại (`node_attribute`), tra giá trị của chiếc xe đang xét để đi xuống nhánh con tương ứng.
   - Nếu gặp giá trị lạ chưa có trong nhánh (`value not in branches`), mô hình dùng nhãn dự phòng `majority_class` của nút hiện tại.
   - Khi chạm tới nút lá, trả về `class_label` tại lá đó.

---

### 2.3. Thuật toán Naïve Bayes & Tuning tham số `m` (`src/naive_bayes.py`, `src/naive_bayes_tuning.py`)

#### Ý tưởng cốt lõi (dành cho người mới)

Khác với ID3 dựng cây câu hỏi, **Naïve Bayes** giải bài toán theo hướng **tính xác suất**: Với một chiếc xe có các đặc điểm $(x_1, x_2, \dots, x_n)$, mô hình tính điểm khả năng chiếc xe đó thuộc từng nhãn (`unacc`, `acc`, `good`, `vgood`), rồi chọn nhãn có điểm cao nhất.

Để tính được điểm xác suất một cách đơn giản và ổn định, code áp dụng 3 nguyên tắc:
1. **Giả định độc lập ("Naïve"):** Xem mức độ ảnh hưởng của từng thuộc tính (`buying`, `safety`, ...) là độc lập với nhau khi đã biết nhãn lớp, nhờ vậy chỉ cần đếm tần suất từng thuộc tính thay vì đếm mọi tổ hợp thuộc tính.
2. **Làm trơn m-estimate (`calculate_m_estimate`):** Nếu một tổ hợp (ví dụ `safety=low` đi với `vgood`) chưa từng xuất hiện trong tập Train (`match_count = 0`), phép nhân xác suất thông thường sẽ bị biến thành `0` và phá hỏng kết quả tính cho lớp đó. Công thức m-estimate khắc phục bằng cách cộng thêm một lượng điều chỉnh dựa trên tham số **`m`**:
   $$P(x_i \mid c) = \frac{\text{match\_count} + m \cdot p}{\text{class\_count} + m}, \quad \text{với } p = \frac{1}{\text{số giá trị của thuộc tính } x_i}$$
   - Khi `m` nhỏ, xác suất bám sát dữ liệu đếm được. Khi `m` lớn, xác suất kéo mạnh hơn về phân phối đều $p$ để tránh quá cực đoan với dữ liệu ít mẫu.
3. **Dùng tổng Logarit (`calculate_class_log_score`):** Nhân nhiều xác suất nhỏ (ví dụ `0.02 * 0.05 * ...`) dễ khiến máy tính làm tròn thành `0`. Vì $\log(a \times b) = \log(a) + \log(b)$ và hàm $\log$ giữ nguyên thứ tự lớn/nhỏ, code lấy `math.log(...)` rồi cộng lại để tính toán chính xác về mặt số học.

#### Luồng huấn luyện kèm Tuning tham số `m` (`naive_bayes.fit` + `naive_bayes_tuning.py`)

```mermaid
flowchart TD
    NB_FIT["naive_bayes.fit(train, val)"] --> TUNE["naive_bayes_tuning.tune_m(train, val)"]
    TUNE --> LOOP["Duyệt từng m trong [1.0, 0.5, 2.0, 3.0, 5.0, 10.0]"]
    LOOP --> TRAIN_CAND["train_model(train, m) -> priors + likelihoods (m-estimate)"]
    TRAIN_CAND --> VAL_PRED["predict(val_no_class, candidate_model)"]
    VAL_PRED --> VAL_SCORE["metrics.measure(val_pred, val_truth) -> lấy điểm F1"]
    VAL_SCORE --> PICK["Chọn mô hình có điểm F1 trên tập Validation cao nhất"]
```

Chi tiết từng bước:

1. **`fit(training_set, validation_records)` (`naive_bayes.py`):**
   - Kiểm tra `training_set` không rỗng, sau đó **gọi thẳng `naive_bayes_tuning.tune_m(training_set, validation_records)`** để tìm tham số `m` tốt nhất trước khi trả về mô hình cuối cùng.
2. **Luồng Tuning trong `naive_bayes_tuning.py`:**
   - **`tune_m(..., candidate_m_values=None, metric_name="f1")`:** Gọi `evaluate_all_m_values`, duyệt qua danh sách kết quả của các giá trị `m` và chọn trả về `best_model` có điểm `f1` (Macro F1) cao nhất trên tập Validation.
     - *Tại sao dùng tập Validation để chọn `m`?* Nếu chọn `m` trên tập Train, mô hình dễ chọn `m` quá nhỏ dẫn đến "học thuộc lòng" (overfitting). Nếu chọn trực tiếp trên tập Test, điểm đánh giá cuối cùng sẽ mất tính khách quan.
   - **`evaluate_all_m_values(...)`:** Dùng danh sách ứng viên mặc định `DEFAULT_M_VALUES = [1.0, 0.5, 2.0, 3.0, 5.0, 10.0]`, tách nhãn của tập Validation bằng `remove_records_class(validation_records)`, rồi lần lượt gọi `evaluate_m_value` cho từng `m`.
   - **`evaluate_m_value(...)`:** Với một giá trị `m` cụ thể, gọi `naive_bayes.train_model(training_set, m=m_value)` để huấn luyện mô hình ứng viên, chạy `naive_bayes.predict` trên tập Validation, rồi chấm điểm bằng `metrics.measure`.
3. **Luồng huấn luyện lõi `train_model(training_set, m=1.0)` (`naive_bayes.py`):**
   - Lấy danh sách thuộc tính (`get_attributes`), nhãn lớp (`get_class_labels`) và các giá trị hợp lệ (`get_attribute_values`).
   - **`count_examples_per_class`:** Đếm số lượng mẫu của từng nhãn trong tập Train.
   - **`calculate_prior_probabilities`:** Tính **xác suất tiên nghiệm** $P(c) = \frac{\text{số mẫu lớp } c}{\text{tổng số mẫu Train}}$ (tỷ lệ xuất hiện tự nhiên của mỗi nhãn).
   - **`calculate_conditional_probabilities`:** Với từng nhãn lớp và từng thuộc tính:
     - Gọi **`count_attribute_values_for_class`** để đếm xem trong các xe thuộc lớp $c$, mỗi giá trị của thuộc tính xuất hiện bao nhiêu lần.
     - Gọi **`calculate_attribute_probabilities`** → tính xác suất đồng đều `p = 1.0 / len(possible_values)` rồi gọi **`calculate_m_estimate(match_count, class_count, m, p)`** để tính bảng xác suất có điều kiện `likelihoods`.
   - Trả về `dict` mô hình gồm `class_labels`, `attributes`, `attributes_values`, giá trị `m` đã chọn, bảng `priors` và bảng `likelihoods`.

#### Luồng dự đoán (`naive_bayes.predict(records, naive_bayes_model)`)

1. **`predict(records, naive_bayes_model)`:** Kiểm tra hợp lệ đầu vào bằng `validate_record_attributes_and_attributes_values`, sau đó gọi `predict_for_a_record` cho từng mẫu.
2. **`predict_for_a_record(record, naive_bayes_model)`:**
   - Duyệt qua cả 4 nhãn lớp trong `class_labels`, gọi **`calculate_class_log_score(record, class_label, naive_bayes_model)`**.
   - Hàm `calculate_class_log_score` khởi tạo điểm bằng `math.log(prior)`, sau đó cộng dồn `math.log(conditional_prob)` ứng với từng giá trị thuộc tính của chiếc xe đang xét.
   - Chọn và trả về nhãn lớp có điểm `log_score` lớn nhất.

---

### 2.4. Đánh giá và đo lường mô hình (`src/metrics.py`, `src/evaluate_predict.py`)

#### Ý nghĩa các chỉ số (dành cho người mới)

Khi kiểm tra mô hình trên tập Test (261 xe), mỗi dự đoán của mô hình khi so sánh với nhãn thật đối với một lớp $c$ bất kỳ sẽ rơi vào 1 trong 4 trường hợp của **Ma trận nhầm lẫn (Confusion Matrix)**:
- **TP (True Positive):** Thực tế là lớp $c$ và mô hình đoán đúng là $c$.
- **FP (False Positive):** Thực tế *không phải* lớp $c$, nhưng mô hình đoán nhầm thành $c$ (báo nhầm).
- **FN (False Negative):** Thực tế là lớp $c$, nhưng mô hình đoán thành lớp khác (bỏ sót).
- **TN (True Negative):** Thực tế không phải lớp $c$ và mô hình cũng không đoán là $c$.

Từ 4 giá trị này, hệ thống tính 4 chỉ số đánh giá:
- **Precision (`TP / (TP + FP)`):** Trong số các xe mô hình *gắn nhãn* là $c$, có bao nhiêu phần trăm thực sự đúng. (Precision cao nghĩa là ít đoán nhầm).
- **Recall (`TP / (TP + FN)`):** Trong tổng số xe *thực tế* thuộc lớp $c$, mô hình tìm ra được bao nhiêu phần trăm. (Recall cao nghĩa là ít bỏ sót).
- **F1-score (`2 * Precision * Recall / (Precision + Recall)`):** Trung bình điều hòa giữa Precision và Recall. F1 chỉ cao khi cả Precision lẫn Recall đều tốt.
- **Accuracy (`Số mẫu đoán đúng toàn bộ / Tổng số mẫu`):** Tỷ lệ đoán đúng chung trên cả tập Test.
- **Tại sao dùng Macro Average cho Precision, Recall, F1?** Trong `metrics.py`, Precision, Recall và F1 được tính riêng cho từng lớp (`unacc`, `acc`, `good`, `vgood`) rồi lấy trung bình cộng đều 4 lớp (**Macro Average**). Cách tính này coi trọng 4 lớp ngang nhau — giúp phát hiện ngay nếu mô hình chỉ đoán tốt lớp đông `unacc` (70%) mà làm kém ở các lớp hiếm `good`, `vgood` (~4%).

#### Luồng chấm điểm trong `src/metrics.py`

Hàm chính **`measure(predicted_records, ground_truth_records)`** thực hiện tuần tự các bước:
1. **`extract_records_class_labels`** & **`validate_records_class_labels_length`:** Lấy danh sách nhãn dự đoán và nhãn thật, đảm bảo số lượng mẫu hai bên khớp nhau.
2. **`get_all_class_labels`:** Gom toàn bộ tên các lớp xuất hiện trong tập dữ liệu (sắp xếp theo bảng chữ cái).
3. **`build_confusion_matrix_per_class`** → **`calculate_confusion_for_one_class`:** Xây dựng bảng đếm `TP`, `TN`, `FP`, `FN` riêng cho từng lớp.
4. **`calculate_metrics_per_class`:** Từ bảng `TP/TN/FP/FN` của mỗi lớp, gọi **`calculate_precision`**, **`calculate_recall`**, **`calculate_f1`** để tính điểm riêng cho từng lớp (xử lý an toàn trả về `0.0` nếu mẫu số bằng `0`).
5. **`calculate_macro_average`:** Lấy trung bình cộng đều qua tất cả các lớp cho 3 chỉ số `precision`, `recall`, `f1`.
6. **`calculate_accuracy`:** Đếm tổng số mẫu dự đoán trùng khớp với nhãn thật trên toàn tập Test và chia cho tổng số mẫu, trả về dictionary gồm 4 chỉ số `{"precision", "recall", "f1", "accuracy"}`.

---

## 3. Hướng dẫn sử dụng

### Yêu cầu môi trường
- **Python 3** (khuyến nghị Python 3.10+ trở lên). Không cần cài thêm bất kỳ thư viện bên ngoài nào.

### Cách 1: Chạy toàn bộ quy trình khép kín (`main.py`)

Di chuyển vào thư mục gốc của dự án `BT_Thi/` và chạy:

```bash
cd On_thi/BT_Thi
python3 main.py
```

Lệnh này tự động chạy liền mạch: Đọc CSV → Làm sạch & chia tập 70/15/15 → (Tạo đặc trưng mới nếu bật) → Huấn luyện & lưu mô hình ID3 và Naïve Bayes → Dự đoán trên tập Test → In bảng điểm `Precision`, `Recall`, `F1`, `Accuracy` của cả 2 mô hình ra màn hình.

### Cách 2: Chạy riêng từng luồng trong `src/`

Di chuyển vào thư mục `On_thi/BT_Thi/src/` và chạy từng script theo thứ tự:

```bash
cd On_thi/BT_Thi/src

# 1. Tiền xử lý, chia tập, (FE nếu bật) và huấn luyện + lưu 2 mô hình
python3 train.py

# 2. (Tuỳ chọn) Xem thống kê phân bố giá trị & nhãn của bộ dữ liệu
python3 analyze_prepare_data.py

# 3. Dùng 2 mô hình đã lưu để dự đoán trên tập test và xuất ra thư mục predict/
python3 predict.py

# 4. Đọc file trong predict/ và đối chiếu với nhãn thật để in 4 chỉ số đánh giá
python3 evaluate_predict.py
```

### Tùy chỉnh cấu hình để chạy thực nghiệm

1. **Bật / tắt Feature Engineering:**
   - Mở `main.py` (dòng 31) và chỉnh:
     - `USE_FEATURE_ENGINEERING = False` (chỉ dùng 6 thuộc tính gốc).
     - `USE_FEATURE_ENGINEERING = True` (dùng 8 thuộc tính: 6 gốc + `price`, `comfort`).
   - *Lưu ý:* Khi chạy thực nghiệm, nên chạy trực tiếp bằng `python3 main.py` vì `main.py` dùng đúng `test_records` vừa tạo trong bộ nhớ để dự đoán và chấm điểm. Nếu bạn chạy tách lẻ qua `src/train.py`, `src/predict.py`, `src/evaluate_predict.py` ở chế độ tắt Feature Engineering (`USE_FEATURE_ENGINEERING = False` trong `src/train.py`), hãy nhớ sửa đường dẫn `INPUT_DATA_PATH` trong `src/predict.py` và `GROUND_TRUTH_PATH` trong `src/evaluate_predict.py` từ `results/featured/test_data.json` về `results/processed/test_data.json`.
2. **Thay đổi Random Seed khi chia tập dữ liệu:**
   - Mở `src/data_processing.py` (dòng 76), thay đổi giá trị mặc định `seed=50` trong hàm:
     ```python
     def stratified_split_3way(class_groups, train_ratio=0.7, val_ratio=0.15, seed=50):
     ```
   - Mỗi lần đổi sang một `seed` khác (ví dụ: `10`, `20`, `30`, `42`, `50`), tập Train / Validation / Test sẽ được xáo trộn khác đi nhưng vẫn giữ nguyên tỷ lệ phân tầng 70% / 15% / 15%.

---

## 4. Kết quả đánh giá chạy thực nghiệm

Quy trình thực nghiệm:
- Chạy **5 lần** khi **tắt Feature Engineering** (`USE_FEATURE_ENGINEERING = False`) với **5 giá trị `seed` khác nhau** (`10`, `23`, `37`, `65`, `71`).
- Chạy **5 lần** khi **bật Feature Engineering** (`USE_FEATURE_ENGINEERING = True`) với **5 giá trị `seed` khác nhau** (`104`, `138`, `142`, `155`, `199`).
- Ghi lại 4 chỉ số (`Precision`, `Recall`, `F1`, `Accuracy`) ở mỗi lần chạy và tính giá trị **Trung bình (Mean)** của 5 lần chạy.
- *Mẹo:* Giá trị `m` tối ưu mà Naïve Bayes tự chọn sau bước tuning có thể xem trực tiếp ở trường `"m"` trong file `results/models/naive_bayes_model.json`.

### 4.1. Thí nghiệm 1: Tắt Feature Engineering (`USE_FEATURE_ENGINEERING = False` – 6 thuộc tính gốc)

#### Bảng 1A. Kết quả mô hình ID3 (Không Feature Engineering)

| Lần chạy | Random Seed | Precision (Macro) | Recall (Macro) | F1 (Macro) | Accuracy |
| :---: | :---: | :---: | :---: | :---: | :---: |
| Lần 1 | `10` | `0.6647` | `0.6729` | `0.6653` | `0.8851` |
| Lần 2 | `23` | `0.8575` | `0.8868` | `0.8643` | `0.9310` |
| Lần 3 | `37` | `0.7855` | `0.7602` | `0.7689` | `0.9272` |
| Lần 4 | `65` | `0.8184` | `0.8140` | `0.8095` | `0.9195` |
| Lần 5 | `71` | `0.6022` | `0.6163` | `0.6088` | `0.8736` |
| **Trung bình** | **—** | **`0.7457`** | **`0.7500`** | **`0.7434`** | **`0.9073`** |

#### Bảng 1B. Kết quả mô hình Naïve Bayes (Không Feature Engineering)

| Lần chạy | Random Seed | Tham số `m` tối ưu | Precision (Macro) | Recall (Macro) | F1 (Macro) | Accuracy |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Lần 1 | `10` | `5` | `0.6475` | `0.4894` | `0.5264` | `0.8276` |
| Lần 2 | `23` | `0.5` | `0.9080` | `0.5484` | `0.5885` | `0.8774` |
| Lần 3 | `37` | `2` | `0.6101` | `0.4740` | `0.5011` | `0.8276` |
| Lần 4 | `65` | `1` | `0.7536` | `0.6471` | `0.6884` | `0.8582` |
| Lần 5 | `71` | `1` | `0.6062` | `0.5569` | `0.5756` | `0.8467` |
| **Trung bình** | **—** | **—** | **`0.7051`** | **`0.5432`** | **`0.5760`** | **`0.8475`** |

---

### 4.2. Thí nghiệm 2: Bật Feature Engineering (`USE_FEATURE_ENGINEERING = True` – 8 thuộc tính)

#### Bảng 2A. Kết quả mô hình ID3 (Có Feature Engineering)

| Lần chạy | Random Seed | Precision (Macro) | Recall (Macro) | F1 (Macro) | Accuracy |
| :---: | :---: | :---: | :---: | :---: | :---: |
| Lần 1 | `104` | `0.9768` | `0.9136` | `0.9384` | `0.9732` |
| Lần 2 | `138` | `0.9310` | `0.8679` | `0.8885` | `0.9693` |
| Lần 3 | `142` | `0.9653` | `0.9193` | `0.9352` | `0.9808` |
| Lần 4 | `155` | `0.8678` | `0.8552` | `0.8590` | `0.9502` |
| Lần 5 | `199` | `0.8875` | `0.8581` | `0.8669` | `0.9502` |
| **Trung bình** | **—** | **`0.9257`** | **`0.8828`** | **`0.8976`** | **`0.9647`** |

#### Bảng 2B. Kết quả mô hình Naïve Bayes (Có Feature Engineering)

| Lần chạy | Random Seed | Tham số `m` tối ưu | Precision (Macro) | Recall (Macro) | F1 (Macro) | Accuracy |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Lần 1 | `104` | `0.5` | `0.8581` | `0.7720` | `0.7371` | `0.9157` |
| Lần 2 | `138` | `1` | `0.7441` | `0.6833` | `0.6920` | `0.8812` |
| Lần 3 | `142` | `1` | `0.8196` | `0.7590` | `0.6987` | `0.9042` |
| Lần 4 | `155` | `1` | `0.7100` | `0.6707` | `0.6487` | `0.8774` |
| Lần 5 | `199` | `1` | `0.7491` | `0.7191` | `0.6954` | `0.8851` |
| **Trung bình** | **—** | **—** | **`0.7762`** | **`0.7208`** | **`0.6944`** | **`0.8927`** |

---

### 4.3. Bảng tổng hợp so sánh trung bình (5 lần chạy)

| Mô hình | Chế độ Feature Engineering | Precision TB | Recall TB | F1 TB | Accuracy TB |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ID3** | Tắt (6 thuộc tính) | `0.7457` | `0.7500` | `0.7434` | `0.9073` |
| **ID3** | Bật (8 thuộc tính) | `0.9257` | `0.8828` | `0.8976` | `0.9647` |
| **Naïve Bayes** | Tắt (6 thuộc tính) | `0.7051` | `0.5432` | `0.5760` | `0.8475` |
| **Naïve Bayes** | Bật (8 thuộc tính) | `0.7762` | `0.7208` | `0.6944` | `0.8927` |

**Nhận xét nhanh từ kết quả thực nghiệm:**
- Khi **bật Feature Engineering** (thêm `price` và `comfort`), hiệu năng trung bình của **cả hai mô hình đều tăng rõ rệt và ổn định hơn qua các seed**:
  - **ID3:** F1 trung bình tăng từ `0.7434` lên `0.8976` (+`0.1542`), Accuracy tăng từ `0.9073` lên `0.9647` (+`0.0574`).
  - **Naïve Bayes:** F1 trung bình tăng từ `0.5760` lên `0.6944` (+`0.1184`), Recall tăng mạnh nhất từ `0.5432` lên `0.7208` (+`0.1776`), Accuracy tăng từ `0.8475` lên `0.8927` (+`0.0452`).
- Trên bộ dữ liệu Car Evaluation có các thuộc tính rời rạc và tương tác rõ giữa các nhóm đặc trưng, **ID3** đạt độ chính xác vượt trội so với **Naïve Bayes** ở cả hai chế độ.
