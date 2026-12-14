<div align="center">
  <img src="assets/logo.png" alt="Vietnam Map Coloring Logo" width="110" />
  <h1>MAP COLORING</h1>
  <h3>Constraint Satisfaction Problem (CSP), Backtracking &amp; Constraint Propagation</h3>

  <p>
    <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python" />
    <img src="https://img.shields.io/badge/Streamlit-Interactive%20App-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit" />
    <img src="https://img.shields.io/badge/Plotly-Choropleth%20%26%20Charts-3F4F75?logo=plotly&logoColor=white" alt="Plotly" />
    <img src="https://img.shields.io/badge/GeoPandas-Shapely-139C5A" alt="GeoPandas" />
    <img src="https://img.shields.io/badge/HCMUTE-Artificial%20Intelligence-0F172A" alt="HCMUTE AI" />
  </p>

</div>

---

## Mục lục

1. [Giới thiệu dự án](#1-giới-thiệu-dự-án)
2. [Tính năng nổi bật](#2-tính-năng-nổi-bật)
3. [Cấu trúc thư mục](#3-cấu-trúc-thư-mục)
4. [Mô hình hóa CSP & Thuật toán đã cài đặt](#4-mô-hình-hóa-csp--thuật-toán-đã-cài-đặt)
5. [Phân tích học thuật: 3 màu vs 4 màu (Bánh xe lẻ)](#5-phân-tích-học-thuật-3-màu-vs-4-màu-bánh-xe-lẻ)
6. [Kết quả Benchmark thực nghiệm](#6-kết-quả-benchmark-thực-nghiệm)
7. [Nguồn dữ liệu bản đồ & Kiểm định](#7-nguồn-dữ-liệu-bản-đồ--kiểm-định)
8. [Hướng dẫn cài đặt & Chạy ứng dụng](#8-hướng-dẫn-cài-đặt--chạy-ứng-dụng)

---

## 1. Giới thiệu dự án

Dự án cài đặt hoàn toàn từ đầu (**không dùng thư viện giải CSP có sẵn**) các thuật toán giải bài toán **Tô màu Bản đồ (Map Coloring)** dưới dạng **Constraint Satisfaction Problem (CSP)**, kết hợp giao diện web tương tác **Streamlit + Plotly**.

Bên cạnh bản đồ **nước Úc 7 bang/lãnh thổ** kinh điển trong giáo trình AIMA, chương trình sử dụng **bản đồ hành chính thực tế của Việt Nam gồm 34 đơn vị cấp tỉnh sau sắp xếp năm 2025** (theo Nghị quyết số 202/2025/QH15), cho phép sinh viên và giảng viên quan sát trực tiếp sự khác biệt giữa **Pure Backtracking**, các **Heuristic (MRV, Degree, LCV)** và **Lan truyền ràng buộc (FC, AC-3, MAC)**.

---

## 2. Tính năng nổi bật

- **4 phạm vi bản đồ trực quan:**
  - Việt Nam — Toàn quốc (**34 tỉnh/thành**, Post-2025)
  - Việt Nam — Miền Trung & Miền Nam (**16 tỉnh/thành**, tô được 3 màu)
  - Việt Nam — Nam Bộ (**8 tỉnh/thành**, demo từng bước 3 màu)
  - Nước Úc (**7 bang/lãnh thổ**: WA, NT, SA, Q, NSW, V, T — bản đồ giáo trình CSP)
- **Tùy chọn đầy đủ chiến lược giải (Phần 4 & Phần 5):**
  - Suy luận / Lan truyền ràng buộc: **Pure Backtracking**, **Forward Checking (FC)**, **MAC (AC-3)**.
  - Heuristic bật/tắt độc lập: **MRV**, **Degree Heuristic**, **LCV** (và thứ tự gây quay lui mẫu trên bản đồ Úc).
- **Trực quan hóa từng bước trên bản đồ (Step-by-step Visualizer):**
  - Điều khiển `Start`, `Step`, `Auto Run`, `Pause`, `Reset`, `Validate` và thanh trượt tua nhanh đến bước bất kỳ.
  - Đánh dấu màu viền trực tiếp trên bản đồ theo từng trạng thái: `Trying`, `Accepted`, `Propagate`, `Rejected / Wipeout`, `Backtrack`.
- **Tab So sánh hiệu năng (Benchmark):**
  - Chạy đồng thời **7 cấu hình thuật toán** trên cùng bản đồ và miền màu (tắt ghi trace để đo thời gian thực thi chính xác).
  - Xuất bảng chỉ số tổng hợp kèm **4 biểu đồ cột Plotly** so sánh: *Số lần quay lui (Backtracks)*, *Thời gian thực thi (ms)*, *Giá trị miền bị cắt tỉa (Pruned Values)* và *Số bước gán biến (Assignments)*.
- **Kiểm định lời giải tự động (`validator.py`):**
  - Xác nhận toàn bộ biến đã gán màu hợp lệ và mọi cặp địa phương chung biên giới đều thỏa mãn $\text{Color}(A) \neq \text{Color}(B)$.

---

## 3. Cấu trúc thư mục

```text
Vietnam_Map_Coloring/
├── app.py                          # Giao diện web trực quan (Streamlit + Plotly + Tab Benchmark)
├── csp.py                          # Phần 4: Mô hình CSP (X, D, C) + Heuristic MRV, Degree, LCV
├── propagation.py                  # Phần 5: Forward Checking, AC-3 (revise + deque), MAC & restore_domains
├── backtracking.py                 # Bộ giải Backtracking tích hợp suy luận, ghi trace, metrics & benchmark
├── map_data.py                     # Nạp GeoJSON và trích xuất quan hệ giáp ranh bằng GeoPandas/Shapely
├── validator.py                    # Kiểm tra tính toàn vẹn dữ liệu bản đồ và xác nhận lời giải VALID/INVALID
├── requirements.txt                # Danh sách thư viện Python cần thiết
├── .gitignore                      # Loại trừ cache Python, môi trường ảo, bí mật và cấu hình IDE
├── README.md                       # Tài liệu dự án
├── .streamlit/
│   └── config.toml                 # Cấu hình Streamlit
├── assets/
│   └── logo.png                    # Logo dự án
└── data/
    ├── vietnam_provinces.geojson   # Dữ liệu ranh giới 34 tỉnh/thành Việt Nam (Post-2025)
    └── australia_states.geojson    # Dữ liệu ranh giới 7 bang/lãnh thổ nước Úc
```

---

## 4. Mô hình hóa CSP & Thuật toán đã cài đặt

### Phần 4 — Định nghĩa CSP & Backtracking (`csp.py`, `backtracking.py`)

Bài toán tô màu bản đồ được biểu diễn bởi bộ ba chuẩn $(X, D, C)$:
- **Variables ($X$):** Tập hợp các tỉnh/thành phố (hoặc bang) cần tô màu.
- **Domains ($D$):** Tập màu hợp lệ cho mỗi biến — `3 màu {Red, Green, Blue}` hoặc `4 màu {Red, Green, Blue, Yellow}`.
- **Constraints ($C$):** Ràng buộc nhị phân $\text{Color}(X_i) \neq \text{Color}(X_j)$ với mọi cặp địa phương $(X_i, X_j)$ có chung đường biên giới thực tế (chiều dài giao tuyến $> 0\text{ m}$).

Các heuristic hỗ trợ tăng tốc Backtracking:
- **MRV (Minimum Remaining Values):** Chọn biến chưa gán còn ít màu hợp lệ nhất (*fail-first*).
- **Degree Heuristic:** Chọn biến có nhiều láng giềng chưa gán nhất (làm tiêu chí chính hoặc phá hòa cho MRV).
- **LCV (Least Constraining Value):** Thử trước màu làm mất ít lựa chọn nhất trong miền của các láng giềng chưa gán (*fail-last*).

### Phần 5 — Constraint Propagation (`propagation.py`)

- **Forward Checking (FC):** Sau mỗi phép gán $X_i = c$, loại bỏ $c$ khỏi miền $D(X_j)$ của các láng giềng chưa gán; phát hiện *Domain Wipeout* ($D(X_j) = \emptyset$) ngay lập tức để quay lui sớm.
- **AC-3 (Arc Consistency 3):** Cài đặt hàm `revise(Xi, Xj)` và vòng lặp hàng đợi `collections.deque` đảm bảo mọi giá trị $x \in D(X_i)$ đều có giá trị hỗ trợ $y \in D(X_j)$ thỏa mãn ràng buộc.
- **MAC (Maintaining Arc Consistency):** Chạy AC-3 sau mỗi phép gán biến trong quá trình Backtracking để lan truyền ràng buộc dây chuyền trên toàn đồ thị.
- **Tối ưu bộ nhớ & tốc độ:** Thay vì dùng `copy.deepcopy(domains)` ở mỗi mức đệ quy, mọi giá trị bị cắt tỉa đều được lưu vào danh sách `pruned` và hoàn tác cục bộ bằng `restore_domains()` trong $O(k)$ khi quay lui.

---

## 5. Phân tích học thuật: 3 màu vs 4 màu (Bánh xe lẻ)

Theo đồ thị giáp ranh thực tế của **34 tỉnh/thành Việt Nam (Post-2025)** gồm **34 đỉnh** và **58 cạnh biên giới chung**:

- Đồ thị chứa **2 cấu trúc bánh xe lẻ (Odd Wheel)**:
  - **Quanh Hà Nội ($W_5$):** Hà Nội (bậc 5) bị bao kín bởi chu trình lẻ 5 tỉnh:
    `Thái Nguyên — Bắc Ninh — Hưng Yên — Ninh Bình — Phú Thọ — (nối lại Thái Nguyên)`.
  - **Quanh Phú Thọ ($W_7$):** Phú Thọ (bậc 7) bị bao kín bởi chu trình lẻ 7 tỉnh:
    `Lào Cai — Tuyên Quang — Thái Nguyên — Hà Nội — Ninh Bình — Thanh Hóa — Sơn La — (nối lại Lào Cai)`.
- **Hệ quả toán học:** Khi tô tâm (Hà Nội) bằng 1 màu, 5 tỉnh xung quanh chỉ còn lại 2 màu — nhưng một chu trình có **số đỉnh lẻ** không thể tô xen kẽ bằng 2 màu. Vì vậy sắc số $\chi(G) = 4 > 3$:
  - **Toàn quốc 34 tỉnh — 3 màu:** Chắc chắn **VÔ NGHIỆM (`NO SOLUTION FOUND`)**.
  - **Toàn quốc 34 tỉnh — 4 màu:** Luôn **CÓ NGHIỆM (`SOLUTION FOUND`, `VALID`)** theo **Định lý 4 màu (Four Color Theorem)**.
  - **Nam Bộ (8 tỉnh) / Trung–Nam (16 tỉnh) / Úc (7 bang) — 3 màu:** Không chứa bánh xe lẻ nên vẫn tô hoàn chỉnh bằng **3 màu**.

---

## 6. Kết quả Benchmark thực nghiệm

Đo trực tiếp trên **bản đồ Việt Nam 34 tỉnh/thành** (`record_trace=False`, giới hạn an toàn `50,000` lần thử màu):

### Trường hợp 1: Việt Nam 34 tỉnh — 3 màu (Vô nghiệm)

| Thuật toán | Trạng thái | Thời gian (ms) | Bước gán | Quay lui | Giá trị cắt tỉa |
|---|---|---:|---:|---:|---:|
| Pure Backtracking (A-Z) | `MAX STEPS REACHED` | 90.25 | 16,673 | 16,653 | 0 |
| Backtracking + Degree | `MAX STEPS REACHED` | 273.14 | 16,672 | 16,652 | 0 |
| Backtracking + MRV + Degree + LCV | `NO SOLUTION FOUND` | 1.64 | 27 | 27 | 0 |
| Backtracking + FC (A-Z) | `MAX STEPS REACHED` | 300.32 | 50,000 | 49,984 | 77,081 |
| Backtracking + FC + MRV + Degree + LCV | `NO SOLUTION FOUND` | 1.00 | 27 | 27 | 105 |
| Backtracking + MAC (AC-3) (A-Z) | `NO SOLUTION FOUND` | 17.93 | 615 | 615 | 4,590 |
| **Backtracking + MAC (AC-3) + MRV + Degree + LCV** | **`NO SOLUTION FOUND`** | **0.89** | **9** | **9** | **117** |

### Trường hợp 2: Việt Nam 34 tỉnh — 4 màu (Có nghiệm — 100% `VALID`)

| Thuật toán | Trạng thái | Thời gian (ms) | Bước gán | Quay lui | Giá trị cắt tỉa |
|---|---|---:|---:|---:|---:|
| Pure Backtracking (A-Z) | `SOLUTION FOUND` | 1.47 | 239 | 205 | 0 |
| Backtracking + FC (A-Z) | `SOLUTION FOUND` | 0.59 | 128 | 94 | 97 |
| Backtracking + MAC (AC-3) (A-Z) | `SOLUTION FOUND` | 1.13 | 37 | 3 | 58 |
| **Backtracking + FC / MAC + MRV + Degree + LCV** | **`SOLUTION FOUND`** | **0.85 – 1.48** | **34** | **0** | **55** |

> **Nhận xét nổi bật:** Trên bài toán 4 màu (cùng thứ tự A-Z), số lần quay lui giảm mạnh theo thứ tự: **Pure (`205`) → FC (`94`) → MAC (`3`)**. Trên bài toán 3 màu vô nghiệm, **MAC (AC-3) + MRV + Degree + LCV** chỉ cần đúng **9 bước gán (< 1 ms)** để chứng minh vô nghiệm thay vì bùng nổ nhánh như Pure Backtracking.

---

## 7. Nguồn dữ liệu bản đồ & Kiểm định

- **Bản đồ Việt Nam (34 ĐVHC cấp tỉnh — Post-2025):**
  - *Cơ sở pháp lý:* Nghị quyết số 202/2025/QH15 (28 tỉnh, 6 thành phố trực thuộc TW).
  - *Nguồn:* [lamngockhuong/vietnam-3d-map](https://github.com/lamngockhuong/vietnam-3d-map) (commit `6f8e34c`, giấy phép MIT, tổng hợp từ `sapnhap.bando.com.vn` & `gis.vn`).
  - *Xử lý hình học:* Rút gọn đa giác bảo toàn topo (`tolerance=0.005°`), tính chiều dài biên giới chung trên hệ tọa độ mét `EPSG:32648`, loại trừ tiếp xúc tại 1 điểm (bảo toàn đủ 58 cạnh giáp ranh).
- **Bản đồ nước Úc (7 bang/lãnh thổ):**
  - *Nguồn:* Natural Earth 1:50m Cultural Vectors (`ne_50m_admin_1_states_provinces`, Public Domain), gộp ACT & Jervis Bay vào NSW theo chuẩn giáo trình AI (AIMA), chiếu trên `EPSG:3577`.

---

## 8. Hướng dẫn cài đặt & Chạy ứng dụng

### Trên Windows (PowerShell / VS Code)

```powershell
# 1. Di chuyển vào thư mục dự án
cd Vietnam_Map_Coloring

# 2. Tạo môi trường ảo Python
python -m venv .venv-win

# 3. Kích hoạt môi trường ảo
.\.venv-win\Scripts\Activate.ps1

# 4. Cài đặt các thư viện cần thiết
pip install -r requirements.txt

# 5. Khởi chạy ứng dụng Streamlit
streamlit run app.py
```

### Trên macOS / Linux

```bash
cd Vietnam_Map_Coloring
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Sau khi chạy, trình duyệt sẽ tự động mở giao diện tại `http://localhost:8501`.

---
