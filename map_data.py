"""
map_data.py
-----------
Xử lý dữ liệu bản đồ hành chính Việt Nam (34 đơn vị cấp tỉnh sau sắp xếp năm 2025)
và bản đồ nước Úc (7 bang/lãnh thổ giáo trình CSP), kiểm tra tính toàn vẹn GeoJSON
và trích xuất quan hệ giáp ranh thực tế dựa trên đường biên giới chung.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import geopandas as gpd

DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_PATH = DATA_DIR / "vietnam_provinces.geojson"
AUSTRALIA_DATA_PATH = DATA_DIR / "australia_states.geojson"

AUSTRALIA_SCOPE = "Úc (7 bang - Bản đồ giáo trình CSP)"

# Các phạm vi bản đồ hỗ trợ cho mục đích giảng dạy & demo trên lớp
REGION_SCOPES: Dict[str, Optional[List[str]]] = {
    "Toàn quốc (34 tỉnh/thành - Post-2025)": None,
    "Miền Trung & Miền Nam (16 tỉnh/thành - Tô được 3 màu)": [
        "Quảng Trị", "Huế", "Đà Nẵng", "Quảng Ngãi", "Gia Lai", "Đắk Lắk",
        "Khánh Hòa", "Lâm Đồng", "Đồng Nai", "Tây Ninh", "TP. Hồ Chí Minh",
        "Đồng Tháp", "Vĩnh Long", "An Giang", "Cần Thơ", "Cà Mau",
    ],
    "Nam Bộ (8 tỉnh/thành - Demo từng bước 3 màu)": [
        "Đồng Nai", "Tây Ninh", "TP. Hồ Chí Minh", "Đồng Tháp",
        "Vĩnh Long", "An Giang", "Cần Thơ", "Cà Mau",
    ],
    AUSTRALIA_SCOPE: None,
}

DATA_PROVENANCE = {
    "source_name": "lamngockhuong/vietnam-3d-map (nguồn gốc: sapnhap.bando.com.vn & gis.vn)",
    "legal_basis": "Nghị quyết số 202/2025/QH15 (34 ĐVHC cấp tỉnh: 28 tỉnh, 6 thành phố trực thuộc TW)",
    "version": "Commit 6f8e34c (2025-12-06), rút gọn giữ topo tolerance=0.005°",
    "license": "MIT",
}

AUSTRALIA_PROVENANCE = {
    "source_name": "nvkelso/natural-earth-vector (ne_50m_admin_1_states_provinces)",
    "legal_basis": "Bản đồ giáo trình AI kinh điển (7 vùng: WA, NT, SA, Q, NSW, V, T; ACT & Jervis Bay gộp vào NSW)",
    "version": "Natural Earth 1:50m Cultural Vectors",
    "license": "Public Domain",
}


def get_provenance(scope_name: str) -> Dict[str, str]:
    """Trả về thông tin nguồn dữ liệu tương ứng với phạm vi bản đồ đang chọn."""
    if scope_name == AUSTRALIA_SCOPE:
        return AUSTRALIA_PROVENANCE
    return DATA_PROVENANCE


@dataclass
class MapDataset:
    """Cấu trúc dữ liệu bản đồ và đồ thị giáp ranh đã kiểm định."""

    gdf: gpd.GeoDataFrame
    geojson: dict
    provinces: List[str]
    adjacency: Dict[str, List[str]]
    shared_borders: List[Tuple[str, str, float]]
    province_info: Dict[str, dict]
    point_only_touches: List[Tuple[str, str]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    is_valid_data: bool = True
    country_label: str = "Việt Nam"


def load_vietnam_map(
    geojson_path: Optional[Path] = None,
    scope_name: str = "Toàn quốc (34 tỉnh/thành - Post-2025)",
) -> MapDataset:
    """
    Đọc file GeoJSON bản đồ (Việt Nam 34 ĐVHC hoặc Úc 7 bang), kiểm tra tính hợp lệ
    dữ liệu hành chính và xác định chính xác các cặp địa phương có chung đường biên giới.

    Quy tắc xác định giáp ranh:
    - Chuyển hệ tọa độ sang hệ mét (EPSG:32648 cho Việt Nam, EPSG:3577 cho Úc).
    - Hai địa phương A, B được xem là giáp ranh KHI VÀ CHỈ KHI phần giao nhau
      có chiều dài đường biên giới chung > 0 mét (loại trừ tiếp xúc tại 1 điểm).
    """
    is_australia = scope_name == AUSTRALIA_SCOPE
    target_path = geojson_path or (AUSTRALIA_DATA_PATH if is_australia else DATA_PATH)

    if not target_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy dữ liệu bản đồ tại: {target_path}. "
            "Vui lòng kiểm tra lại thư mục data/."
        )

    gdf = gpd.read_file(target_path)
    warnings: List[str] = []

    required_cols = {"ma_tinh", "ten_tinh", "geometry"}
    missing_cols = required_cols - set(gdf.columns)
    if missing_cols:
        raise ValueError(f"File GeoJSON thiếu các cột bắt buộc: {sorted(missing_cols)}")

    expected_count = 7 if is_australia else 34
    full_count = len(gdf)
    unique_names = gdf["ten_tinh"].nunique()
    unique_codes = gdf["ma_tinh"].nunique()

    is_valid_data = True
    if full_count != expected_count:
        warnings.append(
            f"Cảnh báo: Dữ liệu gốc có {full_count} đơn vị (kỳ vọng đúng {expected_count} đơn vị)."
        )
        is_valid_data = False
    if unique_names != full_count or unique_codes != full_count:
        warnings.append(
            f"Cảnh báo: Phát hiện trùng lặp tên ({unique_names}/{full_count}) "
            f"hoặc mã định danh ({unique_codes}/{full_count})."
        )
        is_valid_data = False

    invalid_geom_count = int((~gdf.geometry.is_valid).sum())
    if invalid_geom_count > 0:
        warnings.append(f"Đã tự động chuẩn hóa {invalid_geom_count} đa giác có hình học chưa hợp lệ.")
        gdf["geometry"] = gdf.geometry.buffer(0)

    selected_names = REGION_SCOPES.get(scope_name)
    if selected_names is not None:
        gdf = gdf[gdf["ten_tinh"].isin(selected_names)].copy()
        if len(gdf) != len(selected_names):
            warnings.append("Một số địa phương trong phạm vi vùng chọn không khớp với dữ liệu GeoJSON.")
            is_valid_data = False

    gdf = gdf.sort_values("ten_tinh").reset_index(drop=True)
    provinces = gdf["ten_tinh"].tolist()

    metric_epsg = 3577 if is_australia else 32648
    gdf_proj = gdf.to_crs(epsg=metric_epsg)
    centroids_lonlat = gdf.geometry.representative_point()

    province_info: Dict[str, dict] = {}
    for idx, row in gdf.iterrows():
        name = row["ten_tinh"]
        pt = centroids_lonlat.iloc[idx]
        province_info[name] = {
            "ma_tinh": str(row.get("ma_tinh", "")),
            "ten_tinh": name,
            "loai": str(row.get("loai", "")),
            "sap_nhap": str(row.get("sap_nhap", "")),
            "dtich_km2": float(row.get("dtich_km2", 0.0) or 0.0),
            "dan_so": int(row.get("dan_so", 0) or 0),
            "lon": float(pt.x),
            "lat": float(pt.y),
        }

    adj_sets: Dict[str, set] = {name: set() for name in provinces}
    shared_borders: List[Tuple[str, str, float]] = []
    point_only_touches: List[Tuple[str, str]] = []

    n = len(gdf_proj)
    for i in range(n):
        g1 = gdf_proj.geometry.iloc[i]
        n1 = gdf_proj["ten_tinh"].iloc[i]
        b1 = g1.bounds
        for j in range(i + 1, n):
            g2 = gdf_proj.geometry.iloc[j]
            b2 = g2.bounds
            if b1[2] < b2[0] or b2[2] < b1[0] or b1[3] < b2[1] or b2[3] < b1[1]:
                continue
            n2 = gdf_proj["ten_tinh"].iloc[j]
            if g1.intersects(g2):
                inter = g1.intersection(g2)
                border_len_m = float(inter.length)
                if border_len_m > 0.0:
                    adj_sets[n1].add(n2)
                    adj_sets[n2].add(n1)
                    shared_borders.append((n1, n2, round(border_len_m / 1000.0, 2)))
                else:
                    point_only_touches.append((n1, n2))

    adjacency = {name: sorted(adj_sets[name]) for name in provinces}

    # Với Việt Nam, mọi tỉnh đất liền phải có láng giềng; với Úc, đảo Tasmania (T) có 0 láng giềng là hợp lệ
    if not is_australia:
        isolated = [p for p, nbs in adjacency.items() if len(nbs) == 0]
        if isolated:
            warnings.append(f"Cảnh báo: Phát hiện địa phương không có biên giới chung nào: {isolated}")
            is_valid_data = False

    geojson_dict = json.loads(gdf.to_json())

    return MapDataset(
        gdf=gdf,
        geojson=geojson_dict,
        provinces=provinces,
        adjacency=adjacency,
        shared_borders=sorted(shared_borders),
        province_info=province_info,
        point_only_touches=point_only_touches,
        warnings=warnings,
        is_valid_data=is_valid_data,
        country_label="Úc" if is_australia else "Việt Nam",
    )
