"""
app.py
------
Giao diện minh họa trực quan bài toán:
VIETNAM MAP COLORING – CONSTRAINT SATISFACTION PROBLEM & BACKTRACKING
Sử dụng Streamlit, GeoPandas, Shapely, Plotly và Pandas.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backtracking import SolveResult, TraceStep, solve_csp
from csp import (
    COLOR_LABELS_VI,
    COLOR_PALETTE_HEX,
    DEFAULT_COLORS,
    EXTENDED_COLORS,
    MapColoringCSP,
)
from map_data import (
    AUSTRALIA_SCOPE,
    REGION_SCOPES,
    MapDataset,
    get_provenance,
    load_vietnam_map,
)
from validator import ValidationResult, validate_solution

BASE_DIR = Path(__file__).resolve().parent
LOGO_PATH = BASE_DIR / "assets" / "logo.png"

COLOR_TO_CODE = {
    "Unassigned": 0,
    "Red": 1,
    "Green": 2,
    "Blue": 3,
    "Yellow": 4,
}

DISCRETE_COLORSCALE = [
    [0.00, COLOR_PALETTE_HEX["Unassigned"]],
    [0.20, COLOR_PALETTE_HEX["Unassigned"]],
    [0.20, COLOR_PALETTE_HEX["Red"]],
    [0.40, COLOR_PALETTE_HEX["Red"]],
    [0.40, COLOR_PALETTE_HEX["Green"]],
    [0.60, COLOR_PALETTE_HEX["Green"]],
    [0.60, COLOR_PALETTE_HEX["Blue"]],
    [0.80, COLOR_PALETTE_HEX["Blue"]],
    [0.80, COLOR_PALETTE_HEX["Yellow"]],
    [1.00, COLOR_PALETTE_HEX["Yellow"]],
]

RESULT_BADGE = {
    "Trying": "🟡 Trying (Đang thử)",
    "Accepted": "🟢 Accepted (Chấp nhận)",
    "Rejected": "🔴 Rejected (Từ chối)",
    "Backtrack": "🟣 Backtrack (Quay lui)",
    "Solved": "✅ Solved (Tìm được lời giải)",
    "No Solution": "⛔ No Solution (Vô nghiệm)",
    "Stopped": "⚠️ Stopped (Đạt giới hạn)",
}


st.set_page_config(
    page_title="Vietnam Map Coloring – CSP & Backtracking",
    page_icon="🗺️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# CSS tối ưu khả năng đọc trên máy chiếu khi thuyết trình
st.markdown(
    """
    <style>
        .main-title {
            font-size: 2.0rem;
            font-weight: 800;
            letter-spacing: 0.5px;
            margin-bottom: 0.1rem;
            color: #0F172A;
        }
        .sub-title {
            font-size: 1.05rem;
            font-weight: 500;
            color: #475569;
            margin-bottom: 0.6rem;
        }
        .legend-pill {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 4px 12px;
            border-radius: 999px;
            border: 1px solid #CBD5E1;
            background: #F8FAFC;
            font-size: 0.88rem;
            font-weight: 600;
            margin-right: 8px;
            margin-bottom: 6px;
            color: #0F172A;
        }
        .legend-dot {
            width: 13px;
            height: 13px;
            border-radius: 50%;
            display: inline-block;
            border: 1px solid rgba(0,0,0,0.2);
        }
        .csp-card {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 12px 14px;
            margin-bottom: 10px;
        }
        .step-box {
            background: #EFF6FF;
            border-left: 5px solid #2563EB;
            border-radius: 8px;
            padding: 12px 14px;
            margin-top: 8px;
            margin-bottom: 10px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Đang nạp dữ liệu GeoJSON và tính toán biên giới giáp ranh...")
def cached_load_map(scope_name: str) -> MapDataset:
    return load_vietnam_map(scope_name=scope_name)


def build_csp_from_config(dataset: MapDataset, color_mode: str) -> MapColoringCSP:
    colors = DEFAULT_COLORS if color_mode.startswith("3 màu") else EXTENDED_COLORS
    return MapColoringCSP.from_adjacency(
        provinces=dataset.provinces,
        adjacency=dataset.adjacency,
        colors=colors,
    )


def ensure_solve_trace(csp: MapColoringCSP, algo_key: str) -> SolveResult:
    """Tính trước chuỗi bước thực thi thật từ thuật toán Backtracking để hỗ trợ Step/Auto Run."""
    cache_key = (
        tuple(csp.variables),
        tuple(next(iter(csp.domains.values()))) if csp.domains else (),
        algo_key,
    )
    if (
        st.session_state.get("trace_cache_key") != cache_key
        or st.session_state.get("solve_result") is None
    ):
        result = solve_csp(csp, mode=algo_key)
        st.session_state["trace_cache_key"] = cache_key
        st.session_state["solve_result"] = result
        st.session_state["current_step_idx"] = 0
        st.session_state["auto_running"] = False
        st.session_state["manual_validation"] = None
    return st.session_state["solve_result"]


def render_map_figure(
    dataset: MapDataset,
    assignment: Dict[str, str],
    active_variable: Optional[str] = None,
    active_result: Optional[str] = None,
) -> go.Figure:
    """Vẽ bản đồ Việt Nam bằng Plotly Choropleth với màu sắc rời rạc và viền biên giới rõ nét."""
    provinces = dataset.provinces
    z_values: List[int] = []
    hover_texts: List[str] = []

    for prov in provinces:
        color_name = assignment.get(prov, "Unassigned")
        z_values.append(COLOR_TO_CODE.get(color_name, 0))
        info = dataset.province_info[prov]
        nbs = dataset.adjacency.get(prov, [])
        nb_str = ", ".join(nbs) if nbs else "Không có"
        color_vi = COLOR_LABELS_VI.get(color_name, color_name)
        hover_texts.append(
            f"<b>{prov}</b> (Mã: {info['ma_tinh']})<br>"
            f"Loại: {info['loai']}<br>"
            f"Sáp nhập từ: {info['sap_nhap']}<br>"
            f"<b>Màu hiện tại:</b> {color_vi}<br>"
            f"<b>Số tỉnh giáp ranh ({len(nbs)}):</b> {nb_str}"
        )

    fig = go.Figure()

    # Lớp chính: toàn bộ các tỉnh/thành trong phạm vi đã chọn
    fig.add_trace(
        go.Choropleth(
            geojson=dataset.geojson,
            locations=provinces,
            featureidkey="properties.ten_tinh",
            z=z_values,
            zmin=0,
            zmax=4,
            colorscale=DISCRETE_COLORSCALE,
            showscale=False,
            marker_line_color="#1E293B",
            marker_line_width=1.2,
            text=hover_texts,
            hovertemplate="%{text}<extra></extra>",
        )
    )

    # Lớp nổi bật: đánh dấu tỉnh đang được thuật toán xét ở bước hiện tại
    if active_variable and active_variable in dataset.province_info:
        outline_color = "#F59E0B"  # Vàng cam khi Trying
        if active_result == "Rejected":
            outline_color = "#991B1B"  # Đỏ đậm khi Rejected
        elif active_result == "Backtrack":
            outline_color = "#7E22CE"  # Tím đậm khi Backtrack
        elif active_result == "Accepted":
            outline_color = "#065F46"  # Xanh đậm khi Accepted

        idx_active = provinces.index(active_variable)
        fig.add_trace(
            go.Choropleth(
                geojson=dataset.geojson,
                locations=[active_variable],
                featureidkey="properties.ten_tinh",
                z=[z_values[idx_active]],
                zmin=0,
                zmax=4,
                colorscale=DISCRETE_COLORSCALE,
                showscale=False,
                marker_line_color=outline_color,
                marker_line_width=3.8,
                hoverinfo="skip",
            )
        )

    fig.update_geos(
        fitbounds="locations",
        visible=False,
        bgcolor="rgba(248, 250, 252, 1)",
    )
    fig.update_layout(
        margin=dict(l=0, r=0, t=6, b=0),
        height=620,
        paper_bgcolor="rgba(0,0,0,0)",
        dragmode="pan",
    )
    return fig


def render_legend_html(colors: List[str]) -> str:
    items = ["Unassigned"] + colors
    pills = []
    for name in items:
        hex_col = COLOR_PALETTE_HEX[name]
        label = COLOR_LABELS_VI[name]
        pills.append(
            f'<span class="legend-pill">'
            f'<span class="legend-dot" style="background:{hex_col};"></span>{label}'
            f"</span>"
        )
    return "".join(pills)


# =========================
# SIDEBAR CẤU HÌNH DEMO
# =========================
with st.sidebar:
    st.header("⚙️ Cấu hình bài toán CSP")

    scope_options = list(REGION_SCOPES.keys())
    selected_scope = st.selectbox(
        "Phạm vi bản đồ",
        options=scope_options,
        index=0,
        help="Mặc định dùng toàn bộ 34 ĐVHC cấp tỉnh Việt Nam (2025). Có thể chọn khu vực con hoặc Úc (7 bang).",
    )

    color_mode = st.radio(
        "Miền giá trị màu (Domain D)",
        options=[
            "3 màu: Red, Green, Blue (Theo đề bài)",
            "4 màu: Red, Green, Blue, Yellow (Định lý 4 màu)",
        ],
        index=0,
    )

    algo_options = {
        "Backtracking cơ bản (Theo bậc giảm dần - Degree)": "basic_degree",
        "Backtracking cơ bản (Theo thứ tự A-Z)": "basic_alpha",
        "Backtracking cơ bản (Thứ tự gây quay lui - minh họa Backtrack)": "demo_backtrack",
        "Backtracking nâng cao (MRV + Forward Checking)": "mrv_fc",
    }
    selected_algo_label = st.selectbox(
        "Chiến lược giải Backtracking",
        options=list(algo_options.keys()),
        index=0,
    )
    selected_algo_key = algo_options[selected_algo_label]

    st.divider()
    st.subheader("⏱️ Điều khiển Auto Run")
    auto_delay = st.slider(
        "Độ trễ mỗi nhịp (giây)",
        min_value=0.05,
        max_value=1.50,
        value=0.25,
        step=0.05,
    )
    step_batch = st.select_slider(
        "Số bước tiến mỗi nhịp Auto Run",
        options=[1, 2, 5, 10, 25, 50],
        value=1,
        help="Tăng số bước/nhịp khi trình diễn các kịch bản dài trên toàn quốc.",
    )

    st.divider()
    prov_info = get_provenance(selected_scope)
    with st.expander("📚 Nguồn dữ liệu bản đồ", expanded=False):
        st.caption(f"**Cơ sở:** {prov_info['legal_basis']}")
        st.caption(f"**Nguồn:** {prov_info['source_name']}")
        st.caption(f"**Phiên bản:** {prov_info['version']}")
        st.caption(f"**Giấy phép:** {prov_info['license']}")


# =========================
# NẠP DỮ LIỆU & KHỞI TẠO CSP
# =========================
dataset = cached_load_map(selected_scope)
csp = build_csp_from_config(dataset, color_mode)
solve_result = ensure_solve_trace(csp, selected_algo_key)

total_steps = len(solve_result.steps)
if "current_step_idx" not in st.session_state:
    st.session_state["current_step_idx"] = 0

current_idx = min(st.session_state["current_step_idx"], total_steps)
st.session_state["current_step_idx"] = current_idx


# =========================
# A. TIÊU ĐỀ
# =========================
is_au = selected_scope == AUSTRALIA_SCOPE
col_logo, col_title = st.columns([1, 9], vertical_alignment="center")
with col_logo:
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width=78)
with col_title:
    if is_au:
        st.markdown('<div class="main-title">AUSTRALIA MAP COLORING</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="sub-title">Constraint Satisfaction Problem &amp; Backtracking — '
            "Bản đồ nước Úc 7 bang/lãnh thổ (WA, NT, SA, Q, NSW, V, T)</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown('<div class="main-title">VIETNAM MAP COLORING</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="sub-title">Constraint Satisfaction Problem &amp; Backtracking — '
            "Bản đồ hành chính Việt Nam 34 tỉnh/thành phố (sau sắp xếp 2025)</div>",
            unsafe_allow_html=True,
        )

if dataset.warnings:
    for w in dataset.warnings:
        st.warning(w)


# =========================
# E. CÁC NÚT ĐIỀU KHIỂN
# =========================
btn_cols = st.columns(6)
with btn_cols[0]:
    if st.button("▶ Start", width="stretch", type="primary", help="Giải hoàn chỉnh và hiển thị kết quả cuối"):
        st.session_state["auto_running"] = False
        st.session_state["current_step_idx"] = total_steps
        st.session_state["manual_validation"] = validate_solution(
            csp,
            solve_result.steps[-1].assignment_snapshot if solve_result.steps else {},
            map_warnings=dataset.warnings,
        )
        st.rerun()

with btn_cols[1]:
    if st.button("⏭ Step", width="stretch", disabled=(current_idx >= total_steps), help="Chạy đúng 1 bước thuật toán"):
        st.session_state["auto_running"] = False
        st.session_state["current_step_idx"] = min(total_steps, current_idx + 1)
        st.session_state["manual_validation"] = None
        st.rerun()

with btn_cols[2]:
    if st.button("⏩ Auto Run", width="stretch", disabled=(current_idx >= total_steps or st.session_state.get("auto_running", False))):
        st.session_state["auto_running"] = True
        st.session_state["manual_validation"] = None
        st.rerun()

with btn_cols[3]:
    if st.button("⏸ Pause", width="stretch", disabled=not st.session_state.get("auto_running", False)):
        st.session_state["auto_running"] = False
        st.rerun()

with btn_cols[4]:
    if st.button("🔄 Reset", width="stretch"):
        st.session_state["auto_running"] = False
        st.session_state["current_step_idx"] = 0
        st.session_state["manual_validation"] = None
        st.rerun()

with btn_cols[5]:
    if st.button("✅ Validate", width="stretch", help="Kiểm tra toàn bộ ràng buộc tại trạng thái hiện tại"):
        st.session_state["auto_running"] = False
        current_assign = (
            solve_result.steps[current_idx - 1].assignment_snapshot
            if current_idx > 0
            else {}
        )
        st.session_state["manual_validation"] = validate_solution(
            csp, current_assign, map_warnings=dataset.warnings
        )


# Trạng thái hiện tại theo con trỏ bước
current_step_obj: Optional[TraceStep] = (
    solve_result.steps[current_idx - 1] if current_idx > 0 else None
)
current_assignment: Dict[str, str] = (
    current_step_obj.assignment_snapshot if current_step_obj else {}
)

if current_idx == 0:
    search_status = "IDLE (Chưa bắt đầu)"
elif st.session_state.get("auto_running", False) and current_idx < total_steps:
    search_status = "AUTO RUNNING (Đang chạy)"
elif current_idx < total_steps:
    search_status = "STEPPING / PAUSED (Đang duyệt)"
else:
    search_status = solve_result.status


# =========================
# B. BẢN ĐỒ & C. BẢNG THÔNG TIN CSP
# =========================
col_map, col_info = st.columns([1.55, 1.0], gap="medium")

with col_map:
    st.subheader(f"🗺️ Bản đồ {dataset.country_label} (Tô màu CSP)")
    active_colors = DEFAULT_COLORS if color_mode.startswith("3 màu") else EXTENDED_COLORS
    st.markdown(render_legend_html(active_colors), unsafe_allow_html=True)

    fig = render_map_figure(
        dataset=dataset,
        assignment=current_assignment,
        active_variable=current_step_obj.active_variable if current_step_obj else None,
        active_result=current_step_obj.result if current_step_obj else None,
    )
    st.plotly_chart(
        fig,
        width="stretch",
        config={"scrollZoom": True, "displayModeBar": True},
    )

with col_info:
    st.subheader("📊 Bảng thông tin CSP")
    summary = csp.get_summary(current_assignment)

    m1, m2 = st.columns(2)
    unit_label = "bang/vùng" if is_au else "tỉnh/thành"
    m1.metric("Số lượng biến |X|", f"{summary['num_variables']} {unit_label}")
    m2.metric("Số màu miền |D|", f"{summary['domain_size']} màu")

    m3, m4 = st.columns(2)
    m3.metric("Ràng buộc giáp ranh |C|", f"{summary['num_constraints']} cặp")
    m4.metric("Đã tô màu", f"{summary['assigned_count']} / {summary['num_variables']}")

    st.info(f"**Trạng thái tìm kiếm:** `{search_status}`\n\n**Thuật toán:** {solve_result.algorithm_name}")

    # Hiển thị chi tiết bước đang thực hiện
    st.markdown("### 🔎 Bước hiện tại")
    if current_step_obj is None:
        st.markdown(
            '<div class="step-box">'
            "<b>Bước 0 / "
            f"{total_steps}</b><br>"
            "Nhấn <b>Step</b> để chạy từng bước, <b>Auto Run</b> để xem tự động, hoặc <b>Start</b> để xem kết quả ngay."
            "</div>",
            unsafe_allow_html=True,
        )
    else:
        badge = RESULT_BADGE.get(current_step_obj.result, current_step_obj.result)
        st.markdown(
            f'<div class="step-box">'
            f"<b>Bước {current_step_obj.step} / {total_steps}</b> &nbsp;|&nbsp; {badge}<br>"
            f"<b>Địa phương:</b> {current_step_obj.variable} &nbsp;|&nbsp; "
            f"<b>Màu:</b> {current_step_obj.color}<br>"
            f"<b>Giải thích:</b> {current_step_obj.explanation}"
            f"</div>",
            unsafe_allow_html=True,
        )

    # Bộ đếm tiến trình tại bước hiện tại (tính hoàn toàn từ quá trình chạy)
    tries_now = current_step_obj.tries_so_far if current_step_obj else 0
    conflicts_now = current_step_obj.conflicts_so_far if current_step_obj else 0
    backtracks_now = current_step_obj.backtracks_so_far if current_step_obj else 0

    s1, s2, s3 = st.columns(3)
    s1.metric("Lần thử màu", tries_now)
    s2.metric("Vi phạm ràng buộc", conflicts_now)
    s3.metric("Số lần Backtrack", backtracks_now)

    # Thanh tua bước nhanh để giảng giải lại lúc vấn đáp
    if total_steps > 0 and not st.session_state.get("auto_running", False):
        jumped = st.slider(
            "Tua đến bước bất kỳ (hỗ trợ thuyết trình)",
            min_value=0,
            max_value=total_steps,
            value=current_idx,
        )
        if jumped != current_idx:
            st.session_state["current_step_idx"] = jumped
            st.session_state["manual_validation"] = None
            st.rerun()


# =========================
# HIỂN THỊ KẾT QUẢ VALIDATE THỦ CÔNG (NẾU BẤM NÚT VALIDATE)
# =========================
manual_val: Optional[ValidationResult] = st.session_state.get("manual_validation")
if manual_val is not None:
    if manual_val.is_valid:
        st.success(f"✅ **Kết quả kiểm tra (Validate):** {manual_val.summary_message}")
    else:
        st.error(f"❌ **Kết quả kiểm tra (Validate):** {manual_val.summary_message}")


# =========================
# D. BẢNG THEO DÕI BACKTRACKING & F. KẾT QUẢ
# =========================
tab_log, tab_result, tab_csp = st.tabs(
    [
        "📜 Nhật ký từng bước Backtracking",
        "🏁 Kết quả & Kiểm tra tính chính xác",
        "📐 Mô hình hóa CSP & Dữ liệu 34 tỉnh/thành",
    ]
)

with tab_log:
    st.subheader("📜 Bảng theo dõi Backtracking (Step-by-step Trace)")
    f1, f2 = st.columns([2, 1])
    with f1:
        filter_results = st.multiselect(
            "Lọc theo trạng thái bước",
            options=["Trying", "Accepted", "Rejected", "Backtrack", "Solved", "No Solution", "Stopped"],
            default=["Trying", "Accepted", "Rejected", "Backtrack", "Solved", "No Solution", "Stopped"],
        )
    with f2:
        newest_first = st.checkbox("Hiển thị bước mới nhất lên đầu", value=True)

    visible_steps = solve_result.steps[:current_idx]
    rows = [
        {
            "Step": s.step,
            "Variable": s.variable,
            "Color": s.color,
            "Result": RESULT_BADGE.get(s.result, s.result),
            "RawResult": s.result,
            "Explanation": s.explanation,
        }
        for s in visible_steps
        if s.result in filter_results
    ]

    if not rows:
        st.caption("Chưa có bước nào được thực thi. Nhấn Step, Auto Run hoặc Start để bắt đầu.")
    else:
        df_log = pd.DataFrame(rows)
        if newest_first:
            df_log = df_log.iloc[::-1].reset_index(drop=True)
        st.dataframe(
            df_log[["Step", "Variable", "Color", "Result", "Explanation"]],
            width="stretch",
            height=340,
            hide_index=True,
        )

with tab_result:
    st.subheader("🏁 Kết quả thuật toán & Kiểm định lời giải")

    if current_idx < total_steps:
        st.info(
            f"Thuật toán đang ở bước **{current_idx}/{total_steps}**. "
            "Nhấn **Start** hoặc chạy hết các bước để xem tổng kết cuối cùng."
        )
    else:
        if solve_result.status == "SOLUTION FOUND":
            st.success(f"🎉 **Trạng thái:** `{solve_result.status}`")
        elif solve_result.status == "NO SOLUTION FOUND":
            st.error(f"⛔ **Trạng thái:** `{solve_result.status}`")
            st.info(
                "**Giải thích học thuật (Lý thuyết đồ thị):** Bản đồ 34 tỉnh/thành Việt Nam sau sáp nhập 2025 "
                "chứa các cấu trúc **bánh xe lẻ (Odd Wheel)**:\n"
                "- Quanh **Hà Nội** (bậc 5): chu trình lẻ 5 tỉnh *Thái Nguyên – Bắc Ninh – Hưng Yên – Ninh Bình – Phú Thọ* ($W_5$).\n"
                "- Quanh **Phú Thọ** (bậc 7): chu trình lẻ 7 tỉnh *Lào Cai – Tuyên Quang – Thái Nguyên – Hà Nội – Ninh Bình – Thanh Hóa – Sơn La* ($W_7$).\n\n"
                "Theo toán học, mọi đồ thị chứa bánh xe lẻ đều có **sắc số $\\chi(G) \\ge 4$**, nên **không thể tô bằng 3 màu**. "
                "Đây chính là minh họa thực tế tuyệt vời cho việc Backtracking chứng minh bài toán vô nghiệm! "
                "👉 Hãy thử chuyển sang **4 màu** hoặc chọn **Nam Bộ (8 tỉnh)** / **Miền Trung & Miền Nam (16 tỉnh)** ở thanh bên trái để xem `SOLUTION FOUND`."
            )
        else:
            st.warning(f"⚠️ **Trạng thái:** `{solve_result.status}`")

        r1, r2, r3, r4, r5 = st.columns(5)
        r1.metric("Tổng số lần thử màu", solve_result.total_tries)
        r2.metric("Tổng vi phạm ràng buộc", solve_result.total_conflicts)
        r3.metric("Tổng số lần Backtrack", solve_result.total_backtracks)
        r4.metric("Thời gian thuật toán", f"{solve_result.elapsed_ms:.2f} ms")
        val_res = validate_solution(csp, solve_result.solution, map_warnings=dataset.warnings)
        r5.metric("Kiểm tra hợp lệ", val_res.status_label)

        if val_res.is_valid:
            st.success(f"✅ {val_res.summary_message}")
        else:
            st.warning(f"⚠️ {val_res.summary_message}")

        # Bảng địa phương và màu tương ứng
        if solve_result.solution:
            st.markdown("#### Bảng màu của từng tỉnh/thành phố")
            assign_rows = []
            for p in dataset.provinces:
                info = dataset.province_info[p]
                col = solve_result.solution.get(p, "Unassigned")
                assign_rows.append(
                    {
                        "Mã": info["ma_tinh"],
                        "Tỉnh / Thành phố": p,
                        "Loại": info["loai"],
                        "Hợp nhất từ": info["sap_nhap"],
                        "Số tỉnh giáp ranh": len(dataset.adjacency[p]),
                        "Màu được tô": COLOR_LABELS_VI.get(col, col),
                    }
                )
            st.dataframe(pd.DataFrame(assign_rows), width="stretch", hide_index=True)

            # Bảng kiểm tra chi tiết tất cả các cặp giáp ranh
            st.markdown("#### Kiểm tra từng cặp địa phương giáp ranh")
            edge_rows = []
            for u, v, length_km in dataset.shared_borders:
                cu = solve_result.solution.get(u, "Unassigned")
                cv = solve_result.solution.get(v, "Unassigned")
                ok_pair = (cu != "Unassigned") and (cv != "Unassigned") and (cu != cv)
                edge_rows.append(
                    {
                        "Địa phương A": u,
                        "Màu A": cu,
                        "Địa phương B": v,
                        "Màu B": cv,
                        "Biên giới chung (km)": length_km,
                        "Ràng buộc Color(A) != Color(B)": "✅ Thỏa mãn" if ok_pair else "❌ Vi phạm",
                    }
                )
            st.dataframe(pd.DataFrame(edge_rows), width="stretch", hide_index=True)

with tab_csp:
    st.subheader("📐 Mô hình hóa CSP $(X, D, C)$ cho bản đồ hiện tại")
    st.markdown(
        f"""
        - **Variables ($X$):** Tập gồm **{len(csp.variables)}** đơn vị hành chính cấp tỉnh đang xét.
        - **Domains ($D$):** Mỗi biến $X_i \\in X$ nhận giá trị trong tập màu `{{{', '.join(active_colors)}}}`.
        - **Constraints ($C$):** Gồm **{len(csp.constraints)}** ràng buộc nhị phân dạng `Color(A) != Color(B)` tương ứng với các cặp tỉnh/thành có chung đường biên giới thực tế (chiều dài giao tuyến $> 0$ mét, loại trừ tiếp xúc tại 1 điểm).
        """
    )

    prov_rows = []
    for p in dataset.provinces:
        info = dataset.province_info[p]
        nbs = dataset.adjacency[p]
        prov_rows.append(
            {
                "Mã": info["ma_tinh"],
                "Tên địa phương": p,
                "Phân loại": info["loai"],
                "Thông tin sáp nhập 2025": info["sap_nhap"],
                "Bậc (Số giáp ranh)": len(nbs),
                "Các địa phương giáp ranh": ", ".join(nbs),
            }
        )
    st.dataframe(pd.DataFrame(prov_rows), width="stretch", hide_index=True)


# =========================
# VÒNG LẶP AUTO RUN
# =========================
if st.session_state.get("auto_running", False):
    if current_idx < total_steps:
        time.sleep(auto_delay)
        next_idx = min(total_steps, current_idx + step_batch)
        st.session_state["current_step_idx"] = next_idx
        if next_idx >= total_steps:
            st.session_state["auto_running"] = False
        st.rerun()
    else:
        st.session_state["auto_running"] = False
