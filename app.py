"""
app.py

"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backtracking import (
    SolveResult,
    TraceStep,
    run_benchmark_suite,
    solve_csp,
)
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
    "Propagate": "🔵 Propagate (Lan truyền cắt tỉa)",
    "Rejected": "🔴 Rejected (Từ chối / Wipeout)",
    "Backtrack": "🟣 Backtrack (Quay lui)",
    "Solved": "✅ Solved (Tìm được lời giải)",
    "No Solution": "⛔ No Solution (Vô nghiệm)",
    "Stopped": "⚠️ Stopped (Đạt giới hạn)",
}

INFERENCE_BAR_COLORS = {
    "Pure Backtracking": "#64748B",
    "Forward Checking (FC)": "#2563EB",
    "MAC (AC-3)": "#059669",
}


st.set_page_config(
    page_title="Map Coloring – CSP, Backtracking & Constraint Propagation",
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
            font-size: 1.02rem;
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


def ensure_solve_trace(
    csp: MapColoringCSP,
    inference: str,
    use_mrv: bool,
    use_degree: bool,
    use_lcv: bool,
    variable_order: str,
) -> SolveResult:
    """Tính trước chuỗi bước thực thi thật từ thuật toán để hỗ trợ Step / Auto Run."""
    cache_key = (
        tuple(csp.variables),
        tuple(next(iter(csp.domains.values()))) if csp.domains else (),
        inference,
        use_mrv,
        use_degree,
        use_lcv,
        variable_order,
    )
    if (
        st.session_state.get("trace_cache_key") != cache_key
        or st.session_state.get("solve_result") is None
    ):
        result = solve_csp(
            csp=csp,
            inference=inference,
            use_mrv=use_mrv,
            use_degree=use_degree,
            use_lcv=use_lcv,
            variable_order=variable_order,
            record_trace=True,
        )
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
    """Vẽ bản đồ bằng Plotly Choropleth với màu sắc rời rạc và viền biên giới rõ nét."""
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
            f"<b>Số địa phương giáp ranh ({len(nbs)}):</b> {nb_str}"
        )

    fig = go.Figure()

    # Lớp chính: toàn bộ các địa phương trong phạm vi đã chọn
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

    # Lớp nổi bật: đánh dấu địa phương đang được thuật toán xét ở bước hiện tại
    if active_variable and active_variable in dataset.province_info:
        outline_color = "#F59E0B"  # Vàng cam khi Trying
        if active_result == "Rejected":
            outline_color = "#991B1B"  # Đỏ đậm khi Rejected / Wipeout
        elif active_result == "Backtrack":
            outline_color = "#7E22CE"  # Tím đậm khi Backtrack
        elif active_result == "Accepted":
            outline_color = "#065F46"  # Xanh đậm khi Accepted
        elif active_result == "Propagate":
            outline_color = "#0284C7"  # Xanh lam khi Lan truyền cắt tỉa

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


def build_benchmark_bar_chart(
    df: pd.DataFrame,
    y_col: str,
    title: str,
    y_label: str,
    value_format: str = "{:.0f}",
) -> go.Figure:
    """Tạo biểu đồ cột Plotly so sánh một chỉ số hiệu năng giữa các thuật toán."""
    bar_colors = [
        INFERENCE_BAR_COLORS.get(str(inf), "#64748B") for inf in df["Suy luận"]
    ]
    text_labels = [
        (
            f"{value_format.format(val)} (Dừng)"
            if status == "MAX STEPS REACHED"
            else value_format.format(val)
        )
        for val, status in zip(df[y_col], df["Trạng thái"])
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                x=df["Thuật toán"],
                y=df[y_col],
                marker_color=bar_colors,
                text=text_labels,
                textposition="outside",
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    f"{y_label}: %{{y}}<br>"
                    "<extra></extra>"
                ),
            )
        ]
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=15)),
        yaxis_title=y_label,
        xaxis_tickangle=-22,
        height=390,
        margin=dict(l=20, r=20, t=55, b=110),
        plot_bgcolor="rgba(248, 250, 252, 0.9)",
        paper_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
    )
    return fig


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

    st.divider()
    st.subheader("🧠 Chiến lược suy luận (Phần 5)")
    inference_options = {
        "Pure Backtracking (Không lan truyền)": "none",
        "Backtracking + Forward Checking (FC)": "fc",
        "Backtracking + AC-3 (MAC)": "mac",
    }
    selected_inference_label = st.radio(
        "Thuật toán Constraint Propagation",
        options=list(inference_options.keys()),
        index=0,
        help=(
            "• Pure Backtracking: chỉ kiểm tra xung đột cục bộ.\n"
            "• Forward Checking (FC): xóa màu khỏi miền các láng giềng chưa gán ngay sau mỗi phép gán.\n"
            "• MAC (AC-3): chạy AC-3 lan truyền nhất quán cung sau mỗi phép gán."
        ),
    )
    selected_inference = inference_options[selected_inference_label]

    st.subheader("🎯 Heuristic chọn biến & giá trị (Phần 4)")
    use_mrv = st.checkbox(
        "MRV (Minimum Remaining Values)",
        value=False,
        help="Ưu tiên chọn biến còn ít màu hợp lệ nhất (Fail-first).",
    )
    use_degree = st.checkbox(
        "Degree Heuristic (Bậc chưa gán lớn nhất)",
        value=True,
        help="Chọn biến ràng buộc nhiều láng giềng chưa gán nhất (dùng để phá hòa khi bật MRV).",
    )
    use_lcv = st.checkbox(
        "LCV (Least Constraining Value)",
        value=False,
        help="Ưu tiên thử màu ít loại bỏ lựa chọn của các tỉnh láng giềng nhất.",
    )

    variable_order = "alphabetical"
    if selected_scope == AUSTRALIA_SCOPE and not use_mrv and not use_degree:
        use_demo_order = st.checkbox(
            "Thứ tự gây quay lui trên bản đồ Úc (Demo Backtrack)",
            value=False,
            help="Dùng thứ tự WA → NT → NSW → Q → SA để thấy rõ bước quay lui trên lớp.",
        )
        if use_demo_order:
            variable_order = "custom"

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
solve_result = ensure_solve_trace(
    csp=csp,
    inference=selected_inference,
    use_mrv=use_mrv,
    use_degree=use_degree,
    use_lcv=use_lcv,
    variable_order=variable_order,
)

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
            '<div class="sub-title">CSP, Backtracking &amp; Constraint Propagation (FC / AC-3 / MAC) — '
            "Bản đồ nước Úc 7 bang/lãnh thổ (WA, NT, SA, Q, NSW, V, T)</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown('<div class="main-title">MAP COLORING</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="sub-title">CSP, Backtracking &amp; Constraint Propagation (FC / AC-3 / MAC) — '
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
# B. BẢN ĐỒ & C. BẢNG THÔNG TIN CSP + METRICS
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
    st.subheader("📊 Bảng thông tin CSP & Hiệu năng")
    summary = csp.get_summary(current_assignment)

    m1, m2 = st.columns(2)
    unit_label = "bang/vùng" if is_au else "tỉnh/thành"
    m1.metric("Số lượng biến |X|", f"{summary['num_variables']} {unit_label}")
    m2.metric("Số màu miền |D|", f"{summary['domain_size']} màu")

    m3, m4 = st.columns(2)
    m3.metric("Ràng buộc giáp ranh |C|", f"{summary['num_constraints']} cặp")
    m4.metric("Đã tô màu", f"{summary['assigned_count']} / {summary['num_variables']}")

    st.info(
        f"**Trạng thái tìm kiếm:** `{search_status}`\n\n"
        f"**Thuật toán:** `{solve_result.algorithm_name}`"
    )

    # Hiển thị chi tiết bước đang thực hiện
    st.markdown("### 🔎 Bước hiện tại")
    if current_step_obj is None:
        st.markdown(
            '<div class="step-box">'
            f"<b>Bước 0 / {total_steps}</b><br>"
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

    # Bộ chỉ số hiệu năng theo tiến trình thực thi
    assigns_now = current_step_obj.assignments_so_far if current_step_obj else 0
    tries_now = current_step_obj.tries_so_far if current_step_obj else 0
    backtracks_now = current_step_obj.backtracks_so_far if current_step_obj else 0
    pruned_now = current_step_obj.pruned_so_far if current_step_obj else 0
    conflicts_now = current_step_obj.conflicts_so_far if current_step_obj else 0

    s1, s2, s3 = st.columns(3)
    s1.metric("Bước gán biến", assigns_now)
    s2.metric("Số lần Backtrack", backtracks_now)
    s3.metric("Giá trị cắt tỉa", pruned_now)

    s4, s5, s6 = st.columns(3)
    s4.metric("Lần thử màu", tries_now)
    s5.metric("Xung đột / Wipeout", conflicts_now)
    s6.metric("Thời gian giải", f"{solve_result.elapsed_ms:.2f} ms")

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
# D. CÁC TAB CHI TIẾT: TRACE, KẾT QUẢ, BENCHMARK & MÔ HÌNH CSP
# =========================
tab_log, tab_result, tab_bench, tab_csp = st.tabs(
    [
        "📜 Nhật ký từng bước (Trace)",
        "🏁 Kết quả & Kiểm tra tính chính xác",
        "📊 So sánh hiệu năng (Benchmark)",
        "📐 Mô hình hóa CSP & Lý thuyết (Phần 4 & 5)",
    ]
)

# --- TAB 1: NHẬT KÝ TỪNG BƯỚC ---
with tab_log:
    st.subheader("📜 Bảng theo dõi từng bước (Backtracking & Constraint Propagation)")
    all_step_types = [
        "Trying",
        "Accepted",
        "Propagate",
        "Rejected",
        "Backtrack",
        "Solved",
        "No Solution",
        "Stopped",
    ]
    f1, f2 = st.columns([2, 1])
    with f1:
        filter_results = st.multiselect(
            "Lọc theo trạng thái bước",
            options=all_step_types,
            default=all_step_types,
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
            "Pruned": len(s.pruned_details),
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
            df_log[["Step", "Variable", "Color", "Result", "Pruned", "Explanation"]],
            width="stretch",
            height=360,
            hide_index=True,
        )

# --- TAB 2: KẾT QUẢ & KIỂM ĐỊNH ---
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
                "Mọi đồ thị chứa bánh xe lẻ đều có **sắc số $\\chi(G) \\ge 4$**, nên **không thể tô bằng 3 màu**. "
                "Thử so sánh trong tab **Benchmark**: trong khi Pure Backtracking bị bùng nổ nhánh, "
                "**MAC (AC-3) + MRV + LCV** chỉ cần đúng **9 bước gán biến** (< 1 ms) để chứng minh bài toán vô nghiệm!"
            )
        else:
            st.warning(f"⚠️ **Trạng thái:** `{solve_result.status}`")

        val_res = validate_solution(csp, solve_result.solution, map_warnings=dataset.warnings)
        r1, r2, r3, r4, r5, r6 = st.columns(6)
        r1.metric("Thời gian chạy", f"{solve_result.elapsed_ms:.2f} ms")
        r2.metric("Bước gán biến", solve_result.total_assignments)
        r3.metric("Số lần Backtrack", solve_result.total_backtracks)
        r4.metric("Giá trị cắt tỉa", solve_result.total_pruned_values)
        r5.metric("Xét cung AC-3", solve_result.total_arc_revisions)
        r6.metric("Kiểm tra hợp lệ", val_res.status_label)

        if val_res.is_valid:
            st.success(f"✅ {val_res.summary_message}")
        else:
            st.warning(f"⚠️ {val_res.summary_message}")

        # Bảng địa phương và màu tương ứng
        if solve_result.solution:
            st.markdown("#### Bảng màu của từng địa phương")
            assign_rows = []
            for p in dataset.provinces:
                info = dataset.province_info[p]
                col = solve_result.solution.get(p, "Unassigned")
                assign_rows.append(
                    {
                        "Mã": info["ma_tinh"],
                        "Địa phương": p,
                        "Loại": info["loai"],
                        "Hợp nhất từ": info["sap_nhap"],
                        "Số giáp ranh": len(dataset.adjacency[p]),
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

# --- TAB 3: SO SÁNH HIỆU NĂNG (BENCHMARK) ---
with tab_bench:
    st.subheader("📊 So sánh hiệu năng các thuật toán CSP (Benchmark)")
    st.caption(
        f"Bản đồ hiện tại: **{selected_scope}** ({len(csp.variables)} biến, {len(csp.constraints)} ràng buộc) "
        f"| Miền màu: **{len(active_colors)} màu** (`{', '.join(active_colors)}`). "
        "Chế độ Benchmark tắt ghi log từng bước (`record_trace=False`) để đo chính xác thời gian thuật toán thuần."
    )

    b_col1, b_col2 = st.columns([1.2, 2.0], vertical_alignment="bottom")
    with b_col1:
        bench_limit = st.select_slider(
            "Giới hạn an toàn số lần thử màu (Benchmark)",
            options=[10000, 25000, 50000, 100000],
            value=50000,
            help="Giới hạn số lần thử để Pure Backtracking không bị treo khi bản đồ 3 màu vô nghiệm.",
        )
    with b_col2:
        run_bench_clicked = st.button(
            "🚀 Chạy So sánh hiệu năng (Benchmark)",
            type="primary",
            width="stretch",
        )

    bench_key = (selected_scope, color_mode, bench_limit)
    if run_bench_clicked:
        with st.spinner("Đang chạy đồng thời 7 cấu hình thuật toán CSP..."):
            bench_rows = run_benchmark_suite(csp, max_color_tries=bench_limit)
            st.session_state["bench_cache_key"] = bench_key
            st.session_state["bench_df"] = pd.DataFrame(bench_rows)

    if (
        st.session_state.get("bench_cache_key") == bench_key
        and st.session_state.get("bench_df") is not None
    ):
        df_bench: pd.DataFrame = st.session_state["bench_df"]

        # Tóm tắt nhận xét tự động phục vụ báo cáo
        finished_df = df_bench[df_bench["Trạng thái"] != "MAX STEPS REACHED"]
        if not finished_df.empty:
            best_bt_row = finished_df.loc[finished_df["Quay lui (Backtracks)"].idxmin()]
            fastest_row = finished_df.loc[finished_df["Thời gian (ms)"].idxmin()]
            st.success(
                f"🏆 **Ít quay lui nhất (hoàn tất tìm kiếm):** `{best_bt_row['Thuật toán']}` "
                f"(**{int(best_bt_row['Quay lui (Backtracks)'])}** lần quay lui, "
                f"**{int(best_bt_row['Bước gán (Assignments)'])}** bước gán, "
                f"**{best_bt_row['Thời gian (ms)']:.3f} ms**)  \n"
                f"⚡ **Nhanh nhất (hoàn tất tìm kiếm):** `{fastest_row['Thuật toán']}` "
                f"(**{fastest_row['Thời gian (ms)']:.3f} ms**, "
                f"**{int(fastest_row['Quay lui (Backtracks)'])}** lần quay lui)."
            )

        # Bảng so sánh chi tiết
        st.markdown("#### 📋 Bảng tổng hợp chỉ số hiệu năng")
        st.dataframe(
            df_bench,
            width="stretch",
            hide_index=True,
            column_config={
                "Thời gian (ms)": st.column_config.NumberColumn(format="%.3f ms"),
            },
        )

        # Chú giải màu biểu đồ theo nhóm suy luận
        st.markdown(
            '<span class="legend-pill"><span class="legend-dot" style="background:#64748B;"></span>Pure Backtracking</span>'
            '<span class="legend-pill"><span class="legend-dot" style="background:#2563EB;"></span>Forward Checking (FC)</span>'
            '<span class="legend-pill"><span class="legend-dot" style="background:#059669;"></span>MAC (AC-3)</span>',
            unsafe_allow_html=True,
        )

        # Biểu đồ cột: Số lần quay lui & Thời gian chạy
        ch1, ch2 = st.columns(2)
        with ch1:
            fig_bt = build_benchmark_bar_chart(
                df_bench,
                y_col="Quay lui (Backtracks)",
                title="So sánh Số lần quay lui (Backtracks) — Càng thấp càng tốt",
                y_label="Số lần quay lui",
                value_format="{:,.0f}",
            )
            st.plotly_chart(fig_bt, width="stretch")

        with ch2:
            fig_time = build_benchmark_bar_chart(
                df_bench,
                y_col="Thời gian (ms)",
                title="So sánh Thời gian thực thi (ms) — Càng thấp càng tốt",
                y_label="Thời gian (ms)",
                value_format="{:.2f}",
            )
            st.plotly_chart(fig_time, width="stretch")

        # Biểu đồ cột: Giá trị miền bị cắt tỉa & Bước gán biến
        ch3, ch4 = st.columns(2)
        with ch3:
            fig_pruned = build_benchmark_bar_chart(
                df_bench,
                y_col="Giá trị cắt tỉa (Pruned)",
                title="Số giá trị miền bị cắt tỉa (Pruned Values)",
                y_label="Số giá trị bị cắt tỉa",
                value_format="{:,.0f}",
            )
            st.plotly_chart(fig_pruned, width="stretch")

        with ch4:
            fig_assign = build_benchmark_bar_chart(
                df_bench,
                y_col="Bước gán (Assignments)",
                title="Số bước gán biến (Assignments)",
                y_label="Số bước gán",
                value_format="{:,.0f}",
            )
            st.plotly_chart(fig_assign, width="stretch")
    else:
        st.info(
            "Nhấn nút **🚀 Chạy So sánh hiệu năng (Benchmark)** ở trên để chạy đồng thời 7 cấu hình "
            "(Pure Backtracking, Degree, MRV+LCV, Forward Checking, MAC/AC-3) trên bản đồ và số màu hiện tại."
        )

# --- TAB 4: MÔ HÌNH HÓA CSP & LÝ THUYẾT ---
with tab_csp:
    st.subheader("📐 Mô hình hóa CSP $(X, D, C)$ & Cơ chế Lan truyền ràng buộc")
    st.markdown(
        f"""
        #### Phần 4: Định nghĩa CSP & Backtracking
        - **Variables ($X$):** Tập gồm **{len(csp.variables)}** địa phương đang xét.
        - **Domains ($D$):** Mỗi biến $X_i \\in X$ nhận giá trị trong tập màu `{{{', '.join(active_colors)}}}`.
        - **Constraints ($C$):** Gồm **{len(csp.constraints)}** ràng buộc nhị phân `Color(A) != Color(B)` tương ứng với **{len(csp.constraints) * 2}** cung có hướng $(X_i, X_j)$ giữa các địa phương có chung đường biên giới thực tế (chiều dài giao tuyến $> 0$ m).
        - **Heuristics:**
          + **MRV (Minimum Remaining Values):** Chọn biến còn ít giá trị hợp lệ nhất để phát hiện ngõ cụt sớm (*fail-first*).
          + **Degree Heuristic:** Chọn biến có nhiều láng giềng chưa gán nhất (hoặc dùng để phá hòa cho MRV).
          + **LCV (Least Constraining Value):** Chọn màu làm mất ít lựa chọn nhất của các láng giềng chưa gán (*fail-last*).

        #### Phần 5: Constraint Propagation (Lan truyền ràng buộc)
        - **Forward Checking (FC):** Ngay sau khi gán $X_i = c$, loại bỏ $c$ khỏi $D(X_j)$ của mọi láng giềng $X_j$ chưa gán; phát hiện *Domain Wipeout* ($D(X_j) = \\emptyset$) ngay lập tức.
        - **AC-3 (Arc Consistency 3):** Dùng hàng đợi `collections.deque` và hàm `revise(Xi, Xj)` để đảm bảo mọi giá trị $x \\in D(X_i)$ đều có ít nhất một giá trị hỗ trợ $y \\in D(X_j)$ thỏa mãn ràng buộc.
        - **MAC (Maintaining Arc Consistency):** Chạy AC-3 sau mỗi bước gán biến trong Backtracking.
        - **Tối ưu bộ nhớ & tốc độ:** Ghi nhận danh sách `(variable, color)` bị cắt tỉa (`pruned`) và hoàn tác cục bộ (`restore_domains`) khi quay lui thay vì `copy.deepcopy(domains)`.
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
