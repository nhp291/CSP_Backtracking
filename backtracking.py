"""
backtracking.py
---------------
Phần 4 & Phần 5: Bộ giải CSP bằng thuật toán Backtracking từ đầu (không dùng thư viện CSP có sẵn),
hỗ trợ đầy đủ:
  - Chọn biến (Variable Ordering): Thứ tự A-Z, Thứ tự minh họa, Degree Heuristic, MRV.
  - Chọn giá trị (Value Ordering): Thứ tự mặc định, LCV (Least Constraining Value).
  - Lan truyền ràng buộc (Constraint Propagation / Inference):
      + "none": Pure Backtracking (không cắt tỉa miền trước).
      + "fc"  : Backtracking + Forward Checking.
      + "mac" : Backtracking + MAC (Maintaining Arc Consistency với AC-3).
  - Cơ chế `pruned` / `restore_domains` thay vì `copy.deepcopy(domains)` để tối ưu tốc độ.
  - Ghi nhận đầy đủ chỉ số hiệu năng (Metrics):
      + Thời gian thực thi (elapsed_ms)
      + Số bước gán biến (total_assignments)
      + Số lần thử màu (total_tries)
      + Số vi phạm ràng buộc / rỗng miền (total_conflicts)
      + Số lần quay lui (total_backtracks)
      + Số giá trị miền bị cắt tỉa (total_pruned_values)
      + Số lần xét cung AC-3 (total_arc_revisions)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from csp import MapColoringCSP
from propagation import (
    PropagationResult,
    ac3,
    forward_checking,
    mac,
    restore_domains,
)
from validator import ValidationResult, validate_solution

VALID_INFERENCE_MODES = ("none", "fc", "mac")

INFERENCE_LABELS = {
    "none": "Pure Backtracking",
    "fc": "Forward Checking (FC)",
    "mac": "MAC (AC-3)",
}

# Thứ tự gán biến đặc biệt cho bản đồ Úc nhằm minh họa rõ ràng hiện tượng quay lui (Backtrack)
AUSTRALIA_BACKTRACK_ORDER = [
    "WA (Western Australia)",
    "NT (Northern Territory)",
    "NSW (New South Wales)",
    "Q (Queensland)",
    "SA (South Australia)",
    "V (Victoria)",
    "T (Tasmania)",
]


@dataclass
class TraceStep:
    """Một bước thực thi nguyên tử của thuật toán Backtracking / Constraint Propagation."""

    step: int
    variable: str
    color: str
    # "Trying" | "Accepted" | "Propagate" | "Rejected" | "Backtrack" | "Solved" | "No Solution" | "Stopped"
    result: str
    explanation: str
    assignment_snapshot: Dict[str, str]
    active_variable: Optional[str] = None
    conflict_neighbors: List[str] = field(default_factory=list)
    pruned_details: List[Tuple[str, str]] = field(default_factory=list)
    assignments_so_far: int = 0
    tries_so_far: int = 0
    conflicts_so_far: int = 0
    backtracks_so_far: int = 0
    pruned_so_far: int = 0


@dataclass
class SolveResult:
    """Kết quả đầy đủ kèm toàn bộ chỉ số hiệu năng sau khi chạy thuật toán giải CSP."""

    status: str  # "SOLUTION FOUND" | "NO SOLUTION FOUND" | "MAX STEPS REACHED"
    solution: Dict[str, str]
    steps: List[TraceStep]
    total_tries: int
    total_conflicts: int
    total_backtracks: int
    elapsed_ms: float
    total_assignments: int = 0
    total_pruned_values: int = 0
    total_arc_revisions: int = 0
    validation: Optional[ValidationResult] = None
    algorithm_name: str = ""
    inference_mode: str = "none"


def _format_pruned_summary(pruned: List[Tuple[str, str]], max_items: int = 6) -> str:
    """Định dạng ngắn gọn danh sách (tỉnh, màu) vừa bị cắt tỉa để hiển thị dễ đọc."""
    if not pruned:
        return "không có giá trị nào"
    shown = [f"{var}≠{col}" for var, col in pruned[:max_items]]
    if len(pruned) > max_items:
        shown.append(f"... (+{len(pruned) - max_items} giá trị)")
    return ", ".join(shown)


def _build_algorithm_name(
    inference: str,
    use_mrv: bool,
    use_degree: bool,
    use_lcv: bool,
    variable_order: str,
) -> str:
    """Tạo tên mô tả chuẩn cho cấu hình thuật toán hiện tại."""
    parts = ["Backtracking"]
    if inference == "fc":
        parts.append("FC")
    elif inference == "mac":
        parts.append("MAC (AC-3)")

    heuristics: List[str] = []
    if use_mrv:
        heuristics.append("MRV")
    if use_degree:
        heuristics.append("Degree")
    if use_lcv:
        heuristics.append("LCV")

    if heuristics:
        parts.extend(heuristics)
    elif variable_order == "custom":
        parts.append("Demo Backtrack Order")
    else:
        parts.append("A-Z")

    return " + ".join(parts)


def backtracking_search(
    csp: MapColoringCSP,
    inference: str = "none",
    use_mrv: bool = False,
    use_degree: bool = False,
    use_lcv: bool = False,
    variable_order: str = "alphabetical",
    custom_order: Optional[List[str]] = None,
    max_color_tries: int = 15000,
    record_trace: bool = True,
    use_forward_checking: Optional[bool] = None,
) -> SolveResult:
    """
    Thực hiện thuật toán Backtracking đệ quy kết hợp tùy chọn Heuristic & Lan truyền ràng buộc.

    Tham số:
        csp: Đối tượng MapColoringCSP mô hình hóa (X, D, C).
        inference: Chiến lược lan truyền ràng buộc:
            - "none": Pure Backtracking (chỉ kiểm tra nhất quán cục bộ khi gán).
            - "fc"  : Forward Checking (xóa màu khỏi láng giềng chưa gán sau mỗi phép gán).
            - "mac" : Maintaining Arc Consistency (chạy AC-3 sau mỗi phép gán).
        use_mrv: Bật/tắt heuristic chọn biến Minimum Remaining Values.
        use_degree: Bật/tắt Degree Heuristic (làm tiêu chí chính nếu tắt MRV, hoặc phá hòa nếu bật MRV).
        use_lcv: Bật/tắt heuristic sắp xếp giá trị Least Constraining Value.
        variable_order: Thứ tự chọn biến dự phòng ("alphabetical", "degree", "custom").
        custom_order: Danh sách thứ tự biến tùy chỉnh (khi `variable_order == "custom"`).
        max_color_tries: Giới hạn an toàn số lần thử màu để tránh treo ứng dụng ở các nhánh xấu.
        record_trace: True để lưu nhật ký từng bước (`TraceStep`) phục vụ demo Step/Auto Run;
                      False khi chạy Benchmark để đo thời gian thuật toán thuần chính xác nhất.
        use_forward_checking: Tham số tương thích ngược với phiên bản cũ.
    """
    # Tương thích ngược với tham số cũ `use_forward_checking` và `variable_order="degree"`
    if use_forward_checking is True and inference == "none":
        inference = "fc"
    if inference not in VALID_INFERENCE_MODES:
        raise ValueError(
            f"Giá trị inference không hợp lệ: {inference!r}. Chỉ hỗ trợ {VALID_INFERENCE_MODES}."
        )

    effective_degree = use_degree or (variable_order == "degree")
    domains_are_pruned = inference in ("fc", "mac")

    start_time = time.perf_counter()

    assignment: Dict[str, str] = {}
    # Sao chép miền ban đầu đúng 1 lần duy nhất trước khi tìm kiếm;
    # mọi thay đổi trong đệ quy đều dùng cơ chế pruned + restore_domains (KHÔNG deepcopy).
    current_domains: Dict[str, List[str]] = {
        var: list(vals) for var, vals in csp.domains.items()
    }
    base_colors = next(iter(csp.domains.values()), [])
    value_order: Dict[str, int] = {col: idx for idx, col in enumerate(base_colors)}
    steps: List[TraceStep] = []
    counters = {
        "step": 0,
        "assignments": 0,
        "tries": 0,
        "conflicts": 0,
        "backtracks": 0,
        "pruned": 0,
        "revisions": 0,
        "aborted": False,
    }

    def record(
        variable: str,
        color: str,
        result: str,
        explanation: str,
        active_var: Optional[str] = None,
        conflicts: Optional[List[str]] = None,
        pruned_details: Optional[List[Tuple[str, str]]] = None,
    ) -> None:
        if not record_trace:
            return
        counters["step"] += 1
        steps.append(
            TraceStep(
                step=counters["step"],
                variable=variable,
                color=color,
                result=result,
                explanation=explanation,
                assignment_snapshot=dict(assignment),
                active_variable=active_var,
                conflict_neighbors=list(conflicts) if conflicts else [],
                pruned_details=list(pruned_details) if pruned_details else [],
                assignments_so_far=counters["assignments"],
                tries_so_far=counters["tries"],
                conflicts_so_far=counters["conflicts"],
                backtracks_so_far=counters["backtracks"],
                pruned_so_far=counters["pruned"],
            )
        )

    def recursive_backtrack() -> bool:
        # Điều kiện dừng: tất cả các biến trong X đã được gán màu hợp lệ
        if len(assignment) == len(csp.variables):
            return True

        # Bước 1: Chọn biến chưa gán tiếp theo (MRV / Degree / Custom / A-Z)
        var = csp.select_unassigned_variable(
            assignment=assignment,
            current_domains=current_domains,
            use_mrv=use_mrv,
            use_degree=effective_degree,
            strategy=variable_order if variable_order == "custom" else None,
            custom_order=custom_order,
            domains_pruned=domains_are_pruned,
        )
        if var is None:
            return True

        # Bước 2: Sắp xếp thứ tự giá trị màu cần thử (LCV hoặc thứ tự gốc)
        candidate_colors = csp.order_domain_values(
            variable=var,
            assignment=assignment,
            current_domains=current_domains,
            use_lcv=use_lcv,
        )

        # Bước 3: Thử lần lượt từng màu trong miền ứng viên
        for color in candidate_colors:
            if counters["tries"] >= max_color_tries:
                counters["aborted"] = True
                record(
                    variable=var,
                    color=color,
                    result="Stopped",
                    explanation=(
                        f"Đạt giới hạn an toàn {max_color_tries:,} lần thử màu để tránh treo trình duyệt "
                        "(không gian tìm kiếm nhánh này quá sâu khi thiếu lan truyền ràng buộc)."
                    ),
                    active_var=var,
                )
                return False

            counters["tries"] += 1
            record(
                variable=var,
                color=color,
                result="Trying",
                explanation=f"Đang thử gán màu {color} cho {var}.",
                active_var=var,
            )

            # Kiểm tra ràng buộc cục bộ với các tỉnh láng giềng đã tô màu
            consistent, conflict_nbs = csp.is_consistent(var, color, assignment)
            if not consistent:
                counters["conflicts"] += 1
                conflict_str = ", ".join(conflict_nbs)
                record(
                    variable=var,
                    color=color,
                    result="Rejected",
                    explanation=f"Vi phạm ràng buộc: trùng màu {color} với địa phương giáp ranh ({conflict_str}).",
                    active_var=var,
                    conflicts=conflict_nbs,
                )
                continue

            # Bước 4: Gán màu hợp lệ tạm thời cho biến `var`
            assignment[var] = color
            counters["assignments"] += 1
            record(
                variable=var,
                color=color,
                result="Accepted",
                explanation="Thỏa mãn ràng buộc với tất cả các địa phương giáp ranh đã tô màu.",
                active_var=var,
            )

            # Bước 5: Lan truyền ràng buộc (Constraint Propagation: none / fc / mac)
            prop_result: Optional[PropagationResult] = None
            if inference == "fc":
                prop_result = forward_checking(csp, var, color, assignment, current_domains)
            elif inference == "mac":
                prop_result = mac(csp, var, color, assignment, current_domains)

            branch_consistent = True
            if prop_result is not None:
                counters["pruned"] += len(prop_result.pruned)
                counters["revisions"] += prop_result.revisions

                if prop_result.consistent:
                    if prop_result.pruned:
                        method_label = "Forward Checking" if inference == "fc" else "MAC (AC-3)"
                        record(
                            variable=var,
                            color=color,
                            result="Propagate",
                            explanation=(
                                f"{method_label} cắt tỉa {len(prop_result.pruned)} giá trị miền: "
                                f"{_format_pruned_summary(prop_result.pruned)}."
                            ),
                            active_var=var,
                            pruned_details=prop_result.pruned,
                        )
                else:
                    # Phát hiện cạn kiệt miền giá trị (Domain Wipeout) -> không cần đệ quy sâu hơn
                    branch_consistent = False
                    counters["conflicts"] += 1
                    method_label = "Forward Checking" if inference == "fc" else "MAC (AC-3)"
                    wipeout_var = prop_result.wipeout_var or var
                    cause_var = prop_result.cause_var or var
                    record(
                        variable=wipeout_var,
                        color="-",
                        result="Rejected",
                        explanation=(
                            f"{method_label} phát hiện Domain Wipeout tại {wipeout_var} "
                            f"(miền màu rỗng sau khi lan truyền từ {var} = {color}, "
                            f"đã cắt tỉa {len(prop_result.pruned)} giá trị)."
                        ),
                        active_var=wipeout_var,
                        conflicts=[cause_var],
                        pruned_details=prop_result.pruned,
                    )

            # Bước 6: Nếu miền vẫn nhất quán, gọi đệ quy giải các biến còn lại
            if branch_consistent and recursive_backtrack():
                return True

            # Bước 7: Nhánh thất bại -> hoàn tác miền đã cắt tỉa (O(k)) và quay lui (Backtrack)
            if prop_result is not None and prop_result.restore_list:
                restore_domains(current_domains, prop_result.restore_list, value_order=value_order)

            del assignment[var]
            if counters["aborted"]:
                return False

            counters["backtracks"] += 1
            record(
                variable=var,
                color=color,
                result="Backtrack",
                explanation=(
                    f"Nhánh {var} = {color} không dẫn đến lời giải -> xóa màu, "
                    "khôi phục miền giá trị và quay lui."
                ),
                active_var=var,
            )

        return False

    # Tiền xử lý AC-3 ban đầu nếu đang chạy chế độ MAC
    initial_consistent = True
    if inference == "mac":
        init_prop = ac3(csp, current_domains)
        counters["pruned"] += len(init_prop.pruned)
        counters["revisions"] += init_prop.revisions
        if not init_prop.consistent:
            initial_consistent = False
            counters["conflicts"] += 1
            wipeout_var = init_prop.wipeout_var or "-"
            record(
                variable=wipeout_var,
                color="-",
                result="Rejected",
                explanation=(
                    f"AC-3 khởi tạo phát hiện miền của {wipeout_var} bị rỗng ngay trước khi tìm kiếm."
                ),
                active_var=init_prop.wipeout_var,
                conflicts=[init_prop.cause_var] if init_prop.cause_var else [],
                pruned_details=init_prop.pruned,
            )
        elif init_prop.pruned:
            record(
                variable="-",
                color="-",
                result="Propagate",
                explanation=(
                    f"AC-3 khởi tạo cắt tỉa {len(init_prop.pruned)} giá trị: "
                    f"{_format_pruned_summary(init_prop.pruned)}."
                ),
                pruned_details=init_prop.pruned,
            )

    solved = recursive_backtrack() if initial_consistent else False
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0

    if solved:
        status = "SOLUTION FOUND"
        last_var = steps[-1].variable if steps else "-"
        last_col = steps[-1].color if steps else "-"
        record(
            variable=last_var,
            color=last_col,
            result="Solved",
            explanation=f"Hoàn thành! Tất cả {len(csp.variables)} địa phương đều đã được tô màu hợp lệ.",
            active_var=None,
        )
    elif counters["aborted"]:
        status = "MAX STEPS REACHED"
    else:
        status = "NO SOLUTION FOUND"
        num_colors = len(next(iter(csp.domains.values()))) if csp.domains else 0
        record(
            variable="-",
            color="-",
            result="No Solution",
            explanation=(
                "Đã duyệt hết không gian tìm kiếm: KHÔNG TỒN TẠI cách tô hợp lệ "
                f"với {num_colors} màu cho bản đồ này."
            ),
            active_var=None,
        )

    algo_name = _build_algorithm_name(
        inference=inference,
        use_mrv=use_mrv,
        use_degree=effective_degree,
        use_lcv=use_lcv,
        variable_order=variable_order,
    )

    return SolveResult(
        status=status,
        solution=dict(assignment) if solved else {},
        steps=steps,
        total_assignments=counters["assignments"],
        total_tries=counters["tries"],
        total_conflicts=counters["conflicts"],
        total_backtracks=counters["backtracks"],
        total_pruned_values=counters["pruned"],
        total_arc_revisions=counters["revisions"],
        elapsed_ms=round(elapsed_ms, 3),
        algorithm_name=algo_name,
        inference_mode=inference,
    )


def solve_csp(
    csp: MapColoringCSP,
    inference: Optional[str] = None,
    use_mrv: bool = False,
    use_degree: bool = False,
    use_lcv: bool = False,
    variable_order: str = "alphabetical",
    custom_order: Optional[List[str]] = None,
    max_color_tries: int = 15000,
    record_trace: bool = True,
    mode: Optional[str] = None,
) -> SolveResult:
    """
    Hàm điều phối giải bài toán CSP và tự động gọi bộ kiểm định `validate_solution()`.

    Hỗ trợ cả 2 cách gọi:
      1. Cách mới (khuyên dùng): truyền trực tiếp `inference` ("none"|"fc"|"mac"),
         `use_mrv`, `use_degree`, `use_lcv`, `variable_order`.
      2. Cách cũ (tương thích ngược): truyền `mode` ("basic_alpha", "basic_degree",
         "demo_backtrack", "mrv_fc").
    """
    if inference is None and mode is not None:
        if mode == "basic_alpha":
            result = backtracking_search(
                csp,
                inference="none",
                use_mrv=False,
                use_degree=False,
                use_lcv=False,
                variable_order="alphabetical",
                max_color_tries=max_color_tries,
                record_trace=record_trace,
            )
        elif mode == "demo_backtrack":
            is_australia = set(AUSTRALIA_BACKTRACK_ORDER).issubset(set(csp.variables))
            result = backtracking_search(
                csp,
                inference="none",
                use_mrv=False,
                use_degree=False,
                use_lcv=False,
                variable_order="custom" if is_australia else "alphabetical",
                custom_order=AUSTRALIA_BACKTRACK_ORDER if is_australia else None,
                max_color_tries=max_color_tries,
                record_trace=record_trace,
            )
        elif mode == "mrv_fc":
            result = backtracking_search(
                csp,
                inference="fc",
                use_mrv=True,
                use_degree=True,
                use_lcv=False,
                max_color_tries=max_color_tries,
                record_trace=record_trace,
            )
        else:
            result = backtracking_search(
                csp,
                inference="none",
                use_mrv=False,
                use_degree=True,
                use_lcv=False,
                max_color_tries=max_color_tries,
                record_trace=record_trace,
            )
    else:
        effective_inference = inference or "none"
        effective_custom = custom_order
        if variable_order == "custom" and effective_custom is None:
            if set(AUSTRALIA_BACKTRACK_ORDER).issubset(set(csp.variables)):
                effective_custom = AUSTRALIA_BACKTRACK_ORDER

        result = backtracking_search(
            csp,
            inference=effective_inference,
            use_mrv=use_mrv,
            use_degree=use_degree,
            use_lcv=use_lcv,
            variable_order=variable_order,
            custom_order=effective_custom,
            max_color_tries=max_color_tries,
            record_trace=record_trace,
        )

    result.validation = validate_solution(csp, result.solution)
    return result


def run_benchmark_suite(
    csp: MapColoringCSP,
    max_color_tries: int = 50000,
) -> List[Dict[str, object]]:
    """
    Chạy đồng thời bộ các thuật toán CSP trên cùng một mô hình bản đồ & miền màu
    (với `record_trace=False` để đo thời gian thực thi chính xác không bị nhiễu bởi logging).

    Trả về danh sách dict kết quả phục vụ vẽ bảng & biểu đồ so sánh hiệu năng.
    """
    configs = [
        ("Pure Backtracking (A-Z)", "none", False, False, False),
        ("Backtracking + Degree", "none", False, True, False),
        ("Backtracking + MRV + Degree + LCV", "none", True, True, True),
        ("Backtracking + FC (A-Z)", "fc", False, False, False),
        ("Backtracking + FC + MRV + Degree + LCV", "fc", True, True, True),
        ("Backtracking + MAC (AC-3) (A-Z)", "mac", False, False, False),
        ("Backtracking + MAC (AC-3) + MRV + Degree + LCV", "mac", True, True, True),
    ]

    rows: List[Dict[str, object]] = []
    for label, inf_mode, mrv, deg, lcv in configs:
        res = solve_csp(
            csp=csp,
            inference=inf_mode,
            use_mrv=mrv,
            use_degree=deg,
            use_lcv=lcv,
            max_color_tries=max_color_tries,
            record_trace=False,
        )
        rows.append(
            {
                "Thuật toán": label,
                "Suy luận": INFERENCE_LABELS[inf_mode],
                "Trạng thái": res.status,
                "Thời gian (ms)": res.elapsed_ms,
                "Bước gán (Assignments)": res.total_assignments,
                "Lần thử màu (Tries)": res.total_tries,
                "Quay lui (Backtracks)": res.total_backtracks,
                "Giá trị cắt tỉa (Pruned)": res.total_pruned_values,
                "Xét cung (AC-3 Revisions)": res.total_arc_revisions,
                "Kiểm định": res.validation.status_label if res.validation else "-",
            }
        )
    return rows
