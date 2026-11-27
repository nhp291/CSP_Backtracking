"""
backtracking.py
---------------
Cài đặt thuật toán Backtracking từ đầu (không dùng thư viện giải CSP có sẵn)
kèm ghi nhận nhật ký từng bước (Trying, Accepted, Rejected, Backtrack, Solved/No Solution)
để phục vụ minh họa trực quan trên lớp.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from csp import MapColoringCSP
from validator import ValidationResult, validate_solution


@dataclass
class TraceStep:
    """Một bước thực thi nguyên tử của thuật toán Backtracking."""

    step: int
    variable: str
    color: str
    result: str  # "Trying" | "Accepted" | "Rejected" | "Backtrack" | "Solved" | "No Solution" | "Stopped"
    explanation: str
    assignment_snapshot: Dict[str, str]
    active_variable: Optional[str] = None
    conflict_neighbors: List[str] = field(default_factory=list)
    tries_so_far: int = 0
    conflicts_so_far: int = 0
    backtracks_so_far: int = 0


@dataclass
class SolveResult:
    """Kết quả đầy đủ sau khi chạy thuật toán giải CSP."""

    status: str  # "SOLUTION FOUND" | "NO SOLUTION FOUND" | "MAX STEPS REACHED"
    solution: Dict[str, str]
    steps: List[TraceStep]
    total_tries: int
    total_conflicts: int
    total_backtracks: int
    elapsed_ms: float
    validation: Optional[ValidationResult] = None
    algorithm_name: str = ""


AUSTRALIA_BACKTRACK_ORDER = [
    "WA (Western Australia)",
    "NT (Northern Territory)",
    "NSW (New South Wales)",
    "Q (Queensland)",
    "SA (South Australia)",
    "V (Victoria)",
    "T (Tasmania)",
]


def backtracking_search(
    csp: MapColoringCSP,
    variable_order: str = "degree",
    use_mrv: bool = False,
    use_forward_checking: bool = False,
    max_color_tries: int = 12000,
    custom_order: Optional[List[str]] = None,
) -> SolveResult:
    """
    Hàm 4: backtracking_search()
    Thực hiện thuật toán Backtracking đệ quy để tìm lời giải tô màu bản đồ.

    Quy trình cơ bản:
    1. Nếu tất cả biến đã được gán màu -> trả về SOLUTION FOUND.
    2. Chọn một biến chưa gán bằng `csp.select_unassigned_variable()`.
    3. Thử lần lượt từng màu trong miền giá trị `D`:
       - Ghi nhận trạng thái đang thử (`Trying`).
       - Kiểm tra ràng buộc bằng `csp.is_consistent()`.
       - Nếu hợp lệ (`Accepted`): gán màu, (tùy chọn Forward Checking) rồi gọi đệ quy.
       - Nếu vi phạm (`Rejected`): chuyển sang màu kế tiếp.
    4. Nếu không màu nào dẫn đến lời giải -> xóa gán màu (quay lui `Backtrack`) và trả về False.
    """
    start_time = time.perf_counter()

    assignment: Dict[str, str] = {}
    current_domains: Dict[str, List[str]] = {
        var: list(vals) for var, vals in csp.domains.items()
    }
    steps: List[TraceStep] = []
    counters = {
        "step": 0,
        "tries": 0,
        "conflicts": 0,
        "backtracks": 0,
        "aborted": False,
    }

    strategy = "mrv" if use_mrv else variable_order

    def record(
        variable: str,
        color: str,
        result: str,
        explanation: str,
        active_var: Optional[str] = None,
        conflicts: Optional[List[str]] = None,
    ) -> None:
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
                tries_so_far=counters["tries"],
                conflicts_so_far=counters["conflicts"],
                backtracks_so_far=counters["backtracks"],
            )
        )

    def recursive_backtrack() -> bool:
        if len(assignment) == len(csp.variables):
            return True

        var = csp.select_unassigned_variable(
            assignment=assignment,
            current_domains=current_domains,
            strategy=strategy,
            custom_order=custom_order,
        )
        if var is None:
            return True

        candidate_colors = list(current_domains[var]) if use_forward_checking else list(csp.domains[var])

        for color in candidate_colors:
            if counters["tries"] >= max_color_tries:
                counters["aborted"] = True
                record(
                    variable=var,
                    color=color,
                    result="Stopped",
                    explanation=(
                        f"Đạt giới hạn an toàn {max_color_tries:,} lần thử màu để tránh treo trình duyệt "
                        "(thứ tự biến chưa tối ưu trên đồ thị có nhánh xung đột sâu)."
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

            consistent, conflict_nbs = csp.is_consistent(var, color, assignment)
            if not consistent:
                counters["conflicts"] += 1
                conflict_str = ", ".join(conflict_nbs)
                record(
                    variable=var,
                    color=color,
                    result="Rejected",
                    explanation=f"Vi phạm ràng buộc: trùng màu {color} với tỉnh giáp ranh ({conflict_str}).",
                    active_var=var,
                    conflicts=conflict_nbs,
                )
                continue

            # Chấp nhận màu hợp lệ tại bước hiện tại
            assignment[var] = color
            record(
                variable=var,
                color=color,
                result="Accepted",
                explanation=f"Thỏa mãn ràng buộc với tất cả các tỉnh giáp ranh đã tô màu.",
                active_var=var,
            )

            # Tùy chọn nâng cao: Forward Checking (cắt tỉa miền giá trị của láng giềng chưa tô)
            pruned: List[tuple[str, str]] = []
            domain_wipeout_var: Optional[str] = None
            if use_forward_checking:
                for nb in csp.get_neighbors(var):
                    if nb not in assignment and color in current_domains[nb]:
                        current_domains[nb].remove(color)
                        pruned.append((nb, color))
                        if len(current_domains[nb]) == 0:
                            domain_wipeout_var = nb
                            break

            if domain_wipeout_var is None:
                if recursive_backtrack():
                    return True
            else:
                counters["conflicts"] += 1
                record(
                    variable=domain_wipeout_var,
                    color="-",
                    result="Rejected",
                    explanation=(
                        f"Forward Checking phát hiện {domain_wipeout_var} bị cạn kiệt miền màu "
                        f"sau khi tô {var} = {color}."
                    ),
                    active_var=domain_wipeout_var,
                    conflicts=[var],
                )

            # Không tìm được lời giải ở nhánh này -> khôi phục và quay lui (Backtrack)
            for nb, removed_color in pruned:
                current_domains[nb].append(removed_color)

            if not counters["aborted"]:
                del assignment[var]
                counters["backtracks"] += 1
                record(
                    variable=var,
                    color=color,
                    result="Backtrack",
                    explanation=(
                        f"Nhánh với {var} = {color} không dẫn đến lời giải hợp lệ -> xóa màu và quay lui."
                    ),
                    active_var=var,
                )
            else:
                del assignment[var]
                return False

        return False

    solved = recursive_backtrack()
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
        record(
            variable="-",
            color="-",
            result="No Solution",
            explanation=(
                "Đã duyệt hết không gian tìm kiếm: KHÔNG TỒN TẠI cách tô hợp lệ "
                f"với {len(next(iter(csp.domains.values())))} màu cho bản đồ này."
            ),
            active_var=None,
        )

    algo_parts = ["Backtracking"]
    if use_mrv:
        algo_parts.append("MRV")
    elif variable_order == "custom":
        algo_parts.append("Demo Backtrack Order")
    elif variable_order == "degree":
        algo_parts.append("Degree Heuristic")
    else:
        algo_parts.append("Alphabetical Order")
    if use_forward_checking:
        algo_parts.append("Forward Checking")

    return SolveResult(
        status=status,
        solution=dict(assignment) if solved else {},
        steps=steps,
        total_tries=counters["tries"],
        total_conflicts=counters["conflicts"],
        total_backtracks=counters["backtracks"],
        elapsed_ms=round(elapsed_ms, 2),
        algorithm_name=" + ".join(algo_parts),
    )


def solve_csp(
    csp: MapColoringCSP,
    mode: str = "basic_degree",
    max_color_tries: int = 12000,
) -> SolveResult:
    """
    Hàm 6: solve_csp()
    Điều phối quá trình giải bài toán CSP và gọi bộ kiểm tra tính hợp lệ cuối cùng.
    """
    if mode == "basic_alpha":
        result = backtracking_search(
            csp,
            variable_order="alphabetical",
            use_mrv=False,
            use_forward_checking=False,
            max_color_tries=max_color_tries,
        )
    elif mode == "demo_backtrack":
        # Nếu đang dùng bản đồ Úc thì dùng thứ tự WA->NT->NSW->Q->SA để thấy rõ bước quay lui
        is_australia = set(AUSTRALIA_BACKTRACK_ORDER).issubset(set(csp.variables))
        result = backtracking_search(
            csp,
            variable_order="custom" if is_australia else "alphabetical",
            use_mrv=False,
            use_forward_checking=False,
            max_color_tries=max_color_tries,
            custom_order=AUSTRALIA_BACKTRACK_ORDER if is_australia else None,
        )
    elif mode == "mrv_fc":
        result = backtracking_search(
            csp,
            variable_order="degree",
            use_mrv=True,
            use_forward_checking=True,
            max_color_tries=max_color_tries,
        )
    else:
        # Mặc định: Backtracking cơ bản kết hợp sắp xếp theo bậc giảm dần (Degree)
        result = backtracking_search(
            csp,
            variable_order="degree",
            use_mrv=False,
            use_forward_checking=False,
            max_color_tries=max_color_tries,
        )

    result.validation = validate_solution(csp, result.solution)
    return result

