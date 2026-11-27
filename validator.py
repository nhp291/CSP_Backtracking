"""
validator.py
------------
Kiểm tra tính toàn vẹn dữ liệu bản đồ và xác nhận lời giải cuối cùng của bài toán CSP.
Chỉ kết luận VALID khi toàn bộ địa phương được tô màu hợp lệ và mọi cặp giáp ranh
đều có màu khác nhau.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from csp import MapColoringCSP


@dataclass
class ValidationResult:
    """Kết quả kiểm tra lời giải CSP."""

    is_valid: bool
    status_label: str  # "VALID" | "INVALID"
    total_variables: int
    assigned_variables: int
    total_constraints: int
    satisfied_constraints: int
    unassigned_list: List[str] = field(default_factory=list)
    invalid_color_assignments: List[Tuple[str, str]] = field(default_factory=list)
    violations: List[Tuple[str, str, str]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    summary_message: str = ""


def validate_solution(
    csp: MapColoringCSP,
    assignment: Dict[str, str],
    map_warnings: List[str] | None = None,
) -> ValidationResult:
    """
    Hàm 5: validate_solution()
    Kiểm tra toàn bộ kết quả tô màu trên tất cả biến và tất cả cặp giáp ranh.

    Quy tắc:
    - Nếu dữ liệu bản đồ thiếu quan hệ giáp ranh hoặc có cảnh báo cấu trúc -> cảnh báo.
    - Mọi biến trong X phải được gán màu thuộc miền D.
    - Với từng cặp (A, B) trong C: nếu Color(A) == Color(B) -> INVALID.
    - Chỉ trả về VALID khi tất cả biến đã gán và 0 vi phạm ràng buộc.
    """
    warnings = list(map_warnings) if map_warnings else []

    if len(csp.variables) == 0 or len(csp.constraints) == 0:
        warnings.append("Dữ liệu bản đồ rỗng hoặc thiếu quan hệ giáp ranh.")
        return ValidationResult(
            is_valid=False,
            status_label="INVALID",
            total_variables=len(csp.variables),
            assigned_variables=len(assignment),
            total_constraints=len(csp.constraints),
            satisfied_constraints=0,
            warnings=warnings,
            summary_message="Không thể xác nhận hợp lệ do thiếu dữ liệu bản đồ hoặc ràng buộc.",
        )

    unassigned_list = [var for var in csp.variables if var not in assignment]
    invalid_colors: List[Tuple[str, str]] = []
    for var, color in assignment.items():
        if var in csp.domains and color not in csp.domains[var]:
            invalid_colors.append((var, color))

    violations: List[Tuple[str, str, str]] = []
    satisfied = 0

    for u, v in csp.constraints:
        cu = assignment.get(u)
        cv = assignment.get(v)
        if cu is not None and cv is not None:
            if cu == cv:
                violations.append((u, v, cu))
            else:
                satisfied += 1

    is_complete = len(unassigned_list) == 0 and len(invalid_colors) == 0
    no_violations = len(violations) == 0
    is_valid = is_complete and no_violations and len(warnings) == 0

    if is_valid:
        summary = (
            f"VALID: Tất cả {len(csp.variables)}/{len(csp.variables)} địa phương đã được tô màu "
            f"và {satisfied}/{len(csp.constraints)} ràng buộc biên giới đều được thỏa mãn."
        )
    elif len(violations) > 0:
        summary = (
            f"INVALID: Phát hiện {len(violations)} cặp tỉnh giáp ranh bị trùng màu."
        )
    elif unassigned_list:
        summary = (
            f"INVALID: Còn {len(unassigned_list)}/{len(csp.variables)} địa phương chưa được tô màu."
        )
    else:
        summary = "INVALID: Lời giải không hợp lệ hoặc dữ liệu bản đồ có cảnh báo toàn vẹn."

    return ValidationResult(
        is_valid=is_valid,
        status_label="VALID" if is_valid else "INVALID",
        total_variables=len(csp.variables),
        assigned_variables=len(assignment),
        total_constraints=len(csp.constraints),
        satisfied_constraints=satisfied,
        unassigned_list=unassigned_list,
        invalid_color_assignments=invalid_colors,
        violations=violations,
        warnings=warnings,
        summary_message=summary,
    )

