"""
csp.py
------
Mô hình hóa bài toán Tô màu Bản đồ Việt Nam dưới dạng
Constraint Satisfaction Problem (CSP) gồm 3 thành phần chuẩn:
1. Variables (X): Tập hợp các tỉnh/thành phố Việt Nam.
2. Domains (D): Miền màu hợp lệ cho mỗi tỉnh (mặc định: Red, Green, Blue).
3. Constraints (C): Ràng buộc nhị phân Color(A) != Color(B) với mọi cặp A, B giáp ranh.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

DEFAULT_COLORS = ["Red", "Green", "Blue"]
EXTENDED_COLORS = ["Red", "Green", "Blue", "Yellow"]

COLOR_PALETTE_HEX: Dict[str, str] = {
    "Unassigned": "#E2E8F0",
    "Red": "#EF4444",
    "Green": "#22C55E",
    "Blue": "#3B82F6",
    "Yellow": "#FACC15",
}

COLOR_LABELS_VI: Dict[str, str] = {
    "Unassigned": "Chưa tô màu",
    "Red": "Đỏ (Red)",
    "Green": "Xanh lá (Green)",
    "Blue": "Xanh dương (Blue)",
    "Yellow": "Vàng (Yellow)",
}


@dataclass
class MapColoringCSP:
    """
    Lớp biểu diễn mô hình Constraint Satisfaction Problem (CSP) cho bài toán tô màu bản đồ.

    Thuộc tính:
        variables (X): Danh sách các tỉnh/thành phố cần tô màu.
        domains (D): Từ điển ánh xạ mỗi biến X_i -> danh sách các màu có thể chọn.
        neighbors (C): Danh sách kề biểu diễn các cặp tỉnh/thành phố giáp ranh.
        constraints (C): Danh sách tường minh các cạnh ràng buộc (A, B) với A < B.
    """

    variables: List[str]
    domains: Dict[str, List[str]]
    neighbors: Dict[str, List[str]]
    constraints: List[Tuple[str, str]]

    @classmethod
    def from_adjacency(
        cls,
        provinces: List[str],
        adjacency: Dict[str, List[str]],
        colors: Optional[List[str]] = None,
    ) -> "MapColoringCSP":
        """Khởi tạo đối tượng CSP từ danh sách tỉnh và đồ thị giáp ranh."""
        color_domain = list(colors) if colors else list(DEFAULT_COLORS)
        variables = list(provinces)
        domains = {var: list(color_domain) for var in variables}
        neighbors = {var: sorted(adjacency.get(var, [])) for var in variables}

        edge_set = set()
        for u in variables:
            for v in neighbors[u]:
                if u != v:
                    edge = (u, v) if u < v else (v, u)
                    edge_set.add(edge)
        constraints = sorted(edge_set)

        return cls(
            variables=variables,
            domains=domains,
            neighbors=neighbors,
            constraints=constraints,
        )

    def get_neighbors(self, variable: str) -> List[str]:
        """
        Hàm 1: get_neighbors()
        Trả về danh sách các tỉnh/thành phố có chung đường biên giới với `variable`.
        """
        return self.neighbors.get(variable, [])

    def is_consistent(
        self,
        variable: str,
        color: str,
        assignment: Dict[str, str],
    ) -> Tuple[bool, List[str]]:
        """
        Hàm 2: is_consistent()
        Kiểm tra xem việc gán `color` cho `variable` có vi phạm ràng buộc
        Color(variable) != Color(neighbor) với các tỉnh giáp ranh đã tô màu hay không.

        Trả về:
            (True, []) nếu hợp lệ.
            (False, [danh sách tỉnh xung đột]) nếu vi phạm ràng buộc.
        """
        conflicts = [
            nb for nb in self.get_neighbors(variable)
            if assignment.get(nb) == color
        ]
        return (len(conflicts) == 0, conflicts)

    def select_unassigned_variable(
        self,
        assignment: Dict[str, str],
        current_domains: Optional[Dict[str, List[str]]] = None,
        strategy: str = "degree",
        custom_order: Optional[List[str]] = None,
    ) -> Optional[str]:
        """
        Hàm 3: select_unassigned_variable()
        Chọn một địa phương chưa được gán màu để xét tiếp theo.

        Các chiến lược hỗ trợ:
        - "custom": Chọn theo thứ tự tùy chỉnh (`custom_order`) — dùng để minh họa Backtracking rõ ràng.
        - "alphabetical": Chọn theo thứ tự bảng chữ cái (Backtracking cơ bản thuần).
        - "degree": Chọn biến có nhiều địa phương giáp ranh nhất (Degree Heuristic).
        - "mrv": Chọn biến có ít màu hợp lệ còn lại nhất (Minimum Remaining Values),
                 phá hòa bằng Degree Heuristic.
        """
        unassigned = [var for var in self.variables if var not in assignment]
        if not unassigned:
            return None

        if strategy == "custom" and custom_order:
            for var in custom_order:
                if var in unassigned:
                    return var

        if strategy == "alphabetical":
            return unassigned[0]

        if strategy == "mrv" and current_domains is not None:
            return min(
                unassigned,
                key=lambda var: (
                    len(current_domains[var]),
                    -len(self.get_neighbors(var)),
                    var,
                ),
            )

        # Mặc định: Degree Heuristic (chọn tỉnh có nhiều biên giới chung nhất trước)
        return max(
            unassigned,
            key=lambda var: (len(self.get_neighbors(var)), var),
        )

    def get_summary(self, assignment: Optional[Dict[str, str]] = None) -> dict:
        """Trả về thông số tổng quan của mô hình CSP hiện tại."""
        domain_size = len(next(iter(self.domains.values()))) if self.domains else 0
        assigned_count = len(assignment) if assignment else 0
        return {
            "num_variables": len(self.variables),
            "domain_size": domain_size,
            "num_constraints": len(self.constraints),
            "assigned_count": assigned_count,
        }

