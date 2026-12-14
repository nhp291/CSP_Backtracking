"""
csp.py
------
Phần 4: Mô hình hóa bài toán Tô màu Bản đồ (Map Coloring) dưới dạng
Constraint Satisfaction Problem (CSP) gồm 3 thành phần chuẩn (X, D, C):
  1. Variables (X): Tập hợp các địa phương (tỉnh/thành phố hoặc bang) cần tô màu.
  2. Domains (D): Miền giá trị màu hợp lệ cho mỗi biến (ví dụ: Red, Green, Blue[, Yellow]).
  3. Constraints (C): Ràng buộc nhị phân Color(Xi) != Color(Xj) với mọi cặp Xi, Xj giáp ranh.

Đồng thời cài đặt các heuristic chọn biến và chọn giá trị chuẩn trong AI (AIMA):
  - MRV (Minimum Remaining Values): Chọn biến có ít màu hợp lệ còn lại nhất.
  - Degree Heuristic: Chọn biến có nhiều láng giềng chưa gán màu nhất (làm chính hoặc phá hòa MRV).
  - LCV (Least Constraining Value): Sắp xếp màu theo thứ tự ít loại bỏ lựa chọn của láng giềng nhất.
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

    3 thành phần chuẩn của CSP = (X, D, C):
        - variables (X): Danh sách các tỉnh/thành phố cần tô màu.
        - domains (D): Từ điển ánh xạ mỗi biến Xi -> danh sách các màu có thể chọn.
        - neighbors & constraints (C):
            + neighbors: Danh sách kề biểu diễn đồ thị ràng buộc (Constraint Graph).
            + constraints: Danh sách tường minh các cặp cạnh vô hướng (A, B) với A < B.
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
        """Khởi tạo đối tượng CSP (X, D, C) từ danh sách địa phương và đồ thị giáp ranh."""
        color_domain = list(colors) if colors else list(DEFAULT_COLORS)
        variables = list(provinces)
        domains = {var: list(color_domain) for var in variables}
        neighbors = {var: sorted(adjacency.get(var, [])) for var in variables}

        # Xây dựng tập cạnh ràng buộc vô hướng (u, v) không trùng lặp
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

    # ------------------------------------------------------------------
    # CÁC HÀM THAO TÁC RÀNG BUỘC (CONSTRAINTS - C)
    # ------------------------------------------------------------------
    def get_neighbors(self, variable: str) -> List[str]:
        """Trả về danh sách các địa phương có chung đường biên giới với `variable`."""
        return self.neighbors.get(variable, [])

    def get_arcs(self) -> List[Tuple[str, str]]:
        """
        Trả về toàn bộ danh sách cung có hướng (Xi, Xj) tương ứng với các ràng buộc nhị phân.
        Mỗi cạnh vô hướng (A, B) tạo ra 2 cung có hướng (A, B) và (B, A) dùng cho thuật toán AC-3.
        """
        arcs: List[Tuple[str, str]] = []
        for var in self.variables:
            for nb in self.get_neighbors(var):
                arcs.append((var, nb))
        return arcs

    def check_constraint(
        self,
        var_a: str,
        color_a: str,
        var_b: str,
        color_b: str,
    ) -> bool:
        """
        Hàm kiểm tra ràng buộc nhị phân cơ bản giữa 2 biến:
        Với bài toán tô màu bản đồ, ràng buộc là Color(var_a) != Color(var_b).
        """
        if var_a == var_b:
            return True
        return color_a != color_b

    def is_consistent(
        self,
        variable: str,
        color: str,
        assignment: Dict[str, str],
    ) -> Tuple[bool, List[str]]:
        """
        Kiểm tra việc gán `variable = color` có thỏa mãn ràng buộc
        Color(variable) != Color(neighbor) với mọi láng giềng đã được gán màu hay không.

        Trả về:
            (True, []) nếu hoàn toàn hợp lệ.
            (False, [danh sách láng giềng xung đột]) nếu có vi phạm ràng buộc.
        """
        conflicts = [
            nb
            for nb in self.get_neighbors(variable)
            if nb in assignment and not self.check_constraint(variable, color, nb, assignment[nb])
        ]
        return (len(conflicts) == 0, conflicts)

    # ------------------------------------------------------------------
    # HEURISTIC CHỌN BIẾN (VARIABLE ORDERING: MRV & DEGREE HEURISTIC)
    # ------------------------------------------------------------------
    def _count_remaining_legal_values(
        self,
        variable: str,
        assignment: Dict[str, str],
        current_domains: Dict[str, List[str]],
        domains_pruned: bool,
    ) -> int:
        """
        Đếm số giá trị màu hợp lệ còn lại của `variable`.
        - Nếu đang dùng FC/MAC (`domains_pruned=True`): mọi giá trị trong `current_domains[variable]`
          đều đã nhất quán với các biến đã gán -> chỉ cần lấy `len(current_domains[variable])` (O(1)).
        - Nếu chạy Pure Backtracking (`domains_pruned=False`): miền chưa bị cắt tỉa nên phải
          lọc trực tiếp các màu không trùng với láng giềng đã gán.
        """
        if domains_pruned:
            return len(current_domains[variable])
        assigned_neighbor_colors = {
            assignment[nb] for nb in self.get_neighbors(variable) if nb in assignment
        }
        return sum(1 for c in current_domains[variable] if c not in assigned_neighbor_colors)

    def _unassigned_degree(self, variable: str, assignment: Dict[str, str]) -> int:
        """Đếm số láng giềng CHƯA được gán màu của `variable` (chuẩn Degree Heuristic trong AIMA)."""
        return sum(1 for nb in self.get_neighbors(variable) if nb not in assignment)

    def select_unassigned_variable(
        self,
        assignment: Dict[str, str],
        current_domains: Optional[Dict[str, List[str]]] = None,
        use_mrv: bool = False,
        use_degree: bool = False,
        strategy: Optional[str] = None,
        custom_order: Optional[List[str]] = None,
        domains_pruned: bool = False,
    ) -> Optional[str]:
        """
        Chọn biến chưa gán tiếp theo để thử tô màu.

        Thứ tự ưu tiên:
        1. Nếu `strategy == "custom"` và có `custom_order` (và không bật MRV/Degree):
           chọn theo thứ tự định sẵn (phục vụ minh họa nhánh quay lui trên lớp).
        2. Nếu bật `use_mrv` (Minimum Remaining Values / Fail-first):
           chọn biến có số màu hợp lệ còn lại nhỏ nhất.
           - Nếu đồng thời bật `use_degree`: phá hòa bằng biến có nhiều láng giềng chưa gán nhất.
        3. Nếu chỉ bật `use_degree` (Degree Heuristic):
           chọn biến có số láng giềng chưa gán lớn nhất (phá hòa theo tổng bậc, rồi tên A-Z).
        4. Mặc định (Pure Backtracking thuần): chọn biến đầu tiên chưa gán theo thứ tự A-Z.
        """
        unassigned = [var for var in self.variables if var not in assignment]
        if not unassigned:
            return None

        # Tương thích ngược với tham số `strategy` ở phiên bản cũ
        effective_mrv = use_mrv or (strategy == "mrv")
        effective_degree = use_degree or (strategy == "degree")

        if strategy == "custom" and custom_order and not effective_mrv and not effective_degree:
            for var in custom_order:
                if var in unassigned:
                    return var

        domains_ref = current_domains if current_domains is not None else self.domains

        if effective_mrv:
            # MRV: ưu tiên biến có ít giá trị hợp lệ còn lại nhất;
            # nếu bật Degree Heuristic thì phá hòa bằng bậc chưa gán lớn nhất (dấu trừ để dùng min)
            return min(
                unassigned,
                key=lambda var: (
                    self._count_remaining_legal_values(var, assignment, domains_ref, domains_pruned),
                    -self._unassigned_degree(var, assignment) if effective_degree else 0,
                    -len(self.get_neighbors(var)) if effective_degree else 0,
                    var,
                ),
            )

        if effective_degree:
            # Degree Heuristic: ưu tiên biến ràng buộc với nhiều biến chưa gán nhất
            return max(
                unassigned,
                key=lambda var: (
                    self._unassigned_degree(var, assignment),
                    len(self.get_neighbors(var)),
                    var,
                ),
            )

        # Mặc định: thứ tự bảng chữ cái (Alphabetical)
        return unassigned[0]

    # ------------------------------------------------------------------
    # HEURISTIC SẮP XẾP GIÁ TRỊ (VALUE ORDERING: LCV)
    # ------------------------------------------------------------------
    def order_domain_values(
        self,
        variable: str,
        assignment: Dict[str, str],
        current_domains: Dict[str, List[str]],
        use_lcv: bool = False,
    ) -> List[str]:
        """
        Trả về danh sách các màu cần thử cho `variable`.

        - Nếu `use_lcv=False`: giữ nguyên thứ tự miền màu gốc (Red -> Green -> Blue [-> Yellow]).
        - Nếu `use_lcv=True` (Least Constraining Value - Giá trị ít ràng buộc nhất):
          Ưu tiên chọn màu làm mất ít lựa chọn nhất trong miền giá trị của các láng giềng
          chưa được gán màu -> tăng xác suất tìm được lời giải sớm mà không phải quay lui.
        """
        values = list(current_domains[variable])
        if not use_lcv or len(values) <= 1:
            return values

        unassigned_neighbors = [
            nb for nb in self.get_neighbors(variable) if nb not in assignment
        ]

        def ruled_out_count(color: str) -> int:
            """Đếm tổng số giá trị sẽ bị loại bỏ khỏi miền của các láng giềng chưa gán."""
            return sum(1 for nb in unassigned_neighbors if color in current_domains[nb])

        # Python sort là ổn định (stable), nên khi hòa sẽ giữ nguyên thứ tự màu ban đầu
        return sorted(values, key=ruled_out_count)

    # ------------------------------------------------------------------
    # THÔNG SỐ TỔNG QUAN MÔ HÌNH CSP
    # ------------------------------------------------------------------
    def get_summary(self, assignment: Optional[Dict[str, str]] = None) -> dict:
        """Trả về thông số tổng quan của mô hình CSP hiện tại."""
        domain_size = len(next(iter(self.domains.values()))) if self.domains else 0
        assigned_count = len(assignment) if assignment else 0
        return {
            "num_variables": len(self.variables),
            "domain_size": domain_size,
            "num_constraints": len(self.constraints),
            "num_directed_arcs": len(self.constraints) * 2,
            "assigned_count": assigned_count,
        }
