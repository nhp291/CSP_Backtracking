"""
propagation.py

"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Iterable, List, Optional, Tuple

from csp import MapColoringCSP

# Danh sách các cặp (biến, màu_bị_loại) để ghi nhận vết cắt tỉa và hoàn tác khi quay lui
PrunedList = List[Tuple[str, str]]


@dataclass
class PropagationResult:
    """
    Kết quả trả về của một bước lan truyền ràng buộc (FC, AC-3, hoặc MAC).

    Thuộc tính:
        consistent: True nếu không có biến nào bị rỗng miền; False nếu phát hiện Domain Wipeout.
        pruned: Danh sách (var, color) bị cắt tỉa khỏi miền của các biến CHƯA gán
                (dùng để đếm metric `pruned_values` và hiển thị giải thích).
        restore_list: Toàn bộ cặp (var, color) cần hoàn tác khi quay lui
                      (bao gồm cả việc thu hẹp tạm thời miền của chính biến vừa gán trong MAC).
        wipeout_var: Tên biến bị rỗng miền giá trị (nếu `consistent == False`).
        cause_var: Biến láng giềng trực tiếp gây ra việc rỗng miền (dùng để tô nổi bật trên bản đồ).
        revisions: Số lần gọi hàm `revise(Xi, Xj)` trong AC-3 / MAC.
    """

    consistent: bool
    pruned: PrunedList = field(default_factory=list)
    restore_list: PrunedList = field(default_factory=list)
    wipeout_var: Optional[str] = None
    cause_var: Optional[str] = None
    revisions: int = 0


def restore_domains(
    current_domains: Dict[str, List[str]],
    restore_list: PrunedList,
    value_order: Optional[Dict[str, int]] = None,
) -> None:
    """
    Hoàn tác các giá trị đã bị cắt tỉa khỏi `current_domains` khi thuật toán quay lui.

    Thay vì sao chép toàn bộ từ điển miền (`copy.deepcopy`) ở mỗi mức đệ quy,
    hàm này chỉ khôi phục đúng các phần tử đã bị loại trong bước suy luận vừa rồi (O(k)).
    Nếu có `value_order`, giữ nguyên thứ tự màu ban đầu của các biến vừa khôi phục để đảm bảo
    thứ tự thử giá trị nhất quán khi so sánh công bằng giữa Pure Backtracking, FC và MAC.
    """
    touched_vars = set()
    for var, color in reversed(restore_list):
        current_domains[var].append(color)
        if value_order is not None:
            touched_vars.add(var)

    if value_order is not None:
        for var in touched_vars:
            current_domains[var].sort(key=lambda c: value_order.get(c, 0))


def forward_checking(
    csp: MapColoringCSP,
    var: str,
    color: str,
    assignment: Dict[str, str],
    current_domains: Dict[str, List[str]],
) -> PropagationResult:
    """
    Thuật toán Forward Checking (FC).

    Ý tưởng:
      - Sau khi gán `var = color`, duyệt qua từng tỉnh láng giềng `nb` chưa được tô màu.
      - Nếu `color` đang nằm trong miền giá trị `current_domains[nb]`, xóa `color` khỏi miền đó
        và lưu `(nb, color)` vào danh sách `pruned`.
      - Nếu miền của `nb` trở thành rỗng (`len == 0`) -> phát hiện xung đột sớm (Domain Wipeout)
        và dừng ngay để Backtracking quay lui mà không cần đi sâu hơn.
    """
    pruned: PrunedList = []

    for nb in csp.get_neighbors(var):
        if nb in assignment:
            continue
        if color in current_domains[nb]:
            current_domains[nb].remove(color)
            pruned.append((nb, color))
            if len(current_domains[nb]) == 0:
                return PropagationResult(
                    consistent=False,
                    pruned=pruned,
                    restore_list=list(pruned),
                    wipeout_var=nb,
                    cause_var=var,
                    revisions=0,
                )

    return PropagationResult(
        consistent=True,
        pruned=pruned,
        restore_list=list(pruned),
        revisions=0,
    )


def revise(
    csp: MapColoringCSP,
    xi: str,
    xj: str,
    current_domains: Dict[str, List[str]],
    pruned: PrunedList,
) -> bool:
    """
    Hàm REVISE(csp, Xi, Xj) chuẩn trong thuật toán AC-3.

    Kiểm tra tính nhất quán cung (Xi -> Xj):
      - Với mỗi giá trị `x` trong miền D(Xi):
        Nếu KHÔNG tồn tại bất kỳ giá trị `y` nào trong miền D(Xj) thỏa mãn ràng buộc
        `csp.check_constraint(xi, x, xj, y)` (tức `x != y` với bài toán tô màu bản đồ),
        thì `x` chắc chắn không thể xuất hiện trong lời giải -> xóa `x` khỏi D(Xi)
        và ghi nhận `(xi, x)` vào `pruned`.

    Trả về:
        True nếu có ít nhất một giá trị bị xóa khỏi D(Xi), ngược lại False.
    """
    revised = False
    domain_xj = current_domains[xj]

    # Duyệt trên bản sao danh sách nhỏ (<= 4 màu) để xóa an toàn trên current_domains[xi]
    for x in list(current_domains[xi]):
        has_support = any(
            csp.check_constraint(xi, x, xj, y) for y in domain_xj
        )
        if not has_support:
            current_domains[xi].remove(x)
            pruned.append((xi, x))
            revised = True

    return revised


def ac3(
    csp: MapColoringCSP,
    current_domains: Dict[str, List[str]],
    queue: Optional[Iterable[Tuple[str, str]]] = None,
    assignment: Optional[Dict[str, str]] = None,
) -> PropagationResult:
    """
    Thuật toán AC-3 (Arc Consistency 3) sử dụng hàng đợi `collections.deque`.

    Quy trình:
      1. Khởi tạo hàng đợi `arc_queue`:
         - Nếu `queue is None`: nạp toàn bộ các cung có hướng (Xi, Xj) của đồ thị CSP.
         - Nếu có `queue` truyền vào (trường hợp MAC): chỉ nạp tập cung chịu ảnh hưởng.
      2. Lặp khi `arc_queue` còn phần tử:
         - Lấy cung `(xi, xj) = arc_queue.popleft()`.
         - Gọi `revise(csp, xi, xj, current_domains, pruned)`.
         - Nếu D(xi) bị thu hẹp:
             + Nếu D(xi) rỗng -> lập tức kết luận không nhất quán (Domain Wipeout).
             + Ngược lại, với mọi láng giềng `xk` của `xi` (khác `xj` và chưa gán nếu
               đang chạy trong MAC), thêm cung `(xk, xi)` vào hàng đợi để tiếp tục lan truyền.
    """
    arc_queue: Deque[Tuple[str, str]] = (
        deque(csp.get_arcs()) if queue is None else deque(queue)
    )
    # Tập phụ giúp tránh đẩy trùng cung đang chờ sẵn trong hàng đợi (giảm số lần revise thừa)
    in_queue = set(arc_queue)

    pruned: PrunedList = []
    revisions = 0

    while arc_queue:
        xi, xj = arc_queue.popleft()
        in_queue.discard((xi, xj))
        revisions += 1

        if revise(csp, xi, xj, current_domains, pruned):
            if len(current_domains[xi]) == 0:
                return PropagationResult(
                    consistent=False,
                    pruned=pruned,
                    restore_list=list(pruned),
                    wipeout_var=xi,
                    cause_var=xj,
                    revisions=revisions,
                )

            # Lan truyền sự thay đổi của D(xi) tới các láng giềng xk của xi
            for xk in csp.get_neighbors(xi):
                if xk == xj:
                    continue
                if assignment is not None and xk in assignment:
                    continue
                arc = (xk, xi)
                if arc not in in_queue:
                    arc_queue.append(arc)
                    in_queue.add(arc)

    return PropagationResult(
        consistent=True,
        pruned=pruned,
        restore_list=list(pruned),
        revisions=revisions,
    )


def mac(
    csp: MapColoringCSP,
    var: str,
    color: str,
    assignment: Dict[str, str],
    current_domains: Dict[str, List[str]],
) -> PropagationResult:
    """
    Thuật toán MAC (Maintaining Arc Consistency) sau bước gán `var = color`.

    Quy trình:
      1. Thu hẹp tạm thời miền giá trị của chính biến vừa gán: `D(var) = [color]`.
         Các màu còn lại của `var` được lưu vào `self_pruned` để hoàn tác khi quay lui
         (không tính vào chỉ số `pruned_values` của láng giềng để so sánh công bằng với FC).
      2. Khởi tạo hàng đợi AC-3 gồm tất cả các cung `(nb, var)` với `nb` là láng giềng
         chưa được gán màu của `var`.
      3. Chạy `ac3(...)` để lan truyền ràng buộc dây chuyền trên toàn đồ thị các biến chưa gán.
         - Ví dụ trên bản đồ 34 tỉnh Việt Nam với 3 màu, khi miền của một tỉnh giảm còn 1 màu,
           AC-3 lập tức kéo theo việc xóa màu đó ở các tỉnh kế tiếp trong chu trình bánh xe lẻ
           và phát hiện mâu thuẫn chỉ sau vài phép gán.
    """
    # Bước 1: Ghi nhận và thu hẹp miền của biến vừa gán về đúng 1 giá trị [color]
    self_pruned: PrunedList = [
        (var, val) for val in current_domains[var] if val != color
    ]
    current_domains[var] = [color]

    # Bước 2: Nạp các cung hướng về `var` từ các láng giềng chưa gán
    initial_arcs = [
        (nb, var) for nb in csp.get_neighbors(var) if nb not in assignment
    ]

    # Bước 3: Chạy AC-3 lan truyền từ tập cung khởi tạo
    ac3_result = ac3(
        csp=csp,
        current_domains=current_domains,
        queue=initial_arcs,
        assignment=assignment,
    )

    # Danh sách hoàn tác đầy đủ = các màu loại của chính `var` + các màu bị AC-3 cắt tỉa ở biến khác
    full_restore_list: PrunedList = self_pruned + ac3_result.pruned

    return PropagationResult(
        consistent=ac3_result.consistent,
        pruned=ac3_result.pruned,
        restore_list=full_restore_list,
        wipeout_var=ac3_result.wipeout_var,
        cause_var=ac3_result.cause_var,
        revisions=ac3_result.revisions,
    )
