from __future__ import annotations

import math

Point = tuple[float, float]


def cross_sign(p: Point, a: Point, b: Point) -> int:
    cross = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
    if abs(cross) < 1e-9:
        return 0
    return 1 if cross > 0 else -1


def point_line_distance(p: Point, a: Point, b: Point) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    norm = math.hypot(dx, dy)
    if norm < 1e-12:
        return math.hypot(p[0] - a[0], p[1] - a[1])
    return abs(dx * (a[1] - p[1]) - dy * (a[0] - p[0])) / norm


def side_of_line(p: Point, a: Point, b: Point, on_line_eps: float = 0.5) -> int:
    if point_line_distance(p, a, b) < on_line_eps:
        return 0
    return cross_sign(p, a, b)


def segment_intersection(p1: Point, p2: Point, a: Point, b: Point, eps: float = 1e-9):
    rx, ry = p2[0] - p1[0], p2[1] - p1[1]
    sx, sy = b[0] - a[0], b[1] - a[1]
    denom = rx * sy - ry * sx
    if abs(denom) < 1e-12:
        return None
    qx, qy = a[0] - p1[0], a[1] - p1[1]
    t = (qx * sy - qy * sx) / denom
    u = (qx * ry - qy * rx) / denom
    if -eps <= t <= 1 + eps and -eps <= u <= 1 + eps:
        return t, u
    return None


def point_on_segment(p: Point, a: Point, b: Point, eps: float = 1e-6) -> bool:
    if point_line_distance(p, a, b) > eps:
        return False
    return (
        min(a[0], b[0]) - eps <= p[0] <= max(a[0], b[0]) + eps
        and min(a[1], b[1]) - eps <= p[1] <= max(a[1], b[1]) + eps
    )


def point_in_polygon(p: Point, polygon: list[Point]) -> bool:
    n = len(polygon)
    if n < 3:
        return False
    for i in range(n):
        if point_on_segment(p, polygon[i], polygon[(i + 1) % n]):
            return True
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if (yi > p[1]) != (yj > p[1]):
            x_cross = xi + (p[1] - yi) * (xj - xi) / (yj - yi)
            if x_cross > p[0]:
                inside = not inside
        j = i
    return inside
