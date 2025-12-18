#!/usr/bin/env python3
"""
Santa 2025 - Christmas Tree Packing Challenge Solver (OPTIMIZED)
================================================================
High-performance solver with Numba acceleration and intelligent caching.
"""

import numpy as np
from numpy import float64
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass, field
import multiprocessing as mp
import csv
import sys

try:
    from numba import njit, prange
    from numba.typed import List as NumbaList
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator if not callable(args[0]) else args[0]
    prange = range

# Shapely only for validation
from shapely.geometry import Polygon
from shapely.affinity import rotate, translate

# =============================================================================
# TREE VERTICES (adjust for actual challenge)
# =============================================================================

TREE_VERTICES = np.array([
    [0.0, 1.0],
    [-0.3, 0.4],
    [-0.15, 0.4],
    [-0.4, -0.2],
    [-0.2, -0.2],
    [-0.5, -0.8],
    [-0.15, -0.8],
    [-0.15, -1.0],
    [0.15, -1.0],
    [0.15, -0.8],
    [0.5, -0.8],
    [0.2, -0.2],
    [0.4, -0.2],
    [0.15, 0.4],
    [0.3, 0.4],
], dtype=float64)

# =============================================================================
# NUMBA-ACCELERATED GEOMETRY
# =============================================================================

@njit(cache=True)
def rotate_points(points: np.ndarray, angle_rad: float64,
                  cx: float64, cy: float64) -> np.ndarray:
    """Rotate points around center."""
    cos_a = np.cos(angle_rad)
    sin_a = np.sin(angle_rad)
    n = points.shape[0]
    result = np.empty((n, 2), dtype=float64)
    for i in range(n):
        dx = points[i, 0] - cx
        dy = points[i, 1] - cy
        result[i, 0] = cx + dx * cos_a - dy * sin_a
        result[i, 1] = cy + dx * sin_a + dy * cos_a
    return result

@njit(cache=True)
def transform_points(points: np.ndarray, x: float64, y: float64,
                     angle_rad: float64, cx: float64, cy: float64) -> np.ndarray:
    """Rotate and translate points in one pass."""
    cos_a = np.cos(angle_rad)
    sin_a = np.sin(angle_rad)
    n = points.shape[0]
    result = np.empty((n, 2), dtype=float64)
    for i in range(n):
        dx = points[i, 0] - cx
        dy = points[i, 1] - cy
        result[i, 0] = x + dx * cos_a - dy * sin_a
        result[i, 1] = y + dx * sin_a + dy * cos_a
    return result

@njit(cache=True)
def get_bbox(points: np.ndarray) -> Tuple[float64, float64, float64, float64]:
    """Get bounding box of points."""
    min_x = points[0, 0]
    max_x = points[0, 0]
    min_y = points[0, 1]
    max_y = points[0, 1]
    for i in range(1, points.shape[0]):
        if points[i, 0] < min_x:
            min_x = points[i, 0]
        if points[i, 0] > max_x:
            max_x = points[i, 0]
        if points[i, 1] < min_y:
            min_y = points[i, 1]
        if points[i, 1] > max_y:
            max_y = points[i, 1]
    return min_x, min_y, max_x, max_y

@njit(cache=True)
def bbox_overlap(b1: Tuple[float64, float64, float64, float64],
                 b2: Tuple[float64, float64, float64, float64]) -> bool:
    """Check if two bounding boxes overlap."""
    return not (b1[2] < b2[0] or b2[2] < b1[0] or
                b1[3] < b2[1] or b2[3] < b1[1])

@njit(cache=True)
def point_in_polygon(px: float64, py: float64, poly: np.ndarray) -> bool:
    """Ray casting algorithm for point-in-polygon."""
    n = poly.shape[0]
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i, 0], poly[i, 1]
        xj, yj = poly[j, 0], poly[j, 1]
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside

@njit(cache=True)
def segments_intersect(p1: np.ndarray, p2: np.ndarray,
                       p3: np.ndarray, p4: np.ndarray) -> bool:
    """Check if line segments p1-p2 and p3-p4 intersect."""
    def ccw(A, B, C):
        return (C[1] - A[1]) * (B[0] - A[0]) > (B[1] - A[1]) * (C[0] - A[0])
    return (ccw(p1, p3, p4) != ccw(p2, p3, p4)) and (ccw(p1, p2, p3) != ccw(p1, p2, p4))

@njit(cache=True)
def polygons_intersect(poly1: np.ndarray, poly2: np.ndarray) -> bool:
    """Check if two polygons intersect (edges cross or one contains other)."""
    n1 = poly1.shape[0]
    n2 = poly2.shape[0]

    # Check edge intersections
    for i in range(n1):
        p1 = poly1[i]
        p2 = poly1[(i + 1) % n1]
        for j in range(n2):
            p3 = poly2[j]
            p4 = poly2[(j + 1) % n2]
            if segments_intersect(p1, p2, p3, p4):
                return True

    # Check if one polygon contains a point of the other
    if point_in_polygon(poly1[0, 0], poly1[0, 1], poly2):
        return True
    if point_in_polygon(poly2[0, 0], poly2[0, 1], poly1):
        return True

    return False

@njit(cache=True)
def polygon_area(poly: np.ndarray) -> float64:
    """Shoelace formula for polygon area."""
    n = poly.shape[0]
    area = 0.0
    j = n - 1
    for i in range(n):
        area += (poly[j, 0] + poly[i, 0]) * (poly[j, 1] - poly[i, 1])
        j = i
    return abs(area) / 2.0

@njit(cache=True)
def compute_overlap_penalty(poly1: np.ndarray, poly2: np.ndarray,
                            bbox1: Tuple, bbox2: Tuple) -> float64:
    """Fast overlap penalty computation."""
    # Quick bbox rejection
    if not bbox_overlap(bbox1, bbox2):
        return 0.0

    # Check actual intersection
    if not polygons_intersect(poly1, poly2):
        return 0.0

    # Estimate overlap by bbox intersection area (fast approximation)
    ox1 = max(bbox1[0], bbox2[0])
    oy1 = max(bbox1[1], bbox2[1])
    ox2 = min(bbox1[2], bbox2[2])
    oy2 = min(bbox1[3], bbox2[3])

    if ox2 > ox1 and oy2 > oy1:
        return (ox2 - ox1) * (oy2 - oy1)
    return 0.01  # Small penalty for edge-only intersection

@njit(cache=True)
def compute_boundary_penalty(bbox: Tuple, half_s: float64) -> float64:
    """Compute penalty for boundary violation."""
    penalty = 0.0
    if bbox[0] < -half_s:
        penalty += (-half_s - bbox[0]) ** 2
    if bbox[2] > half_s:
        penalty += (bbox[2] - half_s) ** 2
    if bbox[1] < -half_s:
        penalty += (-half_s - bbox[1]) ** 2
    if bbox[3] > half_s:
        penalty += (bbox[3] - half_s) ** 2
    return penalty

# =============================================================================
# BATCH COMPUTATION FOR EFFICIENCY
# =============================================================================

@njit(cache=True, parallel=True)
def compute_all_transforms(base_vertices: np.ndarray, cx: float64, cy: float64,
                           positions: np.ndarray) -> np.ndarray:
    """Compute all tree transforms in parallel."""
    n_trees = positions.shape[0]
    n_verts = base_vertices.shape[0]
    result = np.empty((n_trees, n_verts, 2), dtype=float64)

    for i in prange(n_trees):
        x, y, theta = positions[i, 0], positions[i, 1], positions[i, 2]
        angle_rad = theta * np.pi / 180.0
        result[i] = transform_points(base_vertices, x, y, angle_rad, cx, cy)

    return result

@njit(cache=True)
def compute_all_bboxes(all_polys: np.ndarray) -> np.ndarray:
    """Compute bounding boxes for all polygons."""
    n = all_polys.shape[0]
    bboxes = np.empty((n, 4), dtype=float64)
    for i in range(n):
        bbox = get_bbox(all_polys[i])
        bboxes[i, 0] = bbox[0]
        bboxes[i, 1] = bbox[1]
        bboxes[i, 2] = bbox[2]
        bboxes[i, 3] = bbox[3]
    return bboxes

@njit(cache=True)
def compute_total_energy(all_polys: np.ndarray, bboxes: np.ndarray,
                         half_s: float64, side_sq: float64,
                         lambda_pen: float64) -> Tuple[float64, float64, float64]:
    """Compute total energy for packing state."""
    n = all_polys.shape[0]
    total_overlap = 0.0
    total_boundary = 0.0

    # Boundary violations
    for i in range(n):
        bbox_i = (bboxes[i, 0], bboxes[i, 1], bboxes[i, 2], bboxes[i, 3])
        total_boundary += compute_boundary_penalty(bbox_i, half_s)

    # Pairwise overlaps
    for i in range(n):
        bbox_i = (bboxes[i, 0], bboxes[i, 1], bboxes[i, 2], bboxes[i, 3])
        for j in range(i + 1, n):
            bbox_j = (bboxes[j, 0], bboxes[j, 1], bboxes[j, 2], bboxes[j, 3])
            total_overlap += compute_overlap_penalty(all_polys[i], all_polys[j],
                                                     bbox_i, bbox_j)

    energy = side_sq + lambda_pen * (total_overlap + total_boundary)
    return energy, total_overlap, total_boundary

@njit(cache=True)
def compute_single_tree_energy(tree_idx: int, all_polys: np.ndarray,
                               bboxes: np.ndarray, half_s: float64,
                               lambda_pen: float64) -> Tuple[float64, float64]:
    """Compute energy contribution from a single tree (for incremental updates)."""
    n = all_polys.shape[0]
    overlap = 0.0
    boundary = 0.0

    bbox_i = (bboxes[tree_idx, 0], bboxes[tree_idx, 1],
              bboxes[tree_idx, 2], bboxes[tree_idx, 3])

    boundary = compute_boundary_penalty(bbox_i, half_s)

    for j in range(n):
        if j != tree_idx:
            bbox_j = (bboxes[j, 0], bboxes[j, 1], bboxes[j, 2], bboxes[j, 3])
            overlap += compute_overlap_penalty(all_polys[tree_idx], all_polys[j],
                                               bbox_i, bbox_j)

    return overlap, boundary

# =============================================================================
# SOLVER
# =============================================================================

@dataclass
class SolverConfig:
    max_iterations: int = 200_000
    initial_temp: float = 5.0
    final_temp: float = 0.0001
    lambda_initial: float = 500.0
    lambda_final: float = 50000.0
    perturb_xy: float = 0.15
    perturb_theta: float = 10.0
    shrink_interval: int = 2000
    shrink_factor: float = 0.998
    num_workers: int = -1


class FastTreePacker:
    """Optimized tree packer using Numba-accelerated operations."""

    def __init__(self, vertices: np.ndarray, config: SolverConfig):
        self.vertices = vertices.astype(float64)
        self.config = config
        self.centroid = np.array([vertices[:, 0].mean(), vertices[:, 1].mean()], dtype=float64)
        self.tree_area = polygon_area(vertices)
        self.rng = np.random.default_rng()

        # Pre-compute rotated vertices for common angles
        self.rotated_cache: Dict[int, np.ndarray] = {}
        for angle in range(0, 360, 1):
            rad = np.radians(angle)
            self.rotated_cache[angle] = rotate_points(
                vertices, rad, self.centroid[0], self.centroid[1]
            )

    def _estimate_side(self, n: int) -> float:
        """Estimate initial side length - generous to ensure validity."""
        bbox = get_bbox(self.vertices)
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        # Special cases for small n
        if n == 1:
            return max(w, h) * 1.05
        elif n <= 4:
            return max(w, h) * np.sqrt(n) * 1.1
        # General case
        return np.sqrt(n) * max(w, h) * 1.1

    def _init_small_n(self, n: int) -> Tuple[float, np.ndarray]:
        """Specialized initialization for small n with tight packing."""
        bbox = get_bbox(self.vertices)
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]

        # Get actual bounds when tree is at origin (accounting for centroid offset)
        test_pos = np.array([[0.0, 0.0, 0.0]], dtype=float64)
        polys = compute_all_transforms(self.vertices, self.centroid[0], self.centroid[1], test_pos)
        actual_bbox = get_bbox(polys[0])
        actual_w = actual_bbox[2] - actual_bbox[0]
        actual_h = actual_bbox[3] - actual_bbox[1]
        max_extent = max(abs(actual_bbox[0]), abs(actual_bbox[1]),
                        abs(actual_bbox[2]), abs(actual_bbox[3]))

        if n == 1:
            # Single tree at center - need side = 2 * max_extent
            return 2 * max_extent * 1.01, np.array([[0.0, 0.0, 0.0]], dtype=float64)

        elif n == 2:
            # Try horizontal arrangement - trees side by side
            dx = actual_w / 2 + 0.02
            side = max(2 * (abs(actual_bbox[0]) + dx + 0.01),
                      2 * (abs(actual_bbox[2]) + dx + 0.01),
                      2 * max_extent) * 1.02
            positions = np.array([[-dx, 0, 0], [dx, 0, 0]], dtype=float64)
            return side, positions

        elif n == 3:
            # Triangle arrangement
            gap = 0.05
            side = max(actual_w * 2 + gap, actual_h * 2 + gap) * 1.3
            dy = actual_h / 2 + gap
            dx = actual_w / 2 + gap
            positions = np.array([
                [0, dy, 0],
                [-dx, -dy, 0],
                [dx, -dy, 0],
            ], dtype=float64)
            return side, positions

        elif n == 4:
            # 2x2 grid
            gap = 0.05
            dx = actual_w / 2 + gap
            dy = actual_h / 2 + gap
            side = max(2 * (max_extent + dx), 2 * (max_extent + dy)) * 1.1
            positions = np.array([
                [-dx, -dy, 0], [dx, -dy, 0],
                [-dx, dy, 0], [dx, dy, 0],
            ], dtype=float64)
            return side, positions

        elif n == 5:
            # 2x2 + 1 arrangement (more compact than star)
            gap = 0.05
            dx = actual_w / 2 + gap
            dy = actual_h / 2 + gap
            side = max(2 * (max_extent + dx), 3 * max_extent) * 1.15
            positions = np.array([
                [-dx, -dy, 0], [dx, -dy, 0],
                [-dx, dy, 0], [dx, dy, 0],
                [0, 0, 0],  # center
            ], dtype=float64)
            return side, positions

        return None, None

    def _init_lattice(self, n: int, side: float) -> np.ndarray:
        """Initialize trees in lattice pattern. Returns (n, 3) array of [x, y, theta]."""
        positions = np.zeros((n, 3), dtype=float64)

        # Get tree dimensions
        bbox = get_bbox(self.vertices)
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]

        # Use generous spacing to prevent overlaps
        spacing_x = w * 1.05
        spacing_y = h * 1.05
        half_s = side / 2 * 0.95

        cols = max(1, int(2 * half_s / spacing_x))

        placed = 0
        row = 0
        while placed < n:
            offset = (spacing_x / 2) if row % 2 else 0
            y = -half_s + (row + 0.5) * spacing_y

            for col in range(cols):
                if placed >= n:
                    break
                x = -half_s + offset + (col + 0.5) * spacing_x
                theta = 180.0 if (row + col) % 2 else 0.0

                positions[placed] = [x, y, theta]
                placed += 1

            row += 1

        return positions

    def _is_valid(self, positions: np.ndarray, side: float) -> bool:
        """Check if configuration is valid (no overlaps, in bounds)."""
        all_polys = compute_all_transforms(self.vertices, self.centroid[0],
                                           self.centroid[1], positions)
        bboxes = compute_all_bboxes(all_polys)
        _, overlap, boundary = compute_total_energy(all_polys, bboxes, side/2,
                                                    side**2, 1.0)
        return overlap < 1e-8 and boundary < 1e-8

    def _binary_search_side(self, n: int, positions: np.ndarray,
                            min_s: float, max_s: float) -> Tuple[float, np.ndarray]:
        """Binary search for minimum valid side."""
        best_s = max_s
        best_pos = positions.copy()

        for _ in range(20):
            mid_s = (min_s + max_s) / 2
            scale = mid_s / best_s
            scaled_pos = positions.copy()
            scaled_pos[:, 0] *= scale
            scaled_pos[:, 1] *= scale

            if self._is_valid(scaled_pos, mid_s):
                best_s = mid_s
                best_pos = scaled_pos.copy()
                max_s = mid_s
            else:
                min_s = mid_s

            if max_s - min_s < 0.01:
                break

        return best_s, best_pos

    def solve(self, n: int, verbose: bool = False) -> Tuple[float, np.ndarray]:
        """Solve packing for n trees."""
        if verbose:
            print(f"Solving n={n}...")

        # Use specialized initialization for small n
        if n <= 5:
            init_side, positions = self._init_small_n(n)
            # Validate and expand if needed
            while not self._is_valid(positions, init_side):
                init_side *= 1.05
                scale = 1.05
                positions[:, 0] *= scale
                positions[:, 1] *= scale
        else:
            # Initialize with generous side
            init_side = self._estimate_side(n)
            positions = self._init_lattice(n, init_side)

            # Ensure initial state is valid by expanding if needed
            while not self._is_valid(positions, init_side):
                init_side *= 1.1
                positions = self._init_lattice(n, init_side)

        # Binary search for tighter initial side
        min_s = np.sqrt(n * self.tree_area / 0.9)
        side, positions = self._binary_search_side(n, positions, min_s, init_side)

        # SA parameters
        cfg = self.config
        T0, T1 = cfg.initial_temp, cfg.final_temp
        max_iter = cfg.max_iterations
        lam0, lam1 = cfg.lambda_initial, cfg.lambda_final

        # Compute initial state
        all_polys = compute_all_transforms(self.vertices, self.centroid[0],
                                           self.centroid[1], positions)
        bboxes = compute_all_bboxes(all_polys)

        # Start with current valid state as best
        best_side = side
        best_positions = positions.copy()
        lam = lam0

        energy, overlap, boundary = compute_total_energy(all_polys, bboxes,
                                                         side/2, side**2, lam)
        if verbose:
            print(f"  Initial: s={side:.4f}, overlap={overlap:.6f}, boundary={boundary:.6f}")

        for iteration in range(max_iter):
            p = iteration / max_iter
            temp = (T0 ** (1 - p)) * (T1 ** p)
            lam = lam0 + (lam1 - lam0) * p
            scale = max(0.1, 1.0 - p * 0.8)

            # Perturb random tree
            idx = self.rng.integers(0, n)
            old_pos = positions[idx].copy()
            old_poly = all_polys[idx].copy()
            old_bbox = bboxes[idx].copy()

            # Compute old contribution
            old_overlap, old_boundary = compute_single_tree_energy(
                idx, all_polys, bboxes, side/2, lam
            )

            # Apply perturbation - scale with side length for better exploration
            xy_scale = cfg.perturb_xy * scale * side / 5.0
            positions[idx, 0] += self.rng.normal(0, xy_scale)
            positions[idx, 1] += self.rng.normal(0, xy_scale)
            if self.rng.random() < 0.3:
                # Try discrete rotations (0, 90, 180, 270)
                positions[idx, 2] = self.rng.choice([0.0, 90.0, 180.0, 270.0])
            else:
                positions[idx, 2] += self.rng.normal(0, cfg.perturb_theta * scale)
                positions[idx, 2] %= 360

            # Update transformed polygon
            angle_rad = positions[idx, 2] * np.pi / 180.0
            all_polys[idx] = transform_points(self.vertices,
                                              positions[idx, 0], positions[idx, 1],
                                              angle_rad, self.centroid[0], self.centroid[1])
            bboxes[idx] = np.array(get_bbox(all_polys[idx]), dtype=float64)

            # Compute new contribution
            new_overlap, new_boundary = compute_single_tree_energy(
                idx, all_polys, bboxes, side/2, lam
            )

            # Delta energy (incremental)
            delta_e = lam * ((new_overlap - old_overlap) + (new_boundary - old_boundary))

            # Accept/reject
            if delta_e < 0 or self.rng.random() < np.exp(-delta_e / max(temp, 1e-10)):
                overlap += (new_overlap - old_overlap)
                boundary += (new_boundary - old_boundary)
                energy = side**2 + lam * (overlap + boundary)

                # Track best valid
                if overlap < 1e-8 and boundary < 1e-8 and side < best_side:
                    best_side = side
                    best_positions = positions.copy()
            else:
                # Revert
                positions[idx] = old_pos
                all_polys[idx] = old_poly
                bboxes[idx] = old_bbox

            # Try shrinking periodically
            if iteration % cfg.shrink_interval == 0 and overlap < 1e-8 and boundary < 1e-8:
                new_side = side * cfg.shrink_factor
                scale_factor = new_side / side
                test_pos = positions.copy()
                test_pos[:, 0] *= scale_factor
                test_pos[:, 1] *= scale_factor

                if self._is_valid(test_pos, new_side):
                    side = new_side
                    positions = test_pos
                    all_polys = compute_all_transforms(self.vertices, self.centroid[0],
                                                       self.centroid[1], positions)
                    bboxes = compute_all_bboxes(all_polys)
                    energy, overlap, boundary = compute_total_energy(
                        all_polys, bboxes, side/2, side**2, lam
                    )

                    if side < best_side:
                        best_side = side
                        best_positions = positions.copy()

            if verbose and iteration % 50000 == 0:
                print(f"  Iter {iteration}: s={side:.4f}, overlap={overlap:.6f}, best={best_side:.4f}")

        # Final: use best found (should always be valid now)
        # If SA found a better solution, use it; otherwise use initial

        if verbose:
            print(f"  Final: n={n}, s={best_side:.6f}")

        return best_side, best_positions


# =============================================================================
# OUTPUT
# =============================================================================

def format_val(v: float) -> str:
    return f"s{v:.6f}"

def generate_csv(results: List[Tuple[int, float, np.ndarray]], output_path: str):
    """Generate submission CSV."""
    with open(output_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['id', 'x', 'y', 'deg'])

        row_id = 0
        for n, side, positions in results:
            for i in range(n):
                x, y, theta = positions[i]
                writer.writerow([row_id, format_val(x), format_val(y), format_val(theta % 360)])
                row_id += 1

    print(f"Output: {output_path}")


def solve_single(args):
    """Worker function."""
    n, vertices, config = args
    packer = FastTreePacker(vertices, config)
    side, positions = packer.solve(n, verbose=False)
    return (n, side, positions)


def main():
    print("=" * 60)
    print("Santa 2025 - Optimized Tree Packer")
    print("=" * 60)

    config = SolverConfig(
        max_iterations=200_000,
        initial_temp=5.0,
        final_temp=0.0001,
        num_workers=-1
    )

    vertices = TREE_VERTICES
    max_n = 200

    print(f"Solving n=1..{max_n}")

    num_workers = config.num_workers
    if num_workers < 0:
        num_workers = mp.cpu_count()

    args_list = [(n, vertices, config) for n in range(1, max_n + 1)]

    if num_workers == 1:
        results = [solve_single(args) for args in args_list]
    else:
        with mp.Pool(num_workers) as pool:
            results = pool.map(solve_single, args_list)

    results.sort(key=lambda x: x[0])

    # Compute score
    score = sum((side ** 2) / n for n, side, _ in results)
    print(f"\nAggregate Score: {score:.4f}")

    generate_csv(results, "submission.csv")

    print("\nTop 10 contributions:")
    contribs = [(n, (side**2)/n, side) for n, side, _ in results]
    contribs.sort(key=lambda x: -x[1])
    for n, contrib, side in contribs[:10]:
        print(f"  n={n}: s={side:.4f}, contrib={contrib:.4f}")


if __name__ == "__main__":
    main()
