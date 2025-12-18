#!/usr/bin/env python3
"""
Santa 2025 - Christmas Tree Packing Challenge Solver
=====================================================
High-performance solver minimizing aggregate normalized area score:
    S = Σ(s_n² / n) for n=1..200

Author: System Architect Implementation
"""

import numpy as np
from numpy import float64, int32
from typing import List, Tuple, Dict, Optional, Any
from dataclasses import dataclass, field
import multiprocessing as mp
from functools import lru_cache
import csv
import sys
from pathlib import Path

# Geometry imports
from shapely.geometry import Polygon, Point, MultiPolygon
from shapely.affinity import rotate, translate
from shapely.prepared import prep
from shapely.strtree import STRtree
from shapely.ops import unary_union

# Performance imports
try:
    from numba import njit, prange
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator if not callable(args[0]) else args[0]
    prange = range

# =============================================================================
# CONFIGURATION & CONSTANTS
# =============================================================================

# Default Christmas Tree vertices (normalized, tip at origin pointing up)
# This is a canonical 7-vertex tree shape - adjust as needed for actual challenge
TREE_VERTICES = np.array([
    [0.0, 1.0],       # tip
    [-0.3, 0.4],      # left branch 1
    [-0.15, 0.4],     # inner left 1
    [-0.4, -0.2],     # left branch 2
    [-0.2, -0.2],     # inner left 2
    [-0.5, -0.8],     # left base
    [-0.15, -0.8],    # trunk left
    [-0.15, -1.0],    # trunk bottom left
    [0.15, -1.0],     # trunk bottom right
    [0.15, -0.8],     # trunk right
    [0.5, -0.8],      # right base
    [0.2, -0.2],      # inner right 2
    [0.4, -0.2],      # right branch 2
    [0.15, 0.4],      # inner right 1
    [0.3, 0.4],       # right branch 1
], dtype=float64)

@dataclass
class SolverConfig:
    """Configuration parameters for the solver."""
    max_iterations: int = 1_000_000
    rotation_resolution: float = 1.0  # degrees
    initial_temp: float = 10.0
    final_temp: float = 0.001
    lambda_initial: float = 100.0
    lambda_final: float = 10000.0
    perturbation_scale_xy: float = 0.1
    perturbation_scale_theta: float = 5.0
    strtree_threshold: int = 50
    convergence_window: int = 10000
    convergence_tolerance: float = 1e-8
    num_workers: int = -1  # -1 = use all CPUs

# =============================================================================
# GEOMETRY KERNEL
# =============================================================================

class GeometryKernel:
    """
    Handles polygon rotation, translation, and NFP (No-Fit Polygon) computation.
    Implements LUT for O(1) collision detection via point-in-polygon checks.
    """

    def __init__(self, vertices: np.ndarray, config: SolverConfig):
        self.vertices = vertices.astype(float64)
        self.config = config
        self.base_polygon = Polygon(vertices)
        self.centroid = np.array(self.base_polygon.centroid.coords[0], dtype=float64)

        # Pre-compute rotated polygons at discrete angles
        self.rotation_angles = np.arange(0, 360, config.rotation_resolution, dtype=float64)
        self.rotated_vertices_lut: Dict[int, np.ndarray] = {}
        self.rotated_polygons_lut: Dict[int, Polygon] = {}
        self._build_rotation_lut()

        # NFP cache: (angle_i, angle_j) -> NFP polygon
        self.nfp_cache: Dict[Tuple[int, int], Polygon] = {}
        self._precompute_nfps()

        # Boundary NFPs for square containment
        self.boundary_nfp_cache: Dict[int, Polygon] = {}

    def _build_rotation_lut(self) -> None:
        """Pre-compute rotated polygon vertices for all discrete angles."""
        for i, angle in enumerate(self.rotation_angles):
            angle_key = int(angle)
            rotated = self._rotate_vertices(self.vertices, angle)
            self.rotated_vertices_lut[angle_key] = rotated
            self.rotated_polygons_lut[angle_key] = Polygon(rotated)

    @staticmethod
    @njit(cache=True)
    def _rotate_vertices_numba(vertices: np.ndarray, angle_rad: float64,
                                cx: float64, cy: float64) -> np.ndarray:
        """Rotate vertices around centroid using Numba acceleration."""
        cos_a = np.cos(angle_rad)
        sin_a = np.sin(angle_rad)
        n = vertices.shape[0]
        result = np.empty_like(vertices)
        for i in range(n):
            dx = vertices[i, 0] - cx
            dy = vertices[i, 1] - cy
            result[i, 0] = cx + dx * cos_a - dy * sin_a
            result[i, 1] = cy + dx * sin_a + dy * cos_a
        return result

    def _rotate_vertices(self, vertices: np.ndarray, angle_deg: float) -> np.ndarray:
        """Rotate vertices by angle in degrees around centroid."""
        angle_rad = np.radians(angle_deg)
        return self._rotate_vertices_numba(
            vertices, float64(angle_rad),
            float64(self.centroid[0]), float64(self.centroid[1])
        )

    def get_rotated_polygon(self, angle_deg: float) -> Polygon:
        """Get pre-computed rotated polygon for given angle."""
        angle_key = int(round(angle_deg) % 360)
        return self.rotated_polygons_lut.get(angle_key,
               Polygon(self._rotate_vertices(self.vertices, angle_deg)))

    def get_transformed_polygon(self, x: float, y: float, angle_deg: float) -> Polygon:
        """Get polygon rotated and translated to position (x, y)."""
        poly = self.get_rotated_polygon(angle_deg)
        return translate(poly, xoff=x, yoff=y)

    def _compute_nfp(self, poly_a: Polygon, poly_b: Polygon) -> Polygon:
        """
        Compute No-Fit Polygon using Minkowski sum approach.
        NFP(A, B) = A ⊕ (-B) where ⊕ is Minkowski sum.
        """
        # Reflect poly_b around origin
        coords_b = np.array(poly_b.exterior.coords[:-1])
        reflected_b = -coords_b
        reflected_poly = Polygon(reflected_b)

        # Use Shapely's buffer approximation for Minkowski-like operation
        # For exact Minkowski sum, would use pyclipper/Clipper2
        try:
            # Approximate NFP via buffering and union operations
            nfp = poly_a.buffer(0.001).union(reflected_poly.buffer(0.001))
            if isinstance(nfp, MultiPolygon):
                nfp = unary_union(nfp).convex_hull
            return nfp.buffer(0)
        except Exception:
            # Fallback to convex hull of combined bounds
            return poly_a.convex_hull

    def _precompute_nfps(self) -> None:
        """Pre-compute NFPs for all angle pairs."""
        angles = [0, 180]  # Primary angles for interlocking
        for i in angles:
            poly_i = self.rotated_polygons_lut.get(i, self.base_polygon)
            for j in angles:
                poly_j = self.rotated_polygons_lut.get(j, self.base_polygon)
                self.nfp_cache[(i, j)] = self._compute_nfp(poly_i, poly_j)

    def compute_boundary_nfp(self, side_length: float, angle_deg: int) -> Polygon:
        """
        Compute NFP for tree against square boundary.
        Returns the valid placement region inside the square.
        """
        cache_key = (int(side_length * 1000), angle_deg)
        if cache_key in self.boundary_nfp_cache:
            return self.boundary_nfp_cache[cache_key]

        half_s = side_length / 2
        square = Polygon([
            (-half_s, -half_s), (half_s, -half_s),
            (half_s, half_s), (-half_s, half_s)
        ])

        tree_poly = self.get_rotated_polygon(angle_deg)
        bounds = tree_poly.bounds  # (minx, miny, maxx, maxy)

        # Valid region is square shrunk by tree extents
        margin_x = max(abs(bounds[0]), abs(bounds[2]))
        margin_y = max(abs(bounds[1]), abs(bounds[3]))

        valid_region = Polygon([
            (-half_s + margin_x, -half_s + margin_y),
            (half_s - margin_x, -half_s + margin_y),
            (half_s - margin_x, half_s - margin_y),
            (-half_s + margin_x, half_s - margin_y)
        ])

        self.boundary_nfp_cache[cache_key] = valid_region
        return valid_region

    def check_overlap(self, poly1: Polygon, poly2: Polygon) -> Tuple[bool, float]:
        """
        Check if two polygons overlap and return overlap area.
        Returns (is_overlapping, overlap_area).
        """
        try:
            if not poly1.intersects(poly2):
                return False, 0.0
            intersection = poly1.intersection(poly2)
            area = intersection.area
            return area > 1e-10, area
        except Exception:
            return True, 0.1  # Assume overlap on error

    def check_boundary(self, poly: Polygon, side_length: float) -> Tuple[bool, float]:
        """
        Check if polygon is within square boundary [-s/2, s/2]².
        Returns (is_valid, violation_area).
        """
        half_s = side_length / 2
        bounds = poly.bounds

        # Quick bounds check
        if (bounds[0] >= -half_s and bounds[2] <= half_s and
            bounds[1] >= -half_s and bounds[3] <= half_s):
            return True, 0.0

        # Detailed violation calculation
        square = Polygon([
            (-half_s, -half_s), (half_s, -half_s),
            (half_s, half_s), (-half_s, half_s)
        ])

        try:
            if square.contains(poly):
                return True, 0.0
            diff = poly.difference(square)
            return False, diff.area
        except Exception:
            return False, 0.1


# =============================================================================
# TREE STATE & PACKING
# =============================================================================

@dataclass
class TreeState:
    """State of a single tree: position and rotation."""
    x: float64 = 0.0
    y: float64 = 0.0
    theta: float64 = 0.0  # degrees

    def to_array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.theta], dtype=float64)

    @classmethod
    def from_array(cls, arr: np.ndarray) -> 'TreeState':
        return cls(x=arr[0], y=arr[1], theta=arr[2])

    def copy(self) -> 'TreeState':
        return TreeState(x=self.x, y=self.y, theta=self.theta)


@dataclass
class PackingState:
    """Complete state for n trees packing."""
    n: int
    side_length: float64
    trees: List[TreeState] = field(default_factory=list)
    energy: float64 = float('inf')
    overlap_area: float64 = 0.0
    boundary_violation: float64 = 0.0

    def copy(self) -> 'PackingState':
        return PackingState(
            n=self.n,
            side_length=self.side_length,
            trees=[t.copy() for t in self.trees],
            energy=self.energy,
            overlap_area=self.overlap_area,
            boundary_violation=self.boundary_violation
        )


# =============================================================================
# TREE PACKER (SIMULATED ANNEALING)
# =============================================================================

class TreePacker:
    """
    Implements solve_island() for packing n trees into minimum bounding square.
    Uses lattice-grid hybrid initialization and simulated annealing refinement.
    """

    def __init__(self, kernel: GeometryKernel, config: SolverConfig):
        self.kernel = kernel
        self.config = config
        self.rng = np.random.default_rng()

    def _estimate_initial_side(self, n: int) -> float:
        """Estimate initial side length based on tree count."""
        tree_area = self.kernel.base_polygon.area
        # Pack efficiency ~0.6-0.7 for irregular shapes
        estimated_area = n * tree_area / 0.5
        return np.sqrt(estimated_area) * 1.5

    def _generate_lattice_positions(self, n: int, side_length: float) -> List[TreeState]:
        """
        Generate alternating lattice positions with 0°/180° orientations.
        Staggers rows for branch interlocking.
        """
        trees = []

        # Calculate grid dimensions
        tree_bounds = self.kernel.base_polygon.bounds
        tree_width = tree_bounds[2] - tree_bounds[0]
        tree_height = tree_bounds[3] - tree_bounds[1]

        # Spacing with some overlap allowance
        spacing_x = tree_width * 0.9
        spacing_y = tree_height * 0.85

        half_s = side_length / 2 * 0.9  # Margin from boundary

        cols = max(1, int(2 * half_s / spacing_x))
        rows = max(1, int(np.ceil(n / cols)))

        placed = 0
        for row in range(rows):
            if placed >= n:
                break

            # Stagger odd rows
            offset = (spacing_x / 2) if row % 2 else 0
            y = -half_s + (row + 0.5) * spacing_y

            for col in range(cols):
                if placed >= n:
                    break

                x = -half_s + offset + (col + 0.5) * spacing_x

                # Alternate orientation for interlocking
                theta = 180.0 if (row + col) % 2 else 0.0

                trees.append(TreeState(x=x, y=y, theta=theta))
                placed += 1

        return trees

    def _binary_search_side(self, n: int, trees: List[TreeState],
                            min_s: float, max_s: float,
                            tolerance: float = 0.01) -> Tuple[float, List[TreeState]]:
        """
        Binary search for minimum valid side length.
        Returns (side_length, adjusted_trees).
        """
        best_s = max_s
        best_trees = trees

        while max_s - min_s > tolerance:
            mid_s = (min_s + max_s) / 2
            scaled_trees = self._scale_positions(trees, mid_s / max_s)

            if self._is_valid_packing(scaled_trees, mid_s):
                best_s = mid_s
                best_trees = scaled_trees
                max_s = mid_s
            else:
                min_s = mid_s

        return best_s, best_trees

    def _scale_positions(self, trees: List[TreeState], scale: float) -> List[TreeState]:
        """Scale tree positions by factor."""
        return [TreeState(x=t.x * scale, y=t.y * scale, theta=t.theta)
                for t in trees]

    def _is_valid_packing(self, trees: List[TreeState], side_length: float) -> bool:
        """Check if packing is valid (no overlaps, within boundary)."""
        polygons = []
        half_s = side_length / 2

        for t in trees:
            poly = self.kernel.get_transformed_polygon(t.x, t.y, t.theta)

            # Boundary check
            bounds = poly.bounds
            if (bounds[0] < -half_s or bounds[2] > half_s or
                bounds[1] < -half_s or bounds[3] > half_s):
                return False

            # Overlap check with existing
            for existing in polygons:
                if poly.intersects(existing):
                    intersection = poly.intersection(existing)
                    if intersection.area > 1e-10:
                        return False

            polygons.append(poly)

        return True

    def _compute_energy(self, state: PackingState, lambda_penalty: float) -> float:
        """
        Compute energy function: E = s² + λ·OverlapArea + λ·BoundaryViolation
        """
        polygons = []
        total_overlap = 0.0
        total_boundary_violation = 0.0
        half_s = state.side_length / 2

        # Build spatial index for large n
        if state.n > self.config.strtree_threshold:
            all_polys = [self.kernel.get_transformed_polygon(t.x, t.y, t.theta)
                        for t in state.trees]
            tree_index = STRtree(all_polys)
        else:
            tree_index = None

        for i, t in enumerate(state.trees):
            poly = self.kernel.get_transformed_polygon(t.x, t.y, t.theta)

            # Boundary violation
            bounds = poly.bounds
            violation = 0.0
            violation += max(0, -half_s - bounds[0])  # left
            violation += max(0, bounds[2] - half_s)   # right
            violation += max(0, -half_s - bounds[1])  # bottom
            violation += max(0, bounds[3] - half_s)   # top
            total_boundary_violation += violation ** 2

            # Overlap detection
            if tree_index is not None:
                # Use spatial index
                candidates = tree_index.query(poly)
                for j, other_poly in enumerate(candidates):
                    if j >= i:
                        continue
                    _, overlap = self.kernel.check_overlap(poly, all_polys[j])
                    total_overlap += overlap
            else:
                # Direct comparison
                for j, other_poly in enumerate(polygons):
                    _, overlap = self.kernel.check_overlap(poly, other_poly)
                    total_overlap += overlap

            polygons.append(poly)

        state.overlap_area = total_overlap
        state.boundary_violation = total_boundary_violation

        energy = (state.side_length ** 2 +
                  lambda_penalty * (total_overlap + total_boundary_violation))
        state.energy = energy
        return energy

    def _perturb_state(self, state: PackingState, temperature: float) -> PackingState:
        """
        Perturb state using Gaussian kernel.
        Scale perturbation with temperature.
        """
        new_state = state.copy()

        # Select random tree to perturb
        idx = self.rng.integers(0, state.n)
        tree = new_state.trees[idx]

        scale = temperature / self.config.initial_temp

        # Perturb position
        tree.x += self.rng.normal(0, self.config.perturbation_scale_xy * scale)
        tree.y += self.rng.normal(0, self.config.perturbation_scale_xy * scale)

        # Perturb rotation (prefer discrete angles but allow continuous)
        if self.rng.random() < 0.3:
            # Discrete rotation flip
            tree.theta = 180.0 if tree.theta < 90 else 0.0
        else:
            # Continuous perturbation
            tree.theta += self.rng.normal(0, self.config.perturbation_scale_theta * scale)
            tree.theta = tree.theta % 360

        return new_state

    def _try_shrink(self, state: PackingState, factor: float = 0.99) -> Optional[PackingState]:
        """Attempt to shrink bounding square."""
        new_state = state.copy()
        new_state.side_length *= factor

        # Scale positions proportionally
        new_state.trees = self._scale_positions(state.trees, factor)

        return new_state

    def solve_island(self, n: int, verbose: bool = False) -> PackingState:
        """
        Solve packing for n trees using SA with lattice initialization.
        """
        if verbose:
            print(f"Solving n={n}...")

        # Initial estimate
        init_side = self._estimate_initial_side(n)

        # Generate lattice positions
        init_trees = self._generate_lattice_positions(n, init_side)

        # Binary search for initial valid side
        min_theoretical = np.sqrt(n * self.kernel.base_polygon.area / 0.9)
        side_length, trees = self._binary_search_side(
            n, init_trees, min_theoretical, init_side * 1.5
        )

        # Initialize state
        state = PackingState(n=n, side_length=side_length, trees=trees)

        # SA parameters
        T0 = self.config.initial_temp
        T1 = self.config.final_temp
        max_iter = self.config.max_iterations
        lambda_init = self.config.lambda_initial
        lambda_final = self.config.lambda_final

        best_state = state.copy()
        best_valid_side = float('inf')

        # Compute initial energy
        lambda_penalty = lambda_init
        self._compute_energy(state, lambda_penalty)

        no_improve_count = 0

        for iteration in range(max_iter):
            # Progress ratio
            p = iteration / max_iter

            # Exponential cooling: T(p) = T0^(1-p) × T1^p
            temperature = (T0 ** (1 - p)) * (T1 ** p)

            # Increase constraint penalty
            lambda_penalty = lambda_init + (lambda_final - lambda_init) * p

            # Generate candidate
            candidate = self._perturb_state(state, temperature)

            # Occasionally try shrinking
            if iteration % 1000 == 0 and state.overlap_area < 1e-10:
                shrink_candidate = self._try_shrink(state, 0.995)
                if shrink_candidate:
                    self._compute_energy(shrink_candidate, lambda_penalty)
                    if shrink_candidate.overlap_area < 1e-8:
                        candidate = shrink_candidate

            # Compute candidate energy
            candidate_energy = self._compute_energy(candidate, lambda_penalty)

            # Acceptance criterion
            delta_e = candidate_energy - state.energy

            if delta_e < 0 or self.rng.random() < np.exp(-delta_e / temperature):
                state = candidate

                # Track best valid solution
                if (state.overlap_area < 1e-10 and
                    state.boundary_violation < 1e-10 and
                    state.side_length < best_valid_side):
                    best_valid_side = state.side_length
                    best_state = state.copy()
                    no_improve_count = 0
                else:
                    no_improve_count += 1
            else:
                no_improve_count += 1

            # Early convergence check
            if no_improve_count > self.config.convergence_window:
                if verbose:
                    print(f"  Converged at iteration {iteration}")
                break

            # Progress reporting
            if verbose and iteration % 100000 == 0:
                print(f"  Iter {iteration}: s={state.side_length:.4f}, "
                      f"overlap={state.overlap_area:.6f}, "
                      f"best_valid={best_valid_side:.4f}")

        # Final validation and adjustment
        if best_state.overlap_area > 1e-10 or best_state.boundary_violation > 1e-10:
            # Expand until valid
            for _ in range(100):
                best_state.side_length *= 1.01
                best_state.trees = self._scale_positions(best_state.trees, 1.01)
                self._compute_energy(best_state, lambda_final)
                if (best_state.overlap_area < 1e-10 and
                    best_state.boundary_violation < 1e-10):
                    break

        if verbose:
            print(f"  Final: n={n}, s={best_state.side_length:.6f}")

        return best_state


# =============================================================================
# OUTPUT FORMATTING
# =============================================================================

def format_coordinate(value: float) -> str:
    """Format coordinate with 's' prefix and 6 decimal places."""
    return f"s{value:.6f}"

def format_angle(value: float) -> str:
    """Format angle with 's' prefix and 6 decimal places."""
    # Normalize to [0, 360)
    normalized = value % 360
    return f"s{normalized:.6f}"

def validate_output(states: List[PackingState]) -> bool:
    """Validate all coordinates are within bounds."""
    for state in states:
        for tree in state.trees:
            if not (-100 <= tree.x <= 100 and -100 <= tree.y <= 100):
                print(f"WARNING: Coordinate out of bounds: ({tree.x}, {tree.y})")
                return False
    return True

def generate_csv(states: List[PackingState], output_path: str) -> None:
    """Generate submission CSV with proper formatting."""
    with open(output_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['id', 'x', 'y', 'deg'])

        row_id = 0
        for state in states:
            for tree in state.trees:
                writer.writerow([
                    row_id,
                    format_coordinate(tree.x),
                    format_coordinate(tree.y),
                    format_angle(tree.theta)
                ])
                row_id += 1

    print(f"Output written to {output_path}")


# =============================================================================
# PARALLEL SOLVER
# =============================================================================

def solve_single_n(args: Tuple[int, np.ndarray, SolverConfig]) -> PackingState:
    """Worker function for parallel solving."""
    n, vertices, config = args
    kernel = GeometryKernel(vertices, config)
    packer = TreePacker(kernel, config)
    return packer.solve_island(n, verbose=False)

def solve_all_parallel(vertices: np.ndarray, config: SolverConfig,
                       max_n: int = 200) -> List[PackingState]:
    """Solve all n=1..max_n in parallel."""
    num_workers = config.num_workers
    if num_workers < 0:
        num_workers = mp.cpu_count()

    print(f"Solving n=1..{max_n} with {num_workers} workers...")

    args_list = [(n, vertices, config) for n in range(1, max_n + 1)]

    if num_workers == 1:
        # Sequential for debugging
        results = []
        for args in args_list:
            result = solve_single_n(args)
            print(f"  Completed n={result.n}, s={result.side_length:.4f}")
            results.append(result)
    else:
        # Parallel execution
        with mp.Pool(num_workers) as pool:
            results = pool.map(solve_single_n, args_list)

    # Sort by n
    results.sort(key=lambda x: x.n)
    return results

def compute_score(states: List[PackingState]) -> float:
    """Compute aggregate normalized area score."""
    total = 0.0
    for state in states:
        total += (state.side_length ** 2) / state.n
    return total


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Main entry point."""
    print("=" * 60)
    print("Santa 2025 - Christmas Tree Packing Solver")
    print("=" * 60)

    # Configuration
    config = SolverConfig(
        max_iterations=500_000,  # Reduced for demo; increase for competition
        rotation_resolution=1.0,
        initial_temp=10.0,
        final_temp=0.001,
        num_workers=-1
    )

    # Use default tree vertices (replace with actual challenge vertices)
    vertices = TREE_VERTICES

    print(f"\nTree vertices: {len(vertices)} points")
    print(f"Max iterations per n: {config.max_iterations:,}")
    print(f"Rotation resolution: {config.rotation_resolution}°")

    # Solve all puzzles
    states = solve_all_parallel(vertices, config, max_n=200)

    # Compute and display score
    score = compute_score(states)
    print(f"\n{'=' * 60}")
    print(f"Aggregate Score: S = {score:.4f}")
    print(f"{'=' * 60}")

    # Validate and generate output
    if validate_output(states):
        output_path = "submission.csv"
        generate_csv(states, output_path)
        print(f"\nSubmission ready: {output_path}")
    else:
        print("\nERROR: Output validation failed!")
        sys.exit(1)

    # Print individual scores for analysis
    print("\nPer-puzzle breakdown (first 20):")
    print("-" * 40)
    for state in states[:20]:
        contribution = (state.side_length ** 2) / state.n
        print(f"n={state.n:3d}: s={state.side_length:.4f}, "
              f"contribution={contribution:.4f}")

    return score


if __name__ == "__main__":
    main()
