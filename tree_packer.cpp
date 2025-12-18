/*
 * Santa 2025 - Christmas Tree Packing Challenge
 * High-Performance C++ Solver
 * Target: s²/n ≈ 0.346
 *
 * Compile: g++ -O3 -march=native -ffast-math -fopenmp -o tree_packer tree_packer.cpp
 */

#include <iostream>
#include <vector>
#include <array>
#include <cmath>
#include <random>
#include <algorithm>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <chrono>
#include <omp.h>
#include <limits>
#include <cstring>

using namespace std;

// =============================================================================
// CONFIGURATION
// =============================================================================

constexpr int MAX_N = 200;
constexpr int MAX_ITERATIONS = 2000000;
constexpr int NFP_ANGLE_RES = 360;  // 1 degree resolution
constexpr double PI = 3.14159265358979323846;
constexpr double EPS = 1e-9;

// CORRECTED COMPETITION VERTICES
// Height = 1.0 (Y: -0.2 to 0.8), Width = 0.7 (X: -0.35 to 0.35)
constexpr int NUM_VERTICES = 15;
constexpr double TREE_VERTS[NUM_VERTICES][2] = {
    {0.0, 0.8},       // tip
    {0.125, 0.5},
    {0.0625, 0.5},
    {0.2, 0.25},
    {0.1, 0.25},
    {0.35, 0.0},
    {0.075, 0.0},
    {0.075, -0.2},    // trunk bottom right
    {-0.075, -0.2},   // trunk bottom left
    {-0.075, 0.0},
    {-0.35, 0.0},
    {-0.1, 0.25},
    {-0.2, 0.25},
    {-0.0625, 0.5},
    {-0.125, 0.5}
};

// =============================================================================
// GEOMETRY PRIMITIVES
// =============================================================================

struct Vec2 {
    double x, y;

    Vec2() : x(0), y(0) {}
    Vec2(double x, double y) : x(x), y(y) {}

    Vec2 operator+(const Vec2& o) const { return Vec2(x + o.x, y + o.y); }
    Vec2 operator-(const Vec2& o) const { return Vec2(x - o.x, y - o.y); }
    Vec2 operator*(double s) const { return Vec2(x * s, y * s); }
    double dot(const Vec2& o) const { return x * o.x + y * o.y; }
    double cross(const Vec2& o) const { return x * o.y - y * o.x; }
    double len() const { return sqrt(x * x + y * y); }
};

struct BBox {
    double minx, miny, maxx, maxy;

    BBox() : minx(1e9), miny(1e9), maxx(-1e9), maxy(-1e9) {}

    void update(double x, double y) {
        minx = min(minx, x);
        miny = min(miny, y);
        maxx = max(maxx, x);
        maxy = max(maxy, y);
    }

    bool overlaps(const BBox& o) const {
        return !(maxx < o.minx || o.maxx < minx || maxy < o.miny || o.maxy < miny);
    }

    bool inside(double half_s) const {
        return minx >= -half_s && maxx <= half_s && miny >= -half_s && maxy <= half_s;
    }
};

struct Polygon {
    vector<Vec2> verts;
    BBox bbox;

    void computeBBox() {
        bbox = BBox();
        for (const auto& v : verts) {
            bbox.update(v.x, v.y);
        }
    }
};

// =============================================================================
// GEOMETRY FUNCTIONS
// =============================================================================

inline Vec2 rotate(const Vec2& p, double cos_a, double sin_a) {
    return Vec2(p.x * cos_a - p.y * sin_a, p.x * sin_a + p.y * cos_a);
}

inline Vec2 rotate(const Vec2& p, double angle_rad) {
    return rotate(p, cos(angle_rad), sin(angle_rad));
}

// Compute centroid of base tree
Vec2 computeCentroid() {
    double cx = 0, cy = 0;
    for (int i = 0; i < NUM_VERTICES; i++) {
        cx += TREE_VERTS[i][0];
        cy += TREE_VERTS[i][1];
    }
    return Vec2(cx / NUM_VERTICES, cy / NUM_VERTICES);
}

// Create rotated polygon at position
Polygon createPolygon(double x, double y, double angle_deg, const Vec2& centroid) {
    Polygon poly;
    poly.verts.resize(NUM_VERTICES);
    double angle_rad = angle_deg * PI / 180.0;
    double cos_a = cos(angle_rad);
    double sin_a = sin(angle_rad);

    for (int i = 0; i < NUM_VERTICES; i++) {
        double vx = TREE_VERTS[i][0] - centroid.x;
        double vy = TREE_VERTS[i][1] - centroid.y;
        poly.verts[i] = Vec2(x + vx * cos_a - vy * sin_a,
                             y + vx * sin_a + vy * cos_a);
    }
    poly.computeBBox();
    return poly;
}

// Point in polygon (ray casting)
bool pointInPolygon(const Vec2& p, const Polygon& poly) {
    int n = poly.verts.size();
    bool inside = false;
    for (int i = 0, j = n - 1; i < n; j = i++) {
        const Vec2& vi = poly.verts[i];
        const Vec2& vj = poly.verts[j];
        if ((vi.y > p.y) != (vj.y > p.y) &&
            p.x < (vj.x - vi.x) * (p.y - vi.y) / (vj.y - vi.y) + vi.x) {
            inside = !inside;
        }
    }
    return inside;
}

// Line segment intersection
bool segmentsIntersect(const Vec2& a, const Vec2& b, const Vec2& c, const Vec2& d) {
    auto ccw = [](const Vec2& A, const Vec2& B, const Vec2& C) {
        return (C.y - A.y) * (B.x - A.x) > (B.y - A.y) * (C.x - A.x);
    };
    return ccw(a, c, d) != ccw(b, c, d) && ccw(a, b, c) != ccw(a, b, d);
}

// Check if two polygons intersect
bool polygonsIntersect(const Polygon& p1, const Polygon& p2) {
    // Quick bbox rejection
    if (!p1.bbox.overlaps(p2.bbox)) return false;

    int n1 = p1.verts.size();
    int n2 = p2.verts.size();

    // Check edge intersections
    for (int i = 0; i < n1; i++) {
        const Vec2& a = p1.verts[i];
        const Vec2& b = p1.verts[(i + 1) % n1];
        for (int j = 0; j < n2; j++) {
            const Vec2& c = p2.verts[j];
            const Vec2& d = p2.verts[(j + 1) % n2];
            if (segmentsIntersect(a, b, c, d)) return true;
        }
    }

    // Check containment
    if (pointInPolygon(p1.verts[0], p2)) return true;
    if (pointInPolygon(p2.verts[0], p1)) return true;

    return false;
}

// =============================================================================
// NFP (No-Fit Polygon) CACHE
// =============================================================================

class NFPCache {
public:
    // Pre-computed bounding boxes for rotated trees at origin
    array<BBox, NFP_ANGLE_RES> rotatedBBox;
    Vec2 centroid;
    double maxExtent;

    void initialize() {
        centroid = computeCentroid();
        maxExtent = 0;

        for (int deg = 0; deg < NFP_ANGLE_RES; deg++) {
            Polygon p = createPolygon(0, 0, deg, centroid);
            rotatedBBox[deg] = p.bbox;
            maxExtent = max(maxExtent, max({abs(p.bbox.minx), abs(p.bbox.maxx),
                                            abs(p.bbox.miny), abs(p.bbox.maxy)}));
        }
    }

    // Quick check if two trees at given positions/angles could overlap
    bool couldOverlap(double x1, double y1, int ang1,
                      double x2, double y2, int ang2) const {
        const BBox& b1 = rotatedBBox[ang1 % NFP_ANGLE_RES];
        const BBox& b2 = rotatedBBox[ang2 % NFP_ANGLE_RES];

        double dx = x2 - x1;
        double dy = y2 - y1;

        // Translate b2 relative to b1
        return !(b1.maxx < b2.minx + dx || b2.maxx + dx < b1.minx ||
                 b1.maxy < b2.miny + dy || b2.maxy + dy < b1.miny);
    }
};

// =============================================================================
// TREE STATE
// =============================================================================

struct TreeState {
    double x, y;
    int angle;  // degrees (0-359)

    TreeState() : x(0), y(0), angle(0) {}
    TreeState(double x, double y, int angle) : x(x), y(y), angle(angle) {}
};

// =============================================================================
// PACKER
// =============================================================================

class TreePacker {
public:
    NFPCache nfp;
    mt19937 rng;

    TreePacker() : rng(chrono::steady_clock::now().time_since_epoch().count()) {
        nfp.initialize();
    }

    // Check if configuration is valid
    bool isValid(const vector<TreeState>& trees, double side) {
        double half_s = side / 2.0;
        int n = trees.size();

        vector<Polygon> polys(n);
        for (int i = 0; i < n; i++) {
            polys[i] = createPolygon(trees[i].x, trees[i].y, trees[i].angle, nfp.centroid);
            if (!polys[i].bbox.inside(half_s)) return false;
        }

        for (int i = 0; i < n; i++) {
            for (int j = i + 1; j < n; j++) {
                if (polygonsIntersect(polys[i], polys[j])) return false;
            }
        }
        return true;
    }

    // Count overlaps and boundary violations (for energy)
    pair<int, int> countViolations(const vector<TreeState>& trees, double side,
                                   vector<Polygon>& polys) {
        double half_s = side / 2.0;
        int n = trees.size();
        int overlaps = 0, boundary = 0;

        polys.resize(n);
        for (int i = 0; i < n; i++) {
            polys[i] = createPolygon(trees[i].x, trees[i].y, trees[i].angle, nfp.centroid);
            if (!polys[i].bbox.inside(half_s)) boundary++;
        }

        for (int i = 0; i < n; i++) {
            for (int j = i + 1; j < n; j++) {
                if (nfp.couldOverlap(trees[i].x, trees[i].y, trees[i].angle,
                                     trees[j].x, trees[j].y, trees[j].angle)) {
                    if (polygonsIntersect(polys[i], polys[j])) overlaps++;
                }
            }
        }
        return {overlaps, boundary};
    }

    // Initialize with tight interlocking lattice
    vector<TreeState> initLattice(int n, double& side) {
        vector<TreeState> trees(n);

        // Get tree dimensions
        double tw = nfp.rotatedBBox[0].maxx - nfp.rotatedBBox[0].minx;
        double th = nfp.rotatedBBox[0].maxy - nfp.rotatedBBox[0].miny;

        // Interlocking: head-to-toe arrangement
        // Trees alternate 0/180 degrees to interlock branches
        // Tight spacing for maximum density
        double spacing_x = tw * 0.52;  // Half-width offset for interlocking
        double spacing_y = th * 0.55;  // Tight vertical spacing

        // Calculate optimal grid
        double aspect = tw / th;
        int cols = max(1, (int)ceil(sqrt(n * aspect)));
        int rows = (n + cols - 1) / cols;

        // Initial side estimate
        side = max(cols * spacing_x * 2, rows * spacing_y) + 2 * nfp.maxExtent + 0.5;

        double half_s = side / 2.0 - nfp.maxExtent - 0.2;

        int placed = 0;
        for (int row = 0; row < rows * 2 && placed < n; row++) {
            // Two sub-rows per logical row for interlocking
            double y = -half_s + (row / 2) * spacing_y * 2 + (row % 2) * spacing_y;

            int startCol = (row % 2);  // Offset alternate rows
            for (int col = startCol; col < cols * 2 && placed < n; col += 2) {
                double x = -half_s + col * spacing_x;
                // Alternate orientation: 0 and 180 for head-to-toe
                int angle = ((row + col) % 2) ? 180 : 0;
                trees[placed++] = TreeState(x, y, angle);
            }
        }

        // Expand until valid
        int expandCount = 0;
        while (!isValid(trees, side) && expandCount < 100) {
            side *= 1.02;
            double scale = 1.02;
            for (auto& t : trees) {
                t.x *= scale;
                t.y *= scale;
            }
            expandCount++;
        }

        return trees;
    }

    // Binary search for minimum valid side
    double binarySearchSide(vector<TreeState>& trees, double minS, double maxS) {
        vector<TreeState> best = trees;
        double bestS = maxS;

        for (int iter = 0; iter < 30; iter++) {
            double mid = (minS + maxS) / 2;
            double scale = mid / bestS;

            vector<TreeState> test = best;
            for (auto& t : test) {
                t.x *= scale;
                t.y *= scale;
            }

            if (isValid(test, mid)) {
                bestS = mid;
                best = test;
                maxS = mid;
            } else {
                minS = mid;
            }

            if (maxS - minS < 0.001) break;
        }

        trees = best;
        return bestS;
    }

    // Simulated Annealing
    pair<double, vector<TreeState>> solve(int n) {
        if (n == 0) return {0, {}};

        // Special case n=1: find minimum bounding square
        if (n == 1) {
            double bestSide = 1e9;
            int bestAngle = 0;
            for (int angle = 0; angle < 360; angle++) {
                const BBox& b = nfp.rotatedBBox[angle];
                double side = 2 * max({abs(b.minx), abs(b.maxx), abs(b.miny), abs(b.maxy)}) * 1.001;
                if (side < bestSide) {
                    bestSide = side;
                    bestAngle = angle;
                }
            }
            return {bestSide, {TreeState(0, 0, bestAngle)}};
        }

        // Special case n=2: exhaustive search for interlocking
        if (n == 2) {
            double bestSide = 1e9;
            vector<TreeState> bestTrees(2);

            // Try all angle combinations and multiple arrangements
            for (int ang1 = 0; ang1 < 360; ang1 += 5) {
                for (int ang2 = 0; ang2 < 360; ang2 += 5) {
                    const BBox& b1 = nfp.rotatedBBox[ang1];
                    const BBox& b2 = nfp.rotatedBBox[ang2];

                    // Try horizontal stacking
                    for (double gap = 0.001; gap < 0.1; gap += 0.002) {
                        double dx = (b1.maxx - b1.minx + b2.maxx - b2.minx) / 2 + gap;
                        vector<TreeState> test = {TreeState(-dx/2, 0, ang1), TreeState(dx/2, 0, ang2)};
                        double side = 0;
                        for (auto& t : test) {
                            Polygon p = createPolygon(t.x, t.y, t.angle, nfp.centroid);
                            side = max(side, 2 * max({abs(p.bbox.minx), abs(p.bbox.maxx),
                                                      abs(p.bbox.miny), abs(p.bbox.maxy)}));
                        }
                        side *= 1.001;
                        if (isValid(test, side) && side < bestSide) {
                            bestSide = side;
                            bestTrees = test;
                        }
                    }

                    // Try vertical stacking
                    for (double gap = 0.001; gap < 0.1; gap += 0.002) {
                        double dy = (b1.maxy - b1.miny + b2.maxy - b2.miny) / 2 + gap;
                        vector<TreeState> test = {TreeState(0, -dy/2, ang1), TreeState(0, dy/2, ang2)};
                        double side = 0;
                        for (auto& t : test) {
                            Polygon p = createPolygon(t.x, t.y, t.angle, nfp.centroid);
                            side = max(side, 2 * max({abs(p.bbox.minx), abs(p.bbox.maxx),
                                                      abs(p.bbox.miny), abs(p.bbox.maxy)}));
                        }
                        side *= 1.001;
                        if (isValid(test, side) && side < bestSide) {
                            bestSide = side;
                            bestTrees = test;
                        }
                    }

                    // Try diagonal - head to toe interlocking
                    for (double gap = 0.001; gap < 0.1; gap += 0.002) {
                        double dx = (b1.maxx - b1.minx) / 2 + gap;
                        double dy = (b1.maxy - b1.miny + b2.maxy - b2.miny) / 4;
                        vector<TreeState> test = {TreeState(-dx/2, -dy, ang1), TreeState(dx/2, dy, ang2)};
                        double side = 0;
                        for (auto& t : test) {
                            Polygon p = createPolygon(t.x, t.y, t.angle, nfp.centroid);
                            side = max(side, 2 * max({abs(p.bbox.minx), abs(p.bbox.maxx),
                                                      abs(p.bbox.miny), abs(p.bbox.maxy)}));
                        }
                        side *= 1.001;
                        if (isValid(test, side) && side < bestSide) {
                            bestSide = side;
                            bestTrees = test;
                        }
                    }
                }
            }
            return {bestSide, bestTrees};
        }

        // Initialize
        double side;
        vector<TreeState> trees = initLattice(n, side);

        // Binary search for tighter initial
        double minS = sqrt(n * 1.5);  // Theoretical minimum estimate
        side = binarySearchSide(trees, minS, side);

        vector<TreeState> best = trees;
        double bestSide = side;

        // SA parameters - aggressive schedule for tight packing
        double T0 = 5.0;
        double T1 = 0.00001;
        int maxIter = min(MAX_ITERATIONS, 800000 + n * 8000);

        vector<Polygon> polys(n);
        auto [overlaps, boundary] = countViolations(trees, side, polys);

        uniform_real_distribution<double> uni(0, 1);
        normal_distribution<double> gauss(0, 1);

        int noImprove = 0;

        for (int iter = 0; iter < maxIter; iter++) {
            double p = (double)iter / maxIter;
            double temp = pow(T0, 1 - p) * pow(T1, p);
            double scale = max(0.05, 1.0 - p * 0.9);

            // Pick random tree
            int idx = rng() % n;
            TreeState old = trees[idx];

            // Perturb
            double xy_scale = scale * side * 0.03;
            trees[idx].x += gauss(rng) * xy_scale;
            trees[idx].y += gauss(rng) * xy_scale;

            if (uni(rng) < 0.2) {
                // Discrete rotation
                int angles[] = {0, 90, 180, 270};
                trees[idx].angle = angles[rng() % 4];
            } else {
                trees[idx].angle = (trees[idx].angle + (int)(gauss(rng) * 5 * scale) + 360) % 360;
            }

            // Compute new violations (incremental)
            Polygon newPoly = createPolygon(trees[idx].x, trees[idx].y, trees[idx].angle, nfp.centroid);
            double half_s = side / 2.0;

            int newOverlaps = 0, newBoundary = 0;
            if (!newPoly.bbox.inside(half_s)) newBoundary = 1;

            for (int j = 0; j < n; j++) {
                if (j != idx) {
                    if (nfp.couldOverlap(trees[idx].x, trees[idx].y, trees[idx].angle,
                                        trees[j].x, trees[j].y, trees[j].angle)) {
                        if (polygonsIntersect(newPoly, polys[j])) newOverlaps++;
                    }
                }
            }

            // Old violations for this tree
            int oldOverlaps = 0, oldBoundary = 0;
            if (!polys[idx].bbox.inside(half_s)) oldBoundary = 1;
            for (int j = 0; j < n; j++) {
                if (j != idx && polygonsIntersect(polys[idx], polys[j])) oldOverlaps++;
            }

            int deltaOverlap = newOverlaps - oldOverlaps;
            int deltaBoundary = newBoundary - oldBoundary;
            double deltaE = 1000.0 * deltaOverlap + 1000.0 * deltaBoundary;

            // Accept/reject
            if (deltaE < 0 || uni(rng) < exp(-deltaE / max(temp, 1e-10))) {
                polys[idx] = newPoly;
                overlaps += deltaOverlap;
                boundary += deltaBoundary;

                // Track best valid
                if (overlaps == 0 && boundary == 0) {
                    if (side < bestSide) {
                        bestSide = side;
                        best = trees;
                        noImprove = 0;
                    }
                }
            } else {
                trees[idx] = old;
                noImprove++;
            }

            // Try shrinking periodically - more aggressive at start
            if (iter % 500 == 0 && overlaps == 0 && boundary == 0) {
                double shrinkFactor = (p < 0.5) ? 0.995 : 0.999;
                double newSide = side * shrinkFactor;
                double shrink = newSide / side;

                vector<TreeState> test = trees;
                for (auto& t : test) {
                    t.x *= shrink;
                    t.y *= shrink;
                }

                if (isValid(test, newSide)) {
                    side = newSide;
                    trees = test;
                    for (int i = 0; i < n; i++) {
                        polys[i] = createPolygon(trees[i].x, trees[i].y, trees[i].angle, nfp.centroid);
                    }

                    if (side < bestSide) {
                        bestSide = side;
                        best = trees;
                        noImprove = 0;
                    }
                }
            }

            // Early exit if stuck
            if (noImprove > 150000 && overlaps == 0 && boundary == 0) break;
        }

        return {bestSide, best};
    }
};

// =============================================================================
// MAIN
// =============================================================================

int main(int argc, char* argv[]) {
    cout << fixed << setprecision(6);
    cout << "Santa 2025 Tree Packer - C++ High Performance" << endl;
    cout << "==============================================" << endl;

    int maxN = MAX_N;
    if (argc > 1) maxN = min(MAX_N, atoi(argv[1]));

    int numThreads = omp_get_max_threads();
    cout << "Threads: " << numThreads << ", Max N: " << maxN << endl;

    vector<double> sides(maxN + 1);
    vector<vector<TreeState>> solutions(maxN + 1);

    auto start = chrono::high_resolution_clock::now();

    #pragma omp parallel for schedule(dynamic)
    for (int n = 1; n <= maxN; n++) {
        TreePacker packer;
        auto [side, trees] = packer.solve(n);

        sides[n] = side;
        solutions[n] = trees;

        double contrib = side * side / n;
        #pragma omp critical
        {
            cout << "n=" << setw(3) << n << ": s=" << setw(8) << side
                 << ", s²/n=" << setw(8) << contrib << endl;
        }
    }

    auto end = chrono::high_resolution_clock::now();
    double elapsed = chrono::duration<double>(end - start).count();

    // Compute total score
    double totalScore = 0;
    for (int n = 1; n <= maxN; n++) {
        totalScore += sides[n] * sides[n] / n;
    }
    double avgContrib = totalScore / maxN;

    cout << "\n==============================================" << endl;
    cout << "Total Score: " << totalScore << endl;
    cout << "Average s²/n: " << avgContrib << endl;
    cout << "Time: " << elapsed << "s" << endl;

    // Write CSV
    ofstream csv("submission.csv");
    csv << "id,x,y,deg" << endl;
    int id = 0;
    for (int n = 1; n <= maxN; n++) {
        for (const auto& t : solutions[n]) {
            csv << id++ << ",s" << fixed << setprecision(10) << t.x
                << ",s" << t.y << ",s" << (double)(t.angle % 360) << endl;
        }
    }
    csv.close();

    cout << "Output: submission.csv" << endl;

    return 0;
}
