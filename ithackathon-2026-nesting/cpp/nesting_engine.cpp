// High-speed C++20 1D-Scanline NFP-BLF, Analytical Ray-Slide, and Guided Local Search (GLS) engine.
// Uses Clipper1 (ClipperLib) with int64 coordinates (SCALE = 1000 -> 0.001 mm).

#include "clipper.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <numeric>
#include <random>
#include <thread>
#include <unordered_map>
#include <vector>

using namespace ClipperLib;
using Clock = std::chrono::steady_clock;

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif

namespace {

constexpr int64_t SCALE = 1000;
constexpr cInt CONTACT_BAND = 6000;   // 6.0 mm adjacency band for contact perimeter reward

struct NFPSeg {
    double x1, y1, dx, dy, len2;
};

struct ScanEdge {
    cInt x_min, x_max;
    double x1, y1, slope;
    int w_delta;
};

struct HorzEdge {
    cInt y_min, y_max;
    double y1, x1, inv_slope;
};

struct NFPPathInfo {
    Path path;
    bool is_ccw;
};

struct NFPEntry {
    std::atomic<int> state{0};  // 0 = uninit, 1 = computing, 2 = ready
    std::vector<NFPPathInfo> paths;
    std::vector<NFPSeg> segs;
    std::vector<ScanEdge> scan_edges;  // sorted by x_min for vertical x0 scanlines
    std::vector<HorzEdge> horz_edges;  // sorted by y_min for horizontal y0 slides
    cInt minx = 0, miny = 0, maxx = 0, maxy = 0;
};

struct Variant {
    int id = 0;
    int type_id = 0;
    int is_repair = 0;
    int quad_group = -1;
    int quad_rot = 0;
    int64_t ifp_x0 = 0, ifp_y0 = 0, ifp_x1 = 0, ifp_y1 = 0;
    double ex_x0 = 0.0, ex_y0 = 0.0, ex_x1 = 0.0, ex_y1 = 0.0;
    double perim_mm = 0.0;
    double buf_area = 0.0;
    Path buf_path;
    cInt bminx = 0, bminy = 0, bmaxx = 0, bmaxy = 0;
};

struct BBox4 {
    cInt x0, y0, x1, y1;
};

inline bool bbox_overlap_strict(const BBox4& a, const BBox4& b) {
    return a.x0 < b.x1 && a.x1 > b.x0 && a.y0 < b.y1 && a.y1 > b.y0;
}

inline void point_seg_dist2(double px, double py, const NFPSeg& s,
                            double& out_d2, double& out_qx, double& out_qy) {
    double vx = px - s.x1;
    double vy = py - s.y1;
    double t = (vx * s.dx + vy * s.dy) / s.len2;
    if (t < 0.0) t = 0.0;
    else if (t > 1.0) t = 1.0;
    out_qx = s.x1 + t * s.dx;
    out_qy = s.y1 + t * s.dy;
    double rx = px - out_qx;
    double ry = py - out_qy;
    out_d2 = rx * rx + ry * ry;
}

inline double overlap_1d_mm(double a0, double a1, double b0, double b1) {
    double lo = (a0 > b0) ? a0 : b0;
    double hi = (a1 < b1) ? a1 : b1;
    return (hi > lo) ? (hi - lo) : 0.0;
}

inline IntPoint rot90_pt(const IntPoint& pt, int q) {
    int c = q & 3;
    if (c == 0) return pt;
    if (c == 1) return IntPoint(-pt.Y, pt.X);
    if (c == 2) return IntPoint(-pt.X, -pt.Y);
    return IntPoint(pt.Y, -pt.X);
}

struct Engine {
    cInt L = 6000000;
    cInt W = 1500000;
    int num_types = 0;

    std::vector<Variant> variants;
    std::vector<std::array<int, 4>> quad_table;
    std::vector<std::vector<int>> type_normal_vars;
    std::vector<std::vector<int>> type_repair_vars;

    std::mutex init_mtx;
    bool cache_ready = false;
    int V_cap = 0;
    std::vector<NFPEntry> nfp_table;
    std::vector<std::mutex> slot_mtx;

    Engine(cInt l_in, cInt w_in, int nt)
        : L(l_in), W(w_in), num_types(nt),
          type_normal_vars(nt), type_repair_vars(nt), slot_mtx(512) {}

    void ensure_cache() {
        if (cache_ready) return;
        std::lock_guard<std::mutex> lk(init_mtx);
        if (cache_ready) return;
        V_cap = static_cast<int>(variants.size());
        std::vector<NFPEntry> tmp(static_cast<size_t>(V_cap) * V_cap);
        nfp_table.swap(tmp);
        cache_ready = true;
    }

    void finalize_entry(NFPEntry& ent) {
        bool first_pt = true;
        for (const auto& pi : ent.paths) {
            const Path& p = pi.path;
            size_t pn = p.size();
            for (size_t i = 0; i < pn; ++i) {
                const IntPoint& a = p[i];
                const IntPoint& b = p[(i + 1) % pn];
                if (first_pt) {
                    ent.minx = ent.maxx = a.X;
                    ent.miny = ent.maxy = a.Y;
                    first_pt = false;
                } else {
                    if (a.X < ent.minx) ent.minx = a.X;
                    if (a.X > ent.maxx) ent.maxx = a.X;
                    if (a.Y < ent.miny) ent.miny = a.Y;
                    if (a.Y > ent.maxy) ent.maxy = a.Y;
                }
                double dx = static_cast<double>(b.X - a.X);
                double dy = static_cast<double>(b.Y - a.Y);
                double len2 = dx * dx + dy * dy;
                if (len2 > 0.0) {
                    ent.segs.push_back({static_cast<double>(a.X), static_cast<double>(a.Y), dx, dy, len2});
                }
                if (a.X != b.X) {
                    cInt xmin = std::min(a.X, b.X);
                    cInt xmax = std::max(a.X, b.X);
                    int w_delta = (a.X < b.X) ? 1 : -1;
                    ent.scan_edges.push_back({xmin, xmax, static_cast<double>(a.X),
                                              static_cast<double>(a.Y), dy / dx, w_delta});
                }
                if (a.Y != b.Y) {
                    cInt ymin = std::min(a.Y, b.Y);
                    cInt ymax = std::max(a.Y, b.Y);
                    ent.horz_edges.push_back({ymin, ymax, static_cast<double>(a.Y),
                                              static_cast<double>(a.X), dx / dy});
                }
            }
        }
        std::sort(ent.scan_edges.begin(), ent.scan_edges.end(),
                  [](const ScanEdge& a, const ScanEdge& b) { return a.x_min < b.x_min; });
        std::sort(ent.horz_edges.begin(), ent.horz_edges.end(),
                  [](const HorzEdge& a, const HorzEdge& b) { return a.y_min < b.y_min; });
    }

    const NFPEntry& get_nfp(int va, int vb) {
        size_t idx = static_cast<size_t>(va) * V_cap + vb;
        NFPEntry& ent = nfp_table[idx];
        if (ent.state.load(std::memory_order_acquire) == 2) {
            return ent;
        }

        // Step A: Canonical symmetry (larger-area family first; consistent family key tie-break).
        int ga = variants[va].quad_group;
        int gb = variants[vb].quad_group;
        int ua0 = (ga >= 0 && ga < static_cast<int>(quad_table.size())) ? quad_table[ga][0] : -1;
        int ub0 = (gb >= 0 && gb < static_cast<int>(quad_table.size())) ? quad_table[gb][0] : -1;
        double aa = (ua0 >= 0) ? variants[ua0].buf_area : variants[va].buf_area;
        double ab = (ub0 >= 0) ? variants[ub0].buf_area : variants[vb].buf_area;
        int key_a = (ga >= 0) ? ga : (1000000 + va);
        int key_b = (gb >= 0) ? gb : (1000000 + vb);
        bool is_canonical = (aa > ab) || (aa == ab && key_a < key_b) || (aa == ab && key_a == key_b && va <= vb);
        if (!is_canonical) {
            const NFPEntry& rev = get_nfp(vb, va);
            std::lock_guard<std::mutex> lk(slot_mtx[idx & 511]);
            if (ent.state.load(std::memory_order_relaxed) == 2) {
                return ent;
            }
            ent.paths.reserve(rev.paths.size());
            for (const auto& rpi : rev.paths) {
                Path np;
                np.reserve(rpi.path.size());
                for (const auto& pt : rpi.path) {
                    np.emplace_back(-pt.X, -pt.Y);
                }
                ent.paths.push_back({std::move(np), rpi.is_ccw});
            }
            finalize_entry(ent);
            ent.state.store(2, std::memory_order_release);
            return ent;
        }

        // Step B: Exact 90-deg quadrant isometry: NFP(A_qa, B_qb) = R_{90*qa}(NFP(A_0, B_{(qb-qa) mod 4})).
        int qa = variants[va].quad_rot & 3;
        int qb = variants[vb].quad_rot & 3;
        if (ga >= 0 && gb >= 0 && qa > 0 && ua0 >= 0) {
            int rel_q = (qb - qa + 4) & 3;
            int vb_rel = (gb < static_cast<int>(quad_table.size())) ? quad_table[gb][rel_q] : -1;
            if (vb_rel >= 0 && (ga != gb || ua0 <= vb_rel)) {
                const NFPEntry& base_ent = get_nfp(ua0, vb_rel);
                std::lock_guard<std::mutex> lk(slot_mtx[idx & 511]);
                if (ent.state.load(std::memory_order_relaxed) == 2) {
                    return ent;
                }
                ent.paths.reserve(base_ent.paths.size());
                for (const auto& bpi : base_ent.paths) {
                    Path np;
                    np.reserve(bpi.path.size());
                    for (const auto& pt : bpi.path) {
                        np.push_back(rot90_pt(pt, qa));
                    }
                    ent.paths.push_back({std::move(np), bpi.is_ccw});
                }
                finalize_entry(ent);
                ent.state.store(2, std::memory_order_release);
                return ent;
            }
        }

        std::lock_guard<std::mutex> lk(slot_mtx[idx & 511]);
        if (ent.state.load(std::memory_order_relaxed) == 2) {
            return ent;
        }

        const Path& a_raw = variants[va].buf_path;
        Path a_path = a_raw;
        if (!Orientation(a_path)) ReversePath(a_path);

        const Path& b_raw = variants[vb].buf_path;
        Path neg_b;
        neg_b.reserve(b_raw.size());
        for (const auto& pt : b_raw) {
            neg_b.emplace_back(-pt.X, -pt.Y);
        }
        if (!Orientation(neg_b)) ReversePath(neg_b);

        Paths ms;
        MinkowskiSum(neg_b, a_path, ms, true);

        int m = static_cast<int>(neg_b.size());
        int minx_i = 0, maxx_i = 0, miny_i = 0, maxy_i = 0;
        for (int i = 1; i < m; ++i) {
            if (neg_b[i].X < neg_b[minx_i].X) minx_i = i;
            if (neg_b[i].X > neg_b[maxx_i].X) maxx_i = i;
            if (neg_b[i].Y < neg_b[miny_i].Y) miny_i = i;
            if (neg_b[i].Y > neg_b[maxy_i].Y) maxy_i = i;
        }
        std::vector<int> shifts;
        if (variants[va].buf_area >= 2.2 * variants[vb].buf_area) {
            shifts = {0, m / 4, m / 2, (3 * m) / 4, minx_i, maxx_i, miny_i, maxy_i};
        } else {
            shifts = {minx_i, maxx_i, miny_i, maxy_i};
        }
        std::sort(shifts.begin(), shifts.end());
        shifts.erase(std::unique(shifts.begin(), shifts.end()), shifts.end());

        Clipper pc;
        if (!ms.empty()) pc.AddPaths(ms, ptSubject, true);
        for (int k : shifts) {
            cInt dx = neg_b[k].X;
            cInt dy = neg_b[k].Y;
            Path sh;
            sh.reserve(a_path.size());
            for (const auto& p : a_path) sh.emplace_back(p.X + dx, p.Y + dy);
            pc.AddPath(sh, ptSubject, true);
        }

        Paths union_paths;
        pc.Execute(ctUnion, union_paths, pftNonZero, pftNonZero);

        for (auto& p : union_paths) {
            if (p.size() < 3) continue;
            bool ccw = Orientation(p);
            ent.paths.push_back({std::move(p), ccw});
        }
        finalize_entry(ent);
        ent.state.store(2, std::memory_order_release);
        return ent;
    }

    void warmup_nfp_parallel(int var_limit, int max_types, int num_threads, double time_budget_ms) {
        ensure_cache();
        auto deadline = Clock::now() + std::chrono::milliseconds(static_cast<int64_t>(std::max(1.0, time_budget_ms)));
        int t_lim = (max_types > 0 && max_types < num_types) ? max_types : num_types;
        std::vector<int> active;
        for (int tid = 0; tid < t_lim; ++tid) {
            const auto& vl = type_normal_vars[tid];
            int lim = (var_limit > 0 && var_limit < static_cast<int>(vl.size()))
                ? var_limit : static_cast<int>(vl.size());
            for (int i = 0; i < lim; ++i) active.push_back(vl[i]);
        }
        int K = static_cast<int>(active.size());
        if (K <= 0) return;

        // Sort descending by buf_area so (active[i], active[j]) with i <= j is canonical
        std::sort(active.begin(), active.end(), [&](int a, int b) {
            if (variants[a].buf_area != variants[b].buf_area) {
                return variants[a].buf_area > variants[b].buf_area;
            }
            return a < b;
        });

        std::vector<std::pair<int, int>> base_pairs;
        std::vector<std::pair<int, int>> iso_pairs;
        base_pairs.reserve(static_cast<size_t>(K) * K / 2 + 16);
        iso_pairs.reserve(static_cast<size_t>(K) * (K + 1) / 2);

        for (int i = 0; i < K; ++i) {
            for (int j = i; j < K; ++j) {
                int va = active[i], vb = active[j];
                if (nfp_table[static_cast<size_t>(va) * V_cap + vb].state.load(std::memory_order_relaxed) == 2) {
                    continue;
                }
                int ga = variants[va].quad_group;
                int gb = variants[vb].quad_group;
                int ua0 = (ga >= 0 && ga < static_cast<int>(quad_table.size())) ? quad_table[ga][0] : -1;
                int qa = variants[va].quad_rot & 3;
                int qb = variants[vb].quad_rot & 3;
                if (ga >= 0 && gb >= 0 && qa > 0 && ua0 >= 0) {
                    int vb_rel = (gb < static_cast<int>(quad_table.size())) ? quad_table[gb][(qb - qa + 4) & 3] : -1;
                    if (vb_rel >= 0 && (ga != gb || ua0 <= vb_rel)) {
                        base_pairs.emplace_back(ua0, vb_rel);
                        iso_pairs.emplace_back(va, vb);
                        continue;
                    }
                }
                base_pairs.emplace_back(va, vb);
                if (va != vb) iso_pairs.emplace_back(vb, va);
            }
        }
        std::sort(base_pairs.begin(), base_pairs.end());
        base_pairs.erase(std::unique(base_pairs.begin(), base_pairs.end()), base_pairs.end());

        auto run_pair_list = [&](const std::vector<std::pair<int, int>>& plist) {
            size_t total = plist.size();
            if (total == 0) return;
            std::atomic<size_t> next_idx{0};
            int nt = std::max(1, std::min<int>(num_threads, static_cast<int>(total)));
            auto work = [&]() {
                while (Clock::now() < deadline) {
                    size_t k = next_idx.fetch_add(1, std::memory_order_relaxed);
                    if (k >= total) break;
                    get_nfp(plist[k].first, plist[k].second);
                }
            };
            if (nt == 1) {
                work();
            } else {
                std::vector<std::thread> ths;
                ths.reserve(nt);
                for (int t = 0; t < nt; ++t) ths.emplace_back(work);
                for (auto& th : ths) th.join();
            }
        };

        run_pair_list(base_pairs);
        if (Clock::now() < deadline) {
            run_pair_list(iso_pairs);
        }
    }

    // Strict NFP validity check for BLF / LNS: returns true iff inside IFP [ifp_x0, lim_x1] x [ifp_y0, ifp_y1]
    // and NOT strictly inside any placed neighbor's NFP. Boundary (-1) is valid (conservative +0.605mm buffer).
    bool is_point_valid_nfp(
        int vid,
        cInt tx,
        cInt ty,
        cInt lim_x1,
        const std::vector<int>& placed_var,
        const std::vector<cInt>& placed_tx,
        const std::vector<cInt>& placed_ty,
        const std::vector<BBox4>& placed_bb,
        int ignore_idx = -1
    ) {
        const Variant& v = variants[vid];
        if (tx < v.ifp_x0 || tx > lim_x1 || ty < v.ifp_y0 || ty > v.ifp_y1) {
            return false;
        }
        BBox4 vb = {tx + v.bminx, ty + v.bminy, tx + v.bmaxx, ty + v.bmaxy};
        int n_placed = static_cast<int>(placed_var.size());
        for (int i = 0; i < n_placed; ++i) {
            if (i == ignore_idx) continue;
            if (!bbox_overlap_strict(vb, placed_bb[i])) continue;
            const NFPEntry& ent = get_nfp(placed_var[i], vid);
            cInt dx = tx - placed_tx[i];
            cInt dy = ty - placed_ty[i];
            if (dx <= ent.minx || dx >= ent.maxx || dy <= ent.miny || dy >= ent.maxy) {
                continue;
            }
            IntPoint pt(dx, dy);
            int winding = 0;
            bool on_boundary = false;
            for (const auto& pi : ent.paths) {
                int pip = PointInPolygon(pt, pi.path);
                if (pip == -1) {
                    on_boundary = true;
                    break;
                }
                if (pip == 1) winding += (pi.is_ccw ? 1 : -1);
            }
            if (!on_boundary && winding != 0) {
                return false;
            }
        }
        return true;
    }

    // Fast analytical slide: pull left (-x) then down/up (-y or +y) along NFP segments.
    // Guarantees output (tx, ty) passes is_point_valid_nfp.
    void slide_compact(
        const Variant& var,
        cInt lim_x1,
        bool y_flip,
        const std::vector<int>& placed_var,
        const std::vector<cInt>& placed_tx,
        const std::vector<cInt>& placed_ty,
        const std::vector<BBox4>& placed_bb,
        cInt& tx,
        cInt& ty
    ) {
        int n_placed = static_cast<int>(placed_var.size());
        if (n_placed == 0) {
            tx = var.ifp_x0;
            ty = y_flip ? var.ifp_y1 : var.ifp_y0;
            return;
        }

        for (int pass = 0; pass < 2; ++pass) {
            cInt old_tx = tx, old_ty = ty;

            // 1) Slide -x at fixed ty
            cInt stop_x = var.ifp_x0;
            cInt by0 = ty + var.bminy;
            cInt by1 = ty + var.bmaxy;
            for (int i = 0; i < n_placed; ++i) {
                const BBox4& b = placed_bb[i];
                if (b.y1 <= by0 || b.y0 >= by1) continue;
                if (b.x0 >= tx + var.bmaxx) continue;
                const NFPEntry& ent = get_nfp(placed_var[i], var.id);
                cInt ax = placed_tx[i];
                cInt ay = placed_ty[i];
                if (ax + ent.maxx <= stop_x) continue;
                cInt dy = ty - ay;
                if (dy < ent.miny || dy >= ent.maxy) continue;
                double d_dy = static_cast<double>(dy);
                double tx_rel = static_cast<double>(tx - ax) + 0.5;
                for (const auto& he : ent.horz_edges) {
                    if (he.y_min > dy) break;
                    if (dy >= he.y_max) continue;
                    double xc = he.x1 + (d_dy - he.y1) * he.inv_slope;
                    if (xc <= tx_rel) {
                        cInt cand_x = ax + static_cast<cInt>(std::ceil(xc)) + 2;
                        if (cand_x > stop_x && cand_x <= tx) {
                            stop_x = cand_x;
                        }
                    }
                }
            }
            if (stop_x < tx) {
                cInt cand = std::clamp(stop_x, var.ifp_x0, tx);
                if (is_point_valid_nfp(var.id, cand, ty, lim_x1, placed_var, placed_tx, placed_ty, placed_bb)) {
                    tx = cand;
                } else {
                    cInt lo = cand, hi = tx;
                    for (int it = 0; it < 6 && hi - lo > 4; ++it) {
                        cInt mid = (lo + hi) / 2;
                        if (is_point_valid_nfp(var.id, mid, ty, lim_x1, placed_var, placed_tx, placed_ty, placed_bb)) {
                            hi = mid;
                        } else {
                            lo = mid;
                        }
                    }
                    tx = hi;
                }
            }

            // 2) Slide y toward bottom (or top if y_flip)
            cInt bx0 = tx + var.bminx;
            cInt bx1 = tx + var.bmaxx;
            if (!y_flip) {
                cInt stop_y = var.ifp_y0;
                for (int i = 0; i < n_placed; ++i) {
                    const BBox4& b = placed_bb[i];
                    if (b.x1 <= bx0 || b.x0 >= bx1) continue;
                    if (b.y0 >= ty + var.bmaxy) continue;
                    const NFPEntry& ent = get_nfp(placed_var[i], var.id);
                    cInt ax = placed_tx[i];
                    cInt ay = placed_ty[i];
                    if (ay + ent.maxy <= stop_y) continue;
                    cInt dx = tx - ax;
                    if (dx < ent.minx || dx >= ent.maxx) continue;
                    double d_dx = static_cast<double>(dx);
                    double ty_rel = static_cast<double>(ty - ay) + 0.5;
                    for (const auto& se : ent.scan_edges) {
                        if (se.x_min > dx) break;
                        if (dx >= se.x_max) continue;
                        double yc = se.y1 + (d_dx - se.x1) * se.slope;
                        if (yc <= ty_rel) {
                            cInt cand_y = ay + static_cast<cInt>(std::ceil(yc)) + 2;
                            if (cand_y > stop_y && cand_y <= ty) {
                                stop_y = cand_y;
                            }
                        }
                    }
                }
                if (stop_y < ty) {
                    cInt cand = std::clamp(stop_y, var.ifp_y0, ty);
                    if (is_point_valid_nfp(var.id, tx, cand, lim_x1, placed_var, placed_tx, placed_ty, placed_bb)) {
                        ty = cand;
                    } else {
                        cInt lo = cand, hi = ty;
                        for (int it = 0; it < 6 && hi - lo > 4; ++it) {
                            cInt mid = (lo + hi) / 2;
                            if (is_point_valid_nfp(var.id, tx, mid, lim_x1, placed_var, placed_tx, placed_ty, placed_bb)) {
                                hi = mid;
                            } else {
                                lo = mid;
                            }
                        }
                        ty = hi;
                    }
                }
            } else {
                cInt stop_y = var.ifp_y1;
                for (int i = 0; i < n_placed; ++i) {
                    const BBox4& b = placed_bb[i];
                    if (b.x1 <= bx0 || b.x0 >= bx1) continue;
                    if (b.y1 <= ty + var.bminy) continue;
                    const NFPEntry& ent = get_nfp(placed_var[i], var.id);
                    cInt ax = placed_tx[i];
                    cInt ay = placed_ty[i];
                    if (ay + ent.miny >= stop_y) continue;
                    cInt dx = tx - ax;
                    if (dx < ent.minx || dx >= ent.maxx) continue;
                    double d_dx = static_cast<double>(dx);
                    double ty_rel = static_cast<double>(ty - ay) - 0.5;
                    for (const auto& se : ent.scan_edges) {
                        if (se.x_min > dx) break;
                        if (dx >= se.x_max) continue;
                        double yc = se.y1 + (d_dx - se.x1) * se.slope;
                        if (yc >= ty_rel) {
                            cInt cand_y = ay + static_cast<cInt>(std::floor(yc)) - 2;
                            if (cand_y < stop_y && cand_y >= ty) {
                                stop_y = cand_y;
                            }
                        }
                    }
                }
                if (stop_y > ty) {
                    cInt cand = std::clamp(stop_y, ty, var.ifp_y1);
                    if (is_point_valid_nfp(var.id, tx, cand, lim_x1, placed_var, placed_tx, placed_ty, placed_bb)) {
                        ty = cand;
                    } else {
                        cInt lo = ty, hi = cand;
                        for (int it = 0; it < 6 && hi - lo > 4; ++it) {
                            cInt mid = (lo + hi) / 2;
                            if (is_point_valid_nfp(var.id, tx, mid, lim_x1, placed_var, placed_tx, placed_ty, placed_bb)) {
                                lo = mid;
                            } else {
                                hi = mid;
                            }
                        }
                        ty = lo;
                    }
                }
            }

            if (tx == old_tx && ty == old_ty) break;
        }
    }

    // True perimeter adjacency contact in mm (bounded by var.perim_mm).
    double compute_contact_mm(
        const Variant& var,
        cInt tx,
        cInt ty,
        const std::vector<int>& hits,
        const std::vector<int>& placed_var,
        const std::vector<cInt>& placed_tx,
        const std::vector<cInt>& placed_ty
    ) {
        double vw = var.ex_x1 - var.ex_x0;
        double vh = var.ex_y1 - var.ex_y0;
        const double max_cap = 0.72 * var.perim_mm;
        double contact = 0.0;
        if (tx <= var.ifp_x0 + CONTACT_BAND) contact += vh;
        if (ty <= var.ifp_y0 + CONTACT_BAND) contact += vw;
        if (ty >= var.ifp_y1 - CONTACT_BAND) contact += vw;
        if (contact >= max_cap) return max_cap;

        double vx0 = static_cast<double>(tx) / SCALE + var.ex_x0;
        double vy0 = static_cast<double>(ty) / SCALE + var.ex_y0;
        double vx1 = static_cast<double>(tx) / SCALE + var.ex_x1;
        double vy1 = static_cast<double>(ty) / SCALE + var.ex_y1;
        const double band_sq = static_cast<double>(CONTACT_BAND) * static_cast<double>(CONTACT_BAND);

        for (int idx : hits) {
            int pvid = placed_var[idx];
            const Variant& pv = variants[pvid];
            cInt ax = placed_tx[idx];
            cInt ay = placed_ty[idx];
            const NFPEntry& ent = get_nfp(pvid, var.id);
            cInt dx = tx - ax;
            cInt dy = ty - ay;
            if (dx < ent.minx - CONTACT_BAND || dx > ent.maxx + CONTACT_BAND ||
                dy < ent.miny - CONTACT_BAND || dy > ent.maxy + CONTACT_BAND) {
                continue;
            }
            double px0 = static_cast<double>(ax) / SCALE + pv.ex_x0;
            double py0 = static_cast<double>(ay) / SCALE + pv.ex_y0;
            double px1 = static_cast<double>(ax) / SCALE + pv.ex_x1;
            double py1 = static_cast<double>(ay) / SCALE + pv.ex_y1;
            double ov = overlap_1d_mm(vx0, vx1, px0, px1) + overlap_1d_mm(vy0, vy1, py0, py1);
            if (ov <= 0.0) continue;

            double px = static_cast<double>(dx);
            double py = static_cast<double>(dy);
            bool near = false;
            double qx, qy, d2;
            for (const auto& s : ent.segs) {
                point_seg_dist2(px, py, s, d2, qx, qy);
                if (d2 <= band_sq) {
                    near = true;
                    break;
                }
            }
            if (near) {
                contact += ov;
                if (contact >= max_cap) {
                    return max_cap;
                }
            }
        }
        return std::min(contact, max_cap);
    }

    // Returns penetration depth^2 in mm^2 (> 0 iff strictly inside NFP).
    // Also outputs nearest NFP segment tangent (out_sdx, out_sdy).
    double nfp_overlap_ex(int va, cInt txa, cInt tya, int vb, cInt txb, cInt tyb,
                          double& proj_dx, double& proj_dy,
                          double& out_sdx, double& out_sdy) {
        const NFPEntry& ent = get_nfp(va, vb);
        cInt dx = txb - txa;
        cInt dy = tyb - tya;
        if (dx <= ent.minx || dx >= ent.maxx || dy <= ent.miny || dy >= ent.maxy) {
            return 0.0;
        }

        IntPoint pt(dx, dy);
        int winding = 0;
        for (const auto& pi : ent.paths) {
            int pip = PointInPolygon(pt, pi.path);
            if (pip == -1) return 0.0;
            if (pip == 1) winding += (pi.is_ccw ? 1 : -1);
        }
        if (winding == 0) return 0.0;

        double px = static_cast<double>(dx);
        double py = static_cast<double>(dy);
        double best_d2 = 1e30;
        double best_qx = px, best_qy = py;
        double best_sdx = 1.0, best_sdy = 0.0;
        for (const auto& s : ent.segs) {
            double d2, qx, qy;
            point_seg_dist2(px, py, s, d2, qx, qy);
            if (d2 < best_d2) {
                best_d2 = d2;
                best_qx = qx;
                best_qy = qy;
                best_sdx = s.dx;
                best_sdy = s.dy;
            }
        }
        if (best_d2 <= 4.0) return 0.0;
        proj_dx = best_qx;
        proj_dy = best_qy;
        out_sdx = best_sdx;
        out_sdy = best_sdy;
        return best_d2 * 1e-6;
    }

    double nfp_overlap(int va, cInt txa, cInt tya, int vb, cInt txb, cInt tyb,
                       double& proj_dx, double& proj_dy) {
        double sdx, sdy;
        return nfp_overlap_ex(va, txa, tya, vb, txb, tyb, proj_dx, proj_dy, sdx, sdy);
    }

    struct CrossEvt {
        double y;
        int wd;
    };

    struct BlfScratch {
        std::vector<int> hits;
        std::vector<cInt> cand_x;
        std::vector<CrossEvt> evts;
        std::vector<std::pair<cInt, cInt>> free_ints;
    };

    bool run_blf_single_variant(
        const Variant& var,
        cInt start_x,
        cInt ext_L,
        const std::vector<int>& placed_var,
        const std::vector<cInt>& placed_tx,
        const std::vector<cInt>& placed_ty,
        const std::vector<BBox4>& placed_bb,
        double alpha,
        double beta,
        double lam,
        bool y_flip,
        double best_score_cutoff,
        BlfScratch& sc_buf,
        cInt& out_tx,
        cInt& out_ty,
        double& out_score,
        cInt& out_new_lb
    ) {
        cInt ifp_x0 = var.ifp_x0;
        cInt ifp_y0 = var.ifp_y0;
        cInt ifp_x1 = var.ifp_x1 + (ext_L - L);
        cInt ifp_y1 = var.ifp_y1;
        if (ifp_x0 > ifp_x1 || ifp_y0 > ifp_y1 || start_x > ifp_x1) {
            out_new_lb = ifp_x1 + 1;
            return false;
        }

        cInt v_width = static_cast<cInt>(std::llround((var.ex_x1 - var.ex_x0) * SCALE));
        cInt w_win = std::max<cInt>(240 * SCALE, static_cast<cInt>(1.5 * v_width));
        double x_off_mm = (1.0 - alpha) * var.ex_x0 + alpha * var.ex_x1;
        double W_mm = static_cast<double>(W) / SCALE;
        double max_contact_bonus = (lam > 0.0) ? (lam * 0.72 * var.perim_mm) : 0.0;

        cInt wx0 = std::max(ifp_x0, start_x);
        out_new_lb = wx0;

        int n_placed = static_cast<int>(placed_var.size());
        bool found_any = false;
        double best_sc = best_score_cutoff;
        cInt best_tx = 0, best_ty = 0;

        auto eval_cand = [&](cInt ctx, cInt cty, bool do_slide) {
            if (!is_point_valid_nfp(var.id, ctx, cty, ifp_x1, placed_var, placed_tx, placed_ty, placed_bb)) {
                return;
            }
            if (do_slide) {
                slide_compact(var, ifp_x1, y_flip, placed_var, placed_tx, placed_ty, placed_bb, ctx, cty);
            }
            double x_mm = static_cast<double>(ctx) / SCALE + x_off_mm;
            double y_mm = y_flip ? (W_mm - (static_cast<double>(cty) / SCALE + var.ex_y1))
                                 : (static_cast<double>(cty) / SCALE + var.ex_y0);
            double contact_mm = (lam > 0.0)
                ? compute_contact_mm(var, ctx, cty, sc_buf.hits, placed_var, placed_tx, placed_ty)
                : 0.0;
            double sc = x_mm + beta * y_mm - lam * contact_mm;
            if (!found_any || sc < best_sc) {
                found_any = true;
                best_sc = sc;
                best_tx = ctx;
                best_ty = cty;
            }
        };

        while (wx0 <= ifp_x1) {
            double min_possible = static_cast<double>(wx0) / SCALE + x_off_mm - max_contact_bonus;
            if (best_sc < 1e29 && min_possible > best_sc + 1e-6) {
                if (!found_any) out_new_lb = wx0;
                break;
            }

            cInt wx1 = std::min(ifp_x1, wx0 + w_win);
            if (wx1 < wx0) break;

            sc_buf.hits.clear();
            cInt fx0 = wx0 + var.bminx - CONTACT_BAND;
            cInt fx1 = wx1 + var.bmaxx + CONTACT_BAND;
            cInt fy0 = ifp_y0 + var.bminy - CONTACT_BAND;
            cInt fy1 = ifp_y1 + var.bmaxy + CONTACT_BAND;
            for (int i = 0; i < n_placed; ++i) {
                const BBox4& b = placed_bb[i];
                if (b.x1 >= fx0 && b.x0 <= fx1 && b.y1 >= fy0 && b.y0 <= fy1) {
                    sc_buf.hits.push_back(i);
                }
            }

            if (sc_buf.hits.empty()) {
                cInt tx = std::min(wx0, ifp_x1);
                cInt ty = y_flip ? ifp_y1 : ifp_y0;
                eval_cand(tx, ty, false);
                if (found_any) break;
            }

            // Build sorted candidate vertical slices in [wx0, wx1]
            sc_buf.cand_x.clear();
            sc_buf.cand_x.push_back(wx0);
            constexpr cInt kStep = 3000;  // 3.0 mm scanline grid (tightened sub-mm by slide_compact)
            for (cInt gx = ((wx0 / kStep) + 1) * kStep; gx <= wx1; gx += kStep) {
                sc_buf.cand_x.push_back(gx);
            }
            sc_buf.cand_x.push_back(wx1);

            for (int idx : sc_buf.hits) {
                const NFPEntry& ent = get_nfp(placed_var[idx], var.id);
                cInt rx = placed_tx[idx] + ent.maxx + 2;
                if (rx >= wx0 && rx <= wx1) sc_buf.cand_x.push_back(rx);
                cInt lx = placed_tx[idx] + ent.minx - 2;
                if (lx >= wx0 && lx <= wx1) sc_buf.cand_x.push_back(lx);
            }
            std::sort(sc_buf.cand_x.begin(), sc_buf.cand_x.end());
            sc_buf.cand_x.erase(std::unique(sc_buf.cand_x.begin(), sc_buf.cand_x.end()), sc_buf.cand_x.end());

            for (cInt x0 : sc_buf.cand_x) {
                double slice_lb = static_cast<double>(x0) / SCALE + x_off_mm - max_contact_bonus;
                if (best_sc < 1e29 && slice_lb > best_sc + 1e-6) {
                    break;
                }

                sc_buf.evts.clear();
                for (int idx : sc_buf.hits) {
                    cInt ax = placed_tx[idx];
                    cInt ay = placed_ty[idx];
                    const NFPEntry& ent = get_nfp(placed_var[idx], var.id);
                    cInt dx = x0 - ax;
                    if (dx < ent.minx || dx >= ent.maxx) continue;
                    double d_dx = static_cast<double>(dx);
                    double d_ay = static_cast<double>(ay);
                    for (const auto& se : ent.scan_edges) {
                        if (se.x_min > dx) break;
                        if (dx >= se.x_max) continue;
                        double yc = d_ay + se.y1 + (d_dx - se.x1) * se.slope;
                        sc_buf.evts.push_back({yc, se.w_delta});
                    }
                }

                if (sc_buf.evts.empty()) {
                    cInt cy0 = y_flip ? ifp_y1 : ifp_y0;
                    eval_cand(x0, cy0, true);
                    if (ifp_y1 > ifp_y0) {
                        cInt cy1 = y_flip ? ifp_y0 : ifp_y1;
                        eval_cand(x0, cy1, true);
                    }
                    continue;
                }

                std::sort(sc_buf.evts.begin(), sc_buf.evts.end(),
                          [](const CrossEvt& a, const CrossEvt& b) { return a.y < b.y; });

                sc_buf.free_ints.clear();
                int winding = 0;
                cInt cur_start = ifp_y0;
                size_t ei = 0, en = sc_buf.evts.size();
                while (ei < en) {
                    double y_val = sc_buf.evts[ei].y;
                    int dw = 0;
                    while (ei < en && std::abs(sc_buf.evts[ei].y - y_val) < 1e-4) {
                        dw += sc_buf.evts[ei].wd;
                        ei++;
                    }
                    int new_w = winding + dw;
                    if (winding == 0 && new_w != 0) {
                        cInt y_end = static_cast<cInt>(std::floor(y_val)) - 2;
                        cInt a = std::max(cur_start, ifp_y0);
                        cInt b = std::min(y_end, ifp_y1);
                        if (a <= b) sc_buf.free_ints.emplace_back(a, b);
                    } else if (winding != 0 && new_w == 0) {
                        cur_start = std::max(ifp_y0, static_cast<cInt>(std::ceil(y_val)) + 2);
                    }
                    winding = new_w;
                }
                if (winding == 0) {
                    cInt a = std::max(cur_start, ifp_y0);
                    cInt b = ifp_y1;
                    if (a <= b) sc_buf.free_ints.emplace_back(a, b);
                }

                for (const auto& iv : sc_buf.free_ints) {
                    cInt ya = iv.first;
                    cInt yb = iv.second;
                    cInt first_y = y_flip ? yb : ya;
                    cInt second_y = y_flip ? ya : yb;
                    eval_cand(x0, first_y, true);
                    if (yb > ya) {
                        eval_cand(x0, second_y, true);
                    }
                }
            }

            if (found_any) {
                break;
            }
            if (wx1 >= ifp_x1) {
                out_new_lb = ifp_x1 + 1;
                break;
            }
            wx0 = wx1 + 1;
            out_new_lb = wx0;
        }

        if (found_any && best_sc < best_score_cutoff) {
            out_tx = best_tx;
            out_ty = best_ty;
            out_score = best_sc;
            return true;
        }
        return false;
    }

    int run_blf_internal(
        const int* order_type_id,
        int n_items,
        double alpha,
        double beta,
        double lam,
        bool y_flip,
        cInt ext_L,
        int abort_after,
        bool use_repair,
        int var_limit,
        Clock::time_point deadline,
        const std::atomic<bool>* stop_flag,
        std::vector<int>& out_var,
        std::vector<cInt>& out_tx,
        std::vector<cInt>& out_ty,
        std::vector<int>& out_placed_mask
    ) {
        ensure_cache();
        int V = V_cap;
        std::vector<cInt> lb(V, 0);
        for (int v = 0; v < V; ++v) lb[v] = variants[v].ifp_x0;

        std::vector<int> placed_var;
        std::vector<cInt> placed_tx, placed_ty;
        std::vector<BBox4> placed_bb;
        placed_var.reserve(n_items);
        placed_tx.reserve(n_items);
        placed_ty.reserve(n_items);
        placed_bb.reserve(n_items);

        out_var.assign(n_items, -1);
        out_tx.assign(n_items, 0);
        out_ty.assign(n_items, 0);
        out_placed_mask.assign(n_items, 0);

        BlfScratch sc_buf;
        std::vector<int> unplaced_indices;
        int n_placed = 0;
        int mid_repairs = 0;

        auto try_place_item = [&](int item_idx, const std::vector<int>& vlist, int lim) -> bool {
            bool best_found = false;
            int best_v = -1;
            cInt best_tx = 0, best_ty = 0;
            double best_sc = 1e30;

            int n_v = static_cast<int>(vlist.size());
            if (lim > 0 && lim < n_v) n_v = lim;
            for (int vi = 0; vi < n_v; ++vi) {
                if ((stop_flag && stop_flag->load(std::memory_order_relaxed)) ||
                    Clock::now() >= deadline) {
                    break;
                }
                int vid = vlist[vi];
                const Variant& var = variants[vid];
                cInt cand_tx = 0, cand_ty = 0, new_lb = lb[vid];
                double cand_sc = 0.0;
                bool ok = run_blf_single_variant(
                    var, lb[vid], ext_L, placed_var, placed_tx, placed_ty, placed_bb,
                    alpha, beta, lam, y_flip, best_sc, sc_buf, cand_tx, cand_ty, cand_sc, new_lb
                );
                lb[vid] = new_lb;
                if (ok && (!best_found || cand_sc < best_sc)) {
                    best_found = true;
                    best_v = vid;
                    best_tx = cand_tx;
                    best_ty = cand_ty;
                    best_sc = cand_sc;
                }
            }
            if (!best_found) return false;

            const Variant& bv = variants[best_v];
            placed_var.push_back(best_v);
            placed_tx.push_back(best_tx);
            placed_ty.push_back(best_ty);
            placed_bb.push_back({best_tx + bv.bminx, best_ty + bv.bminy,
                                 best_tx + bv.bmaxx, best_ty + bv.bmaxy});
            out_var[item_idx] = best_v;
            out_tx[item_idx] = best_tx;
            out_ty[item_idx] = best_ty;
            out_placed_mask[item_idx] = 1;
            n_placed++;
            return true;
        };

        bool aborted = false;
        for (int i = 0; i < n_items; ++i) {
            if ((stop_flag && stop_flag->load(std::memory_order_relaxed)) ||
                Clock::now() >= deadline) {
                aborted = true;
                break;
            }
            int tid = order_type_id[i];
            bool ok = try_place_item(i, type_normal_vars[tid], var_limit);
            if (!ok && use_repair && i >= (n_items * 3) / 4 && mid_repairs < 8 && !type_repair_vars[tid].empty()) {
                ok = try_place_item(i, type_repair_vars[tid], 0);
                if (ok) mid_repairs++;
            }
            if (!ok) {
                unplaced_indices.push_back(i);
                if (abort_after > 0 && static_cast<int>(unplaced_indices.size()) > abort_after) {
                    aborted = true;
                    break;
                }
            }
        }

        if (!aborted && use_repair && !unplaced_indices.empty() && unplaced_indices.size() <= 4) {
            std::vector<int> still_unplaced;
            for (int i : unplaced_indices) {
                if ((stop_flag && stop_flag->load(std::memory_order_relaxed)) ||
                    Clock::now() >= deadline) {
                    aborted = true;
                    still_unplaced.push_back(i);
                    break;
                }
                int tid = order_type_id[i];
                if (type_repair_vars[tid].empty() || !try_place_item(i, type_repair_vars[tid], 0)) {
                    still_unplaced.push_back(i);
                }
            }
            unplaced_indices.swap(still_unplaced);
        }

        return (!aborted && unplaced_indices.empty() && n_placed == n_items) ? 1 : 0;
    }

    int run_gls_internal(
        const int* order_type_id,
        int n_items,
        double alpha,
        double compress_split,
        uint64_t seed,
        Clock::time_point deadline,
        const std::atomic<bool>* stop_flag,
        std::vector<int>& out_var,
        std::vector<cInt>& out_tx,
        std::vector<cInt>& out_ty
    ) {
        ensure_cache();
        if (n_items <= 0) return 1;
        for (int i = 0; i < n_items; ++i) {
            if (type_normal_vars[order_type_id[i]].empty()) return 0;
        }

        std::mt19937_64 rng(seed);

        std::vector<int> mask;
        cInt ext_L = static_cast<cInt>(L * 1.25);
        run_blf_internal(
            order_type_id, n_items, alpha, 0.03, 0.16, false,
            ext_L, n_items + 1, false, 0, deadline, stop_flag,
            out_var, out_tx, out_ty, mask
        );
        if ((stop_flag && stop_flag->load(std::memory_order_relaxed)) || Clock::now() >= deadline) {
            return 0;
        }
        for (int i = 0; i < n_items; ++i) {
            if (!mask[i]) return 0;
        }

        auto compute_max_right = [&]() -> cInt {
            cInt mr = 0;
            for (int i = 0; i < n_items; ++i) {
                const Variant& v = variants[out_var[i]];
                cInt r_edge = out_tx[i] + static_cast<cInt>(std::ceil(v.ex_x1 * SCALE));
                if (r_edge > mr) mr = r_edge;
            }
            return mr;
        };

        cInt max_right = compute_max_right();
        if (max_right <= L) {
            return 1;
        }
        if (max_right > static_cast<cInt>(L * 1.22)) {
            return 0;
        }

        auto eff_x1 = [&](const Variant& v, cInt cL) -> cInt {
            return v.ifp_x1 + (cL - L);
        };

        std::vector<BBox4> cur_bb(n_items);
        auto update_bb = [&](int i) {
            const Variant& v = variants[out_var[i]];
            cur_bb[i] = {out_tx[i] + v.bminx, out_ty[i] + v.bminy,
                         out_tx[i] + v.bmaxx, out_ty[i] + v.bmaxy};
        };

        auto shrink_to = [&](cInt target_L) {
            cInt cur_mr = compute_max_right();
            cInt tail_start = std::max<cInt>(0, target_L - 600 * SCALE);
            if (cur_mr > target_L && cur_mr > tail_start) {
                double ratio = static_cast<double>(target_L - tail_start) / static_cast<double>(cur_mr - tail_start);
                for (int i = 0; i < n_items; ++i) {
                    const Variant& v = variants[out_var[i]];
                    cInt lim = eff_x1(v, target_L);
                    cInt nx = out_tx[i];
                    if (nx > tail_start) {
                        nx = tail_start + static_cast<cInt>(std::llround((nx - tail_start) * ratio));
                    }
                    out_tx[i] = std::clamp(nx, v.ifp_x0, lim);
                }
            } else {
                for (int i = 0; i < n_items; ++i) {
                    const Variant& v = variants[out_var[i]];
                    out_tx[i] = std::clamp(out_tx[i], v.ifp_x0, eff_x1(v, target_L));
                }
            }
            for (int i = 0; i < n_items; ++i) update_bb(i);
        };

        cInt excess = max_right - L;
        cInt shrink_step = std::max<cInt>(20 * SCALE, excess / 4);
        cInt cur_L = std::max(L, max_right - shrink_step);
        shrink_to(cur_L);

        std::unordered_map<uint64_t, int> penalties;
        penalties.reserve(256);
        auto pair_key = [](int a, int b) -> uint64_t {
            if (a > b) std::swap(a, b);
            return (static_cast<uint64_t>(a) << 20) | static_cast<uint64_t>(b);
        };
        auto get_pen = [&](int a, int b) -> int {
            auto it = penalties.find(pair_key(a, b));
            return (it == penalties.end()) ? 0 : it->second;
        };

        const double gls_lambda = 0.35;

        auto eval_piece = [&](int u, int vid, cInt tx, cInt ty, bool use_pen, double cutoff) -> double {
            const Variant& v = variants[vid];
            BBox4 bu = {tx + v.bminx, ty + v.bminy, tx + v.bmaxx, ty + v.bmaxy};
            double total = 0.0;
            double pdx = 0.0, pdy = 0.0;
            for (int i = 0; i < n_items; ++i) {
                if (i == u) continue;
                if (!bbox_overlap_strict(bu, cur_bb[i])) continue;
                double pd2 = nfp_overlap(out_var[i], out_tx[i], out_ty[i], vid, tx, ty, pdx, pdy);
                if (pd2 > 0.0) {
                    double w = use_pen ? (1.0 + gls_lambda * get_pen(u, i)) : 1.0;
                    total += w * pd2;
                    if (total >= cutoff) return total;
                }
            }
            return total;
        };

        struct ColInfo {
            int other;
            double pd2;
            double w;
            cInt proj_tx;
            cInt proj_ty;
            double tan_ux;
            double tan_uy;
        };

        auto find_pocket_zero = [&](int u, int vid, cInt center_x, cInt cL, cInt& res_tx, cInt& res_ty) -> bool {
            const Variant& v = variants[vid];
            cInt lim_x1 = eff_x1(v, cL);
            if (v.ifp_x0 > lim_x1 || v.ifp_y0 > v.ifp_y1) return false;
            cInt half_w = 125 * SCALE;
            cInt wx0 = std::max(v.ifp_x0, center_x - half_w);
            cInt wx1 = std::min(lim_x1, center_x + half_w);
            if (wx1 <= wx0) wx1 = std::min(lim_x1, wx0 + 250 * SCALE);
            if (wx1 <= wx0) return false;

            cInt fx0 = wx0 + v.bminx, fx1 = wx1 + v.bmaxx;
            cInt fy0 = v.ifp_y0 + v.bminy, fy1 = v.ifp_y1 + v.bmaxy;

            Clipper pc;
            cInt wy0 = v.ifp_y0;
            cInt wy1 = (v.ifp_y1 > v.ifp_y0) ? v.ifp_y1 : (v.ifp_y0 + 1);
            Path subj = {{wx0, wy0}, {wx1, wy0}, {wx1, wy1}, {wx0, wy1}};
            pc.AddPath(subj, ptSubject, true);

            bool any_hit = false;
            for (int i = 0; i < n_items; ++i) {
                if (i == u) continue;
                const BBox4& b = cur_bb[i];
                if (b.x1 >= fx0 && b.x0 <= fx1 && b.y1 >= fy0 && b.y0 <= fy1) {
                    any_hit = true;
                    const NFPEntry& ent = get_nfp(out_var[i], vid);
                    cInt ax = out_tx[i], ay = out_ty[i];
                    for (const auto& pi : ent.paths) {
                        Path tr;
                        tr.reserve(pi.path.size());
                        for (const auto& pt : pi.path) tr.emplace_back(pt.X + ax, pt.Y + ay);
                        pc.AddPath(tr, ptClip, true);
                    }
                }
            }
            if (!any_hit) {
                res_tx = wx0;
                res_ty = v.ifp_y0;
                return true;
            }
            Paths sol;
            pc.Execute(ctDifference, sol, pftNonZero, pftNonZero);
            for (const auto& sp : sol) {
                for (const auto& pt : sp) {
                    if (pt.X >= v.ifp_x0 && pt.X <= lim_x1 && pt.Y >= v.ifp_y0 && pt.Y <= v.ifp_y1) {
                        res_tx = pt.X;
                        res_ty = pt.Y;
                        return true;
                    }
                }
            }
            return false;
        };

        std::vector<int> colliding;
        std::vector<ColInfo> cols;
        int kicks = 0;
        int passes = 0;
        double prev_pass_E = 1e30;
        int stall_passes = 0;

        while (Clock::now() < deadline &&
               !(stop_flag && stop_flag->load(std::memory_order_relaxed))) {
            colliding.clear();
            double total_raw_E = 0.0;
            for (int i = 0; i < n_items; ++i) {
                double ei = eval_piece(i, out_var[i], out_tx[i], out_ty[i], false, 1e30);
                if (ei > 0.0) {
                    colliding.push_back(i);
                    total_raw_E += ei;
                }
            }
            passes++;

            if (colliding.empty()) {
                if (cur_L <= L) {
                    return 1;
                }
                cInt cur_mr = compute_max_right();
                cInt next_L = std::max(L, std::min(cur_L, cur_mr) - shrink_step);
                cur_L = next_L;
                shrink_to(cur_L);
                penalties.clear();
                prev_pass_E = 1e30;
                stall_passes = 0;
                continue;
            }

            if (total_raw_E >= prev_pass_E * 0.99) {
                stall_passes++;
            } else {
                stall_passes = 0;
            }
            prev_pass_E = std::min(prev_pass_E, total_raw_E);

            std::shuffle(colliding.begin(), colliding.end(), rng);
            bool any_improved = false;

            for (int u : colliding) {
                if (Clock::now() >= deadline ||
                    (stop_flag && stop_flag->load(std::memory_order_relaxed))) {
                    return 0;
                }

                int tid = order_type_id[u];
                int cur_v = out_var[u];
                const Variant& cv = variants[cur_v];
                cInt cv_lim_x1 = eff_x1(cv, cur_L);

                cols.clear();
                double cur_E = 0.0;
                for (int i = 0; i < n_items; ++i) {
                    if (i == u) continue;
                    if (!bbox_overlap_strict(cur_bb[u], cur_bb[i])) continue;
                    double pdx = 0.0, pdy = 0.0, sdx = 1.0, sdy = 0.0;
                    double pd2 = nfp_overlap_ex(out_var[i], out_tx[i], out_ty[i], cur_v, out_tx[u], out_ty[u],
                                                pdx, pdy, sdx, sdy);
                    if (pd2 > 0.0) {
                        double w = 1.0 + gls_lambda * get_pen(u, i);
                        cur_E += w * pd2;
                        double ddx = pdx - static_cast<double>(out_tx[u] - out_tx[i]);
                        double ddy = pdy - static_cast<double>(out_ty[u] - out_ty[i]);
                        double dn = std::hypot(ddx, ddy);
                        cInt px_out = out_tx[i] + static_cast<cInt>(std::llround(pdx + (dn > 1e-9 ? 3.0 * ddx / dn : 0.0)));
                        cInt py_out = out_ty[i] + static_cast<cInt>(std::llround(pdy + (dn > 1e-9 ? 3.0 * ddy / dn : 0.0)));
                        px_out = std::clamp(px_out, cv.ifp_x0, cv_lim_x1);
                        py_out = std::clamp(py_out, cv.ifp_y0, cv.ifp_y1);
                        double sn = std::hypot(sdx, sdy);
                        double tux = (sn > 1e-9) ? (sdx / sn) : 1.0;
                        double tuy = (sn > 1e-9) ? (sdy / sn) : 0.0;
                        cols.push_back({i, pd2, w, px_out, py_out, tux, tuy});
                    }
                }
                if (cols.empty()) continue;

                double best_E = cur_E;
                int best_v = cur_v;
                cInt best_tx = out_tx[u], best_ty = out_ty[u];

                auto test_cand = [&](int vid, cInt cx, cInt cy) {
                    double e = eval_piece(u, vid, cx, cy, true, best_E);
                    if (e < best_E - 1e-9) {
                        best_E = e;
                        best_v = vid;
                        best_tx = cx;
                        best_ty = cy;
                    }
                };

                double sum_w = 0.0, rep_x = 0.0, rep_y = 0.0;
                for (const auto& c : cols) {
                    test_cand(cur_v, c.proj_tx, c.proj_ty);
                    // Tangential edge-slide along NFP segment (critical for slanted polygon faces)
                    for (double ts : {-30000.0, -12000.0, -4000.0, 4000.0, 12000.0, 30000.0}) {
                        cInt tx_t = std::clamp(c.proj_tx + static_cast<cInt>(std::llround(ts * c.tan_ux)),
                                               cv.ifp_x0, cv_lim_x1);
                        cInt ty_t = std::clamp(c.proj_ty + static_cast<cInt>(std::llround(ts * c.tan_uy)),
                                               cv.ifp_y0, cv.ifp_y1);
                        test_cand(cur_v, tx_t, ty_t);
                    }
                    sum_w += c.w;
                    rep_x += c.w * static_cast<double>(c.proj_tx - out_tx[u]);
                    rep_y += c.w * static_cast<double>(c.proj_ty - out_ty[u]);
                }
                if (sum_w > 0.0) {
                    for (double s_alpha : {0.6, 1.0, 1.35}) {
                        cInt cx = std::clamp(out_tx[u] + static_cast<cInt>(std::llround(s_alpha * rep_x / sum_w)),
                                             cv.ifp_x0, cv_lim_x1);
                        cInt cy = std::clamp(out_ty[u] + static_cast<cInt>(std::llround(s_alpha * rep_y / sum_w)),
                                             cv.ifp_y0, cv.ifp_y1);
                        test_cand(cur_v, cx, cy);
                    }
                }

                if (best_E > 0.0) {
                    static constexpr int kDirs[8][2] = {
                        {-1, 0}, {1, 0}, {0, -1}, {0, 1},
                        {-1, -1}, {-1, 1}, {1, -1}, {1, 1}
                    };
                    static constexpr cInt kScales[6] = {
                        32 * SCALE, 10 * SCALE, 3 * SCALE, 1 * SCALE, 300, 100
                    };
                    for (cInt sc : kScales) {
                        bool moved_scale = false;
                        for (int d = 0; d < 8; ++d) {
                            cInt cx = std::clamp(best_tx + kDirs[d][0] * sc, cv.ifp_x0, cv_lim_x1);
                            cInt cy = std::clamp(best_ty + kDirs[d][1] * sc, cv.ifp_y0, cv.ifp_y1);
                            if (cx == best_tx && cy == best_ty) continue;
                            double prev_b = best_E;
                            test_cand(best_v, cx, cy);
                            if (best_E < prev_b) moved_scale = true;
                        }
                        if (!moved_scale && sc >= 10 * SCALE) continue;
                        if (best_E == 0.0) break;
                    }
                }

                if (best_E > 0.0) {
                    const auto& all_vars = type_normal_vars[tid];
                    bool zero_found = false;
                    if (colliding.size() <= 10 && !all_vars.empty() &&
                        (deadline - Clock::now()) > std::chrono::milliseconds(800)) {
                        for (size_t vi = 0; vi < all_vars.size() && vi < 4 && !zero_found; ++vi) {
                            int vid = (vi == 0) ? cur_v : all_vars[rng() % all_vars.size()];
                            const Variant& vv = variants[vid];
                            cInt vv_lim = eff_x1(vv, cur_L);
                            if (vv.ifp_x0 > vv_lim || vv.ifp_y0 > vv.ifp_y1) continue;
                            cInt px = 0, py = 0;
                            std::uniform_int_distribution<cInt> dx(vv.ifp_x0, vv_lim);
                            cInt centers[2] = {std::clamp(out_tx[u], vv.ifp_x0, vv_lim), dx(rng)};
                            for (cInt c_x : centers) {
                                if (find_pocket_zero(u, vid, c_x, cur_L, px, py)) {
                                    if (eval_piece(u, vid, px, py, false, 1e-12) == 0.0) {
                                        best_E = 0.0;
                                        best_v = vid;
                                        best_tx = px;
                                        best_ty = py;
                                        zero_found = true;
                                        break;
                                    }
                                }
                            }
                        }
                    }

                    if (!zero_found && all_vars.size() > 1) {
                        for (size_t r_idx = 0; r_idx < all_vars.size(); ++r_idx) {
                            int vid = all_vars[r_idx];
                            if (vid == cur_v) continue;
                            const Variant& vv = variants[vid];
                            cInt vv_lim = eff_x1(vv, cur_L);
                            if (vv.ifp_x0 <= vv_lim && vv.ifp_y0 <= vv.ifp_y1) {
                                test_cand(vid, std::clamp(best_tx, vv.ifp_x0, vv_lim),
                                          std::clamp(best_ty, vv.ifp_y0, vv.ifp_y1));
                            }
                        }
                    }
                }

                if (best_E < cur_E - 1e-9) {
                    out_var[u] = best_v;
                    out_tx[u] = best_tx;
                    out_ty[u] = best_ty;
                    update_bb(u);
                    any_improved = true;
                } else if (n_items > 1) {
                    for (int sw = 0; sw < 2; ++sw) {
                        int m = static_cast<int>(rng() % n_items);
                        if (m == u || order_type_id[m] == tid) continue;
                        int vm = out_var[m];
                        const Variant& mvar = variants[vm];
                        cInt cx_u = std::clamp(out_tx[m], cv.ifp_x0, cv_lim_x1);
                        cInt cy_u = std::clamp(out_ty[m], cv.ifp_y0, cv.ifp_y1);
                        cInt cx_m = std::clamp(out_tx[u], mvar.ifp_x0, eff_x1(mvar, cur_L));
                        cInt cy_m = std::clamp(out_ty[u], mvar.ifp_y0, mvar.ifp_y1);

                        double em_old = eval_piece(m, vm, out_tx[m], out_ty[m], true, 1e30);
                        cInt old_ux = out_tx[u], old_uy = out_ty[u];
                        BBox4 old_ubb = cur_bb[u];
                        out_tx[u] = cx_u; out_ty[u] = cy_u; update_bb(u);
                        double eu_new = eval_piece(u, cur_v, cx_u, cy_u, true, cur_E + em_old);
                        double em_new = eval_piece(m, vm, cx_m, cy_m, true, cur_E + em_old - eu_new);

                        if (eu_new + em_new < cur_E + em_old - 1e-6) {
                            out_tx[m] = cx_m; out_ty[m] = cy_m; update_bb(m);
                            any_improved = true;
                            break;
                        } else {
                            out_tx[u] = old_ux; out_ty[u] = old_uy; cur_bb[u] = old_ubb;
                        }
                    }
                }
            }

            if (!any_improved || stall_passes >= 6) {
                stall_passes = 0;
                struct PairUtil { int a, b; double util; };
                std::vector<PairUtil> pair_utils;
                double max_util = -1.0;
                double pdx = 0.0, pdy = 0.0;
                for (int u : colliding) {
                    for (int i = u + 1; i < n_items; ++i) {
                        if (!bbox_overlap_strict(cur_bb[u], cur_bb[i])) continue;
                        double pd2 = nfp_overlap(out_var[u], out_tx[u], out_ty[u],
                                                 out_var[i], out_tx[i], out_ty[i], pdx, pdy);
                        if (pd2 > 0.0) {
                            double util = pd2 / (1.0 + get_pen(u, i));
                            pair_utils.push_back({u, i, util});
                            if (util > max_util) max_util = util;
                        }
                    }
                }
                if (!pair_utils.empty()) {
                    int pa = -1, pb = -1;
                    for (const auto& pu : pair_utils) {
                        if (pu.util >= 0.8 * max_util) {
                            penalties[pair_key(pu.a, pu.b)] += 1;
                            if (pu.util == max_util) { pa = pu.a; pb = pu.b; }
                        }
                    }
                    if (pa >= 0) {
                        int victim = (rng() % 2 == 0) ? pa : pb;
                        int vtid = order_type_id[victim];
                        const auto& all_vars = type_normal_vars[vtid];
                        double best_v_E = eval_piece(victim, out_var[victim], out_tx[victim], out_ty[victim], true, 1e30);
                        int bvid = out_var[victim];
                        cInt btx = out_tx[victim], bty = out_ty[victim];
                        for (size_t vi = 0; vi < all_vars.size() && vi < 4; ++vi) {
                            int vid = all_vars[vi];
                            const Variant& vv = variants[vid];
                            cInt x0 = vv.ifp_x0, x1 = eff_x1(vv, cur_L);
                            cInt y0 = vv.ifp_y0, y1 = vv.ifp_y1;
                            if (x0 > x1 || y0 > y1) continue;
                            for (int gx = 0; gx < 16; ++gx) {
                                cInt cx = x0 + ((x1 - x0) * gx) / 15;
                                for (int gy = 0; gy < 4; ++gy) {
                                    cInt cy = y0 + ((y1 - y0) * gy) / 3;
                                    double e = eval_piece(victim, vid, cx, cy, true, best_v_E);
                                    if (e < best_v_E - 1e-9) {
                                        best_v_E = e;
                                        bvid = vid;
                                        btx = cx;
                                        bty = cy;
                                    }
                                }
                            }
                        }
                        if (bvid != out_var[victim] || btx != out_tx[victim] || bty != out_ty[victim]) {
                            out_var[victim] = bvid;
                            out_tx[victim] = btx;
                            out_ty[victim] = bty;
                            update_bb(victim);
                        }
                    }
                }

                kicks++;
                if (kicks % 200 == 0) {
                    for (auto& kv : penalties) kv.second = (kv.second + 1) / 2;
                }
            }
        }
        return 0;
    }

    int run_lns_internal(
        const int* order_type_id,
        int n_items,
        double alpha,
        double init_beta,
        double init_lam,
        bool init_yflip,
        int init_var_limit,
        uint64_t seed,
        Clock::time_point deadline,
        const std::atomic<bool>* stop_flag,
        std::vector<int>& out_var,
        std::vector<cInt>& out_tx,
        std::vector<cInt>& out_ty,
        std::vector<int>& out_mask,
        const int* seed_var = nullptr,
        const cInt* seed_tx = nullptr,
        const cInt* seed_ty = nullptr,
        const int* seed_mask = nullptr
    ) {
        ensure_cache();
        if (n_items <= 0) return 1;
        for (int i = 0; i < n_items; ++i) {
            if (type_normal_vars[order_type_id[i]].empty()) return 0;
        }

        std::mt19937_64 rng(seed);

        auto type_area_mm2 = [&](int tid) -> double {
            const auto& vl = type_normal_vars[tid];
            if (vl.empty()) return 1.0;
            return variants[vl[0]].buf_area / (static_cast<double>(SCALE) * SCALE);
        };

        auto eval_unplaced = [&](const std::vector<int>& mask, int& out_cnt, double& out_area) {
            out_cnt = 0;
            out_area = 0.0;
            for (int i = 0; i < n_items; ++i) {
                if (!mask[i]) {
                    out_cnt++;
                    out_area += type_area_mm2(order_type_id[i]);
                }
            }
        };

        // Initial warm start on [0, L]
        std::vector<int> best_var, best_mask;
        std::vector<cInt> best_tx, best_ty;
        int ok = 0;
        if (seed_var != nullptr) {
            // Warm start from a layout built elsewhere (e.g. by the FFT solver): keep it as the incumbent.
            best_var.assign(seed_var, seed_var + n_items);
            best_tx.assign(seed_tx, seed_tx + n_items);
            best_ty.assign(seed_ty, seed_ty + n_items);
            best_mask.assign(seed_mask, seed_mask + n_items);
            ok = 1;
            for (int i = 0; i < n_items; ++i) if (!best_mask[i]) { ok = 0; break; }
        } else {
            ok = run_blf_internal(
                order_type_id, n_items, alpha, init_beta, init_lam, init_yflip,
                L, n_items + 1, false, init_var_limit, deadline, stop_flag,
                best_var, best_tx, best_ty, best_mask
            );
        }
        if (ok) {
            out_var.swap(best_var);
            out_tx.swap(best_tx);
            out_ty.swap(best_ty);
            out_mask.swap(best_mask);
            return 1;
        }
        if ((stop_flag && stop_flag->load(std::memory_order_relaxed)) || Clock::now() >= deadline) {
            out_var.swap(best_var);
            out_tx.swap(best_tx);
            out_ty.swap(best_ty);
            out_mask.swap(best_mask);
            return 0;
        }

        int best_unp_cnt = 0;
        double best_unp_area = 0.0;
        eval_unplaced(best_mask, best_unp_cnt, best_unp_area);

        std::vector<int> cur_var = best_var;
        std::vector<cInt> cur_tx = best_tx;
        std::vector<cInt> cur_ty = best_ty;
        std::vector<int> cur_mask = best_mask;
        int cur_unp_cnt = best_unp_cnt;
        double cur_unp_area = best_unp_area;

        BlfScratch sc_buf;
        int V = V_cap;
        std::vector<cInt> lb(V, 0);
        std::vector<int> placed_var;
        std::vector<cInt> placed_tx, placed_ty;
        std::vector<BBox4> placed_bb;
        placed_var.reserve(n_items);
        placed_tx.reserve(n_items);
        placed_ty.reserve(n_items);
        placed_bb.reserve(n_items);

        static constexpr cInt kBands[5] = {1100 * SCALE, 1700 * SCALE, 2500 * SCALE, 3500 * SCALE, 4600 * SCALE};
        static constexpr double kAlphas[4] = {1.0, 0.8, 0.5, 0.0};
        static constexpr double kBetas[3] = {1e-4, 0.02, 0.05};
        static constexpr double kLams[5] = {0.0, 0.06, 0.13, 0.20, 0.28};

        int iter = 0;
        int stall = 0;

        while (Clock::now() < deadline &&
               !(stop_flag && stop_flag->load(std::memory_order_relaxed))) {
            iter++;
            if (stall >= 10) {
                cur_var = best_var;
                cur_tx = best_tx;
                cur_ty = best_ty;
                cur_mask = best_mask;
                cur_unp_cnt = best_unp_cnt;
                cur_unp_area = best_unp_area;
                stall = 0;
            }

            std::vector<int> cand_var = cur_var;
            std::vector<cInt> cand_tx = cur_tx;
            std::vector<cInt> cand_ty = cur_ty;
            std::vector<int> cand_mask = cur_mask;

            // Choose Ruin operator: 0-1=Right-Tail Band, 2=Low-Density Strip, 3=Cavity, 4=Large-Host+Cluster
            int op_roll = static_cast<int>(rng() % 5);
            std::vector<int> ruin_list;
            std::vector<int> prev_unp_list;
            cInt min_ruin_x = L;

            auto item_cx = [&](int i) -> cInt {
                const Variant& v = variants[cur_var[i]];
                return cur_tx[i] + static_cast<cInt>(std::llround(0.5 * (v.ex_x0 + v.ex_x1) * SCALE));
            };
            auto item_cy = [&](int i) -> cInt {
                const Variant& v = variants[cur_var[i]];
                return cur_ty[i] + static_cast<cInt>(std::llround(0.5 * (v.ex_y0 + v.ex_y1) * SCALE));
            };

            if (op_roll <= 1) {
                int band_idx = (iter + stall / 2) % 5;
                cInt cutoff_x = std::max<cInt>(0, L - kBands[band_idx]);
                for (int i = 0; i < n_items; ++i) {
                    if (!cur_mask[i]) {
                        prev_unp_list.push_back(i);
                    } else if (item_cx(i) >= cutoff_x) {
                        ruin_list.push_back(i);
                        cand_mask[i] = 0;
                        cInt lx = cur_tx[i] + static_cast<cInt>(std::floor(variants[cur_var[i]].ex_x0 * SCALE));
                        if (lx < min_ruin_x) min_ruin_x = lx;
                    }
                }
            } else if (op_roll == 2) {
                // Compute strip area in 10 x-bins of L/10
                double strip_area[10] = {0};
                cInt bin_w = std::max<cInt>(1, L / 10);
                for (int i = 0; i < n_items; ++i) {
                    if (!cur_mask[i]) continue;
                    int b = std::clamp<int>(static_cast<int>(item_cx(i) / bin_w), 0, 9);
                    strip_area[b] += type_area_mm2(order_type_id[i]);
                }
                int best_b = 3 + static_cast<int>(rng() % 5);
                double min_sa = 1e30;
                for (int b = 2; b <= 8; ++b) {
                    double jitter = strip_area[b] * (0.9 + 0.2 * static_cast<double>(rng() % 100) / 100.0);
                    if (jitter < min_sa) { min_sa = jitter; best_b = b; }
                }
                cInt rx0 = std::max<cInt>(0, best_b * bin_w - 400 * SCALE);
                cInt rx1 = (iter % 2 == 0) ? L : std::min(L, rx0 + 2200 * SCALE);
                for (int i = 0; i < n_items; ++i) {
                    if (!cur_mask[i]) {
                        prev_unp_list.push_back(i);
                    } else {
                        cInt cx = item_cx(i);
                        if (cx >= rx0 && cx <= rx1) {
                            ruin_list.push_back(i);
                            cand_mask[i] = 0;
                            cInt lx = cur_tx[i] + static_cast<cInt>(std::floor(variants[cur_var[i]].ex_x0 * SCALE));
                            if (lx < min_ruin_x) min_ruin_x = lx;
                        }
                    }
                }
            } else if (op_roll == 3) {
                // Localized cavity around (xc, yc) biased toward right half
                double u1 = static_cast<double>(rng() % 1000) / 1000.0;
                double u2 = static_cast<double>(rng() % 1000) / 1000.0;
                cInt xc = static_cast<cInt>((0.35 + 0.62 * u1) * L);
                cInt yc = static_cast<cInt>(u2 * W);
                std::vector<std::pair<double, int>> dists;
                dists.reserve(n_items);
                for (int i = 0; i < n_items; ++i) {
                    if (!cur_mask[i]) {
                        prev_unp_list.push_back(i);
                    } else {
                        double dx = static_cast<double>(item_cx(i) - xc);
                        double dy = static_cast<double>(item_cy(i) - yc);
                        dists.emplace_back(dx * dx + dy * dy, i);
                    }
                }
                size_t k_rm = std::min<size_t>(dists.size(), 30 + (rng() % 65));
                if (k_rm > 0) {
                    std::nth_element(dists.begin(), dists.begin() + k_rm, dists.end());
                    for (size_t k = 0; k < k_rm; ++k) {
                        int idx = dists[k].second;
                        ruin_list.push_back(idx);
                        cand_mask[idx] = 0;
                        cInt lx = cur_tx[idx] + static_cast<cInt>(std::floor(variants[cur_var[idx]].ex_x0 * SCALE));
                        if (lx < min_ruin_x) min_ruin_x = lx;
                    }
                }
            } else {
                // op_roll == 4: Large/concave host + local neighbor cluster ruin (allows 16-20 angle re-seating)
                std::vector<std::pair<double, int>> hosts;
                hosts.reserve(n_items);
                for (int i = 0; i < n_items; ++i) {
                    if (!cur_mask[i]) {
                        prev_unp_list.push_back(i);
                    } else if (item_cx(i) >= static_cast<cInt>(0.25 * L)) {
                        double sc = type_area_mm2(order_type_id[i]) * (0.7 + 0.6 * (static_cast<double>(rng() % 100) / 100.0));
                        hosts.emplace_back(-sc, i);
                    }
                }
                if (!hosts.empty()) {
                    size_t top_h = std::min<size_t>(hosts.size(), 8);
                    std::nth_element(hosts.begin(), hosts.begin() + top_h - 1, hosts.end());
                    int host_idx = hosts[rng() % top_h].second;
                    cInt xc = item_cx(host_idx);
                    cInt yc = item_cy(host_idx);
                    std::vector<std::pair<double, int>> dists;
                    dists.reserve(n_items);
                    for (int i = 0; i < n_items; ++i) {
                        if (!cur_mask[i]) continue;
                        double dx = static_cast<double>(item_cx(i) - xc);
                        double dy = static_cast<double>(item_cy(i) - yc);
                        dists.emplace_back(dx * dx + dy * dy, i);
                    }
                    size_t k_rm = std::min<size_t>(dists.size(), 25 + (rng() % 31));
                    if (k_rm > 0) {
                        std::nth_element(dists.begin(), dists.begin() + k_rm - 1, dists.end());
                        for (size_t k = 0; k < k_rm; ++k) {
                            int idx = dists[k].second;
                            ruin_list.push_back(idx);
                            cand_mask[idx] = 0;
                            cInt lx = cur_tx[idx] + static_cast<cInt>(std::floor(variants[cur_var[idx]].ex_x0 * SCALE));
                            if (lx < min_ruin_x) min_ruin_x = lx;
                        }
                    }
                }
            }

            if (ruin_list.empty() && prev_unp_list.empty()) continue;

            // Build kept prefix obstacles
            placed_var.clear();
            placed_tx.clear();
            placed_ty.clear();
            placed_bb.clear();
            for (int i = 0; i < n_items; ++i) {
                if (!cand_mask[i]) continue;
                int v = cand_var[i];
                const Variant& bv = variants[v];
                placed_var.push_back(v);
                placed_tx.push_back(cand_tx[i]);
                placed_ty.push_back(cand_ty[i]);
                placed_bb.push_back({cand_tx[i] + bv.bminx, cand_ty[i] + bv.bminy,
                                     cand_tx[i] + bv.bmaxx, cand_ty[i] + bv.bmaxy});
            }

            // Build recreation queue with unplaced-priority boosting
            struct QItem { double key; int idx; };
            std::vector<QItem> queue;
            queue.reserve(prev_unp_list.size() + ruin_list.size());
            int ord_mode = iter % 3;
            std::uniform_real_distribution<double> jit(0.80, 1.20);
            if (ord_mode == 0) {
                for (int i : prev_unp_list) {
                    queue.push_back({-(1e9 + type_area_mm2(order_type_id[i]) * jit(rng)), i});
                }
                for (int i : ruin_list) {
                    queue.push_back({-type_area_mm2(order_type_id[i]) * jit(rng), i});
                }
            } else if (ord_mode == 1) {
                for (int i : prev_unp_list) {
                    queue.push_back({-type_area_mm2(order_type_id[i]) * 1.45 * jit(rng), i});
                }
                for (int i : ruin_list) {
                    queue.push_back({-type_area_mm2(order_type_id[i]) * jit(rng), i});
                }
            } else {
                for (int i : prev_unp_list) {
                    queue.push_back({-type_area_mm2(order_type_id[i]) * 2.0, i});
                }
                for (int i : ruin_list) {
                    queue.push_back({-type_area_mm2(order_type_id[i]), i});
                }
            }
            std::sort(queue.begin(), queue.end(),
                      [](const QItem& a, const QItem& b) { return a.key < b.key; });

            double rec_alpha = kAlphas[rng() % 4];
            double rec_beta = kBetas[rng() % 3];
            double rec_lam = kLams[rng() % 5];
            bool rec_yflip = (rng() % 2 == 1);
            int rec_vlim = (iter % 3 == 0) ? 4 : ((iter % 3 == 1) ? 8 : 0);
            bool full_scan = (iter % 5 == 0);
            cInt base_x_floor = full_scan ? 0 : std::max<cInt>(0, min_ruin_x - 120 * SCALE);

            for (int v = 0; v < V; ++v) {
                cInt vw = static_cast<cInt>(std::llround((variants[v].ex_x1 - variants[v].ex_x0) * SCALE));
                lb[v] = std::max(variants[v].ifp_x0, base_x_floor - vw);
            }

            int rep_used = 0;
            int q_n = static_cast<int>(queue.size());
            bool timed_out = false;
            for (int qi = 0; qi < q_n; ++qi) {
                if ((stop_flag && stop_flag->load(std::memory_order_relaxed)) || Clock::now() >= deadline) {
                    timed_out = true;
                    break;
                }
                int item_idx = queue[qi].idx;
                int tid = order_type_id[item_idx];

                auto try_q = [&](const std::vector<int>& vlist, int lim) -> bool {
                    bool bf = false;
                    int bv_id = -1;
                    cInt btx = 0, bty = 0;
                    double bsc = 1e30;
                    int n_v = static_cast<int>(vlist.size());
                    if (lim > 0 && lim < n_v) n_v = lim;
                    for (int vi = 0; vi < n_v; ++vi) {
                        if ((stop_flag && stop_flag->load(std::memory_order_relaxed)) ||
                            Clock::now() >= deadline) {
                            break;
                        }
                        int vid = vlist[vi];
                        cInt ctx = 0, cty = 0, nlb = lb[vid];
                        double csc = 0.0;
                        bool found = run_blf_single_variant(
                            variants[vid], lb[vid], L, placed_var, placed_tx, placed_ty, placed_bb,
                            rec_alpha, rec_beta, rec_lam, rec_yflip, bsc, sc_buf, ctx, cty, csc, nlb
                        );
                        lb[vid] = nlb;
                        if (found && (!bf || csc < bsc)) {
                            bf = true;
                            bv_id = vid;
                            btx = ctx;
                            bty = cty;
                            bsc = csc;
                        }
                    }
                    if (!bf) return false;
                    const Variant& bv = variants[bv_id];
                    placed_var.push_back(bv_id);
                    placed_tx.push_back(btx);
                    placed_ty.push_back(bty);
                    placed_bb.push_back({btx + bv.bminx, bty + bv.bminy, btx + bv.bmaxx, bty + bv.bmaxy});
                    cand_var[item_idx] = bv_id;
                    cand_tx[item_idx] = btx;
                    cand_ty[item_idx] = bty;
                    cand_mask[item_idx] = 1;
                    return true;
                };

                bool placed_ok = try_q(type_normal_vars[tid], rec_vlim);
                if (!placed_ok && rep_used < 6 && !type_repair_vars[tid].empty()) {
                    placed_ok = try_q(type_repair_vars[tid], 0);
                    if (placed_ok) rep_used++;
                }
            }
            if (timed_out) break;

            int new_cnt = 0;
            double new_area = 0.0;
            eval_unplaced(cand_mask, new_cnt, new_area);
            if (new_cnt == 0) {
                out_var.swap(cand_var);
                out_tx.swap(cand_tx);
                out_ty.swap(cand_ty);
                out_mask.swap(cand_mask);
                return 1;
            }

            if (new_area < best_unp_area - 1e-6 || (std::abs(new_area - best_unp_area) <= 1e-6 && new_cnt < best_unp_cnt)) {
                best_var = cand_var;
                best_tx = cand_tx;
                best_ty = cand_ty;
                best_mask = cand_mask;
                best_unp_cnt = new_cnt;
                best_unp_area = new_area;
                cur_var = std::move(cand_var);
                cur_tx = std::move(cand_tx);
                cur_ty = std::move(cand_ty);
                cur_mask = std::move(cand_mask);
                cur_unp_cnt = new_cnt;
                cur_unp_area = new_area;
                stall = 0;
            } else if (new_area <= cur_unp_area * 1.03) {
                cur_var = std::move(cand_var);
                cur_tx = std::move(cand_tx);
                cur_ty = std::move(cand_ty);
                cur_mask = std::move(cand_mask);
                cur_unp_cnt = new_cnt;
                cur_unp_area = new_area;
                stall++;
            } else {
                stall++;
            }
        }

        out_var.swap(best_var);
        out_tx.swap(best_tx);
        out_ty.swap(best_ty);
        out_mask.swap(best_mask);
        return (best_unp_cnt == 0) ? 1 : 0;
    }
};

}  // namespace

EXPORT void* create_engine(int64_t L, int64_t W, int num_types) {
    return new Engine(static_cast<cInt>(L), static_cast<cInt>(W), num_types);
}

EXPORT void destroy_engine(void* ptr) {
    delete static_cast<Engine*>(ptr);
}

EXPORT int add_variant(
    void* ptr,
    int type_id,
    int is_repair,
    int quad_group,
    int quad_rot,
    int64_t ifp_x0, int64_t ifp_y0, int64_t ifp_x1, int64_t ifp_y1,
    double ex_x0, double ex_y0, double ex_x1, double ex_y1,
    const int64_t* buf_xy, int n_verts
) {
    Engine* eng = static_cast<Engine*>(ptr);
    Variant v;
    v.id = static_cast<int>(eng->variants.size());
    v.type_id = type_id;
    v.is_repair = is_repair;
    v.quad_group = quad_group;
    v.quad_rot = quad_rot & 3;
    v.ifp_x0 = ifp_x0;
    v.ifp_y0 = ifp_y0;
    v.ifp_x1 = ifp_x1;
    v.ifp_y1 = ifp_y1;
    v.ex_x0 = ex_x0;
    v.ex_y0 = ex_y0;
    v.ex_x1 = ex_x1;
    v.ex_y1 = ex_y1;

    v.buf_path.reserve(n_verts);
    for (int i = 0; i < n_verts; ++i) {
        cInt x = static_cast<cInt>(buf_xy[2 * i]);
        cInt y = static_cast<cInt>(buf_xy[2 * i + 1]);
        v.buf_path.emplace_back(x, y);
        if (i == 0) {
            v.bminx = v.bmaxx = x;
            v.bminy = v.bmaxy = y;
        } else {
            if (x < v.bminx) v.bminx = x;
            if (x > v.bmaxx) v.bmaxx = x;
            if (y < v.bminy) v.bminy = y;
            if (y > v.bmaxy) v.bmaxy = y;
        }
    }
    if (!Orientation(v.buf_path)) ReversePath(v.buf_path);
    v.buf_area = std::abs(Area(v.buf_path));

    double perim = 0.0;
    for (int i = 0; i < n_verts; ++i) {
        const IntPoint& a = v.buf_path[i];
        const IntPoint& b = v.buf_path[(i + 1) % n_verts];
        perim += std::hypot(static_cast<double>(b.X - a.X), static_cast<double>(b.Y - a.Y));
    }
    v.perim_mm = std::max(1.0, perim / SCALE);

    if (is_repair) {
        eng->type_repair_vars[type_id].push_back(v.id);
    } else {
        eng->type_normal_vars[type_id].push_back(v.id);
        if (quad_group >= 0) {
            if (quad_group >= static_cast<int>(eng->quad_table.size())) {
                eng->quad_table.resize(quad_group + 1, {-1, -1, -1, -1});
            }
            eng->quad_table[quad_group][quad_rot & 3] = v.id;
        }
    }
    eng->variants.push_back(std::move(v));
    return static_cast<int>(eng->variants.size()) - 1;
}

EXPORT void cpp_warmup_nfp(void* ptr, int var_limit, int max_types, int num_threads, double time_budget_ms) {
    static_cast<Engine*>(ptr)->warmup_nfp_parallel(var_limit, max_types, num_threads, time_budget_ms);
}

EXPORT int cpp_run_blf(
    void* ptr,
    const int* order_type_id,
    int n_items,
    double alpha,
    double beta,
    double lam,
    int y_flip,
    int64_t ext_L,
    int abort_after,
    int use_repair,
    int var_limit,
    double time_budget_ms,
    int* out_var,
    int64_t* out_tx,
    int64_t* out_ty,
    int* out_placed_mask
) {
    Engine* eng = static_cast<Engine*>(ptr);
    auto deadline = Clock::now() + std::chrono::milliseconds(static_cast<int64_t>(std::max(1.0, time_budget_ms)));
    std::vector<int> pv, pmask;
    std::vector<cInt> ptx, pty;
    int ok = eng->run_blf_internal(
        order_type_id, n_items, alpha, beta, lam, y_flip != 0,
        static_cast<cInt>(ext_L), abort_after, use_repair != 0, var_limit,
        deadline, nullptr, pv, ptx, pty, pmask
    );
    for (int i = 0; i < n_items; ++i) {
        out_var[i] = pv[i];
        out_tx[i] = ptx[i];
        out_ty[i] = pty[i];
        out_placed_mask[i] = pmask[i];
    }
    return ok;
}

EXPORT int cpp_run_gls(
    void* ptr,
    const int* order_type_id,
    int n_items,
    double alpha,
    double compress_split,
    uint64_t seed,
    double time_budget_ms,
    int* out_var,
    int64_t* out_tx,
    int64_t* out_ty
) {
    Engine* eng = static_cast<Engine*>(ptr);
    auto deadline = Clock::now() + std::chrono::milliseconds(static_cast<int64_t>(std::max(1.0, time_budget_ms)));
    std::vector<int> pv;
    std::vector<cInt> ptx, pty;
    int ok = eng->run_gls_internal(
        order_type_id, n_items, alpha, compress_split, seed,
        deadline, nullptr, pv, ptx, pty
    );
    if (ok) {
        for (int i = 0; i < n_items; ++i) {
            out_var[i] = pv[i];
            out_tx[i] = ptx[i];
            out_ty[i] = pty[i];
        }
    }
    return ok;
}

EXPORT int cpp_run_lns(
    void* ptr,
    const int* order_type_id,
    int n_items,
    double alpha,
    int init_var_limit,
    uint64_t seed,
    double time_budget_ms,
    int* out_var,
    int64_t* out_tx,
    int64_t* out_ty,
    int* out_placed_mask
) {
    Engine* eng = static_cast<Engine*>(ptr);
    auto deadline = Clock::now() + std::chrono::milliseconds(static_cast<int64_t>(std::max(1.0, time_budget_ms)));
    std::vector<int> pv, pmask;
    std::vector<cInt> ptx, pty;
    double init_beta = (init_var_limit == 4) ? 0.05 : 0.02;
    double init_lam = (init_var_limit == 4) ? 0.12 : 0.18;
    int ok = eng->run_lns_internal(
        order_type_id, n_items, alpha, init_beta, init_lam, false,
        init_var_limit, seed, deadline, nullptr, pv, ptx, pty, pmask
    );
    for (int i = 0; i < n_items; ++i) {
        out_var[i] = pv[i];
        out_tx[i] = ptx[i];
        out_ty[i] = pty[i];
        out_placed_mask[i] = pmask[i];
    }
    return ok;
}

// Same as cpp_run_lns but starts from a given layout (variant id, tx, ty, placed flag per item).
EXPORT int cpp_run_lns_seeded(
    void* ptr,
    const int* order_type_id,
    int n_items,
    double alpha,
    int init_var_limit,
    uint64_t seed,
    double time_budget_ms,
    const int* in_var,
    const int64_t* in_tx,
    const int64_t* in_ty,
    const int* in_mask,
    int* out_var,
    int64_t* out_tx,
    int64_t* out_ty,
    int* out_placed_mask
) {
    Engine* eng = static_cast<Engine*>(ptr);
    auto deadline = Clock::now() + std::chrono::milliseconds(static_cast<int64_t>(std::max(1.0, time_budget_ms)));
    std::vector<int> pv, pmask;
    std::vector<cInt> ptx, pty;
    double init_beta = (init_var_limit == 4) ? 0.05 : 0.02;
    double init_lam = (init_var_limit == 4) ? 0.12 : 0.18;
    int ok = eng->run_lns_internal(
        order_type_id, n_items, alpha, init_beta, init_lam, false,
        init_var_limit, seed, deadline, nullptr, pv, ptx, pty, pmask,
        in_var, reinterpret_cast<const cInt*>(in_tx), reinterpret_cast<const cInt*>(in_ty), in_mask
    );
    for (int i = 0; i < n_items; ++i) {
        out_var[i] = pv[i];
        out_tx[i] = ptx[i];
        out_ty[i] = pty[i];
        out_placed_mask[i] = pmask[i];
    }
    return ok;
}

// Run `num_tasks` tasks in parallel using up to `num_threads` std::threads.
// mode[t]: 0 = BLF, 1 = GLS, 2 = LNS. Supports per-task n_items (for mixing singletons + super-pieces).
EXPORT int cpp_run_batch(
    void* ptr,
    int num_tasks,
    int num_threads,
    const int* task_n_items,
    const int* task_offsets,
    const int* all_order_type_ids,
    const int* mode,
    const double* alpha,
    const double* beta,
    const double* lam,
    const int* y_flip,
    const int* var_limit,
    const int* use_repair,
    const double* compress_split,
    const uint64_t* seeds,
    double time_budget_ms,
    int* out_var,
    int64_t* out_tx,
    int64_t* out_ty
) {
    Engine* eng = static_cast<Engine*>(ptr);
    eng->ensure_cache();
    auto deadline = Clock::now() + std::chrono::milliseconds(static_cast<int64_t>(std::max(1.0, time_budget_ms)));

    std::atomic<bool> stop_flag{false};
    std::atomic<int> winner{-1};
    std::mutex win_mtx;

    int nt = std::max(1, std::min(num_threads, num_tasks));
    std::atomic<int> next_task{0};

    auto worker_fn = [&]() {
        std::vector<int> pv, pmask;
        std::vector<cInt> ptx, pty;
        while (!stop_flag.load(std::memory_order_relaxed) && Clock::now() < deadline) {
            int t = next_task.fetch_add(1, std::memory_order_relaxed);
            if (t >= num_tasks) break;
            int ni = task_n_items[t];
            const int* ord = all_order_type_ids + task_offsets[t];
            int ok = 0;
            if (mode[t] == 0) {
                ok = eng->run_blf_internal(
                    ord, ni, alpha[t], beta[t], lam[t], y_flip[t] != 0,
                    eng->L, 5, use_repair[t] != 0, var_limit[t], deadline, &stop_flag, pv, ptx, pty, pmask
                );
            } else if (mode[t] == 1) {
                ok = eng->run_gls_internal(
                    ord, ni, alpha[t], compress_split[t], seeds[t],
                    deadline, &stop_flag, pv, ptx, pty
                );
            } else {
                ok = eng->run_lns_internal(
                    ord, ni, alpha[t], beta[t], lam[t], y_flip[t] != 0,
                    var_limit[t], seeds[t], deadline, &stop_flag, pv, ptx, pty, pmask
                );
            }
            if (ok) {
                std::lock_guard<std::mutex> lk(win_mtx);
                if (winner.load(std::memory_order_relaxed) < 0) {
                    winner.store(t, std::memory_order_relaxed);
                    stop_flag.store(true, std::memory_order_release);
                    for (int i = 0; i < ni; ++i) {
                        out_var[i] = pv[i];
                        out_tx[i] = ptx[i];
                        out_ty[i] = pty[i];
                    }
                }
                break;
            }
        }
    };

    if (nt == 1) {
        worker_fn();
    } else {
        std::vector<std::thread> threads;
        threads.reserve(nt);
        for (int i = 0; i < nt; ++i) threads.emplace_back(worker_fn);
        for (auto& th : threads) th.join();
    }
    return winner.load(std::memory_order_relaxed);
}
