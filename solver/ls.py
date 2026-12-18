"""Ruin-and-recreate local search for the last missing pieces of an n-set layout.

The greedy placer (nest.place_target) aborts at the first piece that does not fit. Here the greedy pass skips such
pieces instead, which leaves a nearly complete layout plus a short list of missing pieces. The search then repeats:
remove a few neighbouring pieces, put them back together with the missing ones (largest first, shuffled a little),
keep the result when no more area is missing than before. All positions still come from nest.try_place, i.e. the
raster proposes and shapely verifies, so a layout from here is exactly as valid as one from the greedy placer.
"""
import time
import numpy as np
import shapely
import torch
from PIL import Image, ImageDraw
import nest
from nest import Layout, Raster, make_poly, GAP, SAFE, DEV


class State:
    def __init__(self, L, W, cfg):
        self.L, self.W, self.cfg = L, W, cfg
        self.layout = Layout(L, W)
        self.ras = Raster(L, W, cfg["res"])
        self.ent = []          # (ti, V rotated, tx, ty) parallel to layout.polys

    # -- placing
    def add(self, ti, V, tx, ty):
        poly = make_poly(V, tx, ty)
        self.layout.add(poly, ti)
        self.ras.add(poly, V, tx, ty)
        self.ent.append((ti, V, tx, ty))

    # -- snapshots (cheap: the raster is 1 MB on the CPU and 4 MB on the GPU)
    def snap(self):
        r = self.ras
        return (list(self.layout.polys), list(self.layout.meta), list(self.layout.bufs), list(self.layout.bedges),
                list(self.ent), r.occ.copy(), r.occ_t.clone(), r.maxcol)

    def restore(self, s):
        lay, r = self.layout, self.ras
        lay.polys, lay.meta, lay.bufs, lay.bedges = list(s[0]), list(s[1]), list(s[2]), list(s[3])
        lay.dirty = True
        self.ent = list(s[4])
        r.occ[:] = s[5]; r.occ_t.copy_(s[6]); r.maxcol = s[7]
        r.st = None

    # -- removing
    def remove(self, idxs):
        idxs = sorted(set(idxs), reverse=True)
        lay, r = self.layout, self.ras
        gone = [lay.polys[i] for i in idxs]
        for i in idxs:
            for lst in (lay.polys, lay.meta, lay.bufs, lay.bedges, self.ent):
                if len(lst) > i:
                    del lst[i]
        lay.dirty = True
        pad = GAP + SAFE + 4 * r.res
        bx = np.array([g.bounds for g in gone])
        x0, y0 = bx[:, 0].min() - pad, bx[:, 1].min() - pad
        x1, y1 = bx[:, 2].max() + pad, bx[:, 3].max() + pad
        X0 = max(0, int(x0 / r.res) - 2); Y0 = max(0, int(y0 / r.res) - 2)
        X1 = min(r.GX, int(x1 / r.res) + 3); Y1 = min(r.GY, int(y1 / r.res) + 3)
        # redraw the region from the pieces that remain (their buffered outlines, as Raster.add draws them)
        im = Image.new("L", (X1 - X0, Y1 - Y0), 0)
        d = ImageDraw.Draw(im)
        box = shapely.box(X0 * r.res - pad, Y0 * r.res - pad, X1 * r.res + pad, Y1 * r.res + pad)
        for p in lay.polys:
            if not shapely.intersects(p, box):
                continue
            b = p.buffer(GAP + SAFE, 8)
            if b.geom_type != "Polygon":
                b = max(b.geoms, key=lambda g: g.area)
            ext = np.array(b.exterior.coords)
            d.polygon([(x / r.res - X0, y / r.res - Y0) for x, y in ext], fill=1, outline=1)
        blk = np.asarray(im)
        r.occ[Y0:Y1, X0:X1] = blk
        r.occ_t[Y0:Y1, X0:X1] = torch.from_numpy(blk.astype(np.float32)).to(DEV)
        r.st = None


def _fill(state, order, types, ang, deadline):
    """greedy, skipping pieces that do not fit; returns the list of missing piece types"""
    missing = []
    for ti in order:
        if time.time() > deadline or nest.expired():
            missing.append(ti)
            continue
        r = nest.try_place(state.layout, state.ras, types[ti], state.cfg, ang)
        if r is None:
            missing.append(ti)
            continue
        th, V, tx, ty = r
        state.add(ti, V, tx, ty)
    return missing


def solve(inp, cfg, n, types, ang, budget, seed=0, log=None):
    """Try to place n sets within `budget` seconds. Returns (placed, info); placed = [(ti, absolute V)] or None."""
    t0 = time.time(); deadline = t0 + budget
    rng = np.random.default_rng(seed)
    L, W = inp["L"], inp["W"]
    order = []
    for ti, t in enumerate(types):
        order += [ti] * (n * t.q)
    order.sort(key=lambda ti: -types[ti].area)
    st = State(L, W, cfg)
    missing = _fill(st, order, types, ang, deadline)
    area = lambda ms: sum(types[ti].area for ti in ms)
    best_area = area(missing)
    info = dict(initial_missing=len(missing), trials=0, accepted=0)
    if log:
        log(f"greedy leaves {len(missing)} pieces missing")
    while missing and time.time() < deadline and not nest.expired():
        info["trials"] += 1
        snap = st.snap()
        # ruin: a seed piece (half of the time one near the free end of the sheet), plus its nearest neighbours
        ent = st.ent
        cent = np.array([(V + np.array([tx, ty])).mean(0) for _, V, tx, ty in ent])
        if rng.random() < 0.5:
            right = np.argsort(-cent[:, 0])[: max(8, len(ent) // 4)]
            s = int(rng.choice(right))
        else:
            s = int(rng.integers(len(ent)))
        k = int(rng.integers(2, 8))
        near = np.argsort(np.hypot(*(cent - cent[s]).T))[:k]
        removed = [ent[i][0] for i in near]
        st.remove(list(near))
        cand = removed + missing
        # recreate: biggest first with a little shuffling
        keyv = [-types[ti].area * rng.uniform(0.8, 1.25) for ti in cand]
        cand = [cand[i] for i in np.argsort(keyv)]
        new_missing = _fill(st, cand, types, ang, deadline)
        a = area(new_missing)
        if a <= best_area + 1e-9:
            if a < best_area - 1e-9:
                info["accepted"] += 1
                if log:
                    log(f"trial {info['trials']}: missing {len(new_missing)} pieces ({time.time()-t0:.0f}s)")
            missing, best_area = new_missing, a
        else:
            st.restore(snap)
    info["time"] = time.time() - t0
    info["missing"] = len(missing)
    if missing:
        return None, info
    return [(ti, V + np.array([tx, ty])) for ti, V, tx, ty in st.ent], info
