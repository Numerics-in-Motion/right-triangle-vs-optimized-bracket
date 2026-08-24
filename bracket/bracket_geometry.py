"""The four brackets, rasterised onto ONE shared grid at EXACTLY equal mass
(Spinoff 001).

THE SHELF BRACKET. A square design domain of side L. The left edge is the
wall; two bolt patches hold it there. The load hangs from the free tip of the
shelf at the top right. Every candidate is some way of getting metal from the
bolts to that tip, and the inside corner -- where the vertical leg meets the
shelf -- is where the video happens.

Working coordinates are (a, b) = (x, L - y): distance from the wall face and
distance from the top face. In those coordinates the plain L-bracket of leg
thickness t is simply {a <= t} or {b <= t}, and its re-entrant corner sits at
(t, t), which makes all four shapes easy to write down and, more importantly,
easy to check.

EQUAL MASS IS EXACT, NOT NEARLY. Video 19's lesson is that "equal by
construction" is a claim, not a guarantee, and that rounding two edges
independently silently loses a cell. Bisecting a thickness until the cell
count is *close* has the same disease: the count is a step function of the
thickness, so "close" is the best it can ever do, and the candidates end up a
few dozen elements apart.

So the thickness is not the parameter. For each candidate we build the
INCLUSION LEVEL of every element -- the smallest thickness at which that
element is part of the shape -- and then take the `n_solid` elements with the
smallest level. The sub-level sets of that field ARE the candidate's shape
family, so the result is exactly the candidate's shape at exactly the mass
budget, for every candidate, with integer equality rather than a tolerance.
"""
from __future__ import annotations

import numpy as np

KEYS = ("sharp", "fillet", "gusset", "topopt")
LABELS = {"sharp": "SHARP L", "fillet": "FILLETED L",
          "gusset": "GUSSET", "topopt": "OPTIMIZED"}
SHORT = {"sharp": "sharp", "fillet": "filleted", "gusset": "gusset",
         "topopt": "optimized"}


# ---------------------------------------------------------------------------
# inclusion-level machinery
# ---------------------------------------------------------------------------
def inclusion_level(inside, pts, t_hi, iters=52):
    """Smallest t at which each point is inside the shape.

    `inside(pts, t)` must be monotone in t (a point that has joined the shape
    never leaves it). Points that never join get `t_hi`.
    """
    lo = np.zeros(len(pts))
    hi = np.full(len(pts), float(t_hi))
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        ins = inside(pts, mid)
        hi = np.where(ins, mid, hi)
        lo = np.where(ins, lo, mid)
    return hi


def mask_from_level(level, shape, n_solid):
    """Take exactly `n_solid` elements, lowest level first. Ties break by
    element index so the result is deterministic and reproducible."""
    order = np.argsort(level, kind="stable")
    keep = order[:n_solid]
    mask = np.zeros(int(np.prod(shape)), dtype=bool)
    mask[keep] = True
    return mask.reshape(shape), float(level[order[n_solid - 1]])


# ---------------------------------------------------------------------------
# the shapes, in (a, b) coordinates
# ---------------------------------------------------------------------------
def _inside_sharp(ab, t):
    a, b = ab[:, 0], ab[:, 1]
    return (a <= t) | (b <= t)


def _make_inside_fillet(R):
    """L-bracket with a fillet of FIXED radius R at the inside corner.

    The fillet adds the square [t, t+R] x [t, t+R] minus the disk of radius R
    centred at (t+R, t+R) -- the arc tangent to both inner faces. Monotone in
    t: over the only t-window where a point can sit in that square, the disk
    test is increasing, so material once added is never taken away.
    """
    def inside(ab, t):
        a, b = ab[:, 0], ab[:, 1]
        core = (a <= t) | (b <= t)
        in_box = (a >= t) & (b >= t) & (a <= t + R) & (b <= t + R)
        outside_disk = (a - t - R) ** 2 + (b - t - R) ** 2 >= R * R
        return core | (in_box & outside_disk)
    return inside


def _make_inside_gusset(ratio):
    """L-bracket plus a solid right-triangular gusset in the corner, with the
    gusset legs a fixed multiple of the leg thickness so ONE parameter scales
    the whole bracket (the work order's 'single scale factor')."""
    def inside(ab, t):
        a, b = ab[:, 0], ab[:, 1]
        core = (a <= t) | (b <= t)
        tri = (a >= t) & (b >= t) & ((a - t) + (b - t) <= ratio * t)
        return core | tri
    return inside


# ---------------------------------------------------------------------------
# domain, supports and load pad
# ---------------------------------------------------------------------------
class Domain:
    """Grid, bolt patches and load pad -- identical for every candidate."""

    def __init__(self, cfg):
        g = cfg["geometry"]
        self.n = int(g["n_elements"])
        self.L = float(g["domain_size"])
        self.h = self.L / self.n
        self.thickness = float(g["plate_thickness"])
        self.volume_fraction = float(g["volume_fraction"])
        self.n_solid = int(round(self.volume_fraction * self.n * self.n))
        self.fillet_radius = float(g["fillet_radius_frac"]) * self.L
        self.gusset_ratio = float(g["gusset_leg_ratio"])
        self.bolt_len = float(g["bolt_patch_frac"]) * self.L
        self.pad_len = float(g["load_pad_frac"]) * self.L
        self.critical_distance = float(g["critical_distance_frac"]) * self.L

        i = np.arange(self.n)
        cx = (i + 0.5) * self.h
        self.centres = np.stack(np.meshgrid(cx, cx, indexing="xy"), axis=-1)
        xx = np.broadcast_to(cx[None, :], (self.n, self.n))
        yy = np.broadcast_to(cx[:, None], (self.n, self.n))
        self.elem_x = xx.ravel()
        self.elem_y = yy.ravel()
        self.ab = np.stack([self.elem_x, self.L - self.elem_y], axis=1)

    # -- node sets (global node ids on the full grid) ------------------------
    def _node_ids(self, sel_x, sel_y):
        nx1 = self.n + 1
        c = np.arange(nx1) * self.h
        ii = np.nonzero(sel_x(c))[0]
        jj = np.nonzero(sel_y(c))[0]
        return (jj[:, None] * nx1 + ii[None, :]).ravel()

    def bolt_nodes(self):
        """Two patches on the wall face (x = 0): the shelf root and the foot of
        the leg. Fully fixed."""
        tol = 1e-9
        lower = self._node_ids(lambda c: c <= tol,
                               lambda c: c <= self.bolt_len + tol)
        upper = self._node_ids(lambda c: c <= tol,
                               lambda c: c >= self.L - self.bolt_len - tol)
        return np.unique(np.concatenate([lower, upper]))

    def pad_nodes(self):
        """The load fitting: the top surface over the last `pad_len` of the
        shelf, driven together as one rigid platen."""
        tol = 1e-9
        return self._node_ids(lambda c: c >= self.L - self.pad_len - tol,
                              lambda c: c >= self.L - tol)

    def passive_solid(self):
        """Elements the topology optimiser is not allowed to remove: the metal
        under the bolts and under the load pad. Without this the optimiser can
        legally delete the material a boundary condition is applied to, and
        the fairness assert would then fail on the OPTIMISER's output rather
        than on a geometry mistake."""
        m = np.zeros((self.n, self.n), dtype=bool)
        b = self.bolt_len
        p = self.pad_len
        x, y = self.elem_x.reshape(m.shape), self.elem_y.reshape(m.shape)
        pad_depth = max(2.0 * self.h, 0.02 * self.L)
        m |= (x <= max(2.0 * self.h, 0.02 * self.L)) & (y <= b)
        m |= (x <= max(2.0 * self.h, 0.02 * self.L)) & (y >= self.L - b)
        m |= (x >= self.L - p) & (y >= self.L - pad_depth)
        return m


# ---------------------------------------------------------------------------
# the roster
# ---------------------------------------------------------------------------
def build_analytic_masks(dom: Domain):
    """sharp / fillet / gusset at exactly `dom.n_solid` elements each."""
    shape = (dom.n, dom.n)
    out, levels = {}, {}
    specs = {
        "sharp": _inside_sharp,
        "fillet": _make_inside_fillet(dom.fillet_radius),
        "gusset": _make_inside_gusset(dom.gusset_ratio),
    }
    for k, fn in specs.items():
        lv = inclusion_level(fn, dom.ab, t_hi=dom.L)
        out[k], levels[k] = mask_from_level(lv, shape, dom.n_solid)
    return out, levels


def leg_thickness(mask, dom: Domain):
    """Realised leg thickness, measured off the mask rather than trusted: the
    number of solid elements in the bottom row (the vertical leg, away from
    the corner) times the element size."""
    return float(mask[0].sum()) * dom.h


def connected_component(mask, seeds):
    """Flood fill from `seeds` (a boolean array) through 4-connected solid
    elements."""
    from collections import deque
    ny, nx = mask.shape
    seen = np.zeros_like(mask)
    q = deque()
    for j, i in zip(*np.nonzero(seeds & mask)):
        seen[j, i] = True
        q.append((j, i))
    while q:
        j, i = q.popleft()
        for dj, di in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            y, x = j + dj, i + di
            if 0 <= y < ny and 0 <= x < nx and mask[y, x] and not seen[y, x]:
                seen[y, x] = True
                q.append((y, x))
    return seen


def support_and_load_elements(dom: Domain):
    """Elements adjacent to the bolt patches and to the load pad -- used as
    flood-fill seeds and as the 'is the load path even attached' check."""
    x = dom.elem_x.reshape(dom.n, dom.n)
    y = dom.elem_y.reshape(dom.n, dom.n)
    sup = (x <= dom.h) & ((y <= dom.bolt_len) | (y >= dom.L - dom.bolt_len))
    ld = (x >= dom.L - dom.pad_len) & (y >= dom.L - dom.h)
    return sup, ld


def check_load_path(mask, dom: Domain):
    """Is the load actually attached to the bolts through solid material?"""
    sup, ld = support_and_load_elements(dom)
    comp = connected_component(mask, sup)
    attached = bool((comp & ld).any())
    return dict(attached=attached,
                connected_cells=int(comp.sum()),
                total_cells=int(mask.sum()),
                floating_cells=int(mask.sum() - comp.sum()))
