"""Load direction as a rotated nodal basis at the load pad (Spinoff 010).

WHY THIS EXISTS

A comment on the bracket video, and the most-liked one the channel has had,
said the comparison was unfair: the L profiles carry the tip load in BENDING
about a long lever arm while the optimised bracket turns it into COMPRESSION.
Answering it means re-running the same brackets with the load direction
changed and nothing else changed.

**Rotating a force vector does not do that here.** The trophy `P_limit` comes
from a DISPLACEMENT-controlled path (`bracket_plasticity.LimitLoadPath`): the
pad's y DOFs are driven together and the trophy is the maximum reaction. A
force vector `f` only enters the elastic pre-pass. So the generalisation has to
be in the boundary condition, not in the load.

WHAT THIS DOES

The existing condition at the pad is "y prescribed, x free" -- a platen rigid
in y that the material may slide under. The direct generalisation is a **skew
roller**: a local basis at the pad nodes with

    d = ( sin t, -cos t)    prescribed  (the driving direction)
    q = ( cos t,  sin t)    free        (perpendicular, no external restraint)

At t = 0 this is exactly the existing condition, which is what makes the
re-match honest. This is not the only possible generalisation; it is the one
that changes the existing boundary condition least.

`P_limit` IS NOT AN INPUT. It is displacement-controlled, so the reaction is an
output and it is expected to differ with t -- that difference is the thing
being measured. What is held fixed is the rig, the material, the mesh, the pad
region, the control law, the increment schedule, the collapse criterion, and
the STRUCTURE of the boundary condition. Only the angle changes.

ONE TRANSFORM CONVENTION, EVERYWHERE

`T` is orthogonal, block-diagonal, identity except for a 2x2 block at each pad
node. With `u = T uh`:

    tangent   Kh = T^T K T
    residual  rh = T^T r
    Dirichlet applied to the *rotated* dof `uh[pad_d]`
    reaction  R_d = sum rh[pad_d],  R_q = sum rh[pad_q]

Because `T` is orthogonal, `uh . rh = u . r`, so internal work is invariant --
that identity is asserted in the gates rather than assumed. Mixing conventions
(rotating K but not the residual, or recovering the reaction in the old basis)
is the failure mode this docstring exists to prevent.
"""
from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from bracket_fem import (assemble, element_strains, internal_force,
                         shape_derivatives, von_mises)
from bracket_plasticity import consistent_tangent, return_map


def basis(theta):
    """(d, q) for a driving angle `theta` in radians.

    theta = 0    -> d = ( 0, -1): straight down, the original case
    theta = pi/2 -> d = (-1,  0): horizontal, TOWARD THE WALL

    The sign on the x component matters and was wrong once. The wall is at
    x = 0 and the shelf extends to +x, so +x pulls the shelf OUT (tension).
    The comment asked for the compression-dominated state, so increasing theta
    has to push the tip back toward the wall. Gate 9A caught this by reporting
    a positive axial force -- tension -- at theta = 90.
    """
    c, s = np.cos(theta), np.sin(theta)
    return np.array([-s, -c]), np.array([c, -s])


def rotation(mesh, pad_dof_xy, theta):
    """Orthogonal `T` with `u = T uh`, identity away from the pad.

    `pad_dof_xy` is the (n, 2) array of REDUCED dof indices from
    `mesh.dof_of_nodes(...)`, not grid node ids. The mesh contains only solid
    cells, so its numbering is not the grid's -- taking `2*node` on a grid id
    addresses an unrelated dof, which is how the first run of this gate
    produced a path that took no steps at all.
    """
    d, q = basis(theta)
    n = mesh.n_dof
    rows, cols, vals = [], [], []
    pad_pairs = {int(a): int(b) for a, b in np.asarray(pad_dof_xy, dtype=int)}
    handled = set()
    for ix, iy in pad_pairs.items():
        # [ux]   [q_x d_x] [uq]
        # [uy] = [q_y d_y] [ud]
        rows += [ix, ix, iy, iy]
        cols += [ix, iy, ix, iy]
        vals += [q[0], d[0], q[1], d[1]]
        handled.update((ix, iy))
    for i in range(n):
        if i not in handled:
            rows.append(i); cols.append(i); vals.append(1.0)
    return sp.csr_matrix((vals, (rows, cols)), shape=(n, n))


def pad_dofs_rotated(pad_dof_xy):
    """(q dofs, d dofs). The rotated dof sits in the same slot as the global
    component it replaces: x-slot -> q, y-slot -> d."""
    a = np.asarray(pad_dof_xy, dtype=int)
    return np.sort(a[:, 0]), np.sort(a[:, 1])


class SkewLimitLoadPath:
    """The 8/6 path with the pad condition expressed in a rotated basis.

    Every argument other than `theta` and `pad_nodes` means what it means in
    `bracket_plasticity.LimitLoadPath`, and the schedule is copied rather than
    re-tuned -- a different increment schedule would be a second variable.
    """

    def __init__(self, mesh, material, fixed_dofs, pad_dof_xy, theta,
                 first_step, k_elastic, elastic_growth=1.25,
                 plastic_step_frac=0.02, plastic_growth=1.08,
                 step_cap=None, n_steps=90, newton_tol=1e-6, max_newton=25):
        self.mesh = mesh
        self.mat = material
        self.fixed = np.asarray(fixed_dofs, dtype=int)
        self.theta = float(theta)
        self.pad_q, self.pad_d = pad_dofs_rotated(pad_dof_xy)
        self.T = rotation(mesh, pad_dof_xy, self.theta)
        self.Tt = self.T.T.tocsr()
        self.first_step = float(first_step)
        self.k_elastic = float(k_elastic)
        self.elastic_growth = float(elastic_growth)
        self.plastic_step_frac = float(plastic_step_frac)
        self.plastic_growth = float(plastic_growth)
        self.step_cap = (float(step_cap) if step_cap is not None
                         else float("inf"))
        self.n_steps = int(n_steps)
        self.newton_tol = float(newton_tol)
        self.max_newton = int(max_newton)
        self.B, self.w = shape_derivatives(mesh.h)
        self.C = material["C"]
        self.Cinv = np.linalg.inv(self.C)
        self.sy = material["sigma_y"]

    # -- the one place the convention lives -------------------------------
    def _rotate_K(self, K):
        return (self.Tt @ K @ self.T).tocsr()

    def _rotate_r(self, r):
        return self.Tt @ r

    def _to_global(self, uh):
        return self.T @ uh

    def run(self, plateau_tol=1e-3, plateau_hits=3, verbose=False,
            record_snapshots=False, section_probe=None):
        """`section_probe(sigma) -> dict` is called on every committed step and
        its output is stored in the history. It is a diagnostic hook: nothing
        it returns feeds back into the path or into the trophy."""
        mesh = self.mesh
        n_el = mesh.n_elem
        eps_p = np.zeros((n_el, 4, 3))
        uh = np.zeros(mesh.n_dof)                    # ROTATED displacements
        driven = np.concatenate([self.fixed, self.pad_d])
        free = np.setdiff1d(np.arange(mesh.n_dof), driven)

        disp, load, plastic_frac = [0.0], [0.0], [0.0]
        rq_hist, work_err = [0.0], []
        rq_max_hist, rq_l2_hist, free_res_hist = [0.0], [0.0], [0.0]
        snapshots = [] if record_snapshots else None
        if snapshots is not None:
            snapshots.append(np.zeros(n_el, dtype=np.float32))
        history, hits = [], 0
        converged_last = True
        sig = np.zeros((n_el, 4, 3))
        dgam = np.zeros((n_el, 4))
        pl = np.zeros((n_el, 4), dtype=bool)
        dtot, dd = 0.0, self.first_step
        plastic_phase = False

        for step in range(1, self.n_steps + 1):
            if not plastic_phase and plastic_frac[-1] > 0.0:
                plastic_phase = True
                dd = max(self.plastic_step_frac * max(load) / self.k_elastic,
                         self.first_step)
            dd = min(dd, self.step_cap)
            D = consistent_tangent(sig, dgam, self.C, self.Cinv, pl)
            try:
                Kh = self._rotate_K(assemble(mesh, D, self.B, self.w))
                duh = np.zeros(mesh.n_dof)
                # +dd along d. At theta=0, d=(0,-1) so this is -dd in global y,
                # which is what the original path prescribes.
                duh[self.pad_d] = dd
                rhs = -(Kh[free][:, driven] @ duh[driven])
                duh[free] = spla.spsolve(Kh[free][:, free].tocsc(), rhs)
            except Exception:
                duh = None
            if duh is None or not np.all(np.isfinite(duh)):
                converged_last = False
                break
            uh += duh
            dtot += dd

            ok = False
            for _ in range(self.max_newton):
                u = self._to_global(uh)
                eps = element_strains(mesh, u, self.B)
                sig_tr = np.einsum("ij,egj->egi", self.C, eps - eps_p)
                sig, dgam, pl = return_map(sig_tr, self.sy, self.mat["E"],
                                           self.mat["nu"])
                r = internal_force(mesh, sig, self.B, self.w)
                rh = self._rotate_r(r)
                scale = max(np.linalg.norm(rh), 1e-12)
                if np.linalg.norm(rh[free]) <= self.newton_tol * scale:
                    ok = True
                    break
                D = consistent_tangent(sig, dgam, self.C, self.Cinv, pl)
                try:
                    Kh = self._rotate_K(assemble(mesh, D, self.B, self.w))
                    duc = spla.spsolve(Kh[free][:, free].tocsc(), -rh[free])
                except Exception:
                    break
                if not np.all(np.isfinite(duc)):
                    break
                uh[free] += duc

            u = self._to_global(uh)
            eps = element_strains(mesh, u, self.B)
            sig_tr = np.einsum("ij,egj->egi", self.C, eps - eps_p)
            sig, dgam, pl = return_map(sig_tr, self.sy, self.mat["E"],
                                       self.mat["nu"])
            if not ok:
                converged_last = False
                break

            eps_p = eps - np.einsum("ij,egj->egi", self.Cinv, sig)

            # ---- RAW physical residual, BEFORE any system modification ----
            # Nothing below writes into `r_raw` or `rh_raw`, and the linear
            # solves above only SLICE the system (`Kh[free][:, free]`) rather
            # than replacing prescribed rows. That ordering matters: a reaction
            # read after Dirichlet rows have been zeroed or replaced is either
            # lost or artificially zero, and a work identity checked on the
            # modified vectors proves nothing physical.
            r_raw = internal_force(mesh, sig, self.B, self.w)
            rh_raw = self._rotate_r(r_raw)

            # trophy: the generalised reaction conjugate to the driven dof
            P = float(np.sum(rh_raw[self.pad_d]))

            # The perpendicular direction carries NO external restraint, so
            # every one of its dofs must be in equilibrium -- not merely their
            # sum. A sum can read zero while +e and -e cancel across the pad,
            # so the local measures are the real implementation gate and the
            # sum is kept only as a diagnostic.
            rq = rh_raw[self.pad_q]
            Rq = float(np.sum(rq))
            rq_max = float(np.max(np.abs(rq)))
            rq_l2 = float(np.linalg.norm(rq))
            # the same question asked of every free dof, in the units Newton
            # actually converged against
            scale_r = max(float(np.linalg.norm(rh_raw)), 1e-12)
            free_res = float(np.max(np.abs(rh_raw[free])) / scale_r)

            # work conjugacy on the RAW vectors: T orthogonal => uh.rh = u.r
            work_err.append(abs(float(uh @ rh_raw) - float(u @ r_raw))
                            / max(abs(float(u @ r_raw)), 1e-12))

            disp.append(dtot)
            load.append(P)
            rq_hist.append(Rq)
            rq_max_hist.append(rq_max)
            rq_l2_hist.append(rq_l2)
            free_res_hist.append(free_res)
            plastic_frac.append(float(np.mean(pl)))
            rec = dict(disp=dtot, load=P, R_q=Rq, R_q_max=rq_max,
                       R_q_l2=rq_l2, free_residual_rel=free_res,
                       plastic_fraction=plastic_frac[-1])
            if section_probe is not None:
                rec.update(section_probe(sig))
            history.append(rec)
            if snapshots is not None:
                snapshots.append(np.asarray(
                    von_mises(sig).mean(axis=1) / self.sy, dtype=np.float32))
            if verbose:
                print("      step %2d  d=%.5f mm  R_d=%9.1f N  R_q=%.2e  "
                      "plastic=%.3f" % (step, dtot * 1e3, P, Rq,
                                        plastic_frac[-1]))
            dd *= (self.plastic_growth if plastic_phase else
                   self.elastic_growth)
            if len(load) > 3 and load[-1] > 0:
                growth = (load[-1] - load[-2]) / max(load[-1], 1e-12)
                hits = hits + 1 if growth < plateau_tol else 0
                if hits >= plateau_hits:
                    break

        disp, load = np.array(disp), np.array(load)
        rq_hist = np.array(rq_hist)
        i_max = int(np.argmax(load))
        scale = max(float(np.max(np.abs(load))), 1e-12)
        return dict(theta=self.theta, disp=disp, load=load,
                    R_q=rq_hist, R_q_rel=float(np.max(np.abs(rq_hist)) / scale),
                    R_q_max_rel=float(np.max(rq_max_hist) / scale),
                    R_q_l2_rel=float(np.max(rq_l2_hist) / scale),
                    free_residual_rel=float(np.max(free_res_hist)),
                    work_conjugacy_rel_err=float(max(work_err)) if work_err
                    else 0.0,
                    plastic_fraction=np.array(plastic_frac),
                    limit_load=float(load[i_max]),
                    disp_at_limit=float(disp[i_max]),
                    plateaued=bool(hits >= plateau_hits),
                    newton_converged=bool(converged_last),
                    reached_end=bool(len(load) - 1 >= self.n_steps),
                    snapshots=(np.array(snapshots) if snapshots else None),
                    sigma=sig, plastic=pl, u=self._to_global(uh),
                    von_mises=von_mises(sig), history=history)


# ---------------------------------------------------------------------------
def section_forces(mesh, sigma, mask_cut_elems, y_of_elem, thickness, h):
    """Axial force and bending moment on a cut at a FIXED GLOBAL x-station.

        N = int sxx dA
        M = int sxx (y - ybar) dA      about that cut's own centroid

    **The cut is the same global x-station for all four brackets**, not a
    per-shape "equivalent member section". For the two L profiles that station
    IS the same physical section (the shelf root), which is what the comment
    was about; for the gusset and the optimised shape the same station cuts
    whatever material happens to be there, which is reported but not used to
    rank anything.

    This is a GATE, not a trophy. Nothing here creates a new winner: it exists
    only to check that turning the load actually moved the L profiles toward
    the compression-dominated state the comment asked for. Track

        |M(theta)| / |M(0)|      must fall
        |N(theta)| / |N(0)|
        |M| / (|N| * h_sec)      a dimensionless bending-vs-axial measure

    If |M| does not fall for the L profiles, the sweep is not answering the
    comment and the design has to change -- regardless of how clean the
    skew-roller mathematics is.
    """
    idx = np.flatnonzero(mask_cut_elems)
    if idx.size == 0:
        return dict(N=float("nan"), M=float("nan"), n_elems=0)
    sxx = sigma[idx, :, 0].mean(axis=1)          # per-element mean s_xx
    dA = h * thickness
    y = np.asarray(y_of_elem)[idx]
    N = float(np.sum(sxx) * dA)
    ybar = float(np.mean(y))
    M = float(np.sum(sxx * (y - ybar)) * dA)
    return dict(N=N, M=M, ybar=ybar, n_elems=int(idx.size))
