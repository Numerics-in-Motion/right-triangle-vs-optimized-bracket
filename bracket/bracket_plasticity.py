"""Plane-stress von Mises perfect plasticity, and the limit-load path
(Spinoff 001).

WHY THIS EXISTS. A sharp re-entrant corner is an elastic stress
singularity: the field goes as r^(lambda-1) with lambda ~ 0.5445 for a 90
degree wedge, so the peak stress does NOT converge under mesh refinement. A
"yield load" read off the peak element stress is a function of dx wearing a
physicist's coat. The LIMIT load is not: plasticity spreads the singular
field into a finite zone, and the collapse load of a ductile body converges
(from above) as the mesh refines. So the trophy metric is computed here.

THE RETURN MAP. Plane stress is the awkward case -- the out-of-plane
condition s_33 = 0 has to survive the plastic update, so a 3D radial return
does not transfer. Writing the stress in the invariant pair

    A = sxx + syy      B = sxx - syy      t = sxy

diagonalises both the elastic matrix and the flow direction, and the yield
function becomes

    f^2 = A^2 / 4 + 3 B^2 / 4 + 3 t^2 = sy^2

with the consistency update collapsing to two scalar denominators

    A = A_tr / (1 + c1 dg)     c1 = E / (2 (1 - nu))
    B = B_tr / (1 + c2 dg)     c2 = 3 G
    t = t_tr / (1 + c2 dg)

so one scalar Newton solve per Gauss point, vectorised, gives the exact
perfect-plasticity update. The consistent tangent then follows in closed
form from Xi = (C^-1 + dg P)^-1 with a rank-one correction.

Perfect plasticity (no hardening) is deliberate: with hardening there is no
plateau and "the collapse load" becomes a displacement threshold someone
chose. The load path here is DISPLACEMENT controlled, so the limit point is
a maximum of the measured reaction, not a place where the solver falls over.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse.linalg as spla

from bracket_fem import (assemble, element_strains, internal_force,
                         shape_derivatives, von_mises)

# yield-function metric: f^2 = sigma^T P sigma
P_MAT = np.array([[1.0, -0.5, 0.0],
                  [-0.5, 1.0, 0.0],
                  [0.0, 0.0, 3.0]])


def return_map(sigma_trial, sy, E, nu, newton_iters=40, tol=1e-12):
    """Vectorised plane-stress perfect-plasticity return map.

    `sigma_trial` is (..., 3). Returns (sigma, dgamma, plastic_flag).
    """
    st = np.asarray(sigma_trial, dtype=float)
    A_tr = st[..., 0] + st[..., 1]
    B_tr = st[..., 0] - st[..., 1]
    t_tr = st[..., 2]

    G = E / (2.0 * (1.0 + nu))
    c1 = E / (2.0 * (1.0 - nu))
    c2 = 3.0 * G

    f2_tr = 0.25 * A_tr ** 2 + 0.75 * B_tr ** 2 + 3.0 * t_tr ** 2
    plastic = f2_tr > sy * sy * (1.0 + 1e-14)

    dg = np.zeros_like(A_tr)
    if np.any(plastic):
        a = A_tr[plastic]
        b = B_tr[plastic]
        s = t_tr[plastic]
        q = 0.75 * b ** 2 + 3.0 * s ** 2
        p = 0.25 * a ** 2
        x = np.zeros_like(a)
        # Convergence is judged on the RESIDUAL, not on the step in x. dgamma
        # carries units of 1/stress, so it is ~1e-11 for steel: an absolute
        # step tolerance of 1e-12 looks tight and actually stops Newton after
        # one iteration, leaving the returned stress 0.4% off the yield
        # surface. That error then feeds every limit load in the video.
        for _ in range(newton_iters):
            d1 = 1.0 + c1 * x
            d2 = 1.0 + c2 * x
            g = p / d1 ** 2 + q / d2 ** 2 - sy * sy
            if np.max(np.abs(g)) <= tol * sy * sy:
                break
            dgdx = -2.0 * c1 * p / d1 ** 3 - 2.0 * c2 * q / d2 ** 3
            x = np.maximum(x - g / dgdx, 0.0)
        dg[plastic] = x

    d1 = 1.0 + c1 * dg
    d2 = 1.0 + c2 * dg
    A = A_tr / d1
    B = B_tr / d2
    t = t_tr / d2
    sig = np.stack([0.5 * (A + B), 0.5 * (A - B), t], axis=-1)
    return sig, dg, plastic


def consistent_tangent(sigma, dgamma, C, Cinv, plastic):
    """D_alg = Xi - (Xi P s)(s^T P Xi) / (s^T P Xi P s), Xi = (C^-1 + dg P)^-1.

    The 3x3 inverse is done numerically -- 57 600 of them take about 10 ms and
    the closed form buys nothing but a chance to get a sign wrong.
    """
    shape = sigma.shape[:-1]
    D = np.broadcast_to(C, shape + (3, 3)).copy()
    if not np.any(plastic):
        return D
    idx = np.nonzero(plastic)
    dg = dgamma[idx][..., None, None]
    Xi = np.linalg.inv(Cinv[None, :, :] + dg * P_MAT[None, :, :])
    s = sigma[idx]                                   # (m, 3)
    Ps = s @ P_MAT.T                                 # (m, 3)
    XiPs = np.einsum("mij,mj->mi", Xi, Ps)           # (m, 3)
    denom = np.einsum("mi,mi->m", Ps, XiPs)          # (m,)
    safe = np.maximum(np.abs(denom), 1e-30) * np.sign(np.where(denom == 0, 1.0, denom))
    D[idx] = Xi - np.einsum("mi,mj->mij", XiPs, XiPs) / safe[:, None, None]
    return D


def damage_load(result, fraction):
    """Load at which the yielded AREA first reaches `fraction` of the bracket.

    This is the second axis, and it replaces the obvious one for a reason
    worth stating plainly: a sharp re-entrant corner has NO first-yield load.
    Its elastic stress field diverges at the corner, so some material there is
    above yield at any load, however small. "When does it start to yield" has
    no finite answer; "how much load until the damage has spread over 1% of
    the bracket" does, and it converges under mesh refinement because it is an
    integral of a field rather than a sample of a singular one.

    Linear interpolation between the bracketing increments; returns NaN if the
    path never got there.
    """
    pf = np.asarray(result["plastic_fraction"], dtype=float)
    load = np.asarray(result["load"], dtype=float)
    hit = np.nonzero(pf >= fraction)[0]
    if hit.size == 0:
        return float("nan")
    i = int(hit[0])
    if i == 0:
        return float(load[0])
    p0, p1 = pf[i - 1], pf[i]
    if p1 <= p0:
        return float(load[i])
    w = (fraction - p0) / (p1 - p0)
    return float(load[i - 1] + w * (load[i] - load[i - 1]))


class LimitLoadPath:
    """Displacement-controlled elastoplastic path; the trophy is max reaction.

    `pad_dofs` are driven together (a rigid load fitting), `fixed_dofs` are the
    bolts. The measured load is the summed reaction on the pad.
    """

    def __init__(self, mesh, material, fixed_dofs, pad_dofs,
                 first_step, k_elastic, elastic_growth=1.25,
                 plastic_step_frac=0.02, plastic_growth=1.08,
                 step_cap=None, n_steps=90, newton_tol=1e-6, max_newton=25):
        """Two-phase adaptive displacement increments.

        No single schedule works for all four brackets, because they are not
        the same kind of structure. An L-bracket carries the load in BENDING
        and the optimised bracket carries it AXIALLY, so their stiffnesses
        differ by a factor of thirty and their collapse displacements, measured
        in units of "deflection at the 1 kN reference load", differ by a factor
        of four. A constant increment sized for one of them either lands four
        times the yield load in step 1 for another (which is how the gusset
        bracket first "collapsed", with a floating-point overflow) or runs out
        of steps before the plateau (which is how the optimised bracket first
        under-reported its own collapse load by never reaching it).

        So the schedule is written in terms of each bracket's OWN behaviour:

          elastic phase   -- nothing has yielded yet, nothing is being
                             measured: grow the increment fast (x1.25).
          plastic phase   -- entered the moment the first Gauss point yields.
                             The increment is reset to whatever moves the load
                             by `plastic_step_frac` of the load reached so far,
                             using the bracket's own elastic stiffness, and
                             then creeps up by `plastic_growth`. This is the
                             stretch the damage metric is read from, so it is
                             the stretch that gets the resolution.
        """
        self.mesh = mesh
        self.mat = material
        self.fixed = np.asarray(fixed_dofs, dtype=np.int64)
        self.pad = np.asarray(pad_dofs, dtype=np.int64)
        self.first_step = float(first_step)
        self.k_elastic = float(k_elastic)
        self.elastic_growth = float(elastic_growth)
        self.plastic_step_frac = float(plastic_step_frac)
        self.plastic_growth = float(plastic_growth)
        self.step_cap = float(step_cap) if step_cap else 400.0 * float(first_step)
        self.n_steps = int(n_steps)
        self.newton_tol = float(newton_tol)
        self.max_newton = int(max_newton)
        self.B, self.w = shape_derivatives(mesh.h)
        self.C = material["C"]
        self.Cinv = np.linalg.inv(self.C)
        self.sy = material["sigma_y"]

    def run(self, plateau_tol=1e-3, plateau_hits=3, verbose=False,
            record_snapshots=False):
        mesh = self.mesh
        n_el = mesh.n_elem
        eps_p = np.zeros((n_el, 4, 3))
        u = np.zeros(mesh.n_dof)
        driven = np.concatenate([self.fixed, self.pad])
        all_dof = np.arange(mesh.n_dof)
        free = np.setdiff1d(all_dof, driven)

        disp, load, plastic_frac = [0.0], [0.0], [0.0]
        snapshots = [] if record_snapshots else None
        if snapshots is not None:
            snapshots.append(np.zeros(n_el, dtype=np.float32))
        history = []
        hits = 0
        converged_last = True
        # state at the last CONVERGED step -- the predictor below must use the
        # tangent from there, not from a state that already has the whole
        # displacement increment dumped onto the pad while the rest of the mesh
        # is still where it was. Doing the latter puts 20% strain in the pad
        # elements on iteration zero, drives them fully plastic, and hands
        # Newton a singular tangent on step 1 of every case.
        sig = np.zeros((n_el, 4, 3))
        dgam = np.zeros((n_el, 4))
        pl = np.zeros((n_el, 4), dtype=bool)
        d = 0.0
        dd = self.first_step
        plastic_phase = False
        for step in range(1, self.n_steps + 1):
            if not plastic_phase and plastic_frac[-1] > 0.0:
                plastic_phase = True
                dd = max(self.plastic_step_frac * max(load) / self.k_elastic,
                         self.first_step)
            dd = min(dd, self.step_cap)
            D = consistent_tangent(sig, dgam, self.C, self.Cinv, pl)
            try:
                K = assemble(mesh, D, self.B, self.w)
                du = np.zeros(mesh.n_dof)
                du[self.pad] = -dd
                rhs = -(K[free][:, driven] @ du[driven])
                du[free] = spla.spsolve(K[free][:, free].tocsc(), rhs)
            except Exception:
                du = None
            if du is None or not np.all(np.isfinite(du)):
                converged_last = False
                if verbose:
                    print("      step %d: tangent is singular -- collapse" % step)
                break
            u += du
            d += dd
            ok = False
            for _ in range(self.max_newton):
                eps = element_strains(mesh, u, self.B)
                sig_tr = np.einsum("ij,egj->egi", self.C, eps - eps_p)
                sig, dgam, pl = return_map(sig_tr, self.sy, self.mat["E"],
                                           self.mat["nu"])
                r = internal_force(mesh, sig, self.B, self.w)
                res = -r
                # The free DOFs carry no external load, so equilibrium means
                # r[free] = 0. It has to be measured against the size of the
                # WHOLE internal force vector (which is dominated by the
                # reactions on the driven DOFs) -- normalising it by its own
                # norm asks whether 1 <= tol, which is never true and turns
                # every step into a false collapse.
                scale = max(np.linalg.norm(r), 1e-12)
                if np.linalg.norm(res[free]) <= self.newton_tol * scale:
                    ok = True
                    break
                D = consistent_tangent(sig, dgam, self.C, self.Cinv, pl)
                try:
                    K = assemble(mesh, D, self.B, self.w)
                    duc = spla.spsolve(K[free][:, free].tocsc(), res[free])
                except Exception:
                    break
                if not np.all(np.isfinite(duc)):
                    break
                u[free] += duc
            eps = element_strains(mesh, u, self.B)
            sig_tr = np.einsum("ij,egj->egi", self.C, eps - eps_p)
            sig, dgam, pl = return_map(sig_tr, self.sy, self.mat["E"], self.mat["nu"])
            if not ok:
                converged_last = False
                if verbose:
                    print("      step %d did not converge -- collapse" % step)
                break
            # commit
            eps_p = eps - np.einsum("ij,egj->egi", self.Cinv, sig)
            r = internal_force(mesh, sig, self.B, self.w)
            P = float(-np.sum(r[self.pad]))
            disp.append(d)
            load.append(P)
            plastic_frac.append(float(np.mean(pl)))
            history.append(dict(disp=d, load=P, plastic_fraction=plastic_frac[-1]))
            if snapshots is not None:
                # what the video draws: von Mises normalised by sigma_y, so
                # "red = 1 = this metal has given up" needs no colour bar and
                # is automatically on ONE scale across all four brackets (§25).
                snapshots.append(np.asarray(
                    von_mises(sig).mean(axis=1) / self.sy, dtype=np.float32))
            if verbose:
                print("      step %2d  d=%.5f mm  P=%9.1f N  plastic=%.3f"
                      % (step, d * 1e3, P, plastic_frac[-1]))
            dd *= (self.plastic_growth if plastic_phase else self.elastic_growth)
            if len(load) > 3 and load[-1] > 0:
                growth = (load[-1] - load[-2]) / max(load[-1], 1e-12)
                hits = hits + 1 if growth < plateau_tol else 0
                if hits >= plateau_hits:
                    break
        disp = np.array(disp)
        load = np.array(load)
        i_max = int(np.argmax(load))
        return dict(disp=disp, load=load, plastic_fraction=np.array(plastic_frac),
                    limit_load=float(load[i_max]),
                    disp_at_limit=float(disp[i_max]),
                    plateaued=bool(hits >= plateau_hits),
                    newton_converged=bool(converged_last),
                    reached_end=bool(len(load) - 1 >= self.n_steps),
                    snapshots=(np.array(snapshots) if snapshots else None),
                    sigma=sig, plastic=pl, u=u.copy(),
                    von_mises=von_mises(sig), history=history)
