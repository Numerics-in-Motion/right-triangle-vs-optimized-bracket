"""One bracket, three numbers (Spinoff 001).

    stiffness      elastic tip deflection under a reference load
    P_damage       load at which the yielded area reaches 1% of the bracket
    P_limit        collapse, by elastoplastic displacement control

WHY NEITHER OF THESE IS "FIRST YIELD". The brief allowed yield onset or
ultimate load. First yield is not available: one of the four candidates has a
sharp re-entrant corner, whose elastic stress field diverges as r^(lambda-1)
with lambda ~ 0.5445. Some material at that corner is above yield at ANY
load, however small, so the sharp bracket has no finite first-yield load at
all -- and a number read off the peak element stress does not measure one, it
measures the element size. It halves every time the mesh does.

Both metrics used here are mesh-independent by construction:

  * P_limit comes from an elastoplastic path. The collapse load of a ductile
    body with a notch is finite and convergent, because plasticity spreads the
    singular field over a finite plastic zone. This is the TROPHY.

  * P_damage is the load at which the YIELDED AREA first reaches a stated
    fraction of the bracket. It is an integral of a field rather than a sample
    of a singular one, so it converges; and being a fraction of area rather
    than a fixed length, it does not quietly favour thick members over thin
    ones the way a fixed averaging length does. This is the second axis, and
    it is the thing the screen actually shows: how fast the red spreads.

An earlier draft used the Theory of Critical Distances (von Mises averaged
over a disc of fixed radius L_c). It was dropped because L_c interacts with
member width: the optimised bracket's limbs are barely wider than the disc, so
the average diluted their stress and handed them a yield load 2.4x their own
local first yield. A length scale that is small compared with one candidate
and large compared with another is not a fair measurement.

`nonlocal_stress` survives as a rendering aid only, and is never ranked on.
"""
from __future__ import annotations

import time

import numpy as np
from scipy import ndimage

from bracket_fem import (assemble, build_mesh, elastic_matrix, element_strains,
                         nodal_from_gauss, shape_derivatives, solve_constrained,
                         von_mises)
from bracket_geometry import check_load_path
from bracket_plasticity import LimitLoadPath, damage_load


def material_from(cfg):
    m = cfg["material"]
    E, nu = float(m["E"]), float(m["nu"])
    return dict(E=E, nu=nu, sigma_y=float(m["sigma_y"]),
                density=float(m["density"]), C=elastic_matrix(E, nu))


def build_case(mask, dom, material):
    """Mesh + boundary conditions for one bracket. Raises if the bolts or the
    load pad do not sit on solid material (SKILL.md 5 -- no nearest-node
    fallback), and if the load is not attached to the bolts."""
    path = check_load_path(mask, dom)
    if not path["attached"]:
        raise ValueError("the load pad is not connected to the bolts through "
                         "solid material: %s" % path)
    mesh = build_mesh(mask, dom.h, dom.thickness)
    bolt = mesh.dof_of_nodes(dom.bolt_nodes())
    pad = mesh.dof_of_nodes(dom.pad_nodes())
    B, w = shape_derivatives(dom.h)
    return dict(mesh=mesh, dom=dom, material=material,
                fixed=np.sort(bolt.ravel()), pad_y=np.sort(pad[:, 1]),
                pad_nodes=dom.pad_nodes(), bolt_nodes=dom.bolt_nodes(),
                B=B, w=w, load_path=path)


def elastic(case, P_ref):
    mesh, mat = case["mesh"], case["material"]
    K = assemble(mesh, mat["C"], case["B"], case["w"])
    f = np.zeros(mesh.n_dof)
    f[case["pad_y"]] = -P_ref / len(case["pad_y"])
    u, _ = solve_constrained(K, f, case["fixed"])
    eps = element_strains(mesh, u, case["B"])
    sig = np.einsum("ij,egj->egi", mat["C"], eps)
    vm = nodal_from_gauss(mesh, von_mises(sig))
    return dict(u=u, sigma=sig, vm_field=vm,
                tip_disp=float(abs(u[case["pad_y"]].mean())),
                peak_vm=float(np.nanmax(vm)), P_ref=float(P_ref))


def disc_kernel(radius_cells):
    r = int(np.ceil(radius_cells))
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return (x * x + y * y <= radius_cells * radius_cells).astype(float)


def nonlocal_stress(vm_field, mask, radius_cells):
    """Area Method: mean von Mises over the MATERIAL inside a disc of radius
    L_c. Void cells contribute nothing and are not counted in the divisor, so
    the average is over material, not over space."""
    k = disc_kernel(radius_cells)
    v = np.where(mask, np.nan_to_num(vm_field), 0.0)
    num = ndimage.correlate(v, k, mode="constant", cval=0.0)
    den = ndimage.correlate(mask.astype(float), k, mode="constant", cval=0.0)
    out = np.full(vm_field.shape, np.nan)
    ok = mask & (den > 0)
    out[ok] = num[ok] / den[ok]
    return out


def local_first_yield(case, elastic_result):
    """P at which the PEAK element stress reaches sigma_y.

    Reported, never ranked on. For the sharp bracket this number is a function
    of the mesh (it falls without bound as the element size falls) and the
    mesh study prints exactly that, which is the evidence for why the ranking
    uses something else.
    """
    sy = case["material"]["sigma_y"]
    return float(elastic_result["P_ref"] * sy / elastic_result["peak_vm"])


def limit_load(case, cfg, verbose=False, record_snapshots=False):
    s = cfg["solver"]
    el = case["_elastic"]
    # Step 1 is a small fraction of the load that the bracket carries
    # elastically at P_ref, so the damage metric is read on a finely resolved
    # part of the path; the increment then grows into the plateau.
    u1 = el["tip_disp"] * float(s["first_step_frac"])
    path = LimitLoadPath(case["mesh"], case["material"], case["fixed"],
                         case["pad_y"], first_step=u1,
                         k_elastic=el["P_ref"] / el["tip_disp"],
                         elastic_growth=float(s["elastic_growth"]),
                         plastic_step_frac=float(s["plastic_step_frac"]),
                         plastic_growth=float(s["plastic_growth"]),
                         step_cap=el["tip_disp"] * float(s["step_cap_frac"]),
                         n_steps=int(s["n_steps"]),
                         newton_tol=float(s["newton_tol"]),
                         max_newton=int(s["max_newton"]))
    t0 = time.time()
    res = path.run(plateau_tol=float(s["plateau_tol"]),
                   plateau_hits=int(s["plateau_hits"]), verbose=verbose,
                   record_snapshots=record_snapshots)
    res["runtime_s"] = time.time() - t0
    res["vm_final"] = nodal_from_gauss(case["mesh"], res["von_mises"])
    res["plastic_final"] = nodal_from_gauss(case["mesh"],
                                            res["plastic"].astype(float))
    return res


def analyse(mask, dom, material, cfg, verbose=False, record_snapshots=False):
    """Everything one bracket contributes to the ranking."""
    case = build_case(mask, dom, material)
    P_ref = float(cfg["solver"]["reference_load"])
    el = elastic(case, P_ref)
    case["_elastic"] = el
    lim = limit_load(case, cfg, verbose=verbose, record_snapshots=record_snapshots)
    frac = float(cfg["solver"]["damage_fraction"])
    P_dam = damage_load(lim, frac)
    n_cells = int(mask.sum())
    volume = n_cells * dom.h * dom.h * dom.thickness
    return dict(
        case=case, elastic=el, limit=lim,
        n_cells=n_cells, volume=volume,
        mass=volume * material["density"],
        stiffness=float(P_ref / el["tip_disp"]),
        damage_fraction=frac,
        P_damage=float(P_dam), P_limit=float(lim["limit_load"]),
        reserve=float(lim["limit_load"] / P_dam) if P_dam == P_dam else float("nan"),
        P_local_first_yield=local_first_yield(case, el),
        peak_vm_at_ref=float(el["peak_vm"]),
        plateaued=bool(lim["plateaued"]),
        runtime_s=float(lim["runtime_s"]))
