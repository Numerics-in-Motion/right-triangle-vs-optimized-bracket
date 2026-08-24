"""A commenter asked for a right triangle. Drawn properly, it changes the answer.

    python -m pip install -r requirements.txt
    python reproduce.py                 # ~4 minutes
    python reproduce.py --quick         # the two headline shapes only
    python reproduce.py --no-verify     # skip the comparison against reference/

An earlier video compared four shelf brackets carrying the same load with the
same mass of steel: a sharp L, a filleted L, a gusseted L, and a
topology-optimised shape. The optimiser won by 4.15x over the best hand-drawn
bracket, and the video said something close to "you cannot draw this by hand".

A viewer said: what about a right triangle?

The first attempt at answering used a small corner wedge, which is not what
anybody means by a right triangle on a shelf bracket. Drawn properly -- corner
to corner, the hypotenuse running from the foot of the wall to the tip of the
shelf -- it is a different structure entirely, and the commenter was right.

    best hand-drawn L (gusset)      7,222 N
    right triangle, hollowed       21,339 N     2.95x the best L
    topology-optimised             29,988 N     1.41x the triangle

The gap the earlier video called 4.15x is 1.41x once someone draws the obvious
shape. That is the result, and it is a correction to our own video.

WHY IT WORKS

The hypotenuse spans the whole domain, so the load runs down it as axial force.
An L bracket has to bend about a long arm to get the load to the wall. The
triangle is not a better L -- it is a different load path.

WHAT IS HELD FIXED

Every bracket is exactly 7,680 cells of the same steel: same mass, same domain,
same bolt pattern, same load pad, same solver, same increment schedule rule.
A solid corner-to-corner triangle would need 12,880 cells -- 1.68x the budget --
so it is HOLLOWED until it hits 7,680 exactly. Its wall thickness is therefore
a consequence of the budget, not a parameter anyone chose.

WHERE THE SHAPES COME FROM

`shapes.npz`. The sharp, filleted and gusseted L profiles are analytic and this
package could re-derive them; the optimised shape is the output of a topology
optimiser, and the hollow triangle came from a build step that was run once and
not kept. Rather than pretend otherwise, all five arrive as data with their
cell counts checked here, and what this package re-derives is the PHYSICS.

`reference/reference_canonical.json` holds the numbers to beat. It was written
from the original studies' own output, not from this package, so agreeing with
it means something.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "bracket"))

import numpy as np

import bracket_solver as bsolve
from bracket_geometry import Domain
from bracket_solver import material_from

HERE = os.path.dirname(os.path.abspath(__file__))
SHAPES = ("sharp", "fillet", "gusset", "topopt", "triangle")
QUICK = ("gusset", "triangle")
LABELS = {"sharp": "sharp L", "fillet": "filleted L", "gusset": "gusseted L",
          "topopt": "topology-optimised", "triangle": "right triangle"}
HAND_DRAWN = ("sharp", "fillet", "gusset")
BUDGET_CELLS = 7680


def load_inputs():
    cfg = json.load(open(os.path.join(HERE, "config.json"), encoding="utf-8"))
    z = np.load(os.path.join(HERE, "shapes.npz"))
    shapes = {k: z[k].astype(bool) for k in z.files}
    return cfg, shapes


def load_reference():
    p = os.path.join(HERE, "reference", "reference_canonical.json")
    return json.load(open(p, encoding="utf-8"))


def fairness_gate(shapes, echo=print):
    """Same steel, or the comparison is not a comparison.

    Every competitor must be exactly the budget. This is checked before any
    load is applied, because a shape that is 2% heavier would carry more load
    for a reason that has nothing to do with its geometry.
    """
    echo("   fairness -- every bracket is the same steel")
    ok = True
    for k in SHAPES:
        n = int(shapes[k].sum())
        good = n == BUDGET_CELLS
        ok &= good
        echo("      [%s] %-20s %5d cells" % ("OK " if good else "FAIL",
                                             LABELS[k], n))
    solid = shapes.get("triangle_solid_reference")
    if solid is not None:
        n = int(solid.sum())
        echo("      (a SOLID corner-to-corner triangle would be %d cells, "
             "%.2fx the budget --" % (n, n / BUDGET_CELLS))
        echo("       which is why the one that competes is hollow)")
        sub = bool((shapes["triangle"] & ~solid).sum() == 0)
        echo("      [%s] the hollow triangle lies inside the solid one"
             % ("OK " if sub else "FAIL"))
        ok &= sub
    return ok


def steel_in_outer_third(mask, dom):
    """How much of the metal sits in the third of the domain nearest the load.

    The optimiser's answer to "where should the steel be" is: out towards the
    load. This measures that, so the claim is a number rather than a look.
    """
    n = mask.shape[1]
    cut = int(round(n * 2.0 / 3.0))
    outer = mask[:, cut:].sum()
    return float(outer) / float(mask.sum())


def working_fraction(res):
    """The share of the metal above half its yield stress at the limit load.

    A bracket where most of the steel is idle is carrying its load through a
    small part of itself. This is that share, straight off the solved stress
    field at the last converged step.
    """
    lim = res["limit"]
    vm = lim.get("vm_final", lim.get("von_mises"))
    if vm is None:
        return None
    mat = res["case"]["material"]
    sy = float(mat.get("yield_stress", mat.get("sigma_y", 0.0)))
    if sy <= 0:
        return None
    v = np.asarray(vm, dtype=float).ravel()
    v = v[np.isfinite(v) & (v > 0)]
    if v.size == 0:
        return None
    return float((v >= 0.5 * sy).mean())


def run(cfg, shapes, keys, echo=print):
    dom, mat = Domain(cfg), material_from(cfg)
    out = {}
    for k in keys:
        t0 = time.time()
        res = bsolve.analyse(shapes[k], dom, mat, cfg)
        res["case"]["material"] = mat
        out[k] = dict(
            P_limit=float(res["P_limit"]),
            P_damage=float(res["P_damage"]),
            n_cells=int(res["n_cells"]),
            mass_kg=float(res["mass"]),
            stiffness_N_per_m=float(res["stiffness"]),
            plateaued=bool(res["plateaued"]),
            steel_in_outer_third=steel_in_outer_third(shapes[k], dom),
            working_fraction=working_fraction(res),
            runtime_s=round(time.time() - t0, 1))
        w = out[k]["working_fraction"]
        echo("      %-20s P_limit %9.1f N   mass %.4f kg   steel in outer "
             "third %5.1f%%%s"
             % (LABELS[k], out[k]["P_limit"], out[k]["mass_kg"],
                100 * out[k]["steel_in_outer_third"],
                "   working %.1f%%" % (100 * w) if w is not None else ""))
    return out


def verify(table, ref, echo=print):
    """Does this run reproduce the published study?

    The reference was written from the original studies' own output. If this
    package disagrees with it, either the package is wrong or the video was,
    and both are worth knowing.
    """
    tol = float(ref["tolerance"]["relative"])
    echo("   verification -- against numbers this package did not produce")
    ok = True
    for k, got in table.items():
        want = ref["P_limit_N"].get(k)
        if want is None:
            continue
        rel = abs(got["P_limit"] - want) / want
        good = rel <= tol
        ok &= good
        echo("      [%s] %-20s %9.1f N  vs  %9.1f N   (%.3f%%)"
             % ("OK " if good else "FAIL", LABELS[k], got["P_limit"], want,
                100 * rel))
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="only the two shapes the headline compares")
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--out-dir", default="results")
    a = ap.parse_args(argv)
    t0 = time.time()

    cfg, shapes = load_inputs()
    keys = QUICK if a.quick else SHAPES
    print("A commenter's right triangle")
    print("   five brackets, %d cells of the same steel each, one load"
          % BUDGET_CELLS)
    print()
    if not fairness_gate(shapes):
        print("\n   the shapes are not the same mass. Nothing below would mean "
              "anything.")
        return 1

    print()
    print("   the run")
    table = run(cfg, shapes, keys)

    print()
    best_hand = max((table[k]["P_limit"] for k in HAND_DRAWN if k in table),
                    default=None)
    derived = {}
    if best_hand and "triangle" in table:
        derived["triangle_over_best_hand_drawn"] = table["triangle"]["P_limit"] / best_hand
    if best_hand and "topopt" in table:
        derived["optimised_over_best_hand_drawn"] = table["topopt"]["P_limit"] / best_hand
    if "topopt" in table and "triangle" in table:
        derived["optimised_over_triangle"] = table["topopt"]["P_limit"] / table["triangle"]["P_limit"]
    for k, v in derived.items():
        print("   %-34s %.4f" % (k.replace("_", " "), v))

    ok = True
    if not a.no_verify:
        print()
        ok = verify(table, load_reference())

    os.makedirs(a.out_dir, exist_ok=True)
    payload = dict(budget_cells=BUDGET_CELLS, results=table, derived=derived,
                   verified=(None if a.no_verify else ok),
                   quick=bool(a.quick), runtime_s=round(time.time() - t0, 1))
    with open(os.path.join(a.out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)
    print()
    print("   Saved: %s" % os.path.join(a.out_dir, "results.json"))

    print()
    print("=" * 70)
    print("MAIN CONCLUSION")
    print("=" * 70)
    print()
    if "triangle" in table and best_hand:
        print("The commenter was right. A right triangle drawn corner to corner")
        print("carries %.0f N against the best hand-drawn bracket's %.0f N --"
              % (table["triangle"]["P_limit"], best_hand))
        print("%.2f times as much, on identical steel."
              % derived["triangle_over_best_hand_drawn"])
        if "topopt" in table:
            print()
            print("It also closes most of the gap the earlier video made much of:")
            print("the optimiser's lead over the best hand-drawn bracket is")
            print("%.2fx, and its lead over the triangle is %.2fx."
                  % (derived["optimised_over_best_hand_drawn"],
                     derived["optimised_over_triangle"]))
    print()
    print("LIMITATIONS: 2D plane stress, one load direction, one bolt pattern,")
    print("small strains, no contact and no bolt modelling. The shapes arrive")
    print("as data (see the header); what is re-derived here is the physics.")
    print("No number above is hardcoded -- every one is computed by this run.")
    print("   %.1f s" % (time.time() - t0))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
