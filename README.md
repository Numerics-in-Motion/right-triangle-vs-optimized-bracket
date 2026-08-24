# A Commenter's Right Triangle

An earlier video compared four shelf brackets carrying the same load with the
same mass of steel — a sharp L, a filleted L, a gusseted L, and a
topology-optimised shape — and the optimiser won by **4.15×** over the best
hand-drawn bracket.

A viewer asked: what about a right triangle?

**They were right, and the earlier video overstated its case.**

```
python -m pip install -r requirements.txt
python reproduce.py               # ~4 minutes, all five brackets
python reproduce.py --quick       # the two the headline compares
```

---

## The result

| bracket | limit load | on identical steel |
|---|---|---|
| sharp L | 6,346 N | |
| filleted L | 6,691 N | |
| **gusseted L** | **7,222 N** | best hand-drawn |
| **right triangle, hollowed** | **21,339 N** | **2.95× the best L** |
| topology-optimised | 29,988 N | 1.41× the triangle |

The gap the earlier video made much of — **4.15×** between the optimiser and
the best hand-drawn bracket — is **1.41×** once someone draws the obvious
shape.

## Why it works

The hypotenuse spans the whole domain, so the load runs down it as **axial
force**. An L bracket has to bend about a long arm to get the load back to the
wall. The triangle is not a better L; it is a different load path.

Two measurements say the same thing without needing the picture:

| | gusseted L | right triangle | topology-optimised |
|---|---|---|---|
| steel in the outer third, nearest the load | 13.8 % | 17.7 % | **31.5 %** |
| metal above half its yield stress at collapse | 24.6 % | **43.8 %** | **56.6 %** |

The optimiser pushes metal outwards and gets more of it working. The triangle
does the same thing, less far.

## What is held fixed

Every bracket is **exactly 7,680 cells** — 1.0852 kg — of the same steel, in
the same domain, with the same bolt pattern, the same load pad and the same
solver. `reproduce.py` checks the cell counts before it applies any load,
because a bracket 2 % heavier would carry more load for a reason that has
nothing to do with its shape.

A **solid** corner-to-corner triangle would need 12,880 cells — **1.68× the
budget**. So the one that competes is **hollowed** until it hits 7,680 exactly.
Its wall thickness is a consequence of the budget, not a parameter anyone
chose.

## The correction inside this study

The first attempt at answering the comment used a small corner **wedge** in the
re-entrant corner. Its diagonal carried about 1 % of the strain energy, and an
entire storyline was built around the triangle "disappearing" — a rim sweep, a
narrative, the lot.

That is not what anybody means by a right triangle on a shelf bracket. Drawn
properly, corner to corner, it is eleven times stronger than the wedge and it
beats every hand-drawn bracket in the original video. The storyline went in the
bin with the shape.

## Where the shapes come from

`shapes.npz`. The sharp, filleted and gusseted profiles are analytic and this
package could re-derive them. The optimised shape is the output of a topology
optimiser. The hollow triangle came from a build step that was run once and not
kept.

Rather than pretend otherwise, **all five arrive as data**, their cell counts
are checked here, and what this package re-derives is the **physics** — the
elastoplastic, displacement-controlled collapse path that produces every load
in the table above.

`reference/reference_canonical.json` holds the numbers to beat. It was written
from the original studies' own recorded output, **not** from this package, so
agreeing with it means something. This run agrees to **0.000 %** on all five.

## Limitations

* 2D plane stress
* one load direction, one bolt pattern, one load pad
* small strains; no contact, no bolt modelling, no fracture
* the ranking is a **limit load** from a displacement-controlled path, not a
  peak-stress number — peak stress at a sharp re-entrant corner is a mesh
  artefact and does not converge

## Files

| | |
|---|---|
| `reproduce.py` | the run: fairness gate, five collapse paths, verification |
| `bracket/` | the solver — mesh, elasticity, return-mapping plasticity, limit path |
| `shapes.npz` | the five brackets, plus the solid triangle for reference |
| `config.json` | material, domain, solver settings |
| `reference/reference_canonical.json` | the published numbers, from the original studies |
| `results/results.json` | what this run produced |

If something in here is wrong, please say so. That is the most useful thing you
can send back.
