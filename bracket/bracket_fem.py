"""Plane-stress Q4 finite elements on a structured grid (Spinoff 001).

The series has never done continuum mechanics -- `fem.py` is a 2D *frame*
code, one element per member. A bracket is a lump of metal with a corner in
it, and the whole point of the video is what happens at that corner, so it
needs a field, not a line.

Every element is the SAME square, so the shape-function derivatives are
computed once and reused: `B` is a fixed (4, 3, 8) array (four Gauss points,
three strain components, eight element DOF). Only the material tangent
changes from point to point.

Void elements are not in the system at all. A bracket that fills 30% of its
design domain leaves 70% of the grid empty, and carrying those nodes would
triple the DOF count for nothing -- and leave the stiffness matrix singular.
`Mesh` therefore keeps only the DOFs that touch solid material.

Stress convention throughout: sigma = [sxx, syy, sxy], strain =
[exx, eyy, gxy] with ENGINEERING shear, so the two are work-conjugate and
C[2, 2] = G.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

GAUSS = np.array([-1.0, 1.0]) / np.sqrt(3.0)


def elastic_matrix(E: float, nu: float) -> np.ndarray:
    """Plane-stress constitutive matrix (engineering shear)."""
    c = E / (1.0 - nu * nu)
    return np.array([[c, c * nu, 0.0],
                     [c * nu, c, 0.0],
                     [0.0, 0.0, 0.5 * c * (1.0 - nu)]])


def shape_derivatives(h: float):
    """B at the four Gauss points of a square element of side `h`.

    Node order is counter-clockwise from the lower-left corner, matching
    `Mesh.edof`. Returns (B, weight) where `weight` already carries det(J)
    and the Gauss weight (both 1) but NOT the out-of-plane thickness.
    """
    B = np.zeros((4, 3, 8))
    g = 0
    for eta in GAUSS:
        for xi in GAUSS:
            dN_dxi = 0.25 * np.array([-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)])
            dN_deta = 0.25 * np.array([-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)])
            dN_dx = dN_dxi * (2.0 / h)
            dN_dy = dN_deta * (2.0 / h)
            for a in range(4):
                B[g, 0, 2 * a] = dN_dx[a]
                B[g, 1, 2 * a + 1] = dN_dy[a]
                B[g, 2, 2 * a] = dN_dy[a]
                B[g, 2, 2 * a + 1] = dN_dx[a]
            g += 1
    return B, (h * h / 4.0)


@dataclass
class Mesh:
    """A structured grid restricted to the solid elements of `mask`.

    `mask` is (nely, nelx) with row 0 at the BOTTOM, matching the node
    numbering below and matplotlib's `origin="lower"`.
    """
    mask: np.ndarray
    h: float
    thickness: float
    nelx: int
    nely: int
    elems: np.ndarray        # (n_solid, 2) as (row j, col i)
    edof: np.ndarray         # (n_solid, 8) indices into the REDUCED dof vector
    n_dof: int
    node_of_dof: np.ndarray  # (n_dof,) global node id, for reporting
    active_nodes: np.ndarray

    @property
    def n_elem(self) -> int:
        return len(self.elems)

    def element_centres(self) -> np.ndarray:
        j, i = self.elems[:, 0], self.elems[:, 1]
        return np.stack([(i + 0.5) * self.h, (j + 0.5) * self.h], axis=1)

    def node_xy(self, node_ids) -> np.ndarray:
        nx1 = self.nelx + 1
        i = np.asarray(node_ids) % nx1
        j = np.asarray(node_ids) // nx1
        return np.stack([i * self.h, j * self.h], axis=-1)

    def dof_of_nodes(self, node_ids):
        """Reduced DOF indices (ux, uy) for global node ids. Raises if any of
        the nodes is not part of the structure -- the Video 1 rule: no silent
        nearest-node fallback."""
        node_ids = np.atleast_1d(np.asarray(node_ids, dtype=np.int64))
        lookup = self._node_lookup
        missing = node_ids[lookup[node_ids] < 0]
        if missing.size:
            raise ValueError(
                "nodes %s carry no solid material -- a boundary condition "
                "cannot be applied there. Fix the geometry; do not fall back "
                "to the nearest node (SKILL.md 5)." % missing[:8].tolist())
        k = lookup[node_ids]
        return np.stack([2 * k, 2 * k + 1], axis=-1)


def build_mesh(mask: np.ndarray, h: float, thickness: float) -> Mesh:
    nely, nelx = mask.shape
    nx1 = nelx + 1
    jj, ii = np.nonzero(mask)
    elems = np.stack([jj, ii], axis=1)
    n0 = jj * nx1 + ii
    nodes = np.stack([n0, n0 + 1, n0 + 1 + nx1, n0 + nx1], axis=1)
    active = np.unique(nodes)
    lookup = np.full(nx1 * (nely + 1), -1, dtype=np.int64)
    lookup[active] = np.arange(len(active))
    k = lookup[nodes]
    edof = np.empty((len(elems), 8), dtype=np.int64)
    edof[:, 0::2] = 2 * k
    edof[:, 1::2] = 2 * k + 1
    m = Mesh(mask=mask, h=h, thickness=thickness, nelx=nelx, nely=nely,
             elems=elems, edof=edof, n_dof=2 * len(active),
             node_of_dof=np.repeat(active, 2), active_nodes=active)
    m._node_lookup = lookup
    return m


def _assembly_index(mesh: Mesh):
    rows = np.repeat(mesh.edof, 8, axis=1).ravel()
    cols = np.tile(mesh.edof, (1, 8)).ravel()
    return rows, cols


def assemble(mesh: Mesh, D, B, w) -> sp.csc_matrix:
    """Global stiffness. `D` is either one 3x3 matrix (uniform elastic) or a
    per-element-per-Gauss-point (n_elem, 4, 3, 3) tangent."""
    scale = w * mesh.thickness
    if np.ndim(D) == 2:
        ke = scale * np.einsum("gki,kl,glj->ij", B, np.asarray(D), B)
        vals = np.broadcast_to(ke.ravel(), (mesh.n_elem, 64)).ravel()
    else:
        ke = scale * np.einsum("gki,egkl,glj->eij", B, D, B)
        vals = ke.ravel()
    rows, cols = _assembly_index(mesh)
    K = sp.coo_matrix((vals, (rows, cols)),
                      shape=(mesh.n_dof, mesh.n_dof)).tocsc()
    return K


def internal_force(mesh: Mesh, sigma, B, w) -> np.ndarray:
    """f_int = sum_e sum_g w * t * B^T sigma."""
    fe = (w * mesh.thickness) * np.einsum("gki,egk->ei", B, sigma)
    f = np.zeros(mesh.n_dof)
    np.add.at(f, mesh.edof.ravel(), fe.ravel())
    return f


def element_strains(mesh: Mesh, u, B) -> np.ndarray:
    ue = u[mesh.edof]                       # (n_elem, 8)
    return np.einsum("gki,ei->egk", B, ue)  # (n_elem, 4, 3)


def solve_constrained(K, f, fixed, prescribed=None):
    """Solve K u = f with `fixed` DOFs held at `prescribed` (default 0).

    Returns (u, reaction) where `reaction` is the full residual K u - f, whose
    entries on the fixed DOFs are the support/actuator reactions.
    """
    n = K.shape[0]
    u = np.zeros(n)
    fixed = np.asarray(fixed, dtype=np.int64)
    if prescribed is not None:
        u[fixed] = prescribed
    free = np.setdiff1d(np.arange(n), fixed, assume_unique=False)
    rhs = f[free] - K[free][:, fixed] @ u[fixed]
    Kff = K[free][:, free].tocsc()
    u[free] = spla.spsolve(Kff, rhs)
    return u, K @ u - f


def assemble_cst(mesh: Mesh, D) -> sp.csc_matrix:
    """The same mesh discretised with constant-strain TRIANGLES instead of Q4.

    This is the independent-implementation check (SKILL.md 7). The series
    normally cross-checks a GPU solver against a CPU one, which tests the
    arithmetic; this is a CPU-only code, so the cross-check has to come from a
    different DISCRETISATION instead -- which is a stronger test, because CST
    and Q4 disagree in a known way (CST is stiffer) and must converge to the
    same answer. Each square is split into two triangles along one diagonal.
    """
    h, tz = mesh.h, mesh.thickness
    D = np.asarray(D)
    A = 0.5 * h * h
    tris = ((0, 1, 2), (0, 2, 3))
    corners = np.array([[0.0, 0.0], [h, 0.0], [h, h], [0.0, h]])
    rows, cols, vals = [], [], []
    for tri in tris:
        p = corners[list(tri)]
        b = np.array([p[1, 1] - p[2, 1], p[2, 1] - p[0, 1], p[0, 1] - p[1, 1]])
        c = np.array([p[2, 0] - p[1, 0], p[0, 0] - p[2, 0], p[1, 0] - p[0, 0]])
        B = np.zeros((3, 6))
        for a in range(3):
            B[0, 2 * a] = b[a]
            B[1, 2 * a + 1] = c[a]
            B[2, 2 * a] = c[a]
            B[2, 2 * a + 1] = b[a]
        B /= (2.0 * A)
        ke = tz * A * (B.T @ D @ B)
        cols_e = np.empty((mesh.n_elem, 6), dtype=np.int64)
        for a, node in enumerate(tri):
            cols_e[:, 2 * a] = mesh.edof[:, 2 * node]
            cols_e[:, 2 * a + 1] = mesh.edof[:, 2 * node + 1]
        rows.append(np.repeat(cols_e, 6, axis=1).ravel())
        cols.append(np.tile(cols_e, (1, 6)).ravel())
        vals.append(np.broadcast_to(ke.ravel(), (mesh.n_elem, 36)).ravel())
    return sp.coo_matrix((np.concatenate(vals),
                          (np.concatenate(rows), np.concatenate(cols))),
                         shape=(mesh.n_dof, mesh.n_dof)).tocsc()


def von_mises(sigma) -> np.ndarray:
    """sigma is (..., 3) as [sxx, syy, sxy]."""
    s = np.asarray(sigma)
    return np.sqrt(s[..., 0] ** 2 - s[..., 0] * s[..., 1]
                   + s[..., 1] ** 2 + 3.0 * s[..., 2] ** 2)


def nodal_from_gauss(mesh: Mesh, per_gauss) -> np.ndarray:
    """Element-average of a per-Gauss-point scalar, laid back out on the full
    (nely, nelx) grid with NaN in the void -- this is what gets drawn."""
    per_elem = np.asarray(per_gauss).mean(axis=1)
    out = np.full(mesh.mask.shape, np.nan)
    out[mesh.elems[:, 0], mesh.elems[:, 1]] = per_elem
    return out
