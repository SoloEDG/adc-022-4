"""Tied embedding/projection model: one shared weight table.

The business model reuses a single table ``W`` (shape ``classes x dim``) for
both the input embedding and the output projection.  A naive integration
would store the table twice (once per use) and norm the two gradient
contributions separately, which shrinks the clip factor and desynchronises
training from the privacy ledger.  Here the table appears exactly once in the
flat layout and the per-sample gradient is the *net* gradient — the
embedding-side and projection-side contributions summed — so the norm and the
clip are computed once for the whole table.

Forward for one record (input token ``t``, label ``y``)::

    h = W[t]              # input embedding lookup   (use 1 of the table)
    z = W @ h + b         # output projection        (use 2 of the table)
    loss = cross_entropy(softmax(z), y)

Net gradient of the shared table (formed before any norm)::

    d      = softmax(z) - onehot(y)
    g_proj = outer(d, h)                 # projection-side contribution
    g_emb  = outer(onehot(t), W.T @ d)   # embedding-side contribution
    g_W    = g_proj + g_emb              # NET gradient: one norm, one clip

The flat per-sample gradient is ``[g_W.ravel(), d]``; the shared table appears
exactly once, so any parameter shard slices an already-netted gradient and can
never double-count the table's contribution.
"""
from dataclasses import dataclass

import numpy as np

from .grads import cross_entropy, softmax


@dataclass
class TiedParams:
    table: np.ndarray  # (classes, dim) shared embedding/projection table
    b: np.ndarray  # (classes,) output bias

    def flat(self) -> np.ndarray:
        return np.concatenate([self.table.ravel(), self.b.ravel()])

    @property
    def size(self) -> int:
        return int(self.table.size + self.b.size)

    def copy(self) -> "TiedParams":
        return TiedParams(self.table.copy(), self.b.copy())


def unflatten_tied(vec, classes, dim) -> TiedParams:
    vec = np.asarray(vec, dtype=np.float64)
    nw = classes * dim
    return TiedParams(vec[:nw].reshape(classes, dim).copy(), vec[nw:].copy())


def init_tied(classes, dim, seed=0, scale=0.05) -> TiedParams:
    rng = np.random.default_rng(seed)
    return TiedParams(
        table=rng.normal(scale=scale, size=(classes, dim)).astype(np.float64),
        b=np.zeros(classes, dtype=np.float64),
    )


def logits(params: TiedParams, tokens: np.ndarray) -> np.ndarray:
    tokens = np.asarray(tokens, dtype=np.int64)
    h = params.table[tokens]
    with np.errstate(all="ignore"):
        return h @ params.table.T + params.b


def loss_single(params: TiedParams, token: int, y: int) -> float:
    z = logits(params, np.asarray([token], dtype=np.int64))[0]
    return cross_entropy(softmax(z), int(y))


def gradient_contributions(params: TiedParams, token: int, y: int):
    """The two gradient contributions to the shared table, kept separate.

    Returns ``(g_proj, g_emb, g_bias, loss)``.  The engine sums
    ``g_proj + g_emb`` into the net gradient *before* norming; this helper
    exists so tests and audits can inspect the two contributions and show what
    a naive split layout would do to the norm and the clip factor.
    """
    W = params.table
    token = int(token)
    y = int(y)
    h = W[token].copy()
    with np.errstate(all="ignore"):
        z = W @ h + params.b
    p = softmax(z)
    loss = cross_entropy(p, y)
    d = p.copy()
    d[y] -= 1.0
    g_proj = np.outer(d, h)
    dh = W.T @ d
    g_emb = np.zeros_like(W)
    g_emb[token] = dh
    return g_proj, g_emb, d, loss


def loss_and_grad_single(params: TiedParams, token: int, y: int):
    """Loss and NET per-sample gradient of one record; closed form, float64."""
    g_proj, g_emb, d, loss = gradient_contributions(params, token, y)
    g_table = g_proj + g_emb
    grad = np.concatenate([g_table.ravel(), d])
    return loss, grad


def per_sample_grads(params: TiedParams, tokens: np.ndarray, y: np.ndarray):
    """Per-sample NET gradient matrix, shape (batch, classes*dim + classes)."""
    tokens = np.asarray(tokens, dtype=np.int64)
    y = np.asarray(y, dtype=np.int64)
    W = params.table
    C, D = W.shape
    B = int(tokens.shape[0])
    h = W[tokens]  # (B, D) embedding lookups
    with np.errstate(all="ignore"):
        z = h @ W.T + params.b  # (B, C) projections
    p = softmax(z)  # (B, C)
    rows = np.arange(B)
    losses = -np.log(np.maximum(p[rows, y], 1e-300))
    d = p.copy()
    d[rows, y] -= 1.0  # (B, C)
    g_proj = d[:, :, None] * h[:, None, :]  # (B, C, D) projection contribution
    dh = d @ W  # (B, D) backprop to the hidden
    g_emb = np.zeros((B, C, D), dtype=np.float64)
    g_emb[rows, tokens] = dh  # embedding contribution lands on row `token`
    g_table = g_proj + g_emb  # NET gradient, summed before any norm
    out = np.empty((B, C * D + C), dtype=np.float64)
    out[:, : C * D] = g_table.reshape(B, C * D)
    out[:, C * D:] = d
    return out, losses


def batch_loss(params: TiedParams, tokens: np.ndarray, y: np.ndarray) -> float:
    tokens = np.asarray(tokens, dtype=np.int64)
    y = np.asarray(y, dtype=np.int64)
    z = logits(params, tokens)
    p = softmax(z)
    rows = np.arange(tokens.shape[0])
    return float(-np.mean(np.log(np.maximum(p[rows, y], 1e-300))))


def net_norm_sq(grad: np.ndarray) -> float:
    """Squared L2 norm of one flat per-sample net gradient."""
    g = np.asarray(grad, dtype=np.float64)
    return float(np.dot(g, g))


def finite_difference(params: TiedParams, token: int, y: int, eps=1e-6) -> np.ndarray:
    """Central differences on the loss; used only by the independent reference."""
    base = params.flat()
    classes, dim = params.table.shape
    out = np.empty(base.size, dtype=np.float64)
    for j in range(base.size):
        plus = base.copy()
        minus = base.copy()
        plus[j] += eps
        minus[j] -= eps
        lp = loss_single(unflatten_tied(plus, classes, dim), token, y)
        lm = loss_single(unflatten_tied(minus, classes, dim), token, y)
        out[j] = (lp - lm) / (2.0 * eps)
    return out
