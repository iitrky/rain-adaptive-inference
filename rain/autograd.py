"""Minimal reverse-mode autodiff on numpy (NHWC layout).

Written because the sandbox has no deep-learning framework. Every op used by
the models is covered by the finite-difference check in tests/gradcheck.py.
"""
import numpy as np

F32 = np.float32


class Tensor:
    __slots__ = ("d", "g", "prev", "back", "req")

    def __init__(self, d, prev=(), back=None, req=False):
        self.d = d
        self.g = None
        self.prev = prev
        self.back = back
        self.req = req

    @property
    def shape(self):
        return self.d.shape


def param(x):
    return Tensor(np.asarray(x, F32), req=True)


def const(x):
    return Tensor(np.asarray(x, F32))


def _unbroadcast(g, shape):
    while g.ndim > len(shape):
        g = g.sum(0)
    for i, s in enumerate(shape):
        if s == 1 and g.shape[i] != 1:
            g = g.sum(i, keepdims=True)
    return g


def _acc(t, g):
    if not t.req:
        return
    if g.shape != t.d.shape:
        g = _unbroadcast(g, t.d.shape)
    t.g = g if t.g is None else t.g + g


def _op(out, prev, back):
    req = any(p.req for p in prev)
    return Tensor(out, prev if req else (), back if req else None, req)


def add(a, b):
    def back(g):
        _acc(a, g)
        _acc(b, g)
    return _op(a.d + b.d, (a, b), back)


def sub(a, b):
    def back(g):
        _acc(a, g)
        _acc(b, -g)
    return _op(a.d - b.d, (a, b), back)


def mul(a, b):
    def back(g):
        if a.req:
            _acc(a, g * b.d)
        if b.req:
            _acc(b, g * a.d)
    return _op(a.d * b.d, (a, b), back)


def scale(a, c):
    def back(g):
        _acc(a, g * c)
    return _op(a.d * F32(c), (a,), back)


def relu(a):
    m = a.d > 0
    def back(g):
        _acc(a, g * m)
    return _op(a.d * m, (a,), back)


def sigmoid(a):
    s = (1.0 / (1.0 + np.exp(-np.clip(a.d, -30, 30)))).astype(F32)
    def back(g):
        _acc(a, g * s * (1 - s))
    return _op(s, (a,), back)


def softmax(a, axis=-1):
    z = a.d - a.d.max(axis, keepdims=True)
    e = np.exp(z)
    s = (e / e.sum(axis, keepdims=True)).astype(F32)
    def back(g):
        _acc(a, s * (g - (g * s).sum(axis, keepdims=True)))
    return _op(s, (a,), back)


def log(a, eps=1e-6):
    def back(g):
        _acc(a, g / (a.d + eps))
    return _op(np.log(a.d + eps).astype(F32), (a,), back)


def getitem(a, key):
    def back(g):
        z = np.zeros_like(a.d)
        z[key] += g
        _acc(a, z)
    return _op(a.d[key], (a,), back)


def reshape(a, shape):
    def back(g):
        _acc(a, g.reshape(a.d.shape))
    return _op(a.d.reshape(shape), (a,), back)


def mean(a, axis=None, keepdims=False):
    out = a.d.mean(axis=axis, keepdims=keepdims)
    n = a.d.size / max(np.asarray(out).size, 1)
    def back(g):
        gg = g if keepdims or axis is None else np.expand_dims(g, axis)
        _acc(a, np.broadcast_to(gg, a.d.shape).astype(F32) / F32(n))
    return _op(np.asarray(out, F32), (a,), back)


def sum_(a, axis=None, keepdims=False):
    out = a.d.sum(axis=axis, keepdims=keepdims)
    def back(g):
        gg = g if keepdims or axis is None else np.expand_dims(g, axis)
        _acc(a, np.broadcast_to(gg, a.d.shape).astype(F32))
    return _op(np.asarray(out, F32), (a,), back)


def matmul(a, b):
    def back(g):
        if a.req:
            _acc(a, g @ b.d.T)
        if b.req:
            _acc(b, a.d.T @ g)
    return _op(a.d @ b.d, (a, b), back)


def linear(x, W, b):
    return add(matmul(x, W), b)


def gap(x):  # (N,H,W,C) -> (N,C)
    return mean(x, axis=(1, 2))


def concat(ts, axis=-1):
    sizes = [t.d.shape[axis] for t in ts]
    out = np.concatenate([t.d for t in ts], axis=axis)
    def back(g):
        idx = np.cumsum([0] + sizes)
        for i, t in enumerate(ts):
            sl = [slice(None)] * g.ndim
            sl[axis] = slice(idx[i], idx[i + 1])
            _acc(t, g[tuple(sl)])
    return _op(out, tuple(ts), back)


def im2col(xp, k, s, Ho, Wo):
    N, H, W, C = xp.shape
    sN, sH, sW, sC = xp.strides
    v = np.lib.stride_tricks.as_strided(
        xp, (N, Ho, Wo, k, k, C), (sN, sH * s, sW * s, sH, sW, sC))
    return v.reshape(N * Ho * Wo, k * k * C)


def conv2d(x, W, b, stride=1, pad=1, k=3):
    """x:(N,H,W,C) W:(k*k*C,Co) b:(Co,)"""
    N, H, Wd, C = x.d.shape
    Co = W.d.shape[1]
    xp = np.pad(x.d, ((0, 0), (pad, pad), (pad, pad), (0, 0))) if pad else x.d
    Ho = (H + 2 * pad - k) // stride + 1
    Wo = (Wd + 2 * pad - k) // stride + 1
    cols = im2col(xp, k, stride, Ho, Wo)
    out = (cols @ W.d + b.d).reshape(N, Ho, Wo, Co)

    def back(g):
        g2 = g.reshape(-1, Co)
        if W.req:
            _acc(W, cols.T @ g2)
        if b.req:
            _acc(b, g2.sum(0))
        if x.req:
            dc = (g2 @ W.d.T).reshape(N, Ho, Wo, k, k, C)
            dxp = np.zeros(xp.shape, F32)
            for i in range(k):
                for j in range(k):
                    dxp[:, i:i + stride * Ho:stride, j:j + stride * Wo:stride, :] += dc[:, :, :, i, j, :]
            _acc(x, dxp[:, pad:pad + H, pad:pad + Wd, :] if pad else dxp)
    return _op(out.astype(F32), (x, W, b), back)


def cross_entropy(logits, y, w=None):
    """mean (optionally weighted) softmax CE; logits (N,K) y int (N,)"""
    z = logits.d - logits.d.max(1, keepdims=True)
    e = np.exp(z)
    p = e / e.sum(1, keepdims=True)
    N = len(y)
    w = np.ones(N, F32) if w is None else w.astype(F32)
    nll = -np.log(p[np.arange(N), y] + 1e-12)
    denom = max(w.sum(), 1e-6)
    val = F32((w * nll).sum() / denom)
    def back(g):
        d = p.copy()
        d[np.arange(N), y] -= 1
        _acc(logits, (g * d * w[:, None] / denom).astype(F32))
    return _op(np.asarray(val, F32), (logits,), back)


def backward(loss):
    topo, seen = [], set()
    stack = [(loss, False)]
    while stack:
        t, done = stack.pop()
        if done:
            topo.append(t)
            continue
        if id(t) in seen:
            continue
        seen.add(id(t))
        stack.append((t, True))
        for p in t.prev:
            if p.req and id(p) not in seen:
                stack.append((p, False))
    loss.g = np.ones_like(loss.d)
    for t in reversed(topo):
        if t.back is not None and t.g is not None:
            t.back(t.g)


class Adam:
    def __init__(self, params, lr=1e-3, b1=0.9, b2=0.999, wd=0.0):
        self.p = params
        self.lr, self.b1, self.b2, self.wd = lr, b1, b2, wd
        self.m = [np.zeros_like(q.d) for q in params]
        self.v = [np.zeros_like(q.d) for q in params]
        self.t = 0

    def step(self, lr=None):
        lr = self.lr if lr is None else lr
        self.t += 1
        for i, q in enumerate(self.p):
            if q.g is None:
                continue
            g = q.g
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g * g
            mh = self.m[i] / (1 - self.b1 ** self.t)
            vh = self.v[i] / (1 - self.b2 ** self.t)
            q.d -= (lr * (mh / (np.sqrt(vh) + 1e-8) + self.wd * q.d)).astype(F32)

    def zero(self):
        for q in self.p:
            q.g = None
