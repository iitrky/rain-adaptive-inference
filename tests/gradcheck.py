import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from rain import autograd as A

rng = np.random.default_rng(0)


def check(build, params, eps=1e-3):
    for p in params:
        p.d = p.d.astype(np.float64)
    A.F32 = np.float64
    loss = build()
    A.backward(loss)
    worst = 0
    for p in params:
        g = p.g.copy()
        idx = [tuple(rng.integers(0, s) for s in p.d.shape) for _ in range(6)]
        for ix in idx:
            o = p.d[ix]
            p.d[ix] = o + eps; lp = float(build().d)
            p.d[ix] = o - eps; lm = float(build().d)
            p.d[ix] = o
            num = (lp - lm) / (2 * eps)
            worst = max(worst, abs(num - g[ix]) / (abs(num) + abs(g[ix]) + 1e-8))
        p.g = None
    return worst


x = A.param(rng.normal(size=(2, 6, 6, 3)))
W1 = A.param(rng.normal(size=(27, 4)) * 0.3); b1 = A.param(np.zeros(4))
W2 = A.param(rng.normal(size=(36, 4)) * 0.3); b2 = A.param(np.zeros(4))
gl = A.param(rng.normal(size=(2, 3)))
wl = A.param(rng.normal(size=(2, 4)))
Wh = A.param(rng.normal(size=(4, 5)) * 0.3); bh = A.param(np.zeros(5))
y = np.array([1, 3])
M = A.const(np.tril(np.ones((4, 4)))[::-1].copy())


def build():
    h = A.relu(A.conv2d(x, W1, b1, stride=2))
    pi = A.softmax(wl)
    m = A.matmul(pi, M)
    h2 = A.mul(A.relu(A.conv2d(h, W2, b2)), A.reshape(m, (2, 1, 1, 4)))
    g = A.sigmoid(A.getitem(gl, (slice(None), 1)))
    h = A.add(h, A.mul(h2, A.reshape(g, (2, 1, 1, 1))))
    z = A.concat([A.gap(h), A.gap(A.scale(h, 0.5))], -1)
    lo = A.linear(A.getitem(z, (slice(None), slice(0, 4))), Wh, bh)
    return A.add(A.cross_entropy(lo, y, np.array([1.0, 0.5])), A.mean(A.log(A.sigmoid(gl))))


w = check(build, [x, W1, b1, W2, b2, gl, wl, Wh, bh])
print("max relative grad error", w)
assert w < 1e-4
print("gradcheck OK")
