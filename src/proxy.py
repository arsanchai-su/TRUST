"""Learned AC-OPF proxies and restoration layers."""
import os, glob, time, copy, numpy as np, torch, torch.nn as nn, osqp, scipy.sparse as sp
from opflib import *
torch.set_num_threads(1)


def load_raw(name):
    """All solved samples of a case; a case stored in parts (name_part1.npy, ...) is joined in order."""
    one = f'../data/{name}.npy'
    parts = [one] if os.path.exists(one) else sorted(glob.glob(f'../data/{name}_part*.npy'))
    if not parts: raise FileNotFoundError(one)
    return [r for q in parts for r in np.load(q, allow_pickle=True)]


def load_data(name):
    return [r for r in load_raw(name) if r['ok']]


class MLP(nn.Module):
    def __init__(self, nin, nout, h=256, depth=3, sig=True):
        super().__init__()
        L = []; d = nin
        for _ in range(depth):
            L += [nn.Linear(d, h), nn.ReLU()]; d = h
        L += [nn.Linear(d, nout)]
        self.net = nn.Sequential(*L); self.sig = sig

    def forward(self, x):
        y = self.net(x)
        return torch.sigmoid(y) if self.sig else y


def fit(model, X, Y, Xv, Yv, epochs=400, lr=1e-3, bs=128, seed=0, loss_fn=None, wd=0.0, verbose=False):
    torch.manual_seed(seed); np.random.seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    X = torch.tensor(X, dtype=torch.float32); Y = torch.tensor(Y, dtype=torch.float32)
    Xv = torch.tensor(Xv, dtype=torch.float32); Yv = torch.tensor(Yv, dtype=torch.float32)
    mse = nn.MSELoss()
    best = (1e9, None); n = len(X)
    for ep in range(epochs):
        model.train(); perm = torch.randperm(n)
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            p = model(X[b])
            loss = mse(p, Y[b]) if loss_fn is None else loss_fn(p, Y[b], X[b])
            loss.backward(); opt.step()
        sched.step()
        if ep % 10 == 9 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                v = mse(model(Xv), Yv).item()
            if v < best[0]:
                best = (v, copy.deepcopy(model.state_dict()))
            if verbose: print(ep, v)
    model.load_state_dict(best[1]); model.eval()
    return model


class Scaler:
    def __init__(self, X):
        self.m = X.mean(0); self.s = X.std(0) + 1e-8
    def __call__(self, X):
        return (X - self.m) / self.s


def _maxv(g, Pd, Qd, u, V):
    viol, Pg, Qg = g.violations(Pd, Qd, u, V)
    return max(viol[c] for c in ('vm', 'pg', 'qg', 'sf', 'ang')), g.cost(Pg)


def restore_trust(g, Pd, Qd, u, iters=6, tol=1e-4, margin=2e-4, sP=0.05, sV=0.01, wcost=1.0,
                  delta=None, V0=None, band=None, accept=True, elastic=None, qp_eps=1e-7, polish=True):
    """TRUST restoration: Newton power flow + trust-region QP on the linearised constraints, repeated.
    A step is accepted only if it does not increase the maximum violation (above tol); otherwise the
    trust region is halved and the QP is solved again. Returns u, V, iterations used, violation trace."""
    lo_u, hi_u = g.u_bounds()
    u = np.clip(u, lo_u, hi_u)
    ngn = len(g.gnr)
    scale = np.concatenate([np.full(ngn, sP), np.full(len(g.vb), sV)])
    V = g.pf(Pd, Qd, u, V0=V0)
    trace = []
    if V is None:
        u2 = u.copy(); u2[ngn:] = np.clip(1.0, lo_u[ngn:], hi_u[ngn:]); V = g.pf(Pd, Qd, u2)
        if V is None:
            return u, None, 0, trace
        u = u2
    mv, c = _maxv(g, Pd, Qd, u, V); trace.append(mv)
    k = 0
    for k in range(iters):
        if mv <= tol and k > 0:
            break
        y, G, lo, hi, dc = g.sens(Pd, Qd, u, V)
        rng_ = np.where(np.isfinite(lo), hi - lo, np.abs(hi))
        if band is None:
            act = np.ones(len(y), bool)
        else:
            act = (y > hi - band * rng_) | (np.isfinite(lo) & (y < lo + band * rng_))
        Ga = G[act]; ya = y[act]
        lo_a = np.where(np.isfinite(lo[act]), lo[act] + margin * rng_[act], -np.inf) - ya
        hi_a = hi[act] - margin * rng_[act] - ya
        cn = abs(c) + 1e-9
        q = wcost * dc * scale / cn * 100.0
        if elastic:
            # elastic mode: one nonnegative slack per linearised constraint, penalised linearly, keeps the QP feasible
            ma = Ga.shape[0]; GS = sp.csc_matrix(Ga * scale[None]); I = sp.eye(ma, format='csc'); Z = sp.csc_matrix((ma, ma))
            A = sp.vstack([sp.hstack([GS, I]), sp.hstack([GS, -I]), sp.hstack([sp.eye(g.nu), sp.csc_matrix((g.nu, ma))]),
                           sp.hstack([sp.csc_matrix((ma, g.nu)), I])]).tocsc()
            l0 = np.concatenate([np.maximum(lo_a, -1e20), np.full(ma, -1e20), (lo_u - u) / scale, np.zeros(ma)])
            u0_ = np.concatenate([np.full(ma, 1e20), np.minimum(hi_a, 1e20), (hi_u - u) / scale, np.full(ma, 1e20)])
            Pq = sp.block_diag([sp.eye(g.nu), 1e-6 * sp.eye(ma)], format='csc'); qq = np.concatenate([q, np.full(ma, elastic)])
            nbox0 = 2 * ma
        else:
            A = sp.vstack([sp.csc_matrix(Ga * scale[None]), sp.eye(g.nu, format='csc')]).tocsc()
            l0 = np.concatenate([np.maximum(lo_a, -1e20), (lo_u - u) / scale])
            u0_ = np.concatenate([np.minimum(hi_a, 1e20), (hi_u - u) / scale])
            Pq = sp.eye(g.nu, format='csc'); qq = q; nbox0 = len(ya)
        dl = delta; moved = False
        for attempt in range(4):
            l = l0.copy(); uu = u0_.copy()
            if dl is not None:
                bx = slice(nbox0, nbox0 + g.nu)
                l[bx] = np.maximum(l[bx], -dl); uu[bx] = np.minimum(uu[bx], dl)
            prob = osqp.OSQP()
            prob.setup(Pq, qq, A, l, uu, verbose=False, eps_abs=qp_eps, eps_rel=qp_eps, max_iter=4000, polish=polish)
            res = prob.solve()
            if res.x is None or not np.all(np.isfinite(res.x[:g.nu])):
                break
            zz = res.x[:g.nu]
            unew = np.clip(u + zz * scale, lo_u, hi_u)
            Vn = g.pf(Pd, Qd, unew, V0=V)
            if Vn is not None:
                mvn, cnw = _maxv(g, Pd, Qd, unew, Vn)
                if not accept or mvn <= max(mv, tol):
                    moved = True; break
            dl = 0.5 * float(np.max(np.abs(zz))) if dl is None else 0.5 * dl
        if not moved:
            break
        u, V, mv, c = unew, Vn, mvn, cnw
        trace.append(mv)
    return u, V, k + 1, trace


def viol_vec(g, Pd, Qd, u, V):
    y, lo, hi = g.cons(Pd, Qd, u, V)
    return np.maximum(y - hi, 0) - np.where(np.isfinite(lo), np.maximum(lo - y, 0), 0)


def restore_grad(g, Pd, Qd, u, steps=50, lr=1e-2, tol=1e-4):
    """DC3-style correction [Donti et al.]: gradient descent on the squared inequality violation
    0.5*||relu(y - hi)||^2 + 0.5*||relu(lo - y)||^2 with respect to the controls, with power-flow
    completion after every step (equalities always satisfied). Steps are taken in the same scaled
    control space as TRUST (Pg in units of 0.05 p.u., Vm in units of 0.01 p.u.)."""
    lo_u, hi_u = g.u_bounds(); u = np.clip(u, lo_u, hi_u)
    ngn = len(g.gnr)
    scale = np.concatenate([np.full(ngn, 0.05), np.full(len(g.vb), 0.01)])
    V = g.pf(Pd, Qd, u)
    if V is None:
        return u, None, 0
    s = 0
    for s in range(steps):
        y, G, lo, hi, dc = g.sens(Pd, Qd, u, V)
        fl = ~np.isfinite(lo)                                   # branch-flow rows are |S|^2: convert to |S|
        sq = np.sqrt(np.maximum(y[fl], 1e-12)); G = G.copy(); y = y.copy(); hi = hi.copy()
        G[fl] = G[fl] / (2 * sq[:, None]); y[fl] = sq; hi[fl] = np.sqrt(hi[fl])
        over = np.maximum(y - hi, 0) - np.where(np.isfinite(lo), np.maximum(lo - y, 0), 0)
        if np.max(np.abs(over)) <= tol:
            break
        grad = (G * scale[None]).T @ over                      # gradient in scaled coordinates
        f0 = 0.5 * np.sum(over ** 2)
        step = lr; moved = False
        for _ in range(10):                                    # Armijo backtracking on the violation
            u_new = np.clip(u - step * grad * scale, lo_u, hi_u)
            Vn = g.pf(Pd, Qd, u_new, V0=V)
            if Vn is not None:
                f1 = 0.5 * np.sum(viol_vec(g, Pd, Qd, u_new, Vn) ** 2)
                if f1 < f0 - 1e-4 * step * np.sum(grad ** 2):
                    moved = True; break
            step *= 0.5
        if not moved: break
        u, V = u_new, Vn
    return u, V, s + 1
