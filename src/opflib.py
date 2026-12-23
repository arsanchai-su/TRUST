"""AC-OPF utilities: PGLib case loading, reference AC-OPF (PYPOWER/PIPS), Newton power flow,
power-flow sensitivities and constraint evaluation. Internal (consecutive) bus indexing throughout."""
import copy, time, warnings
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
warnings.filterwarnings('ignore')
from matpowercaseframes import CaseFrames
from pypower.ext2int import ext2int
from pypower.makeYbus import makeYbus
from pypower.dSbus_dV import dSbus_dV
from pypower.dSbr_dV import dSbr_dV
from pypower.runopf import runopf
from pypower.ppoption import ppoption
from pypower.idx_bus import PD, QD, VM, VA, VMAX, VMIN, BUS_TYPE, GS, BS, BUS_I
from pypower.idx_gen import GEN_BUS, PG, QG, PMAX, PMIN, QMAX, QMIN, VG, GEN_STATUS
from pypower.idx_brch import F_BUS, T_BUS, RATE_A, BR_STATUS, ANGMIN, ANGMAX

PGLIB = '../ext/pglib-opf'
OPT = ppoption(VERBOSE=0, OUT_ALL=0)


def load_case(name, root=PGLIB):
    cf = CaseFrames(f'{root}/pglib_opf_{name}.m')
    ppc = dict(version='2', baseMVA=float(cf.baseMVA), bus=cf.bus.values.astype(float),
               gen=cf.gen.values.astype(float), branch=cf.branch.values.astype(float),
               gencost=cf.gencost.values.astype(float))
    return ppc


class Grid:
    """Static network data in internal indexing for a given topology (branch status vector)."""

    def __init__(self, ppc, br_status=None):
        ppc = copy.deepcopy(ppc)
        if br_status is not None:
            ppc['branch'][:, BR_STATUS] = br_status
        ppc = ext2int(ppc)
        self.ppc = ppc
        bus, gen, br = ppc['bus'], ppc['gen'], ppc['branch']
        self.base = ppc['baseMVA']
        self.nb = bus.shape[0]
        on = br[:, BR_STATUS] > 0
        self.br = br[on]
        self.Ybus, self.Yf, self.Yt = makeYbus(self.base, bus, self.br)
        self.Ybus = sp.csr_matrix(self.Ybus); self.Yf = sp.csr_matrix(self.Yf); self.Yt = sp.csr_matrix(self.Yt)
        self.f = self.br[:, F_BUS].astype(int); self.t = self.br[:, T_BUS].astype(int)
        self.rate = self.br[:, RATE_A] / self.base
        self.gbus = gen[:, GEN_BUS].astype(int)
        self.ng = len(self.gbus)
        self.ref = int(np.where(bus[:, BUS_TYPE] == 3)[0][0])
        self.gref = int(np.where(self.gbus == self.ref)[0][0])
        self.gnr = np.array([g for g in range(self.ng) if g != self.gref])     # generators with Pg control
        self.pvb = np.array(sorted(set(self.gbus) - {self.ref}))              # PV buses
        self.pqb = np.array(sorted(set(range(self.nb)) - set(self.gbus)))     # PQ buses
        self.Pmax = gen[:, PMAX] / self.base; self.Pmin = gen[:, PMIN] / self.base
        self.Qmax = gen[:, QMAX] / self.base; self.Qmin = gen[:, QMIN] / self.base
        self.Vmax = bus[:, VMAX]; self.Vmin = bus[:, VMIN]
        self.Gsh = bus[:, GS] / self.base; self.Bsh = bus[:, BS] / self.base
        gc = ppc['gencost']
        self.c2 = gc[:, 4] * self.base ** 2; self.c1 = gc[:, 5] * self.base; self.c0 = gc[:, 6]
        self.Cg = sp.csr_matrix((np.ones(self.ng), (self.gbus, np.arange(self.ng))), (self.nb, self.ng))
        self.Pd0 = bus[:, PD] / self.base; self.Qd0 = bus[:, QD] / self.base
        # controls: Pg of non-ref generators, Vm at generator buses (ref first, then PV buses)
        self.vb = np.concatenate([[self.ref], self.pvb])
        self.nu = len(self.gnr) + len(self.vb)
        self.angmin = np.radians(self.br[:, ANGMIN]); self.angmax = np.radians(self.br[:, ANGMAX])

    # ----------------------------------------------------------- reference AC-OPF
    def opf(self, Pd, Qd, x0=None):
        ppc = copy.deepcopy(self.ppc)
        ppc['bus'][:, PD] = Pd * self.base; ppc['bus'][:, QD] = Qd * self.base
        ppc = dict(version='2', baseMVA=ppc['baseMVA'], bus=ppc['bus'], gen=ppc['gen'],
                   branch=ppc['branch'], gencost=ppc['gencost'])
        if x0 is not None:     # warm start from a candidate (Pg, Vm at gen buses, full V)
            Pg, Vm, Va = x0
            ppc['gen'][:, PG] = Pg * self.base
            ppc['bus'][:, VM] = Vm; ppc['bus'][:, VA] = np.degrees(Va)
            ppc['gen'][:, VG] = Vm[self.gbus]
            opt = ppoption(OPT, INIT='warm') if False else OPT
        t0 = time.perf_counter()
        r = runopf(ppc, OPT)
        dt = time.perf_counter() - t0
        out = dict(ok=bool(r['success']), t=dt, f=float(r['f']),
                   Pg=r['gen'][:, PG] / self.base, Qg=r['gen'][:, QG] / self.base,
                   Vm=r['bus'][:, VM], Va=np.radians(r['bus'][:, VA]),
                   it=int(r['raw']['output']['iterations']) if 'raw' in r else -1)
        return out

    def cost(self, Pg):
        return float(np.sum(self.c2 * Pg ** 2 + self.c1 * Pg + self.c0))

    def u_from(self, Pg, Vm):
        return np.concatenate([Pg[self.gnr], Vm[self.vb]])

    def u_bounds(self):
        lo = np.concatenate([self.Pmin[self.gnr], self.Vmin[self.vb]])
        hi = np.concatenate([self.Pmax[self.gnr], self.Vmax[self.vb]])
        return lo, hi

    # ----------------------------------------------------------- Newton power flow
    def pf(self, Pd, Qd, u, V0=None, tol=1e-8, maxit=20):
        """Solve AC power flow for controls u. Returns complex V or None."""
        Pg = np.zeros(self.ng); Pg[self.gnr] = u[:len(self.gnr)]
        Vset = u[len(self.gnr):]
        V = np.ones(self.nb, complex) if V0 is None else V0.copy()
        Vm = np.abs(V); Va = np.angle(V)
        Vm[self.vb] = Vset
        V = Vm * np.exp(1j * Va)
        Sinj = (self.Cg @ Pg) - Pd - 1j * Qd          # scheduled injection (ref P and gen Q free)
        pvpq = np.concatenate([self.pvb, self.pqb]).astype(int); pq = self.pqb.astype(int)
        npv = len(pvpq)
        for it in range(maxit + 1):
            mis = V * np.conj(self.Ybus @ V) - Sinj
            F = np.concatenate([mis[pvpq].real, mis[pq].imag])
            if np.max(np.abs(F)) < tol:
                return V
            if it == maxit:
                break
            dS_dVm, dS_dVa = dSbus_dV(self.Ybus, V)
            J = sp.vstack([sp.hstack([dS_dVa[pvpq][:, pvpq].real, dS_dVm[pvpq][:, pq].real]),
                           sp.hstack([dS_dVa[pq][:, pvpq].imag, dS_dVm[pq][:, pq].imag])]).tocsc()
            try:
                dx = spl.spsolve(J, -F)
            except Exception:
                return None
            if not np.all(np.isfinite(dx)):
                return None
            Va[pvpq] += dx[:npv]; Vm[pq] += dx[npv:]
            V = Vm * np.exp(1j * Va)
        return None

    # ----------------------------------------------------------- outputs & constraints
    def outputs(self, Pd, Qd, u, V):
        Pg = np.zeros(self.ng); Pg[self.gnr] = u[:len(self.gnr)]
        S = V * np.conj(self.Ybus @ V)
        Sbus_g = S + Pd + 1j * Qd                        # generation per bus
        Pg[self.gref] = Sbus_g[self.ref].real - (float((self.Cg @ Pg)[self.ref]) - Pg[self.gref])
        # reactive generation per gen bus, shared among gens in proportion to Q range
        Qbus = Sbus_g.imag
        Qg = np.zeros(self.ng)
        for b in self.vb:
            gs = np.where(self.gbus == b)[0]
            rng_ = self.Qmax[gs] - self.Qmin[gs]
            w = rng_ / rng_.sum() if rng_.sum() > 0 else np.ones(len(gs)) / len(gs)
            Qg[gs] = Qbus[b] * w
        Sf = V[self.f] * np.conj(self.Yf @ V); St = V[self.t] * np.conj(self.Yt @ V)
        return Pg, Qg, Sf, St

    def violations(self, Pd, Qd, u, V):
        """Per-constraint-group max violation (p.u.) and equality residual."""
        Pg, Qg, Sf, St = self.outputs(Pd, Qd, u, V)
        Vm = np.abs(V)
        r = {}
        r['vm'] = max(0, np.max(Vm - self.Vmax), np.max(self.Vmin - Vm))
        r['pg'] = max(0, np.max(Pg - self.Pmax), np.max(self.Pmin - Pg))
        r['qg'] = max(0, np.max(Qg - self.Qmax), np.max(self.Qmin - Qg))
        lim = self.rate > 0
        r['sf'] = max(0, np.max(np.abs(Sf[lim]) - self.rate[lim]), np.max(np.abs(St[lim]) - self.rate[lim]))
        dth = np.angle(V[self.f]) - np.angle(V[self.t])
        r['ang'] = max(0, np.max(dth - self.angmax), np.max(self.angmin - dth))
        S = V * np.conj(self.Ybus @ V)
        mis = S - (self.Cg @ Pg - Pd) - 1j * (self.Cg @ Qg - Qd)
        r['eq'] = float(np.max(np.abs(mis)))
        return r, Pg, Qg

    def cons(self, Pd, Qd, u, V):
        """Constraint values in the same row order as sens(), with branch flows as |S|."""
        Pg, Qg, Sf, St = self.outputs(Pd, Qd, u, V)
        y = [[Pg[self.gref]]]; lo = [[self.Pmin[self.gref]]]; hi = [[self.Pmax[self.gref]]]
        for b in self.vb:
            gs = np.where(self.gbus == b)[0]
            y.append([Qg[gs].sum()]); lo.append([self.Qmin[gs].sum()]); hi.append([self.Qmax[gs].sum()])
        pq = self.pqb.astype(int)
        y.append(np.abs(V[pq])); lo.append(self.Vmin[pq]); hi.append(self.Vmax[pq])
        lim = np.where(self.rate > 0)[0]
        for SS in (Sf, St):
            y.append(np.abs(SS[lim])); lo.append(np.full(len(lim), -np.inf)); hi.append(self.rate[lim])
        y.append(np.angle(V[self.f]) - np.angle(V[self.t])); lo.append(self.angmin); hi.append(self.angmax)
        return np.concatenate(y), np.concatenate(lo), np.concatenate(hi)

    # ----------------------------------------------------------- sensitivities
    def sens(self, Pd, Qd, u, V):
        """Linearised constraint functions y(u) ~ y0 + G du around the power-flow solution V.
        y = [Pg_ref, Qg (per gen bus aggregated), Vm(PQ), |Sf|^2, |St|^2, angle diff]."""
        ngn = len(self.gnr); nvb = len(self.vb)
        pvpq = np.concatenate([self.pvb, self.pqb]).astype(int); pq = self.pqb.astype(int)
        dS_dVm, dS_dVa = dSbus_dV(self.Ybus, V)
        dS_dVa = sp.csr_matrix(dS_dVa); dS_dVm = sp.csr_matrix(dS_dVm)
        J = sp.vstack([sp.hstack([dS_dVa[pvpq][:, pvpq].real, dS_dVm[pvpq][:, pq].real]),
                       sp.hstack([dS_dVa[pq][:, pvpq].imag, dS_dVm[pq][:, pq].imag])]).tocsc()
        # dF/du: P mismatch has -Cg for Pg controls; both P and Q depend on Vm at gen buses
        Cgn = self.Cg[:, self.gnr]
        dFdu = sp.vstack([sp.hstack([-Cgn[pvpq], dS_dVm[pvpq][:, self.vb].real]),
                          sp.hstack([sp.csr_matrix((len(pq), ngn)), dS_dVm[pq][:, self.vb].imag])]).tocsc()
        lu = spl.splu(J)
        dxdu = -lu.solve(dFdu.toarray())                       # (nx, nu)
        # full dVa/du, dVm/du
        nb = self.nb; nu = self.nu
        dVa = np.zeros((nb, nu)); dVm = np.zeros((nb, nu))
        dVa[pvpq] = dxdu[:len(pvpq)]
        dVm[pq] = dxdu[len(pvpq):]
        dVm[self.vb, ngn + np.arange(nvb)] = 1.0
        # bus injections
        dS = dS_dVa.toarray() @ dVa + dS_dVm.toarray() @ dVm   # (nb, nu) complex
        Pg, Qg, Sf, St = self.outputs(Pd, Qd, u, V)
        rows = []; y = []; lo = []; hi = []
        # ref generator P
        dPref = dS[self.ref].real.copy()
        gref_other = [g for g in np.where(self.gbus == self.ref)[0] if g != self.gref]
        for g in gref_other:
            dPref[list(self.gnr).index(g)] -= 1.0
        rows.append(dPref[None]); y.append([Pg[self.gref]]); lo.append([self.Pmin[self.gref]]); hi.append([self.Pmax[self.gref]])
        # Q per gen bus (aggregated limits)
        for b in self.vb:
            gs = np.where(self.gbus == b)[0]
            rows.append(dS[b].imag[None]); y.append([Qg[gs].sum()])
            lo.append([self.Qmin[gs].sum()]); hi.append([self.Qmax[gs].sum()])
        # Vm at PQ buses
        rows.append(dVm[pq]); y.append(np.abs(V[pq])); lo.append(self.Vmin[pq]); hi.append(self.Vmax[pq])
        # branch flows |S|^2
        lim = np.where(self.rate > 0)[0]
        dSf_dVa, dSf_dVm, dSt_dVa, dSt_dVm, Sf_, St_ = dSbr_dV(self.br, self.Yf, self.Yt, V)
        dSf = dSf_dVa.toarray() @ dVa + dSf_dVm.toarray() @ dVm
        dSt = dSt_dVa.toarray() @ dVa + dSt_dVm.toarray() @ dVm
        for SS, dSS in ((Sf, dSf), (St, dSt)):
            g2 = 2 * (SS.real[:, None] * dSS.real + SS.imag[:, None] * dSS.imag)
            rows.append(g2[lim]); y.append(np.abs(SS[lim]) ** 2)
            lo.append(np.full(len(lim), -np.inf)); hi.append(self.rate[lim] ** 2)
        # angle differences
        dang = dVa[self.f] - dVa[self.t]
        rows.append(dang); y.append(np.angle(V[self.f]) - np.angle(V[self.t]))
        lo.append(self.angmin); hi.append(self.angmax)
        G = np.vstack(rows); y = np.concatenate(y); lo = np.concatenate(lo); hi = np.concatenate(hi)
        # cost gradient w.r.t. u (through Pg_ref)
        dc = np.zeros(nu)
        dc[:ngn] = 2 * self.c2[self.gnr] * u[:ngn] + self.c1[self.gnr]
        dc += (2 * self.c2[self.gref] * Pg[self.gref] + self.c1[self.gref]) * dPref
        return y, G, lo, hi, dc


# ----------------------------------------------------------- warm-start support
import pypower.opf_execute as _ox
import pips_warm as _pw
_ox.pipsopf_solver = _pw.pipsopf_solver


def opf_warm(g, Pd, Qd, Pg, Qg, V):
    """Reference AC-OPF started from a candidate point (Pg, Qg, complex V)."""
    ppc = copy.deepcopy(g.ppc)
    ppc['bus'][:, PD] = Pd * g.base; ppc['bus'][:, QD] = Qd * g.base
    ppc['bus'][:, VM] = np.abs(V); ppc['bus'][:, VA] = np.degrees(np.angle(V) - np.angle(V[g.ref]))
    ppc['gen'][:, PG] = Pg * g.base; ppc['gen'][:, QG] = Qg * g.base
    ppc['gen'][:, VG] = np.abs(V)[g.gbus]
    ppc = dict(version='2', baseMVA=ppc['baseMVA'], bus=ppc['bus'], gen=ppc['gen'], branch=ppc['branch'], gencost=ppc['gencost'])
    _pw.WARM['on'] = True
    t0 = time.perf_counter()
    try:
        r = runopf(ppc, OPT)
    finally:
        _pw.WARM['on'] = False
    return dict(ok=bool(r['success']), t=time.perf_counter() - t0, f=float(r['f']),
                Pg=r['gen'][:, PG] / g.base, Vm=r['bus'][:, VM])


def dcopf_pf(g, Pd, Qd):
    """DC-OPF dispatch followed by an AC power flow with generator set-points at case values."""
    from pypower.rundcopf import rundcopf
    ppc = copy.deepcopy(g.ppc)
    ppc['bus'][:, PD] = Pd * g.base; ppc['bus'][:, QD] = Qd * g.base
    ppc = dict(version='2', baseMVA=ppc['baseMVA'], bus=ppc['bus'], gen=ppc['gen'], branch=ppc['branch'], gencost=ppc['gencost'])
    t0 = time.perf_counter()
    r = rundcopf(ppc, OPT)
    Pg = r['gen'][:, PG] / g.base
    Vm = np.ones(g.nb); Vm[g.gbus] = g.ppc['gen'][:, VG]
    u = g.u_from(Pg, Vm)
    V = g.pf(Pd, Qd, u)
    return u, V, time.perf_counter() - t0, bool(r['success'])
