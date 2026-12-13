"""Sample loads and solve reference AC-OPF (PYPOWER/PIPS) on PGLib cases; base and N-1 topologies."""
import sys, time, numpy as np, networkx as nx
from opflib import *

def islands(ppc_int_branch, nb, off):
    G = nx.MultiGraph(); G.add_nodes_from(range(nb))
    for k, b in enumerate(ppc_int_branch):
        if k != off and b[BR_STATUS] > 0: G.add_edge(int(b[F_BUS]), int(b[T_BUS]))
    return not nx.is_connected(G)

AMAX = 1.15
def sample_load(g, rng):
    a = rng.uniform(0.85, AMAX)
    k = a * rng.uniform(0.9, 1.1, g.nb)
    return g.Pd0 * k, g.Qd0 * k, a

def main(name, nbase, ntopo, nper, seed, out):
    rng = np.random.default_rng(seed)
    ppc = load_case(name)
    g0 = Grid(ppc)
    R = list(np.load(out, allow_pickle=True)) if APPEND else []
    t0 = time.time()
    def solve(g, topo, line):
        Pd, Qd, a = sample_load(g, rng)
        r = g.opf(Pd, Qd)
        R.append(dict(topo=topo, line=line, alpha=a, Pd=Pd, Qd=Qd, ok=r['ok'], f=r['f'], t=r['t'],
                      Pg=r['Pg'], Qg=r['Qg'], Vm=r['Vm'], Va=r['Va']))
    for i in range(nbase):
        solve(g0, 0, -1)
        if (i + 1) % 500 == 0:
            print(name, 'base', i + 1, round(time.time() - t0), flush=True)
            np.save(out, np.array(R, dtype=object), allow_pickle=True)
    # N-1 topologies: non-transformer?  any branch whose outage keeps the grid connected and nominal OPF feasible
    br = g0.ppc['branch']; nbr = br.shape[0]
    order = rng.permutation(nbr); chosen = []
    for k in order:
        if len(chosen) == ntopo: break
        if islands(br, g0.nb, k): continue
        st = np.ones(nbr); st[k] = 0
        # status vector is in external branch order == internal order for these cases (no out-of-service branches)
        gk = Grid(ppc, st)
        if not gk.opf(gk.Pd0, gk.Qd0)['ok']: continue
        chosen.append((k, gk))
    for j, (k, gk) in enumerate(chosen):
        for i in range(nper):
            solve(gk, j + 1, int(k))
        print(name, 'topo', j + 1, int(k), round(time.time() - t0), flush=True)
    np.save(out, np.array(R, dtype=object), allow_pickle=True)
    ok = np.array([r['ok'] for r in R])
    print(name, 'done', len(R), 'ok', ok.sum(), round(time.time() - t0), flush=True)

APPEND = False
if __name__ == '__main__':
    if len(sys.argv) > 6:
        AMAX = float(sys.argv[6]); APPEND = bool(int(sys.argv[7]))
    name, nbase, ntopo, nper, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    main(name, nbase, ntopo, nper, seed, f'../data/{name}.npy')
