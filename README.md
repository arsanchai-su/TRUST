# TRUST: Trust-Region Power-Flow Restoration for Learned AC-OPF

Code, data and results for the manuscript *"Trust-Region Power-Flow Restoration for Feasible and Topology-Robust Learned AC Optimal Power Flow"* (submitted to IEEE Access).

## Contents
| Folder | Content |
|---|---|
| `src/opflib.py` | PGLib case loading, reference AC-OPF (PYPOWER/PIPS), Newton power flow, sensitivities, constraint evaluation, warm start, DC-OPF |
| `src/proxy.py` | MLP predictor, TRUST restoration (trust-region QP with OSQP), DC3-style gradient restoration |
| `src/gen_opf.py` | Load sampling and reference solutions on base and N-1 topologies |
| `src/exp11.py` | Training of MLP, DeepOPF-V and Lagrangian-dual networks; evaluation of all methods |
| `src/analyze11.py`, `src/time11.py` | Summaries, paired bootstrap with Holm correction, run-time breakdown |
| `src/start_ablation.py` | TRUST started from the MLP, the DC-OPF dispatch and the mean training set-points (last rows of Table XI) |
| `src/tune_grad.py`, `src/tune_trust.py` | Validation-only tuning of the gradient step and of TRUST settings |
| `src/p11_figs.py`, `src/p11_arch.py` | Figures (700 dpi at printed width); `Fig1`–`Fig10` are named as in the manuscript, `Extra_*` are additional plots of tabulated results |
| `data/*.npy` | Solved AC-OPF samples for pglib_opf_case30_ieee, case118_ieee, case300_ieee (300-bus in two parts, joined on loading) |
| `results/` | All evaluation records and result tables used in the manuscript |
| `notebooks/TRUST_Colab_Run_All.ipynb` | One-click reproduction on Google Colab |

## Reproduce
```bash
git clone --depth 1 https://github.com/power-grid-lib/pglib-opf.git ext/pglib-opf
pip install pypower==5.1.21 osqp matpowercaseframes torch statsmodels networkx pandas matplotlib
cd src
for s in 0 1 2; do python exp11.py case30_ieee $s 300 300 4 2; done
for s in 0 1 2; do python exp11.py case118_ieee $s 200 200 4 4; done
for s in 0 1; do python exp11.py case300_ieee $s 60 60 4 4; done
python analyze11.py && python p11_figs.py ../figures_v2
```

In the evaluation records, `iters` counts the final convergence check as well; the number of accepted QP steps is the length of `trace` minus one (Fig. 9).

## License
MIT. PGLib-OPF cases: https://github.com/power-grid-lib/pglib-opf (Creative Commons Attribution 4.0).
