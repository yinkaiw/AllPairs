"""EXP 301 — Iterative "explain-the-peaks" retrieval (Slack: Soha's idea).

For each MSGym-test query, greedily select library neighbors that explain the
most residual query intensity, updating (subtracting) explained peaks each step.
A neighbor "explains" a query peak if it has a peak within TOL of it, either
directly or after the precursor-mass shift (the modified-cosine matching rule).

We report:
  - mean cumulative fraction of TOTAL query intensity explained vs # neighbors,
  - per-query # neighbors needed to explain 50% / 75% of total intensity,
covering the most-intense peaks first (greedy maximizes explained intensity).

Candidate shortlist per query = binned-cosine top-MODSHORT library spectra.

Outputs: results_mol_nn/exp301_explain_peaks.{pkl,png,pdf}
"""
import os, sys, time, pickle, argparse
import numpy as np

OUT = '/cluster/tufts/hassounlab/yiwan01/NearestNeigh/results_mol_nn'
sys.path.insert(0, '/cluster/tufts/hassounlab/yiwan01/NearestNeigh/mol_nn')
from exp300_nn_retrieval import load_cache, bin_matrix, topn_peaks, EMB, TOL

MODSHORT = 200       # binned-cosine shortlist per query
MAXNB = 15           # max neighbors to select
QPEAKS = 50          # top query peaks kept for explanation
LPEAKS = 40          # top library peaks used for matching
THRESH = (0.50, 0.75)

_G = {}


def match_mask(qmz, lmz, shift, tol=TOL):
    """Boolean over query peaks: matched by a lib peak directly or shifted."""
    d = qmz[:, None] - lmz[None, :]
    return ((np.abs(d) <= tol) | (np.abs(d - shift) <= tol)).any(axis=1)


def explain_one(qi):
    Ishort = _G['Ishort']; tr_mz = _G['tr_mz']; te_mz = _G['te_mz']
    tr_pmz = _G['tr_pmz']; te_pmz = _G['te_pmz']
    qmz, qit = te_mz[qi]; qpm = te_pmz[qi]
    total = float(qit.sum())
    if total <= 0 or qmz.size == 0:
        return qi, np.zeros(MAXNB), MAXNB + 1, MAXNB + 1
    shortlist = Ishort[qi]
    # precompute each shortlist spectrum's matched-query-peak mask once
    masks = np.zeros((len(shortlist), qmz.size), dtype=bool)
    for j, ix in enumerate(shortlist):
        lmz, lit = tr_mz[ix]
        masks[j] = match_mask(qmz, lmz, qpm - tr_pmz[ix])
    residual = np.ones(qmz.size, dtype=bool)
    curve = np.zeros(MAXNB)
    selected = []                               # library spectrum indices, greedy order
    explained = 0.0
    for step in range(MAXNB):
        w = qit * residual
        gains = masks @ w                       # intensity each cand would newly explain
        j = int(np.argmax(gains))
        if gains[j] <= 0:
            curve[step:] = explained / total
            break
        selected.append(int(shortlist[j]))
        residual &= ~masks[j]
        explained = total - float((qit * residual).sum())
        curve[step] = explained / total
    # neighbors to reach thresholds (MAXNB+1 = not reached within MAXNB)
    n50 = next((k + 1 for k in range(MAXNB) if curve[k] >= THRESH[0]), MAXNB + 1)
    n75 = next((k + 1 for k in range(MAXNB) if curve[k] >= THRESH[1]), MAXNB + 1)
    return qi, curve, n50, n75, selected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--workers', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 8)))
    args = ap.parse_args()
    t0 = time.time()
    import faiss

    cache = load_cache()
    tr, te = cache['train'], cache['test']
    if args.limit:
        te = te[:args.limit]
    n_te = len(te)
    print(f'[data] library={len(tr)} queries={n_te}', flush=True)

    print('[bin] building binned matrices + shortlist ...', flush=True)
    Xtr = bin_matrix(tr); Xte = bin_matrix(te)
    index = faiss.IndexFlatIP(Xtr.shape[1]); index.add(np.ascontiguousarray(Xtr))
    _, Ishort = index.search(np.ascontiguousarray(Xte), MODSHORT)

    _G.update(Ishort=Ishort,
              tr_mz=[topn_peaks(r['mz'], r['it'], LPEAKS) for r in tr],
              te_mz=[topn_peaks(r['mz'], r['it'], QPEAKS) for r in te],
              tr_pmz=np.array([r['pmz'] for r in tr]),
              te_pmz=np.array([r['pmz'] for r in te]))

    curves = np.zeros((n_te, MAXNB)); n50 = np.zeros(n_te); n75 = np.zeros(n_te)
    selected = [None] * n_te
    from multiprocessing import Pool
    print('[explain] greedy peak explanation ...', flush=True)
    with Pool(args.workers) as pool:
        for qi, curve, a, b, sel in pool.imap_unordered(explain_one, range(n_te), chunksize=64):
            curves[qi] = curve; n50[qi] = a; n75[qi] = b; selected[qi] = sel

    mean_curve = curves.mean(axis=0)
    reached50 = n50 <= MAXNB; reached75 = n75 <= MAXNB
    summary = dict(
        mean_cumulative_explained=mean_curve.tolist(),
        mean_explained_at_1=float(mean_curve[0]),
        mean_explained_at_5=float(mean_curve[4]),
        mean_explained_at_15=float(mean_curve[14]),
        frac_reach_50_within_15=float(reached50.mean()),
        frac_reach_75_within_15=float(reached75.mean()),
        median_nb_to_50=float(np.median(n50[reached50])) if reached50.any() else None,
        median_nb_to_75=float(np.median(n75[reached75])) if reached75.any() else None,
    )
    for k, v in summary.items():
        if not isinstance(v, list):
            print(f'  {k} = {v}', flush=True)

    out = dict(spec='exp301 iterative explain-the-peaks (greedy set-cover, modified matching)',
               n_query=n_te, maxnb=MAXNB, thresholds=THRESH,
               curves=curves, n50=n50, n75=n75, selected=selected, summary=summary,
               elapsed_min=(time.time() - t0) / 60)
    pickle.dump(out, open(f'{OUT}/exp301_explain_peaks.pkl', 'wb'))
    print(f'[save] exp301_explain_peaks.pkl ({out["elapsed_min"]:.1f} min)', flush=True)

    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ks = np.arange(1, MAXNB + 1)
    ax[0].plot(ks, mean_curve * 100, marker='o', color='#2ca02c')
    ax[0].axhline(50, ls='--', color='gray', lw=1); ax[0].axhline(75, ls=':', color='gray', lw=1)
    ax[0].set_xlabel('# library neighbors selected'); ax[0].set_ylabel('mean % of query intensity explained')
    ax[0].set_title('Iterative explain-the-peaks coverage'); ax[0].set_xticks(ks); ax[0].grid(alpha=0.3)
    nb = np.clip(n50[reached50], 1, MAXNB)
    ax[1].hist(nb, bins=np.arange(1, MAXNB + 2) - 0.5, color='#2ca02c', alpha=0.8)
    ax[1].set_xlabel('# neighbors to explain 50% intensity'); ax[1].set_ylabel('# queries')
    ax[1].set_title(f'Reach 50%: {reached50.mean()*100:.0f}% of queries within {MAXNB}'); ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f'{OUT}/exp301_explain_peaks.png', dpi=200, bbox_inches='tight')
    fig.savefig(f'{OUT}/exp301_explain_peaks.pdf', bbox_inches='tight')
    print('[plot] saved', flush=True)


if __name__ == '__main__':
    main()
