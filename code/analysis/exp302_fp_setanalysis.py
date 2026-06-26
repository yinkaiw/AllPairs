"""EXP 302 — Fingerprint set-relationship analysis on the explain-the-peaks sets.

For Soha: in scenario B (exp301 iterative explain-the-peaks), take the cumulative
set of selected neighbors at K = {1,2,3,5,10,15}, OR their Morgan fingerprints into
a predicted bit set, and compare to the TRUE molecule's fingerprint. Each query is
categorized by the set relationship between predicted and true bits:

  equal     : predicted == true
  superset  : true  subset of predicted   (all true bits covered, plus extra bits)
  subset    : predicted subset of true     (only true bits, but some true bits missing)
  partial   : overlap, but neither contains the other (some true missing AND extras)
  disjoint  : no shared bits

We also report bit-level recall = |pred & true| / |true|  (true-bit coverage),
precision = |pred & true| / |pred|, and Jaccard/Tanimoto = |&| / ||.

Outputs: results_mol_nn/exp302_fp_setanalysis.{pkl,png,pdf}
"""
import os, sys, pickle, time
import numpy as np

OUT = '/cluster/tufts/hassounlab/yiwan01/NearestNeigh/results_mol_nn'
sys.path.insert(0, '/cluster/tufts/hassounlab/yiwan01/NearestNeigh/mol_nn')
from exp300_nn_retrieval import load_cache

NBITS = 2048
KSET = [1, 2, 3, 5, 10, 15]


def fp_bool(smiles, cache={}):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit import DataStructs
    if smiles in cache:
        return cache[smiles]
    m = Chem.MolFromSmiles(smiles) if smiles else None
    if m is None:
        cache[smiles] = None; return None
    bv = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=NBITS)
    arr = np.zeros(NBITS, dtype=bool)
    DataStructs.ConvertToNumpyArray(bv, arr)
    cache[smiles] = arr
    return arr


def main():
    t0 = time.time()
    from rdkit.RDLogger import DisableLog
    DisableLog('rdApp.*')

    b = pickle.load(open(f'{OUT}/exp301_explain_peaks.pkl', 'rb'))
    selected = b['selected']
    n_te = b['n_query']
    cache = load_cache()
    tr, te = cache['train'], cache['test']

    print('[fp] building library + query fingerprints ...', flush=True)
    # library molecule fp per spectrum index (via molecule, cached by smiles)
    lib_smiles = [r['smiles'] for r in tr]
    lib_fp_cache = {}
    def lib_fp(idx):
        sm = lib_smiles[idx]
        if sm not in lib_fp_cache:
            lib_fp_cache[sm] = fp_bool(sm)
        return lib_fp_cache[sm]
    q_fp = [fp_bool(r['smiles']) for r in te]

    Kmax = max(KSET)
    cats = ['equal', 'superset', 'subset', 'partial', 'disjoint']
    # per K: category counts + bit metric sums
    res = {K: {c: 0 for c in cats} for K in KSET}
    metr = {K: dict(recall=[], precision=[], tanimoto=[], n_valid=0) for K in KSET}

    print('[set] categorizing per K ...', flush=True)
    for qi in range(n_te):
        tfp = q_fp[qi]
        sel = selected[qi] or []
        if tfp is None or tfp.sum() == 0 or len(sel) == 0:
            continue
        tset = tfp
        pred = np.zeros(NBITS, dtype=bool)
        ptr = 0
        for K in range(1, Kmax + 1):
            if ptr < len(sel) and K <= len(sel):
                f = lib_fp(sel[K - 1])
                if f is not None:
                    pred = pred | f
                ptr = K
            if K not in KSET:
                continue
            inter = int((pred & tset).sum())
            np_ = int(pred.sum()); nt = int(tset.sum())
            if np_ == 0:
                res[K]['disjoint'] += 1; continue
            if inter == 0:
                res[K]['disjoint'] += 1
            elif pred.sum() == nt and inter == nt and np.array_equal(pred, tset):
                res[K]['equal'] += 1
            elif inter == nt:           # all true bits covered, pred has extras
                res[K]['superset'] += 1
            elif inter == np_:          # pred fully inside true, missing some true
                res[K]['subset'] += 1
            else:
                res[K]['partial'] += 1
            metr[K]['recall'].append(inter / nt)
            metr[K]['precision'].append(inter / np_)
            metr[K]['tanimoto'].append(inter / (np_ + nt - inter))
            metr[K]['n_valid'] += 1

    # summarize
    summary = {}
    print('\nK   n     equal super  subset partial disj  | recall  prec  tanim')
    for K in KSET:
        n = metr[K]['n_valid']
        frac = {c: res[K][c] / n for c in cats} if n else {c: 0 for c in cats}
        rec = float(np.mean(metr[K]['recall'])); pre = float(np.mean(metr[K]['precision']))
        tan = float(np.mean(metr[K]['tanimoto']))
        summary[K] = dict(n=n, frac=frac, counts=res[K], recall=rec, precision=pre, tanimoto=tan)
        print('%-3d %-5d %5.1f %5.1f %6.1f %6.1f %5.1f | %5.3f %5.3f %5.3f' % (
            K, n, 100*frac['equal'], 100*frac['superset'], 100*frac['subset'],
            100*frac['partial'], 100*frac['disjoint'], rec, pre, tan))

    out = dict(spec='exp302 FP set-relationship analysis on explain-the-peaks neighbor sets',
               nbits=NBITS, kset=KSET, summary=summary, elapsed_min=(time.time()-t0)/60)
    pickle.dump(out, open(f'{OUT}/exp302_fp_setanalysis.pkl', 'wb'))
    print(f'\n[save] exp302_fp_setanalysis.pkl ({out["elapsed_min"]:.1f} min)', flush=True)

    # ---- plots: stacked category bars + recall/precision curves ----
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    x = np.arange(len(KSET))
    colcat = {'equal': '#2ca02c', 'superset': '#1f77b4', 'subset': '#ff7f0e',
              'partial': '#9467bd', 'disjoint': '#d62728'}
    bottom = np.zeros(len(KSET))
    for c in cats:
        vals = np.array([100*summary[K]['frac'][c] for K in KSET])
        ax[0].bar(x, vals, bottom=bottom, color=colcat[c], label=c)
        bottom += vals
    ax[0].set_xticks(x); ax[0].set_xticklabels(KSET)
    ax[0].set_xlabel('# neighbors (K)'); ax[0].set_ylabel('% of queries')
    ax[0].set_title('FP set relationship: predicted (neighbor union) vs true')
    ax[0].legend(fontsize=8, ncol=5, loc='lower center', bbox_to_anchor=(0.5, -0.32))

    ax[1].plot(KSET, [summary[K]['recall'] for K in KSET], 'o-', color='#1f77b4', label='recall (true-bit coverage)')
    ax[1].plot(KSET, [summary[K]['precision'] for K in KSET], 's-', color='#ff7f0e', label='precision')
    ax[1].plot(KSET, [summary[K]['tanimoto'] for K in KSET], '^-', color='#2ca02c', label='Tanimoto (pred vs true)')
    ax[1].set_xlabel('# neighbors (K)'); ax[1].set_ylabel('mean')
    ax[1].set_title('Bit-level fidelity of neighbor-union fingerprint')
    ax[1].set_xticks(KSET); ax[1].grid(alpha=0.3); ax[1].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(f'{OUT}/exp302_fp_setanalysis.png', dpi=200, bbox_inches='tight')
    fig.savefig(f'{OUT}/exp302_fp_setanalysis.pdf', bbox_inches='tight')
    print('[plot] saved', flush=True)


if __name__ == '__main__':
    main()
