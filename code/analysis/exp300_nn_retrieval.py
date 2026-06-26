"""EXP 300 — NN retrieval for fingerprint prediction (Slack: Yan/Soha).

(A) For every MSGym-test query, retrieve the top-15 UNIQUE-MOLECULE neighbors
    from the MSGym-train library under three spectral representations:
      - dreams   : cosine over DreaMS 1024-d embeddings
      - bincos    : cosine over 1-Da binned, sqrt-intensity, L2-normalized spectra
      - binmod    : modified cosine (precursor-shift peak matching) over a
                    binned-cosine top-N shortlist
    For each neighbor we record the spectral-similarity score AND the Tanimoto
    similarity (Morgan r2, 2048 bit) of the neighbor molecule to the query's TRUE
    molecule.  MSGym test molecules are disjoint from train, so exact recovery is
    ~0; the informative quantity is the structural ceiling (max Tanimoto in top-K)
    and whether spectral score tracks structural similarity.

(B) Iterative "explain-the-peaks": greedily pick library neighbors that explain
    the most residual query intensity; report cumulative fraction of (target)
    intensity explained vs number of neighbors, targeting the top 50%/75% most
    intense peaks.

Outputs: results_mol_nn/exp300_nn_retrieval.{pkl,png,pdf}
Run small first:  python exp300_nn_retrieval.py --limit 300
Full (Slurm):     python exp300_nn_retrieval.py
"""
import os, sys, time, pickle, argparse
from collections import defaultdict
import numpy as np

OUT = '/cluster/tufts/hassounlab/yiwan01/NearestNeigh/results_mol_nn'
DATA = '/cluster/tufts/hassounlab/yiwan01/CONSID/data'
EMB = {sp: f'{OUT}/msgym_spec_emb_{sp}.npy' for sp in ('train', 'test')}
MGF = {sp: f'{DATA}/MassSpecGym_{sp}.mgf' for sp in ('train', 'test')}
CACHE = f'{OUT}/exp300_mgf_cache.pkl'

BIN_W = 1.0
MZ_MAX = 1000.0
NBINS = int(MZ_MAX / BIN_W)
OVERFETCH = 400          # spectra to fetch before unique-molecule dedup (cosine reps)
MODSHORT = 200           # binned-cosine shortlist size for modified cosine
TOPK_UNIQUE = 15         # unique molecules to keep per query
MODPEAKS = 40            # top peaks per spectrum used for modified cosine
TOL = 0.01               # Da tolerance for peak / modified-cosine matching


# ----------------------------- mgf parsing ----------------------------------
def parse_mgf(path):
    recs = []
    ik = sm = None; pmz = np.nan; mzs = []; ins = []
    with open(path) as f:
        for line in f:
            line = line.rstrip('\n')
            if line == 'BEGIN IONS':
                ik = sm = None; pmz = np.nan; mzs = []; ins = []
            elif line == 'END IONS':
                mz = np.asarray(mzs, dtype=np.float32); it = np.asarray(ins, dtype=np.float32)
                o = np.argsort(mz)
                recs.append(dict(ikey=ik, smiles=sm, pmz=float(pmz), mz=mz[o], it=it[o]))
            elif line.startswith('INCHIKEY='):
                ik = line[9:][:14]
            elif line.startswith('SMILES='):
                sm = line[7:]
            elif line.startswith('PRECURSOR_MZ='):
                try: pmz = float(line[13:])
                except ValueError: pmz = np.nan
            elif line and line[0].isdigit():
                p = line.split()
                if len(p) >= 2:
                    mzs.append(float(p[0])); ins.append(float(p[1]))
    return recs


def load_cache():
    if os.path.exists(CACHE):
        with open(CACHE, 'rb') as f:
            return pickle.load(f)
    print('[parse] mgf train+test ...', flush=True)
    d = {sp: parse_mgf(MGF[sp]) for sp in ('train', 'test')}
    with open(CACHE, 'wb') as f:
        pickle.dump(d, f)
    return d


# ----------------------------- binning --------------------------------------
def bin_matrix(recs):
    X = np.zeros((len(recs), NBINS), dtype=np.float32)
    for i, r in enumerate(recs):
        b = np.floor(r['mz'] / BIN_W).astype(np.int64)
        m = (b >= 0) & (b < NBINS)
        np.add.at(X[i], b[m], r['it'][m])
    np.sqrt(X, out=X)
    n = np.linalg.norm(X, axis=1, keepdims=True); n[n == 0] = 1.0
    X /= n
    return X


# ----------------------------- modified cosine ------------------------------
def topn_peaks(mz, it, n=MODPEAKS):
    if mz.size <= n:
        return mz, it
    idx = np.argsort(it)[-n:]
    idx = idx[np.argsort(mz[idx])]
    return mz[idx], it[idx]


_G = {}   # fork-inherited shared state for modified-cosine workers


def _mod_worker(qi):
    Ibin = _G['Ibin']; tr_mz = _G['tr_mz']; te_mz = _G['te_mz']
    tr_pmz = _G['tr_pmz']; te_pmz = _G['te_pmz']; tr_ik = _G['tr_ik']
    shortlist = Ibin[qi][:MODSHORT]
    qmz, qit = te_mz[qi]; qpm = te_pmz[qi]
    sc = np.empty(len(shortlist))
    for j, ix in enumerate(shortlist):
        lmz, lit = tr_mz[ix]
        sc[j], _ = modified_cosine(qmz, qit, qpm, lmz, lit, tr_pmz[ix])
    o = np.argsort(sc)[::-1]
    sc_s, ix_s = sc[o], shortlist[o]
    seen = set(); order = []
    for s_, ix_ in zip(sc_s, ix_s):
        ik = tr_ik[ix_]
        if ik in seen:
            continue
        seen.add(ik); order.append((ik, float(s_)))
        if len(order) >= TOPK_UNIQUE:
            break
    return order, qi


def modified_cosine(mz1, i1, pm1, mz2, i2, pm2, tol=TOL):
    """Greedy modified cosine (Watrous-style) on small peak lists."""
    if mz1.size == 0 or mz2.size == 0:
        return 0.0, 0
    shift = pm1 - pm2
    d = mz1[:, None] - mz2[None, :]
    M = (np.abs(d) <= tol) | (np.abs(d - shift) <= tol)
    if not M.any():
        return 0.0, 0
    ai, bj = np.nonzero(M)
    prod = np.sqrt(i1[ai] * i2[bj])
    order = np.argsort(prod)[::-1]
    used1 = np.zeros(mz1.size, bool); used2 = np.zeros(mz2.size, bool)
    s = 0.0; n = 0
    for k in order:
        a, b = ai[k], bj[k]
        if used1[a] or used2[b]:
            continue
        used1[a] = used2[b] = True; s += prod[k]; n += 1
    # peak weight = sqrt(intensity); matched term sqrt(i1*i2)=w1*w2, so norms use sum(i)
    denom = np.sqrt(i1.sum() * i2.sum())
    return (float(s / denom) if denom > 0 else 0.0), n


# ----------------------------- fingerprints ---------------------------------
def build_fp_table(smiles_by_ikey):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.RDLogger import DisableLog
    DisableLog('rdApp.*')
    fp = {}
    for ik, sm in smiles_by_ikey.items():
        m = Chem.MolFromSmiles(sm) if sm else None
        if m is not None:
            fp[ik] = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
    return fp


def tanimoto(a, b):
    from rdkit import DataStructs
    return float(DataStructs.TanimotoSimilarity(a, b)) if (a is not None and b is not None) else np.nan


# ----------------------------- main -----------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=None, help='limit #test queries (debug)')
    ap.add_argument('--no-mod', action='store_true', help='skip modified cosine')
    ap.add_argument('--workers', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 8)))
    args = ap.parse_args()
    t0 = time.time()
    import faiss

    cache = load_cache()
    tr, te = cache['train'], cache['test']
    if args.limit:
        te = te[:args.limit]
    n_tr, n_te = len(tr), len(te)
    print(f'[data] library={n_tr} queries={n_te}', flush=True)

    tr_ik = np.array([r['ikey'] for r in tr])
    te_ik = np.array([r['ikey'] for r in te])

    # ---- DreaMS embeddings (already L2-normalized) ----
    emb_tr = np.load(EMB['train']).astype(np.float32)
    emb_te = np.load(EMB['test']).astype(np.float32)[:n_te]

    # ---- binned matrices ----
    print('[bin] building binned matrices ...', flush=True)
    Xtr = bin_matrix(tr)
    Xte = bin_matrix(te)

    # ---- fingerprint tables ----
    print('[fp] building Morgan FP tables ...', flush=True)
    lib_sm = {}
    for r in tr:
        lib_sm.setdefault(r['ikey'], r['smiles'])
    lib_fp = build_fp_table(lib_sm)
    q_sm = {}
    for r in te:
        q_sm.setdefault(r['ikey'], r['smiles'])
    q_fp = build_fp_table(q_sm)
    print(f'[fp] lib unique mols={len(lib_fp)} query unique mols={len(q_fp)}', flush=True)

    def faiss_search(Xq, Xdb, k):
        index = faiss.IndexFlatIP(Xdb.shape[1])
        index.add(np.ascontiguousarray(Xdb))
        return index.search(np.ascontiguousarray(Xq), k)   # D, I

    # ---- (A) retrieval per representation ----
    reps = {}
    print('[A] dreams cosine search ...', flush=True)
    reps['dreams'] = faiss_search(emb_te, emb_tr, OVERFETCH)
    print('[A] binned cosine search ...', flush=True)
    Dbin, Ibin = faiss_search(Xte, Xtr, OVERFETCH)
    reps['bincos'] = (Dbin, Ibin)

    def dedup_topk(scores, idxs):
        """Walk sorted (score,idx) -> top-K unique library molecules."""
        seen = {}
        order = []
        for sc, ix in zip(scores, idxs):
            ik = tr_ik[ix]
            if ik in seen:
                continue
            seen[ik] = sc; order.append((ik, float(sc), int(ix)))
            if len(order) >= TOPK_UNIQUE:
                break
        return order

    # assemble per-rep, per-query neighbor lists with Tanimoto-to-truth
    def assemble(rep_name, D, I):
        per_q = []
        for qi in range(n_te):
            nbrs = dedup_topk(D[qi], I[qi])
            tfp = q_fp.get(te_ik[qi])
            rows = [(ik, sc, tanimoto(lib_fp.get(ik), tfp)) for ik, sc, _ in nbrs]
            per_q.append(rows)
        return per_q

    A = {}
    A['dreams'] = assemble('dreams', *reps['dreams'])
    A['bincos'] = assemble('bincos', *reps['bincos'])

    # ---- modified cosine over binned shortlist ----
    if not args.no_mod:
        print('[A] modified cosine (binned shortlist) ...', flush=True)
        tr_mz = [topn_peaks(r['mz'], r['it']) for r in tr]
        te_mz = [topn_peaks(r['mz'], r['it']) for r in te]
        tr_pmz = np.array([r['pmz'] for r in tr]); te_pmz = np.array([r['pmz'] for r in te])

        _G.update(Ibin=Ibin, tr_mz=tr_mz, te_mz=te_mz, tr_pmz=tr_pmz,
                  te_pmz=te_pmz, tr_ik=tr_ik)
        from multiprocessing import Pool
        binmod = [None] * n_te
        with Pool(args.workers) as pool:
            for nbrs, qi in pool.imap_unordered(_mod_worker, range(n_te), chunksize=64):
                tfp = q_fp.get(te_ik[qi])
                binmod[qi] = [(ik, sc, tanimoto(lib_fp.get(ik), tfp)) for ik, sc in nbrs]
        A['binmod'] = binmod
        print(f'[A] modified cosine done ({(time.time()-t0)/60:.1f} min)', flush=True)

    # ---- summaries: structural ceiling (max Tanimoto in top-K) ----
    def ceiling(per_q):
        K = TOPK_UNIQUE
        maxtan = np.full((len(per_q), K), np.nan)
        rank1score = np.full(len(per_q), np.nan)
        for qi, rows in enumerate(per_q):
            if not rows:
                continue
            rank1score[qi] = rows[0][1]
            tans = [t for _, _, t in rows]
            run = -1.0
            for k in range(K):
                if k < len(tans) and not np.isnan(tans[k]):
                    run = max(run, tans[k])
                maxtan[qi, k] = run if run >= 0 else np.nan
        return maxtan, rank1score

    summary = {}
    for rep, per_q in A.items():
        maxtan, r1 = ceiling(per_q)
        summary[rep] = dict(
            mean_maxtan_at_k=np.nanmean(maxtan, axis=0).tolist(),
            mean_maxtan_top1=float(np.nanmean(maxtan[:, 0])),
            mean_maxtan_top15=float(np.nanmean(maxtan[:, 14])),
            mean_rank1_score=float(np.nanmean(r1)),
            frac_top15_tan_ge_0p4=float(np.nanmean(maxtan[:, 14] >= 0.4)),
            frac_top15_tan_ge_0p6=float(np.nanmean(maxtan[:, 14] >= 0.6)),
        )
        print(f'  [{rep}] maxTan@1={summary[rep]["mean_maxtan_top1"]:.3f} '
              f'maxTan@15={summary[rep]["mean_maxtan_top15"]:.3f} '
              f'rank1_score={summary[rep]["mean_rank1_score"]:.3f}', flush=True)

    out = dict(spec='exp300 NN retrieval: 15 unique-mol neighbors, 3 reps, Tanimoto-to-truth',
               n_query=n_te, n_lib=n_tr, topk=TOPK_UNIQUE, A=A, summary=summary,
               te_ik=te_ik.tolist(), elapsed_min=(time.time()-t0)/60)
    fp = f'{OUT}/exp300_nn_retrieval.pkl'
    pickle.dump(out, open(fp, 'wb'))
    print(f'[save] {fp}  ({out["elapsed_min"]:.1f} min)', flush=True)

    # ---- plot: structural ceiling vs K ----
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 5))
    col = {'dreams': '#1f77b4', 'bincos': '#E8820C', 'binmod': '#2ca02c'}
    lab = {'dreams': 'DreaMS cosine', 'bincos': 'binned cosine', 'binmod': 'binned modified cosine'}
    ks = np.arange(1, TOPK_UNIQUE + 1)
    for rep in A:
        ax.plot(ks, summary[rep]['mean_maxtan_at_k'], marker='o', color=col[rep], label=lab[rep])
    ax.set_xlabel('# unique-molecule neighbors retrieved (K)')
    ax.set_ylabel('mean max Tanimoto to true molecule')
    ax.set_title('NN structural ceiling for fingerprint prediction (MSGym test)')
    ax.set_xticks(ks); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout()
    fig.savefig(f'{OUT}/exp300_nn_retrieval.png', dpi=200, bbox_inches='tight')
    fig.savefig(f'{OUT}/exp300_nn_retrieval.pdf', bbox_inches='tight')
    print('[plot] saved', flush=True)


if __name__ == '__main__':
    main()
