"""
Phase 1 — Bin spectra at 0.1 Da on [0, 1000] Da, dedup, compute Morgan FPs.

Inputs:
  results_mol_nn/allpairs_phase0_{library}.pkl  (from phase0_build.py)

Outputs:
  results_mol_nn/allpairs_binned_spec.npz   scipy.sparse.csr_matrix (n, 10000) float32, L2-normalized rows
  results_mol_nn/allpairs_mol_fps.npy       uint8 (n, 512)  Morgan r=2 4096-bit packed
  results_mol_nn/allpairs_metadata.pkl      list[dict] length n
  results_mol_nn/allpairs_unique_fps.npy    uint8 (n_unique_smiles, 512)   (for downstream)
  results_mol_nn/allpairs_smiles_to_fpidx.pkl   {canon_smiles -> idx}

Dedup rules (per user):
  - Group by (canonical_smiles, instrument, ionization, collision_energy_bucket)
  - Within each group keep up to 5 spectra
  - Drop near-duplicates with binned-cosine >= 0.99 within the group
  - Source priority (when picking which to keep):
      MSNLib > NIST23 > CANOPUS > MoNA > MSGym-train > MSGym-val
"""
import argparse
import logging
import os
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy.sparse as sp

NN_ROOT = Path('/cluster/tufts/hassounlab/yiwan01/NearestNeigh')
RESULTS = NN_ROOT / 'results_mol_nn'
LOG_PATH = RESULTS / 'exp280_allpairs_build.log'

BIN_WIDTH = 0.1
MAX_MZ = 1000.0
N_BINS = int(round(MAX_MZ / BIN_WIDTH))  # 10000
ASSERT_NEAR_DUP_COS = 0.99
MAX_PER_GROUP = 5
FP_RADIUS = 2
FP_NBITS = 4096

LIBRARIES_IN_PRIORITY_ORDER = [
    'MSNLib',
    'NIST23',
    'CANOPUS',
    'MoNA',
    'GNPS',
    'MSGym-train',
    'MSGym-val',
]
PRIORITY = {lib: i for i, lib in enumerate(LIBRARIES_IN_PRIORITY_ORDER)}


def setup_logging():
    handlers = [logging.StreamHandler(sys.stdout),
                logging.FileHandler(LOG_PATH, mode='a')]
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(message)s',
        datefmt='%Y-%m-%dT%H:%M:%S',
        handlers=handlers,
        force=True,
    )


def bin_spectrum(peaks, n_bins=N_BINS, bin_width=BIN_WIDTH, max_mz=MAX_MZ):
    """Bin peaks into a 10000-dim vector.
    peaks: (n_peaks, 2) array of (mz, intensity).
    Returns dense float32 vector (10000,) after sqrt-transform + L2 norm,
    AND a sparse representation (indices, values)."""
    mzs = peaks[:, 0]
    its = peaks[:, 1]

    # filter to [0, max_mz)
    mask = (mzs >= 0) & (mzs < max_mz) & (its > 0)
    if not np.any(mask):
        return None, None
    mzs = mzs[mask]
    its = its[mask]

    # sqrt-transform
    its = np.sqrt(its.astype(np.float64))

    # bin
    idx = np.floor(mzs / bin_width).astype(np.int32)
    idx = np.clip(idx, 0, n_bins - 1)

    # accumulate (sum within bin, then sqrt of bin sums is NOT the same as sqrt of peak sums —
    # we sqrt'd peaks first, then sum into bins. This matches MSnLib / cosine-spec convention.)
    binned = np.zeros(n_bins, dtype=np.float64)
    np.add.at(binned, idx, its)

    # L2 normalize
    norm = np.linalg.norm(binned)
    if norm == 0:
        return None, None
    binned /= norm

    nz = np.nonzero(binned)[0].astype(np.int32)
    vals = binned[nz].astype(np.float32)
    return nz, vals


def smiles_to_fp(canon_smiles):
    """Compute Morgan r=2 4096-bit packed FP for a canonical SMILES.
    Returns (uint8 (512,)) or None on failure."""
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
        m = Chem.MolFromSmiles(canon_smiles)
        if m is None:
            return None
        bv = AllChem.GetMorganFingerprintAsBitVect(m, FP_RADIUS, nBits=FP_NBITS)
        arr = np.zeros((FP_NBITS,), dtype=np.uint8)
        from rdkit.DataStructs import ConvertToNumpyArray
        ConvertToNumpyArray(bv, arr)
        return np.packbits(arr)
    except Exception:
        return None


def ce_bucket(ce):
    """Normalize CE to a bucket string. Conservative — use the raw string if non-empty,
    else 'NA'. Different formats (lists vs single floats) remain distinct buckets,
    which we accept as conservative for dedup."""
    if ce is None:
        return 'NA'
    s = str(ce).strip()
    return s if s else 'NA'


def group_key(rec):
    """(canonical_smiles, instrument, ionization_mode, CE_bucket)."""
    return (rec['canonical_smiles'],
            (rec.get('instrument') or 'NA'),
            (rec.get('ionization_mode') or 'NA'),
            ce_bucket(rec.get('collision_energy')))


def dedup_group(group):
    """Given a list of (priority_int, idx_in_global_list, sparse_nz, sparse_vals) tuples,
    sort by priority and drop near-dupes (cos >= 0.99). Keep up to MAX_PER_GROUP."""
    # sort by priority (lower = higher priority), then by original idx for stability
    group.sort(key=lambda t: (t[0], t[1]))

    kept = []  # list of (idx, nz, vals)
    for pri, idx, nz, vals in group:
        is_dup = False
        for kept_idx, kept_nz, kept_vals in kept:
            # cosine = dot of L2-normalized sparse vectors
            cos = sparse_dot(nz, vals, kept_nz, kept_vals)
            if cos >= ASSERT_NEAR_DUP_COS:
                is_dup = True
                break
        if not is_dup:
            kept.append((idx, nz, vals))
            if len(kept) >= MAX_PER_GROUP:
                break
    return [idx for idx, _, _ in kept]


def sparse_dot(a_nz, a_vals, b_nz, b_vals):
    """Dot product of two sparse vectors with int indices and float values, both sorted."""
    i = j = 0
    s = 0.0
    while i < len(a_nz) and j < len(b_nz):
        if a_nz[i] == b_nz[j]:
            s += a_vals[i] * b_vals[j]
            i += 1
            j += 1
        elif a_nz[i] < b_nz[j]:
            i += 1
        else:
            j += 1
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    setup_logging()
    logging.info('==== phase1_dedup_bin start ====')

    out_npz = RESULTS / 'allpairs_binned_spec.npz'
    out_fps = RESULTS / 'allpairs_mol_fps.npy'
    out_meta = RESULTS / 'allpairs_metadata.pkl'
    out_unique_fps = RESULTS / 'allpairs_unique_fps.npy'
    out_smi2fp = RESULTS / 'allpairs_smiles_to_fpidx.pkl'

    if (out_npz.exists() and out_fps.exists() and out_meta.exists()
            and out_unique_fps.exists() and out_smi2fp.exists() and not args.force):
        logging.info('all outputs exist — skipping (use --force to rebuild)')
        return

    # Step 1: load all phase 0 records, bin spectra, accumulate per-record metadata.
    all_records = []  # list of (metadata_dict, sparse_nz, sparse_vals)
    seen_smiles = {}  # canon_smiles -> fp_idx

    libs_loaded = []
    for lib in LIBRARIES_IN_PRIORITY_ORDER:
        pkl_path = RESULTS / f'allpairs_phase0_{lib}.pkl'
        if not pkl_path.exists():
            logging.warning('phase0 pkl missing: %s — skipping', pkl_path)
            continue
        t0 = time.time()
        with open(pkl_path, 'rb') as f:
            recs = pickle.load(f)
        logging.info('[%s] loaded %d records in %.1fs', lib, len(recs), time.time() - t0)
        libs_loaded.append(lib)

        t0 = time.time()
        n_added = 0
        for r in recs:
            nz, vals = bin_spectrum(r['peaks'])
            if nz is None:
                continue
            # store fp_idx — keyed by canonical_smiles
            smi = r['canonical_smiles']
            if smi not in seen_smiles:
                # placeholder; real FPs computed after
                seen_smiles[smi] = len(seen_smiles)
            meta = {
                'spec_id': r['spec_id'],
                'source_library': r['source_library'],
                'smiles': r['smiles'],
                'canonical_smiles': smi,
                'instrument': r['instrument'],
                'ionization_mode': r['ionization_mode'],
                'collision_energy': r['collision_energy'],
                'precursor_mz': r['precursor_mz'],
            }
            all_records.append((meta, nz, vals))
            n_added += 1
        logging.info('[%s] binned %d records (kept %d) in %.1fs (total recs=%d, unique smiles=%d)',
                     lib, len(recs), n_added, time.time() - t0,
                     len(all_records), len(seen_smiles))

    if not all_records:
        logging.error('no records loaded — abort')
        return

    # Step 2: dedup. Group by (smiles, instr, ion, ce_bucket). Within each group,
    # apply source-priority sort + near-dup drop + cap at MAX_PER_GROUP.
    logging.info('grouping for dedup …')
    t0 = time.time()
    groups = defaultdict(list)  # group_key -> list of (priority, idx, nz, vals)
    for i, (meta, nz, vals) in enumerate(all_records):
        gkey = (meta['canonical_smiles'],
                meta['instrument'] or 'NA',
                meta['ionization_mode'] or 'NA',
                ce_bucket(meta['collision_energy']))
        pri = PRIORITY.get(meta['source_library'], 999)
        groups[gkey].append((pri, i, nz, vals))
    logging.info('%d groups built in %.1fs', len(groups), time.time() - t0)

    logging.info('running per-group dedup (near-dup cos >= %.2f, cap %d) …',
                 ASSERT_NEAR_DUP_COS, MAX_PER_GROUP)
    t0 = time.time()
    kept_indices = []
    n_groups_done = 0
    for gkey, group in groups.items():
        if len(group) == 1:
            kept_indices.append(group[0][1])
        else:
            kept_indices.extend(dedup_group(group))
        n_groups_done += 1
        if n_groups_done % 100000 == 0:
            logging.info('  dedup %d/%d groups, kept %d',
                         n_groups_done, len(groups), len(kept_indices))
    logging.info('dedup done in %.1fs: %d → %d records',
                 time.time() - t0, len(all_records), len(kept_indices))

    # Step 3: build final sparse matrix + metadata + FPs
    kept_indices.sort()
    n_final = len(kept_indices)
    logging.info('building sparse CSR (n=%d, n_bins=%d) …', n_final, N_BINS)

    indptr = [0]
    indices_buf = []
    data_buf = []
    metadata = []
    for new_i, old_i in enumerate(kept_indices):
        meta, nz, vals = all_records[old_i]
        indices_buf.append(nz)
        data_buf.append(vals)
        indptr.append(indptr[-1] + len(nz))
        metadata.append(meta)

    indices_all = np.concatenate(indices_buf).astype(np.int32)
    data_all = np.concatenate(data_buf).astype(np.float32)
    indptr_all = np.asarray(indptr, dtype=np.int64)
    spec_csr = sp.csr_matrix((data_all, indices_all, indptr_all),
                             shape=(n_final, N_BINS))
    logging.info('csr nnz=%d (avg %.1f nnz/row)', spec_csr.nnz, spec_csr.nnz / max(1, n_final))

    # Step 4: compute Morgan FPs (one per unique canonical SMILES, then expand to per-row).
    # Parallel via multiprocessing.Pool.imap (RDKit Morgan is CPU-bound).
    logging.info('computing Morgan r=%d/%d-bit FPs for %d unique SMILES …',
                 FP_RADIUS, FP_NBITS, len(seen_smiles))
    t0 = time.time()
    unique_smiles = sorted(seen_smiles.keys())
    smi_to_idx = {smi: i for i, smi in enumerate(unique_smiles)}
    unique_fps = np.zeros((len(unique_smiles), FP_NBITS // 8), dtype=np.uint8)

    n_failed = 0
    import multiprocessing as mp
    n_workers = min(12, mp.cpu_count())
    logging.info('  using %d worker processes', n_workers)
    with mp.Pool(n_workers) as pool:
        for i, fp in enumerate(pool.imap(smiles_to_fp, unique_smiles, chunksize=512)):
            if fp is None:
                n_failed += 1
            else:
                unique_fps[i] = fp
            if (i + 1) % 100000 == 0:
                logging.info('  FP %d/%d (failed %d) elapsed %.1fs',
                             i + 1, len(unique_smiles), n_failed, time.time() - t0)
    logging.info('FPs done in %.1fs (failed %d / %d)',
                 time.time() - t0, n_failed, len(unique_smiles))

    # per-row FP indexing — expand into (n_final, 512)
    per_row_fps = np.zeros((n_final, FP_NBITS // 8), dtype=np.uint8)
    for i, meta in enumerate(metadata):
        idx = smi_to_idx[meta['canonical_smiles']]
        per_row_fps[i] = unique_fps[idx]
        meta['fp_idx'] = idx  # also retain in metadata for downstream

    # Step 5: save
    logging.info('saving outputs …')
    sp.save_npz(out_npz, spec_csr)
    np.save(out_fps, per_row_fps)
    np.save(out_unique_fps, unique_fps)
    with open(out_meta, 'wb') as f:
        pickle.dump(metadata, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(out_smi2fp, 'wb') as f:
        pickle.dump(smi_to_idx, f, protocol=pickle.HIGHEST_PROTOCOL)
    logging.info('wrote %s (%.1f MB)', out_npz.name, out_npz.stat().st_size / 1e6)
    logging.info('wrote %s (%.1f MB)', out_fps.name, out_fps.stat().st_size / 1e6)
    logging.info('wrote %s (%.1f MB)', out_unique_fps.name, out_unique_fps.stat().st_size / 1e6)
    logging.info('wrote %s', out_meta.name)
    logging.info('wrote %s', out_smi2fp.name)

    # Step 6: per-library dedup counts for the report
    counts_in = defaultdict(int)
    counts_out = defaultdict(int)
    for old_i in range(len(all_records)):
        counts_in[all_records[old_i][0]['source_library']] += 1
    for meta in metadata:
        counts_out[meta['source_library']] += 1
    logging.info('per-library counts (pre-dedup → post-dedup):')
    for lib in LIBRARIES_IN_PRIORITY_ORDER:
        if lib in counts_in or lib in counts_out:
            logging.info('  %-12s : %8d → %8d', lib, counts_in[lib], counts_out[lib])

    logging.info('==== phase1_dedup_bin done ====')


if __name__ == '__main__':
    main()
