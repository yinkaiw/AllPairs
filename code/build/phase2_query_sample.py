"""
Phase 2 — Query sample.mgf against AllPairs.

For each query:
  1. parse SMILES / INSTRUMENT_TYPE / IONMODE / PRECURSOR_MZ / peaks
  2. canonicalize query SMILES, compute Morgan r=2 4096-bit FP
  3. bin query at 0.1 Da on [0, 1000] Da, sqrt-transform, L2-normalize
  4. cosine vs all AllPairs rows
  5. top-50 by cosine
  6. compute Tanimoto vs each candidate FP
  7. filter Tan >= 0.7
  8. keep top-5 surviving (by cosine)

Outputs:
  results_mol_nn/sample_query_results.csv
  results_mol_nn/sample_query_results.json
"""
import argparse
import csv
import json
import logging
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

NN_ROOT = Path('/cluster/tufts/hassounlab/yiwan01/NearestNeigh')
RESULTS = NN_ROOT / 'results_mol_nn'
LOG_PATH = RESULTS / 'exp280_allpairs_build.log'
SAMPLE_MGF = NN_ROOT / 'sample.mgf'

BIN_WIDTH = 0.1
MAX_MZ = 1000.0
N_BINS = int(round(MAX_MZ / BIN_WIDTH))  # 10000
K_PRE = 50          # top-K by cosine pre-Tanimoto filter
TAN_THRESHOLD = 0.7
K_FINAL = 5

POPCNT = np.array([bin(i).count('1') for i in range(256)], dtype=np.uint8)

# import shared parsers
sys.path.insert(0, str(Path(__file__).parent))
from phase0_build import parse_mgf_stream, normalize_mgf_record, canonicalize_smiles, adduct_to_ionmode, normalize_ionmode  # noqa: E402
from phase1_dedup_bin import bin_spectrum, smiles_to_fp  # noqa: E402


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


def parse_queries(mgf_path):
    """Parse sample.mgf queries.

    sample.mgf uses SPECTRUM_ID (e.g. 'Challenge-001'), PRECURSOR_MZ, INSTRUMENT_TYPE,
    IONMODE (with leading space sometimes), SMILES. No ADDUCT field.
    """
    queries = []
    for i, raw in enumerate(parse_mgf_stream(mgf_path)):
        # Try to extract IONMODE from raw (already upper-cased keys via parse_mgf_stream)
        rec = normalize_mgf_record(raw, source_library='sample', idx_in_lib=i)
        if rec is None:
            logging.warning('query #%d failed to normalize (no SMILES or no peaks)', i)
            continue
        queries.append(rec)
    return queries


def batch_tanimoto(q_fp, cand_fps):
    """q_fp: (512,) uint8 packed. cand_fps: (n, 512) uint8 packed. Returns (n,) float."""
    and_bits = np.bitwise_and(cand_fps, q_fp[None, :])
    or_bits = np.bitwise_or(cand_fps, q_fp[None, :])
    n_and = POPCNT[and_bits].sum(axis=1)
    n_or = POPCNT[or_bits].sum(axis=1)
    return n_and.astype(np.float64) / np.maximum(n_or, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    setup_logging()
    logging.info('==== phase2_query_sample start ====')

    out_csv = RESULTS / 'sample_query_results.csv'
    out_json = RESULTS / 'sample_query_results.json'

    if out_csv.exists() and out_json.exists() and not args.force:
        logging.info('outputs exist — skipping (use --force to rebuild)')
        return

    # Load AllPairs
    logging.info('loading AllPairs …')
    t0 = time.time()
    spec_csr = sp.load_npz(RESULTS / 'allpairs_binned_spec.npz')
    per_row_fps = np.load(RESULTS / 'allpairs_mol_fps.npy')
    with open(RESULTS / 'allpairs_metadata.pkl', 'rb') as f:
        metadata = pickle.load(f)
    n = spec_csr.shape[0]
    logging.info('AllPairs: %d spectra, %d nnz, FPs %s, meta n=%d (loaded in %.1fs)',
                 n, spec_csr.nnz, per_row_fps.shape, len(metadata), time.time() - t0)
    assert per_row_fps.shape[0] == n == len(metadata), 'AllPairs arrays out of sync'

    # Parse queries
    logging.info('parsing %s …', SAMPLE_MGF)
    queries = parse_queries(SAMPLE_MGF)
    logging.info('parsed %d queries', len(queries))

    # Run queries
    csv_rows = []
    json_rows = []
    n_with_match = 0
    matches_per_query = []

    def empty_csv_row(q, note):
        return {
            'query_id': q['spec_id'],
            'query_smiles': q['canonical_smiles'],
            'rank': '', 'match_smiles': '', 'match_cosine': '',
            'match_tanimoto': '', 'source_library': '', 'instrument': '',
            'ionization_mode': '', 'collision_energy': '',
            'match_spec_id': '', 'note': note,
        }

    def query_meta(q):
        return {
            'query_id': q['spec_id'],
            'query_smiles': q['canonical_smiles'],
            'query_smiles_original': q['smiles'],
            'query_precursor_mz': q['precursor_mz'],
            'query_ionization_mode': q['ionization_mode'],
            'query_instrument': q['instrument'],
        }

    t0 = time.time()
    for qi, q in enumerate(queries):
        # bin + L2 query
        nz, vals = bin_spectrum(q['peaks'])
        if nz is None:
            csv_rows.append(empty_csv_row(q, 'no_query_peaks'))
            json_rows.append({**query_meta(q), 'matches': [], 'note': 'no_query_peaks'})
            matches_per_query.append(0)
            continue

        q_dense = np.zeros(N_BINS, dtype=np.float32)
        q_dense[nz] = vals

        # cosine = csr @ q_dense
        cos_scores = spec_csr @ q_dense  # (n,)

        # top-K_PRE by cosine
        K = min(K_PRE, len(cos_scores))
        top_unsorted = np.argpartition(-cos_scores, K - 1)[:K]
        top_idx = top_unsorted[np.argsort(-cos_scores[top_unsorted])]

        # query FP
        q_fp = smiles_to_fp(q['canonical_smiles'])
        if q_fp is None:
            csv_rows.append(empty_csv_row(q, 'no_query_fp'))
            json_rows.append({**query_meta(q), 'matches': [], 'note': 'no_query_fp'})
            matches_per_query.append(0)
            continue

        # tanimoto vs candidates
        cand_fps = per_row_fps[top_idx]
        tans = batch_tanimoto(q_fp, cand_fps)

        # filter and trim
        keep_mask = tans >= TAN_THRESHOLD
        # top_idx already sorted by cosine desc, take first K_FINAL where keep_mask is True
        keep_positions = np.where(keep_mask)[0][:K_FINAL]

        if len(keep_positions) == 0:
            csv_rows.append(empty_csv_row(q, 'no_match'))
            json_rows.append({**query_meta(q), 'matches': [], 'note': 'no_match'})
            matches_per_query.append(0)
            continue

        n_with_match += 1
        matches_for_json = []
        for rank, pos in enumerate(keep_positions, start=1):
            row_idx = int(top_idx[pos])
            m = metadata[row_idx]
            csv_rows.append({
                'query_id': q['spec_id'],
                'query_smiles': q['canonical_smiles'],
                'rank': rank,
                'match_smiles': m['canonical_smiles'],
                'match_cosine': float(cos_scores[row_idx]),
                'match_tanimoto': float(tans[pos]),
                'source_library': m['source_library'],
                'instrument': m.get('instrument') or '',
                'ionization_mode': m.get('ionization_mode') or '',
                'collision_energy': m.get('collision_energy') or '',
                'match_spec_id': m['spec_id'],
                'note': '',
            })
            matches_for_json.append({
                'rank': rank,
                'match_smiles': m['canonical_smiles'],
                'match_smiles_original': m['smiles'],
                'match_cosine': float(cos_scores[row_idx]),
                'match_tanimoto': float(tans[pos]),
                'source_library': m['source_library'],
                'instrument': m.get('instrument'),
                'ionization_mode': m.get('ionization_mode'),
                'collision_energy': m.get('collision_energy'),
                'precursor_mz': m.get('precursor_mz'),
                'match_spec_id': m['spec_id'],
            })
        matches_per_query.append(len(keep_positions))
        json_rows.append({**query_meta(q), 'matches': matches_for_json})

        if (qi + 1) % 20 == 0:
            logging.info('  query %d/%d (%.1fs elapsed)', qi + 1, len(queries), time.time() - t0)

    dt = time.time() - t0
    logging.info('queries done in %.1fs', dt)

    # write CSV
    fieldnames = ['query_id', 'query_smiles', 'rank', 'match_smiles',
                  'match_cosine', 'match_tanimoto', 'source_library',
                  'instrument', 'ionization_mode', 'collision_energy',
                  'match_spec_id', 'note']
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in csv_rows:
            w.writerow(r)
    logging.info('wrote %s (%d rows)', out_csv, len(csv_rows))

    with open(out_json, 'w') as f:
        json.dump(json_rows, f, indent=2)
    logging.info('wrote %s (%d queries)', out_json, len(json_rows))

    # summary
    matches_arr = np.array(matches_per_query)
    logging.info('summary:')
    logging.info('  %d queries total', len(queries))
    logging.info('  %d queries with >=1 surviving match (%.1f%%)',
                 n_with_match, 100.0 * n_with_match / len(queries))
    logging.info('  matches per query: mean=%.2f median=%.1f min=%d max=%d',
                 matches_arr.mean(), float(np.median(matches_arr)),
                 matches_arr.min(), matches_arr.max())
    for k in range(K_FINAL + 1):
        logging.info('  queries with exactly %d matches: %d',
                     k, int((matches_arr == k).sum()))

    logging.info('==== phase2_query_sample done ====')


if __name__ == '__main__':
    main()
