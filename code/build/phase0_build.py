"""
Phase 0 — Parse MS spectral libraries into per-library pkl records.

Each record dict has:
  spec_id           str
  source_library    str  ('MSNLib' / 'NIST23' / 'CANOPUS' / 'MoNA' / 'MSGym-train' / 'MSGym-val')
  smiles            str  (original)
  canonical_smiles  str  (RDKit canonicalized, isomeric=False for dedup stability)
  instrument        str | None
  ionization_mode   'POSITIVE' / 'NEGATIVE' / None
  collision_energy  str | None  (raw token; downstream consumer parses)
  precursor_mz      float | None
  peaks             np.ndarray shape (n_peaks, 2)  float32 [(mz, intensity), ...]

Each record is written to results_mol_nn/allpairs_phase0_{library}.pkl as a list[dict].
Resumable: if the output pkl exists and is loadable, that library is skipped.

Usage:
    python phase0_build.py --library {MSNLib,NIST23,CANOPUS,MoNA,MSGym-train,MSGym-val,ALL}
"""
import argparse
import logging
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

SPECBRIDGE_DATA = Path('/cluster/tufts/hassounlab/yiwan01/SpecBridge/data')
NN_ROOT = Path('/cluster/tufts/hassounlab/yiwan01/NearestNeigh')
RESULTS = NN_ROOT / 'results_mol_nn'
LOG_PATH = RESULTS / 'exp280_allpairs_build.log'

LIBRARY_SPECS = {
    'MSNLib':     {'kind': 'mgf', 'paths': [SPECBRIDGE_DATA / 'msnlib_canonical.mgf']},
    'NIST23':     {'kind': 'mgf', 'paths': [SPECBRIDGE_DATA / 'nist23.mgf',
                                            SPECBRIDGE_DATA / 'nist23_split.mgf']},
    'CANOPUS':    {'kind': 'mgf', 'paths': [SPECBRIDGE_DATA / 'canopus_all.mgf']},
    'MoNA':       {'kind': 'mona_pkl',
                   'paths': [SPECBRIDGE_DATA / 'MoNA_A_Murcko_split_neighbours_%5BM%2BH%5D%2B_0.05Da.pkl']},
    'MSGym-train':{'kind': 'mgf', 'paths': [SPECBRIDGE_DATA / 'MassSpecGym_train.mgf']},
    'MSGym-val':  {'kind': 'mgf', 'paths': [SPECBRIDGE_DATA / 'MassSpecGym_val.mgf']},
    # GNPS public library: https://external.gnps2.org/gnpslibrary/ALL_GNPS.mgf
    'GNPS':       {'kind': 'mgf', 'paths': [SPECBRIDGE_DATA / 'ALL_GNPS.mgf']},
}


def setup_logging():
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    handlers = [logging.StreamHandler(sys.stdout),
                logging.FileHandler(LOG_PATH, mode='a')]
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(message)s',
        datefmt='%Y-%m-%dT%H:%M:%S',
        handlers=handlers,
        force=True,
    )


def adduct_to_ionmode(adduct):
    if not adduct:
        return None
    a = adduct.strip()
    # take last non-whitespace, non-bracket char if present
    if a.endswith('+'):
        return 'POSITIVE'
    if a.endswith('-'):
        return 'NEGATIVE'
    return None


def normalize_ionmode(val):
    if val is None:
        return None
    s = str(val).strip().upper()
    if s in ('P', 'POS', 'POSITIVE'):
        return 'POSITIVE'
    if s in ('N', 'NEG', 'NEGATIVE'):
        return 'NEGATIVE'
    return None


def canonicalize_smiles(smiles):
    """Canonicalize via RDKit; return None on parse failure."""
    if not smiles:
        return None
    try:
        from rdkit import Chem
        m = Chem.MolFromSmiles(smiles)
        if m is None or m.GetNumAtoms() == 0:
            return None
        # isomeric=False for stable dedup across libraries (some libs lack stereo)
        return Chem.MolToSmiles(m, isomericSmiles=False)
    except Exception:
        return None


def parse_mgf_stream(path):
    """Yield raw dict per BEGIN IONS block. Keys are upper-cased MGF field names.
    peaks is a list of (mz, intensity) float pairs."""
    rec = None
    in_peaks = False
    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line == 'BEGIN IONS':
                rec = {'peaks': []}
                in_peaks = False
                continue
            if line == 'END IONS':
                if rec is not None:
                    yield rec
                rec = None
                in_peaks = False
                continue
            if rec is None:
                continue
            if '=' in line and not in_peaks:
                key, _, val = line.partition('=')
                rec[key.strip().upper()] = val.strip()
            else:
                # peak line: "mz intensity" possibly tab-separated
                in_peaks = True
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        mz = float(parts[0])
                        it = float(parts[1])
                        rec['peaks'].append((mz, it))
                    except ValueError:
                        pass


def normalize_mgf_record(raw, source_library, idx_in_lib):
    smiles = raw.get('SMILES') or raw.get('SMILE')
    canon = canonicalize_smiles(smiles)
    if canon is None:
        return None

    peaks = raw.get('peaks', [])
    if not peaks:
        return None
    peaks_arr = np.asarray(peaks, dtype=np.float32)

    # precursor m/z
    pmz_raw = raw.get('PRECURSOR_MZ') or raw.get('PEPMASS')
    pmz = None
    if pmz_raw:
        try:
            pmz = float(pmz_raw.split()[0])  # PEPMASS may include intensity
        except ValueError:
            pmz = None

    # ionization mode: prefer IONMODE, fallback to ADDUCT polarity
    ionmode = normalize_ionmode(raw.get('IONMODE')) or adduct_to_ionmode(raw.get('ADDUCT'))

    # instrument: INSTRUMENT_TYPE preferred, fallback INSTRUMENT, SOURCE_INSTRUMENT
    instrument = (raw.get('INSTRUMENT_TYPE') or raw.get('INSTRUMENT')
                  or raw.get('SOURCE_INSTRUMENT'))

    # collision energy
    ce_raw = raw.get('COLLISION_ENERGY')
    ce = None
    if ce_raw is not None and ce_raw not in ('None', 'none', 'NONE', '-1.0', '-1', ''):
        ce = ce_raw

    # spec id: NAME, then SPECTRUM_ID, then FEATURE_ID, then fallback
    spec_id = (raw.get('NAME') or raw.get('SPECTRUM_ID') or raw.get('TITLE')
               or raw.get('FEATURE_ID') or f'{source_library}_{idx_in_lib}')

    return {
        'spec_id': str(spec_id),
        'source_library': source_library,
        'smiles': smiles,
        'canonical_smiles': canon,
        'instrument': instrument,
        'ionization_mode': ionmode,
        'collision_energy': ce,
        'precursor_mz': pmz,
        'peaks': peaks_arr,
    }


def parse_mona(path, source_library='MoNA'):
    """Yield dicts from MoNA pickle DataFrame."""
    with open(path, 'rb') as f:
        df = pickle.load(f)

    for i, row in df.iterrows():
        smiles = row.get('SMILES')
        canon = canonicalize_smiles(smiles)
        if canon is None:
            continue

        pp = row.get('PARSED PEAKS')
        if pp is None:
            continue
        # PARSED PEAKS shape (2, N) — row 0 = mz, row 1 = intensity
        pp = np.asarray(pp, dtype=np.float32)
        if pp.ndim != 2 or pp.shape[0] != 2 or pp.shape[1] == 0:
            continue
        peaks_arr = np.stack([pp[0], pp[1]], axis=1).astype(np.float32)

        # precursor m/z
        pmz_val = row.get('PRECURSOR M/Z')
        try:
            pmz = float(pmz_val) if pmz_val is not None else None
            if pmz is not None and (np.isnan(pmz) or pmz <= 0):
                pmz = None
        except Exception:
            pmz = None

        ionmode = normalize_ionmode(row.get('ION MODE'))
        instrument = row.get('INSTRUMENT TYPE') or row.get('INSTRUMENT')
        ce = row.get('COLLISION ENERGY')
        if ce in (None, '', 'None'):
            ce = None
        spec_id = row.get('ID') or f'{source_library}_{i}'

        yield {
            'spec_id': str(spec_id),
            'source_library': source_library,
            'smiles': smiles,
            'canonical_smiles': canon,
            'instrument': str(instrument) if instrument is not None else None,
            'ionization_mode': ionmode,
            'collision_energy': str(ce) if ce is not None else None,
            'precursor_mz': pmz,
            'peaks': peaks_arr,
        }


def build_library(library, force=False):
    spec = LIBRARY_SPECS[library]
    out_pkl = RESULTS / f'allpairs_phase0_{library}.pkl'

    if out_pkl.exists() and not force:
        try:
            with open(out_pkl, 'rb') as f:
                recs = pickle.load(f)
            logging.info('[%s] SKIP — pkl exists with %d records (%s, %.1f MB)',
                         library, len(recs), out_pkl.name,
                         out_pkl.stat().st_size / 1e6)
            return len(recs)
        except Exception as e:
            logging.warning('[%s] existing pkl unreadable (%s); rebuilding', library, e)

    logging.info('[%s] START parse', library)
    t0 = time.time()
    records = []

    if spec['kind'] == 'mgf':
        n_total = 0
        n_kept = 0
        for path in spec['paths']:
            logging.info('[%s] reading %s', library, path)
            for raw in parse_mgf_stream(path):
                n_total += 1
                rec = normalize_mgf_record(raw, library, n_total)
                if rec is not None:
                    records.append(rec)
                    n_kept += 1
                if n_total % 50000 == 0:
                    logging.info('[%s]  %d parsed / %d kept', library, n_total, n_kept)
    elif spec['kind'] == 'mona_pkl':
        n_total = 0
        n_kept = 0
        for path in spec['paths']:
            logging.info('[%s] reading %s', library, path)
            for rec in parse_mona(path, source_library=library):
                n_total += 1
                records.append(rec)
                n_kept += 1
    else:
        raise ValueError(spec['kind'])

    dt = time.time() - t0
    logging.info('[%s] kept %d records in %.1fs', library, len(records), dt)

    tmp = out_pkl.with_suffix('.pkl.tmp')
    with open(tmp, 'wb') as f:
        pickle.dump(records, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, out_pkl)
    logging.info('[%s] wrote %s (%.1f MB)', library, out_pkl.name,
                 out_pkl.stat().st_size / 1e6)
    return len(records)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--library', default='ALL',
                    choices=list(LIBRARY_SPECS.keys()) + ['ALL'])
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()

    setup_logging()
    logging.info('==== phase0_build start (library=%s, force=%s) ====',
                 args.library, args.force)

    libs = list(LIBRARY_SPECS.keys()) if args.library == 'ALL' else [args.library]
    summary = {}
    for lib in libs:
        n = build_library(lib, force=args.force)
        summary[lib] = n

    logging.info('==== phase0_build done ====')
    for lib, n in summary.items():
        logging.info('  %s : %d records', lib, n)


if __name__ == '__main__':
    main()
