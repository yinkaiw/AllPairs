"""EXP 340 — AllPairs corpus: adduct types (pos/neg) + instrument variation.

Soha's request on the AllPairs NN-retrieval corpus:
  1. adduct types, positive first then negative;
  2. for the 2-3 most popular adducts, instrument (machine) variation.

The corpus metadata (results_mol_nn/allpairs_metadata.pkl, 1.34M spectra) carries
ionization_mode, instrument, precursor_mz and SMILES but NOT an explicit adduct
string. We RECOVER the adduct by matching the observed precursor m/z against the
neutral monoisotopic mass of the molecule (RDKit ExactMolWt of canonical_smiles):
    delta = precursor_mz - M
and assigning the closest known singly-charged adduct mass-shift within tolerance,
restricted to the spectrum's ionization mode. Unmatched (incl. likely multiply
charged) are bucketed as 'unassigned'.

Outputs results_mol_nn/exp340_adduct_instrument_analysis.md (+ .pkl).
Run under specbridge (RDKit).
"""
import pickle, time
from collections import Counter, defaultdict
import numpy as np
from rdkit import Chem
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.RDLogger import DisableLog
DisableLog('rdApp.*')

OUT = '/cluster/tufts/hassounlab/yiwan01/NearestNeigh/results_mol_nn'
TOL = 0.02  # Da

# singly-charged adduct mass shifts (monoisotopic; electron mass folded in)
POS = {
    '[M+H]+':        1.007276,
    '[M+Na]+':       22.989218,
    '[M+K]+':        38.963158,
    '[M+NH4]+':      18.033823,
    '[M]+':         -0.000549,
    '[M+H-H2O]+':   -17.003289,
    '[M+H-2H2O]+':  -35.013854,
    '[M+2Na-H]+':    44.971160,
    '[M+CH3OH+H]+':  33.033489,
    '[M+CH3CN+H]+':  42.033823,
}
NEG = {
    '[M-H]-':       -1.007276,
    '[M+Cl]-':       34.969402,
    '[M+FA-H]-':     44.997654,
    '[M+CH3COO]-':   59.013304,
    '[M-H-H2O]-':   -19.017841,
    '[M+Br]-':       78.918885,
    '[M-H+HCOOH]-':  44.997654,
    '[2M-H]-':        None,   # handled specially below (uses 2M)
}


def norm_instrument(s):
    """Group the free-text instrument label into a canonical machine class."""
    t = (s or '').lower()
    if t in ('', 'none', 'nan', 'unknown (lcms)'):
        return 'Unknown'
    # Orbitrap / FT-family (Orbitrap, Q-Exactive, Exactive, Hybrid FT, *ITFT, *QFT, Fusion, Elite, Velos)
    if any(k in t for k in ('orbitrap', 'q-exactive', 'q exactive', 'qehf', 'exactive',
                            'hybrid ft', 'itft', 'qft', 'fusion', 'elite', 'velos', '-ft')):
        return 'Orbitrap/FT'
    # Q-TOF / ToF (qtof, q-tof, tof, maxis, synapt, impact, ittof)
    if any(k in t for k in ('qtof', 'q-tof', 'qtof', 'q tof', 'tof', 'maxis', 'synapt', 'impact')):
        return 'Q-TOF/ToF'
    # triple quad
    if any(k in t for k in ('qqq', 'quattro', 'qq', 'qeqq')):
        return 'Triple-Quad'
    # ion trap (not the FT ones already caught)
    if 'ion trap' in t or t.endswith(' it') or '-it' in t:
        return 'Ion Trap'
    if 'apci' in t or 'appi' in t or 'maldi' in t:
        return 'Other ionization'
    return 'Other'


def assign_adduct(delta, mode):
    table = POS if mode == 'POSITIVE' else NEG
    best, bestd = None, TOL
    for name, shift in table.items():
        if shift is None:
            continue
        d = abs(delta - shift)
        if d < bestd:
            best, bestd = name, d
    return best or 'unassigned'


def main():
    t0 = time.time()
    m = pickle.load(open(f'{OUT}/allpairs_metadata.pkl', 'rb'))
    print(f'loaded {len(m):,} spectra', flush=True)

    # unique-SMILES neutral mass (dedup to keep RDKit cheap)
    smis = {}
    for d in m:
        s = d.get('canonical_smiles') or d.get('smiles')
        if s and s not in smis:
            smis[s] = None
    print(f'unique SMILES: {len(smis):,}; computing ExactMolWt ...', flush=True)
    t = time.time()
    for i, s in enumerate(list(smis)):
        mol = Chem.MolFromSmiles(s)
        smis[s] = ExactMolWt(mol) if mol is not None else None
        if (i + 1) % 100000 == 0:
            print(f'  {i+1:,}/{len(smis):,} ({(time.time()-t)/60:.1f} min)', flush=True)

    # assign adduct per spectrum
    rows = []  # (mode, adduct, instrument, source)
    for d in m:
        mode = d.get('ionization_mode')
        s = d.get('canonical_smiles') or d.get('smiles')
        M = smis.get(s)
        pmz = d.get('precursor_mz')
        inst = d.get('instrument') or 'None'
        src = d.get('source_library')
        if mode not in ('POSITIVE', 'NEGATIVE') or M is None or not isinstance(pmz, (int, float)) or not pmz:
            rows.append((mode, 'unassigned', inst, src)); continue
        add = assign_adduct(pmz - M, mode)
        rows.append((mode, add, inst, src))

    def pct(n, tot):
        return f'{n/tot*100:.1f}%' if tot else '-'

    L = []
    L.append('# EXP 340 — AllPairs corpus: adduct types + instrument variation')
    L.append('')
    L.append(f'- corpus: {len(m):,} spectra (results_mol_nn/allpairs_metadata.pkl)')
    L.append(f'- adduct recovered from precursor m/z vs ExactMolWt(SMILES), tol {TOL} Da, '
             'restricted by ionization mode')
    L.append('')

    for mode in ('POSITIVE', 'NEGATIVE'):
        sub = [r for r in rows if r[0] == mode]
        tot = len(sub)
        c = Counter(r[1] for r in sub)
        L.append(f'## {mode} adducts  (n = {tot:,})')
        L.append('')
        L.append('| adduct | count | % of mode |')
        L.append('|---|---:|---:|')
        for add, n in c.most_common():
            L.append(f'| `{add}` | {n:,} | {pct(n, tot)} |')
        L.append('')

    # instrument variation for the most popular adducts (grouped machine classes)
    overall = Counter(r[1] for r in rows if r[1] != 'unassigned')
    # pick top-2 positive + top-2 negative so both modes are covered
    pos_top = [a for a, _ in Counter(r[1] for r in rows if r[0]=='POSITIVE' and r[1]!='unassigned').most_common(3)]
    neg_top = [a for a, _ in Counter(r[1] for r in rows if r[0]=='NEGATIVE' and r[1]!='unassigned').most_common(3)]
    top_adducts = pos_top[:3] + neg_top[:3]
    classes = ['Orbitrap/FT', 'Q-TOF/ToF', 'Ion Trap', 'Triple-Quad', 'Other ionization', 'Other', 'Unknown']
    L.append('## Machine (instrument-class) variation by adduct')
    L.append('')
    L.append('Instrument free-text grouped into classes. Top-3 positive + top-3 negative adducts.')
    L.append('')
    L.append('| adduct (mode) | n | ' + ' | '.join(classes) + ' |')
    L.append('|---|---:|' + '---:|' * len(classes))
    for add in top_adducts:
        sub = [r for r in rows if r[1] == add]
        tot = len(sub)
        cc = Counter(norm_instrument(r[2]) for r in sub)
        cells = [f'{cc.get(c,0)/tot*100:.1f}%' for c in classes]
        L.append(f'| `{add}` | {tot:,} | ' + ' | '.join(cells) + ' |')
    L.append('')
    L.append('Same, as counts:')
    L.append('')
    L.append('| adduct | n | ' + ' | '.join(classes) + ' |')
    L.append('|---|---:|' + '---:|' * len(classes))
    for add in top_adducts:
        sub = [r for r in rows if r[1] == add]
        cc = Counter(norm_instrument(r[2]) for r in sub)
        cells = [f'{cc.get(c,0):,}' for c in classes]
        L.append(f'| `{add}` | {len(sub):,} | ' + ' | '.join(cells) + ' |')
    L.append('')
    insts_all = [i for i, _ in Counter(r[2] for r in rows).most_common()]

    # cross-tab adduct x instrument (counts) for reference
    L.append('## Cross-tab: top-3 adducts x instrument (counts)')
    L.append('')
    L.append('| adduct \\ instrument | ' + ' | '.join(insts_all[:5]) + ' |')
    L.append('|---|' + '---:|' * len(insts_all[:5]))
    for add in top_adducts:
        cells = []
        for inst in insts_all[:5]:
            n = sum(1 for r in rows if r[1] == add and r[2] == inst)
            cells.append(f'{n:,}')
        L.append(f'| `{add}` | ' + ' | '.join(cells) + ' |')
    L.append('')

    open(f'{OUT}/exp340_adduct_instrument_analysis.md', 'w').write('\n'.join(L) + '\n')
    pickle.dump({'rows': rows, 'top_adducts': top_adducts}, open(f'{OUT}/exp340_adduct_instrument_analysis.pkl', 'wb'))
    print('\n'.join(L))
    print(f'\n[save] exp340_adduct_instrument_analysis.md  ({(time.time()-t0)/60:.1f} min)')


if __name__ == '__main__':
    main()
