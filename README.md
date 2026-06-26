# AllPairs: a multi-source MS/MS corpus + spectral nearest-neighbor analysis

**AllPairs** is a deduplicated, all-sources tandem-MS (MS/MS) corpus assembled to study
spectral nearest-neighbor (NN) retrieval — i.e. given a query spectrum, what do its
DreaMS-embedding neighbors look like, structurally and spectrally. This repository
contains the corpus-build pipeline, the NN-retrieval analysis, and the adduct/instrument
characterization. The large binary artifacts (embeddings, FAISS index, raw peak tables)
are released separately (see `DATA_MANIFEST.md`).

## Corpus

"AllPairs" = **all** the public/licensed MS/MS sources we had access to, merged and
deduplicated into one corpus. Final corpus: **1,341,054 spectra / 236,647 unique
molecules**, both ionization modes (POS 1,027,707 / NEG 312,972).

| source | spectra | unique molecules | spectra/molecule |
|---|---:|---:|---:|
| GNPS            | 685,774 | 212,728 | 3.2 |
| MSNLib          | 456,052 |  46,913 | 9.7 |
| MSGym-train (v1.0) | 91,956 | 16,977 | 5.4 |
| NIST23          |  68,918 |   5,066 | 13.6 |
| MoNA ([M+H]+ subset) | 24,311 | 5,505 | 4.4 |
| CANOPUS         |   8,027 |   7,130 | 1.1 |
| MSGym-val (v1.0) |  6,016 |   1,346 | 4.5 |
| **TOTAL**       | **1,341,054** | **236,647** | 5.7 |

Notes:
- **MassSpecGym version: v1.0** (NeurIPS 2024; `MassSpecGym_train.mgf` = 194,119 spectra
  before dedup/filtering). The newer v1.5 (arXiv:2606.19624, June 2026) post-dates this build.
- **NIST23 dedup:** raw NIST23 is 1,144,127 spectra over only 5,066 molecules (~226
  spectra/molecule, mostly replicate CE/instrument acquisitions); phase-1 dedup collapses
  this ~16x to 68,918 spectra (13.6/molecule, 5.1% of the corpus). GNPS — not NIST23 —
  dominates both spectrum count (51%) and chemical diversity (90% of unique molecules).
- **MoNA** is included only as the `[M+H]+` Murcko-split-neighbours subset used in the
  source experiments, not the full MoNA library.

## Adduct & instrument characterization

Adduct was recovered from `precursor_mz - ExactMolWt(SMILES)` (tol 0.02 Da), restricted by
ionization mode (the build did not store original adduct strings). Full tables in
`results/exp340_adduct_instrument_analysis.md`. Headlines:

- **Positive (1.03M):** `[M+H]+` 78.0%, `[M+NH4]+` 6.9%, `[M+Na]+` 6.3%, `[M+H-H2O]+` 4.8%.
- **Negative (313k):** `[M-H]-` 68.9%, `[M+FA-H]-` 19.3%, `[M+Cl]-` 8.5%.
- **Machine variation (instrument grouped into classes):** `[M+H]+`/`[M+Na]+` carry almost
  all the Q-TOF diversity (~12-13%); `[M+NH4]+`, `[M+FA-H]-`, `[M+Cl]-` are ~98-100%
  Orbitrap/FT (they come almost entirely from LC-ESI-Orbitrap libraries). This adduct<->
  instrument confound matters for NN-retrieval interpretation.

## Repository layout

```
code/build/      corpus-build pipeline (parse -> dedup/bin -> DreaMS-encode -> FAISS)
  phase0_build.py          parse the 7 source libraries into per-source peak tables
  phase1_dedup_bin.py      canonicalize, dedup, bin spectra
  phase2_query_sample.py   sample query spectra for the NN study
  phase3b_dreams_faiss.py  DreaMS-encode all sources -> (N,1024) emb + IndexFlatIP
code/analysis/   the analyses
  exp300_nn_retrieval.py            spectral-NN retrieval + structural agreement
  exp301_explain_peaks.py           how much of a query's peaks a single neighbor explains
  exp302_fp_setanalysis.py          fingerprint set-overlap analysis
  exp340_adduct_instrument_analysis.py  adduct + machine-variation breakdown (this README's tables)
results/         exp340_adduct_instrument_analysis.md  (full adduct x instrument tables)
DATA_MANIFEST.md released data artifacts (embeddings, FAISS, raw peaks) + sizes
```

## Reproducing

1. Place the 7 source libraries under `SpecBridge/data/` (paths in `phase0_build.py`).
2. `phase0_build.py` -> `phase1_dedup_bin.py` -> `phase3b_dreams_faiss.py` (GPU; DreaMS
   `ssl_model.ckpt`, top-60 peaks, mean-pool, L2-norm). Produces `allpairs_metadata.pkl`,
   `allpairs_dreams_spec_emb.npy` (1,341,054 x 1024), and `allpairs_dreams_spec.faiss`.
3. Run the `code/analysis/` scripts against those artifacts.

Environment: Python 3.11, RDKit, FAISS, PyTorch, DreaMS (specbridge env in the source repo).

## Data availability

Binary artifacts (~14 GB) are too large for git; deposit on Zenodo and link here:
**Zenodo DOI: _to be added_**. See `DATA_MANIFEST.md`.
