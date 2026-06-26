# EXP 340 — AllPairs corpus: adduct types + instrument variation

- corpus: 1,341,054 spectra (results_mol_nn/allpairs_metadata.pkl)
- adduct recovered from precursor m/z vs ExactMolWt(SMILES), tol 0.02 Da, restricted by ionization mode

## POSITIVE adducts  (n = 1,027,707)

| adduct | count | % of mode |
|---|---:|---:|
| `[M+H]+` | 801,245 | 78.0% |
| `[M+NH4]+` | 70,734 | 6.9% |
| `[M+Na]+` | 64,288 | 6.3% |
| `[M+H-H2O]+` | 49,011 | 4.8% |
| `unassigned` | 26,979 | 2.6% |
| `[M]+` | 9,273 | 0.9% |
| `[M+H-2H2O]+` | 4,070 | 0.4% |
| `[M+K]+` | 1,891 | 0.2% |
| `[M+2Na-H]+` | 91 | 0.0% |
| `[M+CH3CN+H]+` | 90 | 0.0% |
| `[M+CH3OH+H]+` | 35 | 0.0% |

## NEGATIVE adducts  (n = 312,972)

| adduct | count | % of mode |
|---|---:|---:|
| `[M-H]-` | 215,515 | 68.9% |
| `[M+FA-H]-` | 60,473 | 19.3% |
| `[M+Cl]-` | 26,603 | 8.5% |
| `unassigned` | 9,351 | 3.0% |
| `[M+CH3COO]-` | 944 | 0.3% |
| `[M-H-H2O]-` | 86 | 0.0% |

## Machine (instrument-class) variation by adduct

Instrument free-text grouped into classes. Top-3 positive + top-3 negative adducts.

| adduct (mode) | n | Orbitrap/FT | Q-TOF/ToF | Ion Trap | Triple-Quad | Other ionization | Other | Unknown |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `[M+H]+` | 801,245 | 86.2% | 12.3% | 0.1% | 0.4% | 0.0% | 0.0% | 1.0% |
| `[M+NH4]+` | 70,734 | 97.8% | 2.2% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `[M+Na]+` | 64,288 | 84.7% | 13.5% | 0.2% | 0.0% | 0.0% | 0.0% | 1.5% |
| `[M-H]-` | 215,515 | 93.9% | 4.7% | 1.0% | 0.4% | 0.0% | 0.0% | 0.0% |
| `[M+FA-H]-` | 60,473 | 98.0% | 2.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `[M+Cl]-` | 26,603 | 99.8% | 0.2% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

Same, as counts:

| adduct | n | Orbitrap/FT | Q-TOF/ToF | Ion Trap | Triple-Quad | Other ionization | Other | Unknown |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `[M+H]+` | 801,245 | 690,452 | 98,732 | 699 | 2,961 | 0 | 14 | 8,387 |
| `[M+NH4]+` | 70,734 | 69,165 | 1,525 | 13 | 31 | 0 | 0 | 0 |
| `[M+Na]+` | 64,288 | 54,460 | 8,686 | 140 | 20 | 0 | 1 | 981 |
| `[M-H]-` | 215,515 | 202,454 | 10,218 | 2,072 | 771 | 0 | 0 | 0 |
| `[M+FA-H]-` | 60,473 | 59,274 | 1,199 | 0 | 0 | 0 | 0 | 0 |
| `[M+Cl]-` | 26,603 | 26,545 | 57 | 1 | 0 | 0 | 0 | 0 |

## Cross-tab: top-3 adducts x instrument (counts)

| adduct \ instrument | Orbitrap | LC-ESI-Orbitrap | ESI-Orbitrap | Thermo Finnigan Elite Orbitrap_HCD | QTOF |
|---|---:|---:|---:|---:|---:|
| `[M+H]+` | 282,399 | 191,243 | 127,705 | 46,817 | 39,161 |
| `[M+NH4]+` | 8,056 | 57,233 | 3,852 | 0 | 0 |
| `[M+Na]+` | 14,090 | 34,580 | 5,556 | 0 | 2,380 |
| `[M-H]-` | 115,445 | 9,661 | 71,896 | 0 | 0 |
| `[M+FA-H]-` | 48,190 | 1,517 | 9,561 | 0 | 0 |
| `[M+Cl]-` | 23,183 | 849 | 2,504 | 0 | 0 |

