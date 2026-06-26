# AllPairs — data artifacts (deposit on Zenodo; not in git)

All paths are under `NearestNeigh/results_mol_nn/` in the source workspace.
Total ≈ 14 GB. SHA256 to be added at deposit time.

| file | size | description |
|---|---:|---|
| `allpairs_metadata.pkl` | 0.30 GB | list of 1,341,054 dicts: `spec_id, source_library, smiles, canonical_smiles, instrument, ionization_mode, collision_energy, precursor_mz, fp_idx`. Row order matches the embedding index. |
| `allpairs_dreams_spec_emb.npy` | 5.49 GB | `(1341054, 1024)` float32, L2-normalized DreaMS spectrum embeddings (all 7 sources). |
| `allpairs_dreams_spec.faiss` | 5.49 GB | FAISS `IndexFlatIP` over the embeddings (cosine NN via inner product). |
| `allpairs_dreams_index_map.pkl` | 0.08 GB | list of `(source_library, spec_id)` per embedding row, for traceability. |
| `allpairs_binned_spec.npz` | 0.24 GB | sparse CSR binned spectra (all 1,341,054). |
| `allpairs_phase0_GNPS.pkl` | 1.16 GB | raw per-spectrum peak lists, GNPS. |
| `allpairs_phase0_NIST23.pkl` | 0.54 GB | raw peak lists, NIST23 (licensed — confirm redistribution terms before deposit). |
| `allpairs_phase0_MSNLib.pkl` | 0.28 GB | raw peak lists, MSNLib. |
| `allpairs_phase0_MSGym-train.pkl` | 0.10 GB | raw peak lists, MassSpecGym-train v1.0. |
| `allpairs_phase0_MSGym-val.pkl` | 0.01 GB | raw peak lists, MassSpecGym-val v1.0. |
| `allpairs_phase0_CANOPUS.pkl` | 0.05 GB | raw peak lists, CANOPUS. |
| `allpairs_phase0_MoNA.pkl` | 0.03 GB | raw peak lists, MoNA ([M+H]+ subset). |

## Licensing note
GNPS, MoNA, CANOPUS, MassSpecGym are open. **NIST23 is a commercial/licensed library** —
do not redistribute its raw peaks publicly; either omit `allpairs_phase0_NIST23.pkl` from the
public deposit or release only derived embeddings if the license permits.
