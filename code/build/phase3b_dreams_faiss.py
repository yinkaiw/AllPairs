"""Phase 3b — re-encode the BIG (all-6-source) AllPairs corpus with DreaMS.

Inputs:
  - results_mol_nn/allpairs_metadata.pkl              (655,280 rows: per-row {spec_id, source_library, ...})
  - results_mol_nn/allpairs_phase0_{SRC}.pkl          (per-source raw peak lists)

Process:
  - Build (source_library, spec_id) -> peaks lookup from phase 0 pkls.
  - Walk allpairs_metadata.pkl in order; encode each row's peaks with DreaMS (top-60 peaks, mean-pool, L2-norm) in batches on GPU.
  - Save (N, 1024) float32 matrix + IndexFlatIP FAISS.

Outputs:
  - results_mol_nn/allpairs_dreams_spec_emb.npy       (655,280, 1024) float32, L2-normalized
  - results_mol_nn/allpairs_dreams_spec.faiss         IndexFlatIP over the above
  - results_mol_nn/allpairs_dreams_index_map.pkl      list of (source_library, spec_id) per row, for traceability
"""
import os, sys, pickle, time
import numpy as np

NN  = '/cluster/tufts/hassounlab/yiwan01/NearestNeigh'
OUT = f'{NN}/results_mol_nn'
DREAMS_CKPT = '/cluster/tufts/hassounlab/yiwan01/SpecBridge/data/ssl_model.ckpt'
N_PEAKS = 60
BATCH = 256

SOURCES = ['MSGym-train', 'MSGym-val', 'MSNLib', 'NIST23', 'CANOPUS', 'MoNA', 'GNPS']  # GNPS added: AllPairs = ALL sources


def build_peak_lookup():
    """Build {(source_library, spec_id) -> peaks np.ndarray} from all phase 0 pkls."""
    lookup = {}
    for src in SOURCES:
        p = f'{OUT}/allpairs_phase0_{src}.pkl'
        print(f'[lookup] loading {os.path.basename(p)} ...', flush=True)
        t = time.time()
        with open(p, 'rb') as f:
            rows = pickle.load(f)
        n_before = len(lookup)
        for r in rows:
            key = (r['source_library'], r['spec_id'])
            # First-wins (phase 1 dedup ordering is source-priority, so same key in higher-priority source should already be present)
            if key not in lookup:
                lookup[key] = r['peaks']
        print(f'  {src}: {len(rows):,} rows -> +{len(lookup)-n_before:,} new keys (lookup now {len(lookup):,})  {time.time()-t:.1f}s', flush=True)
    return lookup


def encode_dreams(metadata, peak_lookup, dreams, device, batch=BATCH):
    import torch
    N = len(metadata)
    emb = np.zeros((N, 1024), dtype=np.float32)
    missing = 0
    t0 = time.time()
    for i in range(0, N, batch):
        chunk = metadata[i:i+batch]
        B = len(chunk)
        spec_in = np.zeros((B, N_PEAKS, 2), dtype=np.float32)
        m_arr = np.zeros((B, N_PEAKS), dtype=np.float32)
        for j, r in enumerate(chunk):
            key = (r['source_library'], r['spec_id'])
            peaks = peak_lookup.get(key)
            if peaks is None or len(peaks) == 0:
                missing += 1
                continue
            mz = peaks[:, 0].astype(np.float32)
            inten = peaks[:, 1].astype(np.float32)
            if inten.max() > 0:
                inten = inten / inten.max()
            top_n = min(N_PEAKS, len(mz))
            order = np.argsort(inten)[::-1][:top_n]
            spec_in[j, :top_n, 0] = mz[order]
            spec_in[j, :top_n, 1] = inten[order]
            m_arr[j, :top_n] = 1.0
        spec_t = torch.from_numpy(spec_in).to(device)
        with torch.no_grad():
            out = dreams(spec_t)
        out_np = out.cpu().float().numpy()
        denom = m_arr.sum(axis=1, keepdims=True).clip(min=1)
        pool_b = (out_np * m_arr[..., None]).sum(axis=1) / denom
        norms = np.linalg.norm(pool_b, axis=1, keepdims=True).clip(min=1e-12)
        emb[i:i+B] = (pool_b / norms).astype(np.float32)
        if (i // batch) % 50 == 0:
            elapsed = time.time() - t0
            rate = (i + B) / max(elapsed, 1e-3)
            eta = (N - i - B) / max(rate, 1e-3)
            print(f'  [{i+B:>7,}/{N:,}]  rate={rate:.0f} spec/s  ETA={eta/60:.1f} min  missing={missing}', flush=True)
    print(f'  done: {N:,} encoded, {missing} missing peaks (used zero embedding)', flush=True)
    return emb, missing


def main():
    t_all = time.time()
    print('=' * 72)
    print('Phase 3b — DreaMS-encode the BIG AllPairs corpus (655K rows)')
    print('=' * 72, flush=True)

    print('\n[load] allpairs_metadata.pkl ...', flush=True)
    with open(f'{OUT}/allpairs_metadata.pkl', 'rb') as f:
        meta = pickle.load(f)
    N = len(meta)
    print(f'  N = {N:,}', flush=True)

    print('\n[build] (source, spec_id) -> peaks lookup ...', flush=True)
    lookup = build_peak_lookup()
    print(f'  total lookup keys: {len(lookup):,}', flush=True)

    print('\n[load] DreaMS encoder ...', flush=True)
    sys.path.insert(0, '/cluster/tufts/hassounlab/yiwan01/SpecBridge')
    sys.path.insert(0, '/cluster/tufts/hassounlab/yiwan01/SpecBridge/DreaMS')
    import torch
    from specbridge.adapters.dreams_adapter import load_dreams_encoder
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'  device: {device}', flush=True)
    dreams = load_dreams_encoder(dreams_ckpt=DREAMS_CKPT, n_highest_peaks=N_PEAKS)
    dreams = dreams.to(device).eval()
    print('  encoder loaded', flush=True)

    print(f'\n[encode] {N:,} rows  batch={BATCH} ...', flush=True)
    emb, missing = encode_dreams(meta, lookup, dreams, device, batch=BATCH)

    print('\n[save] embeddings + index_map ...', flush=True)
    np.save(f'{OUT}/allpairs_dreams_spec_emb.npy', emb)
    with open(f'{OUT}/allpairs_dreams_index_map.pkl', 'wb') as f:
        pickle.dump([(r['source_library'], r['spec_id']) for r in meta], f)
    print(f'  saved: allpairs_dreams_spec_emb.npy  ({emb.nbytes/1e9:.2f} GB)', flush=True)

    print('\n[faiss] building IndexFlatIP ...', flush=True)
    import faiss
    idx = faiss.IndexFlatIP(emb.shape[1])
    idx.add(emb)
    faiss.write_index(idx, f'{OUT}/allpairs_dreams_spec.faiss')
    print(f'  saved: allpairs_dreams_spec.faiss  ({os.path.getsize(f"{OUT}/allpairs_dreams_spec.faiss")/1e9:.2f} GB)', flush=True)

    print('\n[sanity] random 100-query self-match ...', flush=True)
    rng = np.random.default_rng(0)
    sample = rng.choice(N, 100, replace=False)
    D, I = idx.search(emb[sample], 1)
    correct = int((I[:, 0] == sample).sum())
    cos_at_1 = float(D[:, 0].mean())
    print(f'  self-match top-1 correct = {correct}/100, mean cos = {cos_at_1:.4f}', flush=True)

    elapsed = (time.time() - t_all) / 60
    print(f'\n=== ALL DONE  elapsed {elapsed:.1f} min  missing={missing} ===', flush=True)


if __name__ == '__main__':
    main()
