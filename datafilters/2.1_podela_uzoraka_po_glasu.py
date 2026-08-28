import os
import sys
import shutil

os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import torch
import soundfile as sf
import numpy as np
from pathlib import Path
from speechbrain.inference.speaker import SpeakerRecognition
from speechbrain.dataio.batch import PaddedBatch

# SIGURNE POSTAVKE: Smanjen batch da ne guši RAM, ređi ispis
DATASET_PATH = Path("./../datasets/dataset_final")
OUTPUT_NPY = "./../results/all_embeddings_2.1_podela_uzoraka_po_glasu.npy"
BATCH_SIZE = 8  # Spušteno na 8 radi stabilnosti sistema

def get_embeddings(file_list):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"DEBUG: Koristim uređaj: {device}")
    
    if os.path.exists("tmp"):
        try:
            shutil.rmtree("tmp")
        except Exception:
            pass
            
    try:
        verification = SpeakerRecognition.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb", 
            savedir="tmp",
            run_opts={"device": device}
        )
    except Exception as e:
        print(f"DEBUG: GREŠKA: {e}")
        sys.exit(1)
    
    embeddings = []
    
    for i in range(0, len(file_list), BATCH_SIZE):
        batch_paths = file_list[i:i+BATCH_SIZE]
        batch_tensors = []
        
        for path in batch_paths:
            try:
                data, sr = sf.read(path)
                signal = torch.tensor(data, dtype=torch.float32)
                if len(signal.shape) > 1 and signal.shape[1] > 1:
                    signal = torch.mean(signal, dim=1)
                batch_tensors.append(signal)
            except Exception:
                continue
        
        if not batch_tensors:
            continue
            
        padded_batch = PaddedBatch([{"id": str(idx), "sig": sig} for idx, sig in enumerate(batch_tensors)])
        wavs, wav_lens = padded_batch.sig
        wavs = wavs.to(device)
        wav_lens = wav_lens.to(device)
        
        with torch.no_grad():
            embs = verification.encode_batch(wavs, wav_lens)
            embs = embs.squeeze(dim=1).cpu().numpy()
            
        embeddings.append(embs)
        
        # Ispisuje se tek na svakih 400 fajlova da VS Code ne bi zablokirao
        processed_count = i + len(batch_paths)
        if processed_count % 400 == 0 or processed_count == len(file_list):
            print(f"Napredak: Obrađeno {processed_count}/{len(file_list)} fajlova...")
        
    if not embeddings:
        print("Greška: Nijedan fajl nije procesiran.")
        sys.exit(1)
        
    return np.concatenate(embeddings, axis=0)

if __name__ == "__main__":
    wav_files = [str(f) for f in DATASET_PATH.glob("*.wav")]
    
    if not wav_files:
        sys.exit(1)
        
    if not os.path.exists(OUTPUT_NPY):
        print(f"Pronađeno {len(wav_files)} fajlova. Pokrećem ekstrakciju...")
        all_embs = get_embeddings(wav_files)
        np.save(OUTPUT_NPY, all_embs)
    else:
        all_embs = np.load(OUTPUT_NPY)

    print("Ekstrakcija gotova. Potrebno je pokrenuti grupisanje")
