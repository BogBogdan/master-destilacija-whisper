import os
import sys
import numpy as np
from pathlib import Path
from sklearn.cluster import Birch
from sklearn.preprocessing import normalize

# Postavke
DATASET_PATH = Path("./../datasets/dataset_final")
OUTPUT_NPY = "./../results/all_embeddings_2.1_podela_uzoraka_po_glasu.npy"

if __name__ == "__main__":
    # Prikupljanje svih .wav fajlova radi mapiranja na kraju
    wav_files = [str(f) for f in DATASET_PATH.glob("*.wav")]
    
    if not wav_files:
        print(f"GREŠKA: Nema .wav fajlova u folderu {DATASET_PATH.resolve()}")
        sys.exit(1)
        
    # Provera da li imamo sačuvane embeddinge od prošlog puta
    if not os.path.exists(OUTPUT_NPY):
        print("GREŠKA: Ne postoji all_embeddings.npy. Skripta je pukla pre nego što je sačuvala podatke.")
        sys.exit(1)
        
    print("Učitavam postojeće embeddinge iz .npy fajla (Ovo je sačuvano!)...")
    all_embs = np.load(OUTPUT_NPY)
    print(f"Uspešno učitano {all_embs.shape[0]} embeddinga nivoa {all_embs.shape[1]}.")

    # KOSINUSNA UDALJENOST TRIK:
    # BIRCH interno koristi L2 (Euklidsku) udaljenost. Ako normalizujemo vektore 
    # na jediničnu dužinu (L2 norm), Euklidska udaljenost postaje direktno 
    # proporcionalna kosinusnoj udaljenosti!
    print("Normalizacija embeddinga za kosinusnu metriku...")
    all_embs_norm = normalize(all_embs, norm='l2')

    # Pokretanje BIRCH algoritma (Ekstremno brz, ne troši RAM, sam nalazi klastere)
    # threshold=0.3 na normalizovanim vektorima odgovara tvom pređašnjem distance_threshold-u
    print("Pokrećem ekspresno grupisanje preko BIRCH algoritma...")
    
    clustering = Birch(
        threshold=0.7, 
        n_clusters=None
    ).fit(all_embs_norm)

    labels = clustering.labels_
    n_speakers = len(set(labels))
    print(f"\nUSPEH! Detektovano govornika: {n_speakers}")
    
    # Upisivanje rezultata mapiranja
    print("Zapisujem rezultate u speaker_mapping.txt...")
    with open("./../results/speaker_mapping_2.2_grupisanje_uzoraka_po_glasu.txt", "w") as f:
        for path, label in zip(wav_files, labels):
            f.write(f"{path}: {label}\n")
            
    print("Sve je završeno! Rezultati su uspešno upisani u 'speaker_mapping.txt'.")