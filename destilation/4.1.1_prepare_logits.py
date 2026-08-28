"""
PROGRAM 4.1.1 — Priprema manifesta runde iz kešovanih logita bazena
====================================================================
Pokreće se pre svakog treninga (4.2), umesto 4.1_extract_logits.py.

Šta radi:
  1. Učitava pkl fajl runde (audio putanje + transkripti).
  2. Za svaki uzorak traži već sačuvan .safetensors fajl u logiti/bazen/
     po UID-ju (ime wav fajla bez ekstenzije).
  3. Automatski filtrira i preskače uzorke kojima nedostaju logiti.
  4. Gradi manifest koji 4.2_train_distill.py direktno koristi.

Nema pokretanja učitelja. Nema GPU-a. Završava za par sekundi.

Pokretanje:
  python 4.1.1_prepare_logits.py \
      --runda 1 \
      --pkl  ../final_error_relearning/podaci/runda1.pkl \
      --bazen ../final_error_relearning/podaci/logiti/bazen \
      --izlaz ../final_error_relearning/podaci/logiti/runda1
"""

import argparse
import os
import pickle
import sys

from tqdm import tqdm


def uid_iz_putanje(p: str) -> str:
    return os.path.splitext(os.path.basename(str(p).replace("\\", "/")))[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runda", type=int, required=True, help="Broj runde (npr. 1)")
    ap.add_argument("--pkl",   required=True, help="Putanja do rundaX.pkl")
    ap.add_argument("--bazen", required=True, help="Folder sa kešovanim logitima bazena")
    ap.add_argument("--izlaz", required=True, help="Folder gde se upisuje manifest runde")
    args = ap.parse_args()

    print(f"=== 4.1.1 Priprema logita za Rundu {args.runda} ===")
    print(f"  pkl:   {args.pkl}")
    print(f"  bazen: {args.bazen}")
    print(f"  izlaz: {args.izlaz}")

    # ----------------------------------------------------------------
    # 1. Učitaj rundu
    # ----------------------------------------------------------------
    with open(args.pkl, "rb") as f:
        podaci = pickle.load(f)

    paths     = podaci["X_train"]
    sentences = podaci["y_train"]
    print(f"  Uzoraka u rundi (originalno): {len(paths)}")

    # ----------------------------------------------------------------
    # 2. Filtriraj i za svaki uzorak pronađi keširani logit po UID-ju
    # ----------------------------------------------------------------
    os.makedirs(args.izlaz, exist_ok=True)

    manifest = {}
    novi_paths = []
    novi_sentences = []
    nedostaje = []

    for p, s in zip(paths, sentences):
        uid   = uid_iz_putanje(p)
        fpath = os.path.join(args.bazen, f"{uid}.safetensors")

        if not os.path.exists(fpath):
            nedostaje.append(uid)
            continue
        
        novi_paths.append(p)
        novi_sentences.append(s)

    # Ažuriramo podatke da odgovaraju samo onima koji imaju logite
    podaci["X_train"] = novi_paths
    podaci["y_train"] = novi_sentences

    for i, (p, s) in enumerate(tqdm(zip(novi_paths, novi_sentences), total=len(novi_paths),
                                       desc="Mapiranje logita")):
        uid   = uid_iz_putanje(p)
        fpath = os.path.join(args.bazen, f"{uid}.safetensors")

        manifest[i] = {
            "audio_path":  str(p).replace("\\", os.sep),
            "sentence":    s,
            "logits_file": fpath,
        }

    # ----------------------------------------------------------------
    # 3. Snimi manifest i ažurirani pkl
    # ----------------------------------------------------------------
    manifest_path = os.path.join(args.izlaz, "train_manifest.pkl")
    with open(manifest_path, "wb") as f:
        pickle.dump(manifest, f)

    with open(args.pkl, "wb") as f:
        pickle.dump(podaci, f)

    print(f"\n  Manifest sačuvan: {manifest_path}")
    print(f"  Mapiranih: {len(manifest)} / {len(paths)} (Preskočeno nedostajućih: {len(nedostaje)})")

    if nedostaje:
        print(f"  [INFO] Automatski ignorisano nedostajućih primeraka: {len(nedostaje)}")
    else:
        print(f"  Sve je pokriveno — spreman za 4.2_train_distill.py!")

    print(f"\nSledece:")
    print(f"  LOGITS_DIR={args.izlaz} EPOCHS=2 python 4.2_train_distill.py")


if __name__ == "__main__":
    main()