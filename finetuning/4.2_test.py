import torch
import json
import os
import re
import difflib
import pickle
from tqdm import tqdm
from transformers import pipeline

# PODEŠAVANJA
# Putanje su relativne u odnosu na ovaj direktorijum (kao u 4.1_train.py),
# a mogu se zadati i spolja preko promenljivih okruženja.
PKL_TEST_PATH = os.environ.get(
    "PKL_DATASET_PATH", "./../serbian_multi_dataset/pickle/finalna_data_split.pkl")
MODEL_PATH = os.environ.get("MODEL_PATH", "./whisper-tiny-serbian-stt")

def izracunaj_tacnost(original, model_izlaz):
    # Whisper obično dodaje interpunkciju, pa je čistimo za upoređivanje
    ref = re.sub(r'[^\w\s]', '', str(original).lower()).split()
    hyp = re.sub(r'[^\w\s]', '', str(model_izlaz).lower()).split()
    if not ref: return 0
    return difflib.SequenceMatcher(None, ref, hyp).ratio()

def pokreni_test_nad_modelom():
    if not os.path.exists(PKL_TEST_PATH):
        print(f"Greška: Pickle fajl nije na {PKL_TEST_PATH}")
        return

    print("Učitavam naš istrenirani model...")
    # Koristimo naš lokalni model
    pipe = pipeline(
        "automatic-speech-recognition",
        model=MODEL_PATH,
        device=0 if torch.cuda.is_available() else -1
    )
    
    print(f"Učitavam test set iz: {PKL_TEST_PATH}...")
    with open(PKL_TEST_PATH, "rb") as f:
        podaci = pickle.load(f)
    
    # Koristimo X_test i y_test iz tvog pickle fajla
    sve_putanje = podaci["X_test"]
    sve_recenice = podaci["y_test"]

    rezultati = []
    ukupna_tacnost = 0

    print(f"Pokrećem testiranje nad {len(sve_putanje)} primera...")

    for i in tqdm(range(len(sve_putanje))):
        try:
            audio_putanja = sve_putanje[i]
            tacan_tekst = sve_recenice[i]

            # Transkripcija modelom
            result = pipe(audio_putanja, generate_kwargs={"language": "serbian", "task": "transcribe"})
            dobijeni_tekst = result["text"].strip()

            skor = izracunaj_tacnost(tacan_tekst, dobijeni_tekst)
            ukupna_tacnost += skor

            rezultati.append({
                "original": tacan_tekst,
                "model": dobijeni_tekst,
                "skor": round(skor * 100, 2)
            })
        except Exception as e:
            print(f"\nPreskačem primer {i} zbog greške: {e}")

    finalni_skor = (ukupna_tacnost / len(rezultati)) * 100 if rezultati else 0
    print("\n" + "="*40)
    print(f"REZULTAT: {finalni_skor:.2f}% tačnosti")
    print("="*40)

    with open("konacni_izvestaj.json", "w", encoding="utf-8") as f:
        json.dump({"prosecna_tacnost": f"{finalni_skor:.2f}%", "detalji": rezultati}, f, ensure_ascii=False, indent=4)

if __name__ == "__main__":
    pokreni_test_nad_modelom()