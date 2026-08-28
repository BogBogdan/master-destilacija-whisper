"""
4.3_test_large_model.py
=======================
Test srpskog Whisper LARGE-V2 modela (učitelja za destilaciju) nad test skupom.

Default model:
    DrishtiSharma/whisper-large-v2-serbian   (fine-tune openai/whisper-large-v2)

Može se zadati i drugi model linkom ili ID-jem:
    python 4.3_test_large_model.py openai/whisper-large-v2
    python 4.3_test_large_model.py https://huggingface.co/DrishtiSharma/whisper-large-v2-serbian

Tok rada (otporan na greške):
    1. PRVO preuzme model (snapshot_download, sa nastavkom i ponovnim pokušajima).
    2. TEK ONDA učita model i pokrene transkripciju.
    3. Prilagođeno za 4 GB VRAM:
         - float16 na GPU + low_cpu_mem_usage,
         - chunk_length_s=30 (dugi audio se cepa, manje memorije),
         - na CUDA OOM automatski pada na CPU (i pri učitavanju i po primeru),
         - svaki primer u try/except — jedna greška ne ruši ceo test,
         - delimičan izveštaj se snima i ako se prekine.
"""

import os
import re
import sys
import json
import pickle
import difflib

import torch
from tqdm import tqdm
from transformers import pipeline

# =====================================================================
#  PODEŠAVANJA
# =====================================================================

# Default model — srpski large-v2 (učitelj). Pregazi argumentom iz komandne linije.
DEFAULT_MODEL = "DrishtiSharma/whisper-large-v2-serbian"

# Kandidati za putanju do pickle test skupa (prvi koji postoji se koristi).
# Tako fajl radi i na ovom i na drugom računaru bez ručne izmene.
PKL_PATH_KANDIDATI = [
    r"C:\Users\bogda\Desktop\master-rad\master-rad\serbian_multi_dataset\pickle\finalna_data_split.pkl",
    os.path.join(os.path.dirname(__file__), "..", "serbian_multi_dataset", "pickle", "finalna_data_split.pkl"),
    r"C:\Users\jovan\Desktop\serbian_multi_dataset\pickle\finalna_data_split.pkl",
]

# Koliko primera testirati (large je spor). None = ceo test skup.
LIMIT = 20

# Koliko puta pokušati preuzimanje pre odustajanja.
MAX_POKUSAJA_DOWNLOAD = 5


# =====================================================================
#  POMOĆNE FUNKCIJE
# =====================================================================

def normalizuj_model_id(link_ili_id: str) -> str:
    """HF link -> čist model ID ('https://huggingface.co/owner/name' -> 'owner/name')."""
    s = link_ili_id.strip().rstrip("/")
    s = re.sub(r"^https?://huggingface\.co/", "", s)
    return s


def nadji_pickle():
    """Vraća prvu postojeću putanju iz liste kandidata, ili None."""
    for p in PKL_PATH_KANDIDATI:
        if p and os.path.exists(p):
            return os.path.abspath(p)
    return None


def je_oom(greska: Exception) -> bool:
    """Prepoznaje CUDA out-of-memory grešku (razne verzije torcha)."""
    if isinstance(greska, getattr(torch.cuda, "OutOfMemoryError", tuple())):
        return True
    return isinstance(greska, RuntimeError) and "out of memory" in str(greska).lower()


def izracunaj_tacnost(original, model_izlaz) -> float:
    """Tačnost kao u 4.2_test.py — čisti interpunkciju i poredi sekvence reči."""
    ref = re.sub(r'[^\w\s]', '', str(original).lower()).split()
    hyp = re.sub(r'[^\w\s]', '', str(model_izlaz).lower()).split()
    if not ref:
        return 0.0
    return difflib.SequenceMatcher(None, ref, hyp).ratio()


def preuzmi_model(model_id: str) -> str:
    """
    Preuzima ceo repo modela PRE pokretanja (sa nastavkom i ponovnim pokušajima).
    Vraća lokalnu putanju do snapshot-a. Ako preuzimanje ne uspe ni iz N pokušaja,
    podiže izuzetak.
    """
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import HfHubHTTPError

    print(f"Preuzimam model '{model_id}' (može potrajati, ~3 GB za large)...")
    poslednja_greska = None
    for pokusaj in range(1, MAX_POKUSAJA_DOWNLOAD + 1):
        try:
            putanja = snapshot_download(
                repo_id=model_id,
                resume_download=True,   # nastavi nedovršeno preuzimanje
            )
            print(f"Model preuzet u: {putanja}")
            return putanja
        except (HfHubHTTPError, OSError, Exception) as e:
            poslednja_greska = e
            print(f"  [pokušaj {pokusaj}/{MAX_POKUSAJA_DOWNLOAD}] Neuspešno preuzimanje: {e}")
            print("  Pokušavam ponovo (preuzimanje se nastavlja odakle je stalo)...")

    raise RuntimeError(f"Preuzimanje modela nije uspelo ni iz {MAX_POKUSAJA_DOWNLOAD} pokušaja: "
                       f"{poslednja_greska}")


def napravi_pipeline(model_putanja: str, na_cpu: bool):
    """ASR pipeline: GPU=float16 (obavezno za large na 4 GB), CPU=float32."""
    if na_cpu or not torch.cuda.is_available():
        print("Učitavam model na CPU (float32) — sporije, ali bez OOM rizika...")
        return pipeline(
            "automatic-speech-recognition",
            model=model_putanja,
            device=-1,
            torch_dtype=torch.float32,
            chunk_length_s=30,
            model_kwargs={"low_cpu_mem_usage": True},
        )

    print("Učitavam model na GPU (float16)...")
    return pipeline(
        "automatic-speech-recognition",
        model=model_putanja,
        device=0,
        torch_dtype=torch.float16,
        chunk_length_s=30,   # cepanje dugog audija -> manja memorija
        model_kwargs={"low_cpu_mem_usage": True},
    )


def snimi_izvestaj(model_id: str, finalni_skor: float, rezultati: list):
    """Snima JSON izveštaj (poziva se i na kraju i pri prekidu)."""
    bezbedno_ime = model_id.replace("/", "__")
    izvestaj = f"izvestaj_{bezbedno_ime}.json"
    with open(izvestaj, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model": model_id,
                "prosecna_tacnost": f"{finalni_skor:.2f}%",
                "broj_primera": len(rezultati),
                "detalji": rezultati,
            },
            f, ensure_ascii=False, indent=4,
        )
    print(f"Izveštaj sačuvan u: {izvestaj}")


# =====================================================================
#  GLAVNA RUTINA
# =====================================================================

def pokreni_test():
    # 1) Model ID iz argumenta ili default-a.
    sirovi = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_MODEL
    model_id = normalizuj_model_id(sirovi)
    print(f"Model koji se testira: {model_id}")

    # 2) Nađi test skup.
    pkl_path = nadji_pickle()
    if pkl_path is None:
        print("Greška: nije pronađen pickle test skup ni na jednoj od kandidat-putanja:")
        for p in PKL_PATH_KANDIDATI:
            print(f"   - {p}")
        print("Izmeni PKL_PATH_KANDIDATI na vrhu fajla.")
        return
    print(f"Koristim test skup: {pkl_path}")

    # 3) PRVO preuzmi model (otporno na prekide veze).
    try:
        model_putanja = preuzmi_model(model_id)
    except Exception as e:
        print(f"Prekidam: {e}")
        return

    # 4) Učitavanje modela uz CUDA OOM fallback na CPU.
    try:
        pipe = napravi_pipeline(model_putanja, na_cpu=False)
    except Exception as e:
        if je_oom(e):
            print("\n[OOM] Nema dovoljno VRAM-a za učitavanje. Prebacujem na CPU...\n")
            torch.cuda.empty_cache()
            pipe = napravi_pipeline(model_putanja, na_cpu=True)
        else:
            print(f"Greška pri učitavanju modela: {e}")
            return

    # 5) Učitavanje test skupa.
    with open(pkl_path, "rb") as f:
        podaci = pickle.load(f)
    sve_putanje = podaci["X_test"]
    sve_recenice = podaci["y_test"]

    if LIMIT is not None:
        sve_putanje = sve_putanje[:LIMIT]
        sve_recenice = sve_recenice[:LIMIT]

    rezultati = []
    ukupna_tacnost = 0.0
    print(f"Pokrećem testiranje nad {len(sve_putanje)} primera...")

    try:
        for i in tqdm(range(len(sve_putanje))):
            try:
                audio_putanja = sve_putanje[i]
                tacan_tekst = sve_recenice[i]

                result = pipe(
                    audio_putanja,
                    generate_kwargs={"language": "serbian", "task": "transcribe"},
                )
                dobijeni_tekst = result["text"].strip()

                skor = izracunaj_tacnost(tacan_tekst, dobijeni_tekst)
                ukupna_tacnost += skor
                rezultati.append({
                    "original": tacan_tekst,
                    "model": dobijeni_tekst,
                    "skor": round(skor * 100, 2),
                })
            except Exception as e:
                if je_oom(e):
                    print(f"\n[OOM] Primer {i} prevelik za VRAM, preskačem.")
                    torch.cuda.empty_cache()
                else:
                    print(f"\nPreskačem primer {i} zbog greške: {e}")
    except KeyboardInterrupt:
        print("\nPrekinuto ručno — snimam delimičan izveštaj...")

    # 6) Rezultat + izveštaj (snima se i pri prekidu).
    finalni_skor = (ukupna_tacnost / len(rezultati)) * 100 if rezultati else 0.0
    print("\n" + "=" * 40)
    print(f"MODEL: {model_id}")
    print(f"REZULTAT: {finalni_skor:.2f}% tačnosti  ({len(rezultati)} primera)")
    print("=" * 40)
    snimi_izvestaj(model_id, finalni_skor, rezultati)


if __name__ == "__main__":
    pokreni_test()
