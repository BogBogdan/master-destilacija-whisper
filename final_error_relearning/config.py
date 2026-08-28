"""
config.py — sva podesavanja na jednom mestu
===========================================
"""

import os

BASE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(BASE, ".."))
IZLAZ = os.path.join(BASE, "podaci")


# =====================================================================
#  ULAZ
# =====================================================================

PKL = os.path.join(REPO, "serbian_multi_dataset", "pickle", "finalna_data_split.pkl")
SPEAKER_MAP = os.path.join(REPO, "results", "speaker_mapping_2.2_grupisanje_uzoraka_po_glasu.txt")

# JEDAN BAZEN. Podela na train i train_extra je samo trag pocetnog nasumicnog
# deljenja i dalje nema znacenje — svake runde se train pravi iznova iz celog
# bazena, pa nema ni "ground truth" ni "pseudo" kolone.
BAZEN = ["train", "train_extra"]

# Audio: putanje u pickle-u su "./../datasets/dataset_final\uzorak_x.wav",
# razresavaju se po imenu foldera + basename-u (kao u destilation/test_distilled.py).
DATASET_ROOT = os.environ.get("DATASET_ROOT", os.path.join(REPO, "..", "datasets"))
SR = 16000


# =====================================================================
#  MODELI
# =====================================================================

UCITELJ = os.environ.get("TEACHER_MODEL_ID", "Sagicc/whisper-large-v3-sr-combined")
UCENIK = os.environ.get("STUDENT_MODEL_DIR",
                        os.path.join(REPO, "destilation", "whisper-tiny-distilled-serbian"))
JEZIK = "serbian"
ZADATAK = "transcribe"
BATCH = 8
MAX_NEW_TOKENS = 200


# =====================================================================
#  FILTER LABELA (korak 1)
# =====================================================================
# Labele nisu rucno proverene, pa se filtrira ceo bazen.

MAX_PONAVLJANJE_NGRAMA = 5        # isti n-gram >= 3 puta uzastopno = petlja
NGRAM_DUZINE = (2, 3, 4, 5)
MIN_RECI = 3

# Fizicke granice (ne zavise od distribucije).
MIN_TRAJANJE = 0.6
MAX_TRAJANJE = 30.0
APS_MIN_ZNAK_SEK = 0.5
APS_MAX_ZNAK_SEK = 35.0



N_RUCNI_PREGLED = 40              # koliko najgorih ide u fajl za rucni pregled


# =====================================================================
#  SASTAV RUNDE, PO GOVORNIKU (korak 2)
# =====================================================================
# Svake runde se train pravi iznova. Pravilo po govorniku:
#
#   <  500 uzoraka  ->  idu SVI, ali izmenjeni (brzina, sum, eho, SpecAugment),
#                       da model ne nabuba bas te snimke napamet
#   >= 500 uzoraka  ->  uzima se 500:  70% onih koje ZNA (najnizi WER)
#                                    + 30% LOSIH        (najvisi WER)
#
# Runda 1 je sve nasumicno — jos nema merenja.

PO_GOVORNIKU = 500
UDEO_DOBRIH = 0.70                # 350 od 500
UDEO_LOSIH = 0.30                 # 150 od 500

BROJ_RUNDI = 4
EPOHA_PO_RUNDI = 2                # informativno, koristi se u treningu
TOP_K = 50                        # informativno: distill_utils.TOP_K


# =====================================================================
#  AUGMENTACIJA — jacina zavisi od toga koliko je puta uzorak vec vidjen
# =====================================================================
# Evidencija je u podaci/videno.json. Jacina:
#
#     j = min(1, koliko_puta_vidjen / JACINA_MAX_VIDENO)
#
#     0 puta -> j = 0.00  nov uzorak, ulazi CIST
#     1 put  -> j = 0.33  blaga izmena
#     2 puta -> j = 0.67  jaca
#     3+     -> j = 1.00  puna
#
# Svi parametri se izvuku nasumicno pa pomnoze sa j, tako da kod j = 0 sve
# ispada u nulu bez ijednog "if"-a.

SEED = 42                         # seed runde = SEED + 1000 * runda
JACINA_MAX_VIDENO = 3

# --- na talasnom obliku (upisuje se u wav) ---
BRZINE = (0.9, 0.95, 1.0, 1.05, 1.1)   # slab efekat na tiny, ali ne smeta
SNR_SUMA = (8.0, 25.0)                 # jak efekat
P_SUM = 0.7
RT60 = (0.15, 0.6)                     # jak efekat
P_REVERB = 0.5

# --- na mel karakteristikama (ide u manifest kao specifikacija) ---
# Whisper mel je uvek 80 x 3000, dopunjen do 30 s, pa promena trajanja malo
# menja ono sto model vidi. Ono sto ga stvarno pomera je maskiranje mela i
# savijanje frekvencijske ose (VTLP) — isti snimak zvuci kao drugi govornik.
VTLP = (0.9, 1.1)                 # koeficijent savijanja frekvencijske ose
VTLP_PRELOM = 0.8                 # do kog dela mel ose ide linearno
SPECAUG_FREQ_MASKI = 2
SPECAUG_FREQ_SIRINA = 12          # max sirina po mel binovima (od 80)
SPECAUG_TIME_MASKI = 2
SPECAUG_TIME_UDEO = 0.05          # max sirina po vremenu, kao udeo trajanja


# =====================================================================
#  DIJAGNOSTIKA (korak 3)
# =====================================================================

# Prag normalizovane Levenshtein distance nad nizom glasova:
# <= 0.3 fonetski blisko (akustika), > 0.3 daleko.
PRAG_FONETSKI = 0.30

# Insertion se racuna kao halucinacija ako je hipoteza u petlji ili ako
# u snimku ima puno tisine.
PRAG_TISINE = 0.45                # udeo tihih okvira
SNR_BINOVI = (0, 5, 10, 15, 20, 25, 30, 99)
