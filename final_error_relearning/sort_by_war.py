"""
Ucitava finalni pickle split, spaja train + train_extra i grupise ih po
stratifikaciji koju vec imamo sacuvanu (speaker_mapping iz 2.2 grupisanja po glasu).

Nista se ne cuva na disk - samo ispis broja klastera i koliko uzoraka
svaki klaster ima, sa kojim podacima (iz kog skupa i primer uzorka).
"""

import os
import sys
import pickle
from collections import Counter, defaultdict

# Windows konzola ume da pukne na nasim slovima (cp1252)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE = os.path.dirname(os.path.abspath(__file__))

PICKLE_PATH = os.path.join(BASE, "..", "serbian_multi_dataset", "pickle", "finalna_data_split.pkl")
MAPPING_PATH = os.path.join(BASE, "..", "results", "speaker_mapping_2.2_grupisanje_uzoraka_po_glasu.txt")

# Koje skupove spajamo i grupisemo
SKUPOVI = ["train", "train_extra"]


def ime_fajla(putanja):
    """Vraca cisto ime .wav fajla (mapiranje je pravljeno pre premestanja foldera)."""
    return os.path.basename(putanja.replace("\\", "/"))


def ucitaj_pickle(path):
    with open(path, "rb") as f:
        data = pickle.load(f)

    print("=" * 70)
    print(" UCITAN PICKLE:", os.path.normpath(path))
    print("=" * 70)
    for k in data:
        print(f"  {k:<16} {len(data[k])} elemenata")
    return data


def ucitaj_stratifikaciju(path):
    """speaker_mapping.txt -> {ime_wav_fajla: id_klastera}"""
    mapa = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if ":" not in line:
                continue
            putanja, klaster = line.rsplit(":", 1)
            mapa[ime_fajla(putanja)] = klaster.strip()

    print("\n" + "=" * 70)
    print(" UCITANA STRATIFIKACIJA (sacuvani podaci o govornicima)")
    print("=" * 70)
    print(f"  Fajl:            {os.path.normpath(path)}")
    print(f"  Zapisa u mapi:   {len(mapa)}")
    print(f"  Razlicitih ID-a: {len(set(mapa.values()))}")
    return mapa


def main():
    data = ucitaj_pickle(PICKLE_PATH)
    mapa = ucitaj_stratifikaciju(MAPPING_PATH)

    # 1) Spajanje svih uzoraka iz train i train_extra
    uzorci = []  # (wav_putanja, tekst, iz_kog_skupa)
    for skup in SKUPOVI:
        X, y = data[f"X_{skup}"], data[f"y_{skup}"]
        if len(X) != len(y):
            print(f"KRITICNA GRESKA: X_{skup} i y_{skup} nisu iste duzine!")
            sys.exit(1)
        uzorci.extend((x, t, skup) for x, t in zip(X, y))

    print("\n" + "=" * 70)
    print(" SPOJENI PODACI ZA GRUPISANJE")
    print("=" * 70)
    for skup in SKUPOVI:
        print(f"  {skup:<12} {len(data['X_' + skup])} uzoraka")
    print(f"  {'UKUPNO':<12} {len(uzorci)} uzoraka")

    # 2) Podela po stratifikaciji (klasteru govornika)
    klasteri = defaultdict(list)
    bez_mapiranja = []

    for wav, tekst, skup in uzorci:
        kljuc = ime_fajla(wav)
        if kljuc in mapa:
            klasteri[mapa[kljuc]].append((wav, tekst, skup))
        else:
            bez_mapiranja.append((wav, tekst, skup))

    # 3) Ispis: broj klastera i koliko uzoraka svaki ima
    print("\n" + "=" * 70)
    print(" PODELA PO STRATIFIKACIJI (klaster govornika)")
    print("=" * 70)
    print(f"  Broj klastera:          {len(klasteri)}")
    print(f"  Uzoraka rasporedjeno:   {sum(len(v) for v in klasteri.values())}")
    print(f"  Bez mapiranja:          {len(bez_mapiranja)}")

    print("\n" + "-" * 70)
    print(f"{'KLASTER':<10}{'UKUPNO':>9}" + "".join(f"{s.upper():>14}" for s in SKUPOVI) + "   PRIMER")
    print("-" * 70)

    poredak = sorted(klasteri.items(), key=lambda kv: len(kv[1]), reverse=True)
    for klaster, stavke in poredak:
        po_skupu = Counter(s for _, _, s in stavke)
        primer = ime_fajla(stavke[0][0])
        red = f"{klaster:<10}{len(stavke):>9}"
        red += "".join(f"{po_skupu.get(s, 0):>14}" for s in SKUPOVI)
        print(f"{red}   {primer}")

    # 4) Kratka statistika o velicinama klastera
    velicine = [len(v) for v in klasteri.values()]
    if velicine:
        velicine_sort = sorted(velicine)
        sredina = velicine_sort[len(velicine_sort) // 2]
        print("-" * 70)
        print(f"  Najveci klaster:  {max(velicine)} uzoraka")
        print(f"  Najmanji klaster: {min(velicine)} uzoraka")
        print(f"  Prosek:           {sum(velicine) / len(velicine):.1f} uzoraka")
        print(f"  Medijana:         {sredina} uzoraka")
        print(f"  Klastera sa < 10 uzoraka: {sum(1 for v in velicine if v < 10)}")

    # 5) Primer sadrzaja najveceg klastera - da se vidi sa kojim podacima radimo
    if poredak:
        najveci, stavke = poredak[0]
        print("\n" + "=" * 70)
        print(f" PRIMER PODATAKA IZ NAJVECEG KLASTERA ({najveci}, {len(stavke)} uzoraka)")
        print("=" * 70)
        for wav, tekst, skup in stavke[:3]:
            print(f"  [{skup}] {os.path.normpath(wav)}")
            print(f"      -> {tekst[:100]}{'...' if len(tekst) > 100 else ''}")

    if bez_mapiranja:
        print("\n" + "=" * 70)
        print(f" UZORCI BEZ KLASTERA U MAPI ({len(bez_mapiranja)})")
        print("=" * 70)
        for wav, _, skup in bez_mapiranja[:10]:
            print(f"  [{skup}] {os.path.normpath(wav)}")
        if len(bez_mapiranja) > 10:
            print(f"  ... i jos {len(bez_mapiranja) - 10}")

    print("\nGotovo - nista nije sacuvano na disk (samo ispis).")


if __name__ == "__main__":
    main()
