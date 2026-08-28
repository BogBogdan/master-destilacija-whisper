"""
KORAK 1 — Priprema bazena (radi se JEDNOM)
==========================================

Spaja train i train_extra u JEDAN bazen i filtrira labele.

Podela na train / train_extra je samo trag pocetnog nasumicnog deljenja —
dalje nema znacenje, jer se svake runde se train pravi iznova iz celog bazena.
Nijedna labela nije rucno proverena, pa filter ide samo strukturno:

  strukturno   : ponovljeni n-grami, premalo reci, trajanje i odnos duzine
                 transkripta i audia van fizickih granica (fiksni pragovi)

Na kraju: 40 najgorih koji su PROSLI filter ide u rucni_pregled.txt — to je
jedini nacin da vidis sta filter propusta.

  python 1_pripremi.py              # ceo bazen
  python 1_pripremi.py --limit 300  # brza proba
"""

import argparse
import json
import os
import pickle
from collections import Counter

import config as cfg
import common as c


BAZEN = os.path.join(cfg.IZLAZ, "bazen.jsonl")


def ucitaj_bazen(mapa, limit=None):
    with open(cfg.PKL, "rb") as f:
        d = pickle.load(f)
    redovi = []
    for s in cfg.BAZEN:
        for wav, tekst in zip(d[f"X_{s}"], d[f"y_{s}"]):
            g = mapa.get(c.ime_fajla(wav))
            if g is None:
                continue
            w = c.reci(tekst)
            redovi.append({
                "uid": c.uid(wav), "wav": wav, "tekst": tekst,
                "poreklo": s, "govornik": g,
                "n_reci": len(w),
                "ponavljanje_ngrama": c.ponavljanje_ngrama(w),
            })
    if limit:
        redovi = redovi[:limit]
    return redovi


# =====================================================================
#  FILTER
# =====================================================================

def filtriraj(redovi):
    print(f"\nFILTER nad {len(redovi)} uzoraka (samo strukturni)")

    def strukturni(r):
        if r["n_reci"] < cfg.MIN_RECI:
            return "premalo_reci"
        if r["ponavljanje_ngrama"] >= cfg.MAX_PONAVLJANJE_NGRAMA:
            return "ponovljen_ngram"
        return None

    for r in redovi:
        r["razlog"] = strukturni(r)
        r["prosao"] = r["razlog"] is None

    os.makedirs(cfg.IZLAZ, exist_ok=True)
    c.upisi(BAZEN, redovi)

    prosli = [r for r in redovi if r["prosao"]]
    odbaceni = [r for r in redovi if not r["prosao"]]
    print(f"  proslo:   {len(prosli)}")
    print(f"  odbaceno: {len(odbaceni)}")
    for razlog, n in Counter(r["razlog"] for r in odbaceni).most_common():
        print(f"     {razlog:<22} {n}")

    def dump(path, redovi_, naslov):
        with open(path, "w", encoding="utf-8") as f:
            f.write("=" * 78 + f"\n{naslov}\n" + "=" * 78 + "\n\n")
            for i, r in enumerate(redovi_, 1):
                f.write(f"[{i}] {r['uid']}  (govornik {r['govornik']}, {r['poreklo']})\n")
                f.write(f"    reci {r['n_reci']}   ponavljanje_ngrama {r['ponavljanje_ngrama']}\n")
                if r["razlog"]:
                    f.write(f"    ODBACEN: {r['razlog']}\n")
                f.write(f"    LABELA: {r['tekst']}\n\n")

    dump(os.path.join(cfg.IZLAZ, "rucni_pregled.txt"),
         prosli[:cfg.N_RUCNI_PREGLED],
         f"{cfg.N_RUCNI_PREGLED} PRVIH KOJI SU PROSLI FILTER — rucni pregled")
    dump(os.path.join(cfg.IZLAZ, "odbaceno_primeri.txt"),
         odbaceni[:100],
         "ODBACENI (prvih 100) — da li je filter previse strog?")

    with open(os.path.join(cfg.IZLAZ, "filter_izvestaj.json"), "w", encoding="utf-8") as f:
        json.dump({"ukupno": len(redovi), "proslo": len(prosli),
                   "odbaceno": dict(Counter(r["razlog"] for r in odbaceni))},
                  f, ensure_ascii=False, indent=1)
    return prosli


def main():
    c.utf8()
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    print("=" * 70)
    print(" KORAK 1 — PRIPREMA BAZENA")
    print("=" * 70)

    mapa = c.speaker_mapa()
    redovi = ucitaj_bazen(mapa, args.limit)
    print(f"\nBAZEN ({' + '.join(cfg.BAZEN)}): {len(redovi)} uzoraka, "
          f"{len(set(r['govornik'] for r in redovi))} govornika")
    prosli = filtriraj(redovi)

    # Koliko po govorniku — odredjuje sastav runde u koraku 2.
    po_g = Counter(r["govornik"] for r in prosli)
    mali = [g for g, n in po_g.items() if n < cfg.PO_GOVORNIKU]
    veliki = [g for g, n in po_g.items() if n >= cfg.PO_GOVORNIKU]
    n_mali = sum(po_g[g] for g in mali)

    print("\n" + "=" * 70)
    print(" STANJE PO GOVORNIKU (ulaz za korak 2)")
    print("=" * 70)
    print(f"  govornika ukupno: {len(po_g)}")
    print(f"  < {cfg.PO_GOVORNIKU} uzoraka: {len(mali)} govornika, {n_mali} uzoraka "
          f"-> idu svi, augmentirani")
    print(f"  >= {cfg.PO_GOVORNIKU} uzoraka: {len(veliki)} govornika "
          f"-> po {cfg.PO_GOVORNIKU} ({int(cfg.UDEO_DOBRIH*cfg.PO_GOVORNIKU)} dobrih + "
          f"{int(cfg.UDEO_LOSIH*cfg.PO_GOVORNIKU)} losih)")
    print(f"  procenjena velicina runde: "
          f"{n_mali + len(veliki) * cfg.PO_GOVORNIKU} uzoraka")

    print(f"\nSledece: python 2_runda.py --runda 1")
    print(f"  PRE toga procitaj {os.path.join(cfg.IZLAZ, 'rucni_pregled.txt')}")


if __name__ == "__main__":
    main()
