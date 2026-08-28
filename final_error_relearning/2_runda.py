"""
KORAK 2 — Pravljenje train skupa za rundu
=========================================

Svake runde se train pravi IZNOVA iz celog bazena. Nema stalnog jezgra —
ako se uzorak ponovi u dve runde, to je zato sto ga je izbor ponovo izabrao.

Pravilo, po svakom govorniku posebno:

  < 500 uzoraka   ->  idu SVI (nema sta da se sece)
  >= 500 uzoraka  ->  uzima se 500:  70% onih koje model ZNA  (najnizi WER)
                                   + 30% LOSIH po kategorijama gresaka
                                     (akustika, jezicki model, halucinacije...)

Runda 1 je sve nasumicno — jos nema izmerenog WER-a.

AUGMENTACIJA ide po tome koliko je puta uzorak vec vidjen (podaci/videno.json),
ne po velicini govornika:

    j = min(1, vidjen_puta / 3)     0 -> cist,  1 -> puna izmena

Nov uzorak ulazi netaknut, ponovljeni se sve vise izoblicava. Time onih 30%
losih, ako su novi, ulaze cisti sami od sebe.

  python 2_runda.py --runda 1
  python 2_runda.py --runda 2 --skorovi podaci/bazen_skorovi_r1.jsonl
"""

import argparse
import json
import os
import pickle
from collections import Counter, defaultdict

import numpy as np
import soundfile as sf
from tqdm import tqdm

import config as cfg
import common as c


VIDENO = os.path.join(cfg.IZLAZ, "videno.json")


def ucitaj_videno():
    return json.load(open(VIDENO, encoding="utf-8")) if os.path.exists(VIDENO) else {}


def snimi_videno(videno):
    os.makedirs(cfg.IZLAZ, exist_ok=True)
    with open(VIDENO, "w", encoding="utf-8") as f:
        json.dump(videno, f, ensure_ascii=False, indent=1)


# =====================================================================
#  IZBOR LOSIH PO KATEGORIJAMA GRESAKA
# =====================================================================

# Redosled odredjuje prioritet pri popunjavanju ako kvote ne mogu biti
# tacno ispunjene (isti redosled kao u 3_dijagnostika.py).
KATEGORIJE_IZBORA = [
    "akustika",
    "jezicki_model",
    "nepoznata_rec",
    "halucinacija",
    "insertion_ostalo",
    "truncation",
    "tih_segment",
]


def izaberi_lose_po_kategorijama(kandidati, skorovi, n_losih, g):
    """
    Bira n_losih uzoraka iz kandidata proporcionalno po kategorijama gresaka.

    Algoritam:
      1. Za svakog kandidata cita kategorije iz skorovi[uid]["kategorije"].
      2. Sabira ukupne greske po kategoriji za ovog govornika.
      3. Proporcionalno rasporedjuje n_losih mjesta po kategorijama.
      4. Za svaku kategoriju (od najvece kvote prema manjoj): sortira uzorke
         po opadajucem broju gresaka TE kategorije i uzima top N, ali samo
         uzorke koji jos nisu izabrani za drugu kategoriju.
      5. Popunjava ostatak (ako kategorija nema dovoljno uzoraka) uzorcima
         s najvisim WER-om koji jos nisu izabrani.

    Svaki izabrani uzorak dobija ulogu "los_<kategorija>" ili "los_dopuna".
    Ako uopste nema kategorija (skoro nula gresaka), fallback je WER sort.
    """
    sa_kat = [
        (r, skorovi[r["uid"]].get("kategorije", {}))
        for r in kandidati if r["uid"] in skorovi
    ]

    if not sa_kat:
        # Nema nijednog skora za ovog govornika—uzmi nasumicno.
        idxs = g.permutation(len(kandidati))[:n_losih]
        return [{**kandidati[int(i)], "uloga": "los"} for i in idxs]

    # Ukupne greske po kategoriji (suma po svim uzorcima govornika)
    zbir_kat = Counter()
    for _, kat in sa_kat:
        zbir_kat.update(kat)
    ukupno_gresaka = sum(zbir_kat.values())

    prisutne = [k for k in KATEGORIJE_IZBORA if zbir_kat.get(k, 0) > 0]

    if not prisutne or ukupno_gresaka == 0:
        # Nema klasifikovanih gresaka—fallback na WER sort.
        poredak = sorted([r for r, _ in sa_kat],
                         key=lambda r: -skorovi[r["uid"]]["wer"])
        return [{**r, "uloga": "los"} for r in poredak[:n_losih]]

    # Proporcionalna kvota po kategoriji (cijeli brojevi, suma = n_losih)
    kvote = {}
    preostalo = n_losih
    for i, k in enumerate(prisutne):
        if i == len(prisutne) - 1:
            kvote[k] = max(0, preostalo)
        else:
            q = max(1, round(n_losih * zbir_kat[k] / ukupno_gresaka))
            q = min(q, preostalo)            # ne prelazi ostatak
            kvote[k] = q
            preostalo -= q

    # Greedy izbor: kategorije od najvece kvote prema manjoj
    uid_do_r = {r["uid"]: r for r, _ in sa_kat}
    izabrani = {}   # uid -> uloga

    for k in sorted(prisutne, key=lambda k: -kvote.get(k, 0)):
        kvota = kvote.get(k, 0)
        if kvota <= 0:
            continue

        # Sortiranje unutar kategorije:
        # Primarno po broju gresaka te kategorije (opadajuce).
        # Sekundarno po loss-u (avg_logprob):
        # - Za halucinacije i jezicki model: veci logprob = samouverenija greska (prioritet)
        # - Za ostalo: manji logprob = veca nesigurnost
        def kljuc_sorta(x):
            r, kat = x
            br_g = kat.get(k, 0)
            lp = skorovi[r["uid"]].get("avg_logprob")
            lp_val = float(lp) if lp is not None else -999.0
            if k in ("halucinacija", "jezicki_model", "nepoznata_rec"):
                return (-br_g, -lp_val)  # visoka samouverenost u gresku
            return (-br_g, lp_val)      # veci loss / nesigurnost

        sortirani = sorted(
            [(r, kat) for r, kat in sa_kat if r["uid"] not in izabrani],
            key=kljuc_sorta
        )
        for r, kat in sortirani:
            if len([u for u, ul in izabrani.items() if ul == f"los_{k}"]) >= kvota:
                break
            if kat.get(k, 0) == 0:
                break  # preostali nemaju ovu gresku—popuna ide u koraku 5
            izabrani[r["uid"]] = f"los_{k}"

    # Popuna do n_losih (nastaje zbog preklapanja ili male kategorije)
    if len(izabrani) < n_losih:
        def kljuc_dopune(x):
            r, _ = x
            s = skorovi[r["uid"]]
            lp = s.get("avg_logprob")
            lp_val = float(lp) if lp is not None else -999.0
            return (-s["wer"], lp_val)

        preostali = sorted(
            [(r, kat) for r, kat in sa_kat if r["uid"] not in izabrani],
            key=kljuc_dopune
        )
        for r, _ in preostali:
            if len(izabrani) >= n_losih:
                break
            izabrani[r["uid"]] = "los_dopuna"

    return [{**uid_do_r[uid], "uloga": uloga}
            for uid, uloga in list(izabrani.items())[:n_losih]]


# =====================================================================
#  IZBOR
# =====================================================================

def sastavi(bazen, runda, skorovi):
    """Vraca (lista_uzoraka, statistika); svaki uzorak dobija 'uloga'."""
    po_g = defaultdict(list)
    for r in bazen:
        po_g[r["govornik"]].append(r)

    n_dobrih = int(round(cfg.UDEO_DOBRIH * cfg.PO_GOVORNIKU))
    n_losih = cfg.PO_GOVORNIKU - n_dobrih

    sastav, stat = [], Counter()
    stat_kat = Counter()   # losih po kategoriji, za ispis

    for govornik in sorted(po_g):
        kandidati = po_g[govornik]
        g = c.rng(f"izbor:{govornik}", runda)

        # --- Manje od 500: idu svi, nema sta da se bira ---
        if len(kandidati) < cfg.PO_GOVORNIKU:
            stat["govornika_malih"] += 1
            for r in kandidati:
                sastav.append({**r, "uloga": "svi"})
            continue

        stat["govornika_velikih"] += 1

        # --- Prva runda (ili nema merenja): nasumicnih 500 ---
        if runda == 1 or not skorovi:
            for i in g.permutation(len(kandidati))[:cfg.PO_GOVORNIKU]:
                sastav.append({**kandidati[i], "uloga": "nasumicno"})
            stat["nasumicno"] += cfg.PO_GOVORNIKU
            continue

        # --- 70% dobrih (najnizi WER, a za isti WER najnizi loss / najveci logprob) ---
        sa_skorom = [r for r in kandidati if r["uid"] in skorovi]
        bez_skora = [r for r in kandidati if r["uid"] not in skorovi]
        stat["bez_skora"] += len(bez_skora)

        def kljuc_dobrih(r):
            s = skorovi[r["uid"]]
            lp = s.get("avg_logprob")
            lp_val = float(lp) if lp is not None else -999.0
            return (s["wer"], -lp_val, r["uid"])

        poredak = sorted(sa_skorom, key=kljuc_dobrih)
        dobri = poredak[:n_dobrih]
        uzeti = {r["uid"] for r in dobri}

        # --- 30% losih po kategorijama gresaka ---
        preostali_kandidati = [r for r in kandidati if r["uid"] not in uzeti]
        losi = izaberi_lose_po_kategorijama(preostali_kandidati, skorovi, n_losih, g)
        for r in losi:
            stat_kat[r["uloga"]] += 1

        izbor = [{**r, "uloga": "dobar"} for r in dobri] + losi
        uloge = {r["uid"]: r["uloga"] for r in izbor}

        # Dopuni do 500 ako nedostaje (rijetko: malo skorovanih uzoraka)
        if len(izbor) < cfg.PO_GOVORNIKU and bez_skora:
            za_dopunu = [r for r in bez_skora if r["uid"] not in uloge]
            for i in g.permutation(len(za_dopunu))[:cfg.PO_GOVORNIKU - len(izbor)]:
                izbor.append({**za_dopunu[i], "uloga": "dopuna"})

        for r in izbor:
            sastav.append(r)
        stat["dobrih"] += len(dobri)
        stat["losih"] += len(losi)

    return sastav, stat, stat_kat


# =====================================================================
#  GLAVNA RUTINA
# =====================================================================

def main():
    c.utf8()
    ap = argparse.ArgumentParser()
    ap.add_argument("--runda", type=int, required=True)
    ap.add_argument("--skorovi", default=None,
                    help="JSONL sa {uid, wer, ...} iz prethodne runde")
    args = ap.parse_args()

    bazen = [r for r in c.citaj(os.path.join(cfg.IZLAZ, "bazen.jsonl")) if r["prosao"]]

    skorovi = {}
    if args.skorovi and os.path.exists(args.skorovi):
        skorovi = {r["uid"]: r for r in c.citaj(args.skorovi)}
    elif args.runda > 1:
        print(f"[PAZNJA] Runda {args.runda} bez --skorovi -> izbor bi bio nasumican. "
              f"Pusti prvo: python 3_dijagnostika.py --runda {args.runda-1} --skoruj-bazen")

    videno = ucitaj_videno()

    print("=" * 70)
    print(f" RUNDA {args.runda} | seed: {cfg.SEED + 1000 * args.runda}")
    print("=" * 70)
    print(f"  bazen (prosli filter):          {len(bazen)}")
    print(f"  izmereni WER iz prethodne runde: {len(skorovi) or 'nema'}")
    print(f"  uzoraka u evidenciji vidjenog:   {len(videno)}")

    sastav, stat, stat_kat = sastavi(bazen, args.runda, skorovi)

    print(f"\n  govornika < {cfg.PO_GOVORNIKU}: {stat['govornika_malih']}"
          f"  |  >= {cfg.PO_GOVORNIKU}: {stat['govornika_velikih']}")
    if stat["dobrih"] or stat["losih"]:
        print(f"  od velikih: {stat['dobrih']} dobrih + {stat['losih']} losih"
              + (f" + {stat['bez_skora']} bez skora" if stat["bez_skora"] else ""))
        if stat_kat:
            print("  losih po kategoriji gresaka:")
            for k in KATEGORIJE_IZBORA + ["los_dopuna", "los"]:
                n = stat_kat.get(f"los_{k}", 0) or stat_kat.get(k, 0)
                if n:
                    print(f"    {k:<22} {n:>5}  ({100*n/stat['losih']:5.1f}%)")
    if stat["nasumicno"]:
        print(f"  od velikih uzeto nasumicno: {stat['nasumicno']}")
    print(f"  TRAIN ZA OVU RUNDU: {len(sastav)} uzoraka")

    # --- Augmentacija po jacini iz evidencije ---
    audio_dir = os.path.join(cfg.IZLAZ, "audio", f"runda{args.runda}")
    os.makedirs(audio_dir, exist_ok=True)

    manifest, nema = [], 0
    raspodela_j = Counter()

    for r in tqdm(sastav, desc="priprema audia"):
        izvor = c.putanja(r["wav"])
        if not os.path.exists(izvor):
            nema += 1
            continue

        puta = videno.get(r["uid"], {}).get("puta", 0)
        j = c.jacina(puta)
        raspodela_j[round(j, 2)] += 1

        osnovno = {"uid": r["uid"], "sentence": r["tekst"], "govornik": r["govornik"],
                   "uloga": r["uloga"], "runda": args.runda,
                   "vidjen_puta": puta, "jacina": round(j, 3)}

        if j <= 0:
            # Nov uzorak — ulazi cist, bez ikakve izmene.
            manifest.append({**osnovno, "audio_path": izvor, "aug": None, "spec": None})
            continue

        g = c.rng(r["uid"], args.runda)
        try:
            x = c.ucitaj_audio(izvor)
        except Exception:
            nema += 1
            continue
        x, aug = c.augmentiraj(x, g, j)
        put = os.path.join(audio_dir, f"{r['uid']}.wav")
        sf.write(put, x, cfg.SR, subtype="PCM_16")
        manifest.append({**osnovno, "audio_path": put, "orig_path": izvor, "aug": aug,
                         # Whisper mel: 100 frejmova po sekundi
                         "spec": c.mel_spec(g, max(1, int(len(x) / cfg.SR * 100)), j)})

    # --- Dopuna evidencije ---
    for m in manifest:
        z = videno.setdefault(m["uid"], {"puta": 0, "runde": []})
        z["puta"] += 1
        z["runde"].append(args.runda)
    snimi_videno(videno)

    man = os.path.join(cfg.IZLAZ, f"runda{args.runda}_manifest.jsonl")
    pkl = os.path.join(cfg.IZLAZ, f"runda{args.runda}.pkl")
    c.upisi(man, manifest)
    with open(pkl, "wb") as f:
        pickle.dump({"X_train": [m["audio_path"] for m in manifest],
                     "y_train": [m["sentence"] for m in manifest]}, f)

    print(f"\n  po ulozi:  {dict(Counter(m['uloga'] for m in manifest))}")
    print(f"  po jacini: {dict(sorted(raspodela_j.items()))}"
          f"   (0 = nov, ulazi cist)")
    if nema:
        print(f"  [PAZNJA] {nema} uzoraka bez audia")
    print(f"\n  manifest:  {man}")
    print(f"  pickle:    {pkl}")
    print(f"  evidencija: {VIDENO}")

    logiti = os.path.join(cfg.IZLAZ, "logiti", f"runda{args.runda}")
    if os.path.isdir(logiti) and os.listdir(logiti):
        print(f"\n  [PAZNJA] {logiti} vec ima fajlova — audio ove runde je nov, "
              f"pa su ti logiti zastareli. Obrisi ih.")
    print(f"\nSledece: logiti ucitelja NA OVOM audiu (README), pa trening "
          f"{cfg.EPOHA_PO_RUNDI} epohe, pa 3_dijagnostika.py")


if __name__ == "__main__":
    main()
