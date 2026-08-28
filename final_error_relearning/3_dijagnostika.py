"""
KORAK 3 — Dijagnostika posle svake runde
========================================

Poravnava hipotezu i referencu i svaku gresku svrstava u kategoriju:

  fonetski bliska supstitucija (d <= 0.30)   -> AKUSTIKA
  fonetski daleka, a rec postoji u korpusu   -> JEZICKI MODEL
  fonetski daleka, rec ne postoji u korpusu  -> NEPOZNATA REC
  insertion u tisini ili ponovljen n-gram    -> HALUCINACIJA UCITELJA
  ostali insertion                           -> INSERTION (ostalo)
  deletion na kraju iskaza                   -> TRUNCATION
  deletion u sredini                         -> TIH SEGMENT

Za srpski fonemski niz ide skoro direktno iz ortografije (samo se digrafi
lj/nj/dz spajaju u jedan glas), pa je prag ~0.3 normalizovane Levenshtein
distance dovoljan da razdvoji blisko od dalekog.

Ispisuje WER po kategoriji, po govorniku i po SNR-u, i prati validacioni WER
kroz runde — kad prestane da pada, staje se.

  python 3_dijagnostika.py --runda 1 --model ../destilation/whisper-tiny-...
  python 3_dijagnostika.py --runda 1 --skoruj-bazen     # WER po uzorku za rundu 2
  python 3_dijagnostika.py --runda 4 --skup test        # TEK NA KRAJU
"""

import argparse
import json
import os
import pickle
from collections import Counter, defaultdict

import numpy as np
from tqdm import tqdm

import config as cfg
import common as c


ISTORIJA = os.path.join(cfg.IZLAZ, "val_wer_istorija.json")

KATEGORIJE = ["akustika", "jezicki_model", "nepoznata_rec", "halucinacija",
              "insertion_ostalo", "truncation", "tih_segment"]


# =====================================================================
#  KLASIFIKACIJA GRESAKA
# =====================================================================

def klasifikuj(ops, hyp_reci, recnik, tisina):
    """
    ops -> Counter kategorija.

    `tisina` je udeo tihih okvira u snimku; sa ponovljenim n-gramom sluzi da se
    insertion prepozna kao halucinacija ucitelja, a ne kao obicna greska.
    """
    petlja = c.ponavljanje_ngrama(hyp_reci) >= cfg.MAX_PONAVLJANJE_NGRAMA
    halucinira = petlja or (tisina is not None and tisina >= cfg.PRAG_TISINE)

    # Poslednji pogodak — sve brisano posle njega je odsecen kraj, ne tih segment.
    poslednji_h = max((i for i, o in enumerate(ops) if o[0] == "h"), default=-1)

    br = Counter()
    for i, (tip, r, h, _) in enumerate(ops):
        if tip == "h":
            continue
        if tip == "s":
            d = c.fonetska_distanca(r, h)
            if d <= cfg.PRAG_FONETSKI:
                br["akustika"] += 1
            elif h in recnik:
                br["jezicki_model"] += 1
            else:
                br["nepoznata_rec"] += 1
        elif tip == "i":
            br["halucinacija" if halucinira else "insertion_ostalo"] += 1
        elif tip == "d":
            br["truncation" if i > poslednji_h else "tih_segment"] += 1
    return br


def dominantna(br):
    return br.most_common(1)[0][0] if br else "bez_greske"


# =====================================================================
#  SKOROVANJE SKUPA
# =====================================================================

def ucitaj_skup(ime, mapa):
    with open(cfg.PKL, "rb") as f:
        d = pickle.load(f)
    kljuc = {"val": "val", "test": "test", "unseen": "test_unseen"}[ime]
    return [{"uid": c.uid(w), "wav": w, "tekst": t,
             "govornik": mapa.get(c.ime_fajla(w), "?")}
            for w, t in zip(d[f"X_{kljuc}"], d[f"y_{kljuc}"])]


def ucitaj_bazen():
    """
    CEO bazen koji je prosao filter.

    Skoruje se ceo, ne samo nevidjeni deo: sledeca runda pravi train iznova i
    rangira sve uzorke govornika da bi izdvojila 70% dobrih i 30% losih.
    """
    return [r for r in c.citaj(os.path.join(cfg.IZLAZ, "bazen.jsonl")) if r["prosao"]]


def skoruj(stavke, model_dir, batch, recnik):
    skorer = c.Skorer(model_dir)
    print(f"  model: {model_dir}  ({skorer.device})")
    izlaz, nema = [], 0

    for i in tqdm(range(0, len(stavke), batch), desc="skorovanje"):
        grupa, audio, meta = [], [], []
        for r in stavke[i:i + batch]:
            p = c.putanja(r["wav"])
            if not os.path.exists(p):
                nema += 1
                continue
            try:
                a = c.ucitaj_audio(p)
            except Exception:
                nema += 1
                continue
            grupa.append(r); audio.append(a)
            meta.append({"snr": c.snr_db(a), "tisina": c.udeo_tisine(a),
                         "trajanje": len(a) / cfg.SR})
        if not grupa:
            continue

        hyp, avg_lp, ns = skorer.dekodiraj(audio)

        for j, r in enumerate(grupa):
            ref_w, hyp_w = c.reci(r["tekst"]), c.reci(hyp[j])
            m = c.poravnaj(ref_w, hyp_w)
            br = klasifikuj(m["ops"], hyp_w, recnik, meta[j]["tisina"])
            izlaz.append({
                "uid": r["uid"], "govornik": r["govornik"],
                "ref": r["tekst"], "hyp": hyp[j],
                "wer": round(m["wer"], 5), "sub": m["sub"], "ins": m["ins"],
                "dele": m["dele"], "n_ref": m["n_ref"],
                "kategorije": dict(br), "kategorija": dominantna(br),
                "snr": round(meta[j]["snr"], 2),
                "tisina": round(meta[j]["tisina"], 3),
                "trajanje": round(meta[j]["trajanje"], 2),
                "avg_logprob": None if np.isnan(avg_lp[j]) else round(float(avg_lp[j]), 5),
                "no_speech": round(float(ns[j]), 6),
                "primeri": [(o[1], o[2]) for o in m["ops"] if o[0] == "s"][:20],
            })
    if nema:
        print(f"  [PAZNJA] {nema} uzoraka bez audia")
    return izlaz


# =====================================================================
#  IZVESTAJ
# =====================================================================

def zbir(redovi):
    S = sum(r["sub"] for r in redovi); I = sum(r["ins"] for r in redovi)
    D = sum(r["dele"] for r in redovi); N = sum(r["n_ref"] for r in redovi)
    return {"n": len(redovi), "wer": (S + I + D) / N if N else 0.0,
            "s": S / N if N else 0, "i": I / N if N else 0, "d": D / N if N else 0}


def red(ime, z, w=22):
    print(f"  {ime:<{w}} n={z['n']:>5}  WER {100*z['wer']:6.2f}%   "
          f"S {100*z['s']:5.2f}  I {100*z['i']:5.2f}  D {100*z['d']:5.2f}")


def snr_bin(s):
    for lo, hi in zip(cfg.SNR_BINOVI[:-1], cfg.SNR_BINOVI[1:]):
        if lo <= s < hi:
            return f"{lo}-{hi} dB"
    return f">={cfg.SNR_BINOVI[-1]} dB"


def izvestaj(redovi, runda, skup):
    print("\n" + "=" * 74)
    print(f" DIJAGNOSTIKA — runda {runda}, skup '{skup}'")
    print("=" * 74)
    uk = zbir(redovi)
    red("UKUPNO", uk)

    # --- Kategorije gresaka ---
    kat = Counter()
    for r in redovi:
        kat.update(r["kategorije"])
    ukupno_gresaka = sum(kat.values()) or 1
    print("\n  Greske po kategoriji:")
    for k in KATEGORIJE:
        n = kat.get(k, 0)
        if n:
            print(f"    {k:<20} {n:>7}  ({100*n/ukupno_gresaka:5.1f}%)")

    # --- WER po govorniku ---
    po_g = defaultdict(list)
    for r in redovi:
        po_g[r["govornik"]].append(r)
    rang = sorted(((g, zbir(v)) for g, v in po_g.items() if zbir(v)["n"] >= 3),
                  key=lambda kv: -kv[1]["wer"])
    print("\n  Najgorih 10 govornika:")
    for g, z in rang[:10]:
        red(f"govornik {g}", z)

    # --- WER po SNR-u ---
    print("\n  Po SNR binu:")
    po_snr = defaultdict(list)
    for r in redovi:
        po_snr[snr_bin(r["snr"])].append(r)
    for k in sorted(po_snr, key=lambda x: float(x.split("-")[0].replace(">=", ""))):
        red(k, zbir(po_snr[k]))

    # --- Sta raditi ---
    print("\n  Sta ovo znaci:")
    ak = kat.get("akustika", 0)
    jm = kat.get("jezicki_model", 0)
    ha = kat.get("halucinacija", 0)
    tr = kat.get("truncation", 0) + kat.get("tih_segment", 0)
    vodeca = max([("akustika", ak), ("jezicki_model", jm),
                  ("halucinacija", ha), ("deletion", tr)], key=lambda kv: kv[1])[0]
    poruke = {
        "akustika": "    Dominira AKUSTIKA -> jaca augmentacija, raznovrsniji uslovi snimanja.",
        "jezicki_model": "    Dominiraju JEZICKE greske -> tekstualna raznolikost, "
                         "eventualno shallow fusion sa LM. Dodavanje audia nece pomoci.",
        "halucinacija": "    Dominiraju HALUCINACIJE -> pooštri filter na labelama ucitelja, "
                        "NE dodaji podatke.",
        "deletion": "    Dominira DELETION -> gledaj granice secenja i tihe segmente, "
                    "ne dodaji jos istog audia.",
    }
    print(poruke[vodeca])
    return uk, kat


def prati_val(runda, wer):
    ist = json.load(open(ISTORIJA, encoding="utf-8")) if os.path.exists(ISTORIJA) else {}
    ist[str(runda)] = wer
    with open(ISTORIJA, "w", encoding="utf-8") as f:
        json.dump(ist, f, indent=1)

    print("\n  Validacioni WER kroz runde:")
    runde = sorted(ist, key=int)
    for i, r in enumerate(runde):
        delta = "" if i == 0 else f"  ({100*(ist[r] - ist[runde[i-1]]):+.2f} p.p.)"
        print(f"    runda {r}: {100*ist[r]:6.2f}%{delta}")
    if len(runde) >= 2 and ist[runde[-1]] >= ist[runde[-2]]:
        print("\n  WER vise ne pada -> STANI. Test i disjunktni skup pusti jednom, sada.")
    elif len(runde) >= cfg.BROJ_RUNDI:
        print(f"\n  Odradjeno {cfg.BROJ_RUNDI} rundi -> kraj po planu.")


def main():
    c.utf8()
    ap = argparse.ArgumentParser()
    ap.add_argument("--runda", type=int, required=True)
    ap.add_argument("--model", default=cfg.UCENIK)
    ap.add_argument("--skup", choices=["val", "test", "unseen"], default="val")
    ap.add_argument("--batch", type=int, default=cfg.BATCH)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--skoruj-bazen", action="store_true",
                    help="skoruj ceo bazen — ulaz za izbor 70/30 u sledecoj rundi")
    args = ap.parse_args()

    mapa = c.speaker_mapa()

    # Recnik korpusa: sve reci iz svih referenci — sluzi da se razlikuje
    # "daleka ali postojeca rec" (jezicki model) od izmisljene reci.
    with open(cfg.PKL, "rb") as f:
        d = pickle.load(f)
    recnik = set()
    for k in d:
        if k.startswith("y_"):
            for t in d[k]:
                recnik.update(c.reci(t))
    print(f"Recnik korpusa: {len(recnik)} razlicitih reci")

    if args.skoruj_bazen:
        stavke = ucitaj_bazen()
        if args.limit:
            stavke = stavke[:args.limit]
        print(f"Skorujem ceo bazen: {len(stavke)} uzoraka")
        redovi = skoruj(stavke, args.model, args.batch, recnik)
        put = os.path.join(cfg.IZLAZ, f"bazen_skorovi_r{args.runda}.jsonl")
        c.upisi(put, redovi)
        print(f"\nUpisano: {put}")
        print(f"Koristi u sledecoj rundi:  python 2_runda.py --runda {args.runda + 1} "
              f"--skorovi {put}")
        return

    if args.skup in ("test", "unseen"):
        print(f"\n[PAZNJA] '{args.skup}' se pusta JEDNOM, na kraju svih rundi.\n")

    stavke = ucitaj_skup(args.skup, mapa)
    if args.limit:
        stavke = stavke[:args.limit]
    print(f"Skup '{args.skup}': {len(stavke)} uzoraka")

    redovi = skoruj(stavke, args.model, args.batch, recnik)
    put = os.path.join(cfg.IZLAZ, f"{args.skup}_skorovi_r{args.runda}.jsonl")
    c.upisi(put, redovi)

    uk, kat = izvestaj(redovi, args.runda, args.skup)
    if args.skup == "val":
        prati_val(args.runda, uk["wer"])

    izv = os.path.join(cfg.IZLAZ, f"dijagnostika_r{args.runda}_{args.skup}.json")
    with open(izv, "w", encoding="utf-8") as f:
        json.dump({"runda": args.runda, "skup": args.skup, "model": args.model,
                   "ukupno": uk, "kategorije": dict(kat)}, f, ensure_ascii=False, indent=1)
    print(f"\n  skorovi:    {put}")
    print(f"  izvestaj:   {izv}")
    print(f"\n  Kvote za 150 pseudo u sledecoj rundi (tek posle prve dijagnostike):")
    print(f"    python 2_runda.py --runda {args.runda + 1} "
          f"--skorovi podaci/bazen_skorovi_r{args.runda}.jsonl --kvote {izv}")


if __name__ == "__main__":
    main()
