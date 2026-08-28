"""
primeri_gresaka.py — konkretni primeri gresaka po kategorijama

Vadi ih iz vec sacuvanih skorova (podaci/val_skorovi_rN.jsonl ili
podaci/bazen_skorovi_rN.jsonl), koji uz svaki uzorak nose i referencu i
hipotezu. Zato ovde ne treba ni model, ni GPU, ni audio.

Postupak je isti kao u 3_dijagnostika.py: ref i hyp se poravnaju
Levenstajnom na nivou reci (common.poravnaj), pa se svaka operacija svrsta
u kategoriju. Razlika je samo u tome sto dijagnostika broji kategorije, a
ova skripta pamti i sam primer, sa okolnim recima da se vidi kontekst.

Da se klasifikacija ovde ne bi vremenom razisla sa onom u dijagnostici,
svaki red se proverava: zbir ovde oznacenih kategorija mora biti jednak
onome sto vrati 3_dijagnostika.klasifikuj.

  python primeri_gresaka.py --skorovi podaci/val_skorovi_r1.jsonl
  python primeri_gresaka.py --skorovi podaci/val_skorovi_r5.jsonl \
      --po-kategoriji 5 --izlaz podaci/primeri_gresaka_r5.txt
"""

import argparse
import importlib.util
import json
import os
import pickle
import sys
from collections import Counter

import config as cfg
import common as c

# Bez ovoga ispis puca na Windows konzoli (nasa slova nisu u cp1252).
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


OPIS = {
    "akustika":         "fonetski bliska zamena — model nije dobro cuo",
    "jezicki_model":    "fonetski daleka zamena, rec postoji u korpusu",
    "nepoznata_rec":    "fonetski daleka zamena, rec ne postoji u korpusu",
    "halucinacija":     "visak reci uz petlju ili tisinu",
    "insertion_ostalo": "ostali visak reci",
    "truncation":       "odsecen kraj iskaza",
    "tih_segment":      "izostavljene reci u sredini iskaza",
}


def ucitaj_dijagnostiku():
    """3_dijagnostika.py ne moze obicnim importom (ime pocinje cifrom)."""
    put = os.path.join(os.path.dirname(os.path.abspath(__file__)), "3_dijagnostika.py")
    spec = importlib.util.spec_from_file_location("dijagnostika", put)
    modul = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modul)
    return modul


def ucitaj_recnik():
    """Sve reci iz svih referenci — isto kao u 3_dijagnostika.main()."""
    with open(cfg.PKL, "rb") as f:
        d = pickle.load(f)
    recnik = set()
    for k in d:
        if k.startswith("y_"):
            for t in d[k]:
                recnik.update(c.reci(t))
    return recnik


def oznaci(ops, hyp_reci, recnik, tisina):
    """
    Isti raspored kao klasifikuj() u 3_dijagnostika.py, samo sto ovde
    zadrzavamo i koja je operacija dala koju kategoriju.

    Vraca listu (redni_broj_operacije, kategorija, rec_iz_reference, rec_iz_hipoteze).
    """
    petlja = c.ponavljanje_ngrama(hyp_reci) >= cfg.MAX_PONAVLJANJE_NGRAMA
    halucinira = petlja or (tisina is not None and tisina >= cfg.PRAG_TISINE)
    poslednji_h = max((i for i, o in enumerate(ops) if o[0] == "h"), default=-1)

    oznake = []
    for i, (tip, r, h, _) in enumerate(ops):
        if tip == "h":
            continue
        if tip == "s":
            d = c.fonetska_distanca(r, h)
            if d <= cfg.PRAG_FONETSKI:
                kat = "akustika"
            elif h in recnik:
                kat = "jezicki_model"
            else:
                kat = "nepoznata_rec"
        elif tip == "i":
            kat = "halucinacija" if halucinira else "insertion_ostalo"
        else:
            kat = "truncation" if i > poslednji_h else "tih_segment"
        oznake.append((i, kat, r, h))
    return oznake


def kontekst(ops, k, prozor):
    """Reci oko k-te operacije, posebno na strani reference i hipoteze."""
    od, do = max(0, k - prozor), min(len(ops), k + prozor + 1)
    ref = " ".join(o[1] for o in ops[od:do] if o[1] is not None)
    hyp = " ".join(o[2] for o in ops[od:do] if o[2] is not None)
    return ref, hyp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skorovi", required=True,
                    help="podaci/val_skorovi_rN.jsonl ili bazen_skorovi_rN.jsonl")
    ap.add_argument("--po-kategoriji", dest="po_kategoriji", type=int, default=3,
                    help="koliko primera ispisati po kategoriji")
    ap.add_argument("--min-reci", dest="min_reci", type=int, default=8,
                    help="preskoci prekratke reference")
    ap.add_argument("--max-wer", dest="max_wer", type=float, default=0.5,
                    help="primeri se biraju iz uzoraka do ovog WER-a, da se greska vidi u citljivoj recenici")
    ap.add_argument("--prozor", type=int, default=4, help="reci levo i desno u kontekstu")
    ap.add_argument("--izlaz", default=None, help="upisi ispis i u datoteku")
    args = ap.parse_args()

    dij = ucitaj_dijagnostiku()
    recnik = ucitaj_recnik()
    print(f"Recnik korpusa: {len(recnik)} razlicitih reci")

    kandidati = {k: [] for k in dij.KATEGORIJE}
    n_redova = neslaganja = 0

    with open(args.skorovi, encoding="utf-8") as f:
        for linija in f:
            if not linija.strip():
                continue
            red = json.loads(linija)
            ref_w, hyp_w = c.reci(red["ref"]), c.reci(red["hyp"])
            if len(ref_w) < args.min_reci:
                continue

            m = c.poravnaj(ref_w, hyp_w)
            oznake = oznaci(m["ops"], hyp_w, recnik, red.get("tisina"))
            n_redova += 1

            # Provera da se ova klasifikacija nije razisla sa dijagnostikom.
            if Counter(k for _, k, _, _ in oznake) != dij.klasifikuj(
                    m["ops"], hyp_w, recnik, red.get("tisina")):
                neslaganja += 1

            for k, kat, r, h in oznake:
                if kat == "halucinacija":
                    # Petlja se ne vidi kroz prozor od nekoliko reci, pa ide ceo iskaz.
                    ref_k, hyp_k = " ".join(ref_w), " ".join(hyp_w)
                else:
                    ref_k, hyp_k = kontekst(m["ops"], k, args.prozor)
                kandidati[kat].append({
                    "uid": red.get("uid", "?"), "wer": m["wer"],
                    "ref": r, "hyp": h, "ref_k": ref_k, "hyp_k": hyp_k,
                })

    redovi = [f"Skorovi: {args.skorovi}",
              f"Uzoraka razmatrano: {n_redova}, primeri se biraju iz onih sa WER <= {args.max_wer:.0%}", ""]

    for kat in dij.KATEGORIJE:
        svi = sorted(kandidati[kat], key=lambda x: x["wer"])
        unutar = [p for p in svi if p["wer"] <= args.max_wer]
        # Halucinacije po prirodi stvari imaju visok WER, pa bi granica ostavila
        # kategoriju praznom; tada se uzima najbolji sto postoji, uz napomenu.
        # Najvise jedan primer po uzorku, da svi ne dodju iz iste recenice.
        vidjeni, lista = set(), []
        for p in (unutar or svi):
            if p["uid"] in vidjeni:
                continue
            vidjeni.add(p["uid"])
            lista.append(p)
            if len(lista) == args.po_kategoriji:
                break
        napomena = "" if unutar else "   [iznad zadate granice WER-a]"
        redovi.append(f"{kat.upper()}  ({OPIS[kat]})   "
                      f"kandidata: {len(unutar)} u granici, {len(svi)} ukupno{napomena}")
        if not lista:
            redovi.append("    nema primera")
        for p in lista:
            if p["ref"] is not None and p["hyp"] is not None:
                d = c.fonetska_distanca(p["ref"], p["hyp"])
                greska = f"{p['ref']} -> {p['hyp']}   (fonetska distanca {d:.2f})"
            elif p["hyp"] is not None:
                greska = f"visak: {p['hyp']}"
            else:
                greska = f"nedostaje: {p['ref']}"
            redovi += [f"    {p['uid']}   WER uzorka {100 * p['wer']:.1f}%",
                       f"      ref: ...{p['ref_k']}...",
                       f"      hyp: ...{p['hyp_k']}...",
                       f"      {greska}"]
        redovi.append("")

    if neslaganja:
        redovi.append(f"PAZNJA: klasifikacija se razisla sa 3_dijagnostika.py "
                      f"na {neslaganja} od {n_redova} uzoraka")

    ispis = "\n".join(redovi)
    print(ispis)
    if args.izlaz:
        with open(args.izlaz, "w", encoding="utf-8") as f:
            f.write(ispis + "\n")
        print(f"\nUpisano u: {args.izlaz}")


if __name__ == "__main__":
    main()
