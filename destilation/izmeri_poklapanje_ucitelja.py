"""
izmeri_poklapanje_ucitelja.py — koliko se najizvesniji token ucitelja poklapa sa
referentnom oznakom.

Radi nad VEC SNIMLJENIM logitima (Program 0 ili 1), pa ne trazi ni GPU ni
ucitelja — samo procita safetensors datoteke sa diska. Svaka od njih nosi
top-K vrednosti, njihove indekse i labele, sve iseceno na pravu duzinu.

Za svaku validnu poziciju poredi se:
  - argmax ucitelja (kolona 0 u topk_indices, jer torch.topk vraca sortirano)
    sa labelom na toj poziciji,
  - i da li se labela uopste nalazi medju K sacuvanih indeksa.

Racunaju se dva broja, jer nisu ista stvar:
  UKUPNO   — sve validne pozicije, ukljucujuci i prefiks specijalnih tokena
             (<|startoftranscript|>, <|sr|>, <|transcribe|>, <|notimestamps|>,
             <|endoftext|>), koje ucitelj pogadja gotovo uvek;
  SADRZAJ  — samo tokeni teksta, dakle ono o cemu destilacija zaista uci.

Pokretanje:
    python izmeri_poklapanje_ucitelja.py --logiti ./teacher_logits
    python izmeri_poklapanje_ucitelja.py \
        --logiti ../final_error_relearning/podaci/logiti/bazen --limit 2000

Zavisnosti: numpy i safetensors (bez torch-a i transformers-a).
"""

import argparse
import glob
import os
import sys

import numpy as np

try:
    from safetensors.numpy import load_file
except ImportError:
    print("Nedostaje safetensors. Instalacija: pip install safetensors numpy")
    sys.exit(1)


# Iste vrednosti kao u distill_utils.py; ovde su prepisane da skripta ne bi
# vukla torch i transformers samo zbog dve konstante.
IGNORE_INDEX = -100

# Whisper: tokeni teksta idu 0..50256, a od 50257 (<|endoftext|>) pocinju
# specijalni tokeni (jezici, zadatak, vremenske oznake).
PRVI_SPECIJALNI = 50257


def izmeri_datoteku(putanja):
    """Vraca (ukupno, pogodjeno, u_topk) posebno za sve i za tokene teksta."""
    d = load_file(putanja)
    labele = d["labels"].astype(np.int64)               # [L]
    indeksi = d["topk_indices"].astype(np.int64)        # [L, K]

    validno = labele != IGNORE_INDEX
    labele = labele[validno]
    indeksi = indeksi[validno]
    if labele.size == 0:
        return (0, 0, 0), (0, 0, 0)

    # Kolona 0 je najveci logit (torch.topk vraca opadajuce sortirano).
    pogodak = indeksi[:, 0] == labele
    u_topk = (indeksi == labele[:, None]).any(axis=1)

    sadrzaj = labele < PRVI_SPECIJALNI
    sve = (labele.size, int(pogodak.sum()), int(u_topk.sum()))
    tekst = (int(sadrzaj.sum()), int(pogodak[sadrzaj].sum()), int(u_topk[sadrzaj].sum()))
    return sve, tekst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logiti", required=True, help="folder sa *.safetensors")
    ap.add_argument("--limit", type=int, default=0,
                    help="koliko uzoraka meriti (0 = svi); bira se ravnomerno, ne prvih N")
    args = ap.parse_args()

    datoteke = sorted(glob.glob(os.path.join(args.logiti, "*.safetensors")))
    if not datoteke:
        print(f"Greska: nema .safetensors datoteka u {args.logiti}")
        sys.exit(1)

    ukupno_na_disku = len(datoteke)
    if args.limit and args.limit < ukupno_na_disku:
        korak = ukupno_na_disku / args.limit
        datoteke = [datoteke[int(i * korak)] for i in range(args.limit)]

    print(f"Logiti: {args.logiti}")
    print(f"Uzoraka: {len(datoteke)} od {ukupno_na_disku} na disku\n")

    zbir = {"sve": [0, 0, 0], "tekst": [0, 0, 0]}
    preskoceno = 0
    for i, p in enumerate(datoteke, 1):
        try:
            sve, tekst = izmeri_datoteku(p)
        except Exception as e:
            preskoceno += 1
            print(f"[PAZNJA] preskacem {os.path.basename(p)}: {e}")
            continue
        for k, v in (("sve", sve), ("tekst", tekst)):
            for j in range(3):
                zbir[k][j] += v[j]
        if i % 2000 == 0:
            print(f"  obradjeno {i}/{len(datoteke)}...", flush=True)

    print(f"\n{'':<10}{'pozicija':>12}{'argmax = labela':>18}{'labela u top-K':>17}")
    for ime, kljuc in (("UKUPNO", "sve"), ("SADRZAJ", "tekst")):
        n, pog, tk = zbir[kljuc]
        if n == 0:
            continue
        print(f"{ime:<10}{n:>12}{100 * pog / n:>17.2f}%{100 * tk / n:>16.2f}%")

    n, pog, _ = zbir["tekst"]
    if n:
        print(f"\nNajizvesniji token ucitelja poklapa se sa referentnom oznakom "
              f"u {100 * pog / n:.1f}% slucajeva (samo tokeni teksta).")
    if preskoceno:
        print(f"Preskoceno datoteka zbog greske: {preskoceno}")


if __name__ == "__main__":
    main()
