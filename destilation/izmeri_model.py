"""
izmeri_model.py — WER i tacnost jednog modela nad test skupom.

Isti skup, ista normalizacija i iste mere kao test_all_models.py, samo za model
zadat putanjom ili HF identifikatorom, da bi svi modeli u radu bili merjeni na
isti nacin.

  python izmeri_model.py openai/whisper-tiny --ime "tiny bez treninga"
  python izmeri_model.py ../finetuning/whisper-tiny-serbian-stt --ime "fino podesen"
  python izmeri_model.py Sagicc/whisper-large-v3-sr-combined --batch 4
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "final_error_relearning")))

import test_all_models as tam
import config as cfg
import common as c


def main():
    c.utf8()
    ap = argparse.ArgumentParser()
    ap.add_argument("model", help="folder ili HF identifikator")
    ap.add_argument("--ime", default=None)
    ap.add_argument("--batch", type=int, default=16, help="manje za velike modele")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--izlaz", default=os.path.join(cfg.IZLAZ, "test_izvestaji_pojedinacno"))
    args = ap.parse_args()

    ime = args.ime or os.path.basename(args.model.rstrip("/\\"))
    print(f"MERENJE: {ime}  ({args.model})")

    redovi = tam.ucitaj_test(args.limit)
    if not redovi:
        print("Greska: nema test uzoraka sa audiom")
        return

    m = tam.Model(args.model, batch=args.batch)
    rez = tam.izmeri(redovi, m.transkribuj(redovi, opis=ime))

    print()
    print(f"  uzoraka        {rez['n']}")
    print(f"  s / i / d      {rez['sub']} / {rez['ins']} / {rez['dele']}")
    print(f"  udeo cirilice  {rez['udeo_cirilice']:.1f} %")
    if rez["prazne_hipoteze"]:
        print(f"  praznih        {rez['prazne_hipoteze']}")

    # Isti redosled kao kolone u Tabeli 7.1 — moze da se prepise direktno.
    print("\n  --- red za tabelu ---")
    print(f"  Podudarnost    {rez['tacnost']:.2f} %")
    print(f"  Prosecan WER   {rez['wer']:.2f} %")
    print(f"  Zbirni WER     {rez['wer_zbirni']:.2f} %")
    print(f"  Medijana WER   {rez['wer_medijana']:.2f} %")
    print(f"  WER > 100 %    {rez['wer_preko_100']}")
    print(f"\n  {ime} | {rez['tacnost']:.2f} % | {rez['wer']:.2f} % | "
          f"{rez['wer_zbirni']:.2f} % | {rez['wer_medijana']:.2f} % | {rez['wer_preko_100']}")

    os.makedirs(args.izlaz, exist_ok=True)
    bezbedno = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in ime)
    put = os.path.join(args.izlaz, f"izvestaj_{bezbedno}.json")
    with open(put, "w", encoding="utf-8") as f:
        json.dump({"ime": ime, "model": args.model, **rez}, f, ensure_ascii=False, indent=1)
    print(f"\n  detaljno -> {put}")


if __name__ == "__main__":
    main()
