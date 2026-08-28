"""
test_all_models.py — poredjenje modela po rundama na test skupu.

Meri X_test iz finalna_data_split.pkl, a ne manifest runde (to je trening skup
te runde). Racuna WER i tacnost po recima, isto kao finetuning/4.2_test.py.

  python test_all_models.py
  python test_all_models.py --limit 200
  python test_all_models.py --modeli model_runda1 model_runda5
"""

import argparse
import difflib
import json
import os
import pickle
import re
import sys

import numpy as np
import torch
from tqdm import tqdm
from transformers import WhisperForConditionalGeneration, WhisperProcessor

_FER = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "..", "final_error_relearning"))
if _FER not in sys.path:
    sys.path.insert(0, _FER)

import config as cfg
import common as c


BROJ_PRIMERA_U_ISPISU = 5


def izracunaj_tacnost(original, model_izlaz):
    """Ista formula kao u finetuning/4.2_test.py."""
    ref = re.sub(r'[^\w\s]', '', str(original).lower()).split()
    hyp = re.sub(r'[^\w\s]', '', str(model_izlaz).lower()).split()
    if not ref:
        return 0
    return difflib.SequenceMatcher(None, ref, hyp).ratio()


def nadji_modele(trazeni=None):
    kandidati = {}
    if os.path.isdir(cfg.UCENIK):
        kandidati["polazni_ucenik"] = cfg.UCENIK
    for runda in range(1, cfg.BROJ_RUNDI + 10):
        p = os.path.join(cfg.IZLAZ, f"model_runda{runda}")
        if os.path.isdir(p):
            kandidati[f"model_runda{runda}"] = p

    if trazeni:
        for t in [t for t in trazeni if t not in kandidati]:
            print(f"[PAZNJA] nema modela '{t}' medju: {', '.join(kandidati) or '-'}")
        kandidati = {k: v for k, v in kandidati.items() if k in trazeni}
    return kandidati


def ucitaj_test(limit=None):
    with open(cfg.PKL, "rb") as f:
        d = pickle.load(f)

    redovi, nema = [], 0
    for wav, tekst in zip(d["X_test"], d["y_test"]):
        put = c.putanja(wav)
        if not os.path.exists(put):
            nema += 1
            continue
        redovi.append({"uid": c.uid(wav), "wav": put, "tekst": tekst})
        if limit and len(redovi) >= limit:
            break

    print(f"  test: {len(redovi)} uzoraka" + (f"   [PAZNJA] {nema} bez audia" if nema else ""))
    return redovi


class Model:
    """Direktno model.generate, batchovano — pipeline se pokazao nepouzdanim."""

    def __init__(self, putanja, batch=16):
        self.batch = batch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.proc = WhisperProcessor.from_pretrained(putanja, language=cfg.JEZIK,
                                                     task=cfg.ZADATAK)
        self.model = WhisperForConditionalGeneration.from_pretrained(putanja)
        self.model = self.model.to(self.device).eval()
        if self.device == "cuda":
            self.model = self.model.half()

    def _generisi(self, feats):
        kw = dict(max_new_tokens=cfg.MAX_NEW_TOKENS, num_beams=1, do_sample=False)
        try:
            return self.model.generate(feats, language=cfg.JEZIK, task=cfg.ZADATAK, **kw)
        except TypeError:
            forced = self.proc.get_decoder_prompt_ids(language=cfg.JEZIK, task=cfg.ZADATAK)
            return self.model.generate(feats, forced_decoder_ids=forced, **kw)

    def transkribuj(self, redovi, opis=""):
        hipoteze = [""] * len(redovi)
        for start in tqdm(range(0, len(redovi), self.batch), desc=opis, leave=False):
            grupa = redovi[start:start + self.batch]
            try:
                feats = np.stack([
                    self.proc.feature_extractor(c.ucitaj_audio(r["wav"]),
                                                sampling_rate=cfg.SR).input_features[0]
                    for r in grupa])
                t = torch.from_numpy(feats).to(self.device)
                if self.device == "cuda":
                    t = t.half()
                with torch.no_grad():
                    ids = self._generisi(t)
                for i, h in enumerate(self.proc.batch_decode(ids, skip_special_tokens=True)):
                    hipoteze[start + i] = h.strip()
            except Exception as e:
                print(f"\n  [PAZNJA] batch {start}-{start + len(grupa)} preskocen: {e}")
        return hipoteze


def izmeri(redovi, hipoteze):
    detalji, weri, acci, acci_sirovo = [], [], [], []
    sub = ins = dele = 0

    for r, hyp in zip(redovi, hipoteze):
        # Cirilica se svodi na latinicu, inace ucitelj koji pise cirilicom
        # dobija WER oko 100% i kad je transkript tacan.
        ref_w, hyp_w = c.reci(r["tekst"]), c.reci(hyp)
        p = c.poravnaj(ref_w, hyp_w)

        skor = difflib.SequenceMatcher(None, ref_w, hyp_w).ratio()
        skor_sirovo = izracunaj_tacnost(r["tekst"], hyp)

        weri.append(p["wer"])
        acci.append(skor)
        acci_sirovo.append(skor_sirovo)
        sub += p["sub"]
        ins += p["ins"]
        dele += p["dele"]

        detalji.append({
            "uid": r["uid"], "audio": r["wav"],
            "original": r["tekst"], "model": hyp,
            "wer": round(p["wer"] * 100, 2),
            "skor": round(skor * 100, 2),
            "skor_sirovo": round(skor_sirovo * 100, 2),
        })

    n_ref = sum(len(c.reci(r["tekst"])) for r in redovi)
    return {
        "n": len(detalji),
        "wer": round(100 * float(np.mean(weri)), 2) if weri else None,
        # Medijana je otpornija na pojedinacne katastrofe od proseka.
        "wer_medijana": round(100 * float(np.median(weri)), 2) if weri else None,
        # WER > 100% znaci da je hipoteza duza od reference (petlja/halucinacija).
        "wer_preko_100": sum(1 for w in weri if w > 1.0),
        "tacnost": round(100 * float(np.mean(acci)), 2) if acci else None,
        "tacnost_sirovo": round(100 * float(np.mean(acci_sirovo)), 2) if acci_sirovo else None,
        # zbirni WER: sve greske / sve reci, otporniji na kratke recenice
        "wer_zbirni": round(100 * (sub + ins + dele) / n_ref, 2) if n_ref else None,
        "sub": sub, "ins": ins, "dele": dele,
        "prazne_hipoteze": sum(1 for d in detalji if not d["model"]),
        "udeo_cirilice": round(100 * float(np.mean(
            [1.0 if any(ch in c._CYR2LAT for ch in d["model"].lower()) else 0.0
             for d in detalji])), 1) if detalji else None,
        "detalji": detalji,
    }


def main():
    c.utf8()
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--modeli", nargs="+", default=None)
    ap.add_argument("--izlaz", default=os.path.join(cfg.IZLAZ, "test_izvestaji"))
    args = ap.parse_args()

    if not os.path.exists(cfg.PKL):
        print(f"Greska: nema pickle-a: {cfg.PKL}")
        return

    print(f"Test skup iz: {cfg.PKL}")
    redovi = ucitaj_test(args.limit)
    if not redovi:
        print(f"Greska: nijedan uzorak nema audio (DATASET_ROOT={cfg.DATASET_ROOT})")
        return

    modeli = nadji_modele(args.modeli)
    if not modeli:
        print(f"Greska: nema modela u {cfg.IZLAZ}")
        return
    print(f"Modeli ({len(modeli)}): {', '.join(modeli)}")

    os.makedirs(args.izlaz, exist_ok=True)
    master = {}

    for ime, putanja in modeli.items():
        print(f"\n{'-' * 70}\n{ime}  ({putanja})")
        try:
            m = Model(putanja, batch=args.batch)
        except Exception as e:
            print(f"  [PRESKOCEN] {e}")
            continue

        rez = izmeri(redovi, m.transkribuj(redovi, opis=ime))

        print(f"  WER {rez['wer']:6.2f}%   tacnost {rez['tacnost']:6.2f}%   "
              f"(zbirni WER {rez['wer_zbirni']:.2f}%, "
              f"s/i/d {rez['sub']}/{rez['ins']}/{rez['dele']}"
              + (f", praznih {rez['prazne_hipoteze']}" if rez["prazne_hipoteze"] else "") + ")")
        if rez["udeo_cirilice"] and rez["udeo_cirilice"] > 1:
            print(f"  [PAZNJA] {rez['udeo_cirilice']}% hipoteza ima cirilicu; bez "
                  f"transliteracije tacnost bi bila {rez['tacnost_sirovo']:.2f}%")
        for d in rez["detalji"][:BROJ_PRIMERA_U_ISPISU]:
            print(f"    ref: {d['original']}")
            print(f"    hip: {d['model']}   (WER {d['wer']}%, tacnost {d['skor']}%)")

        master[ime] = {k: v for k, v in rez.items() if k != "detalji"}

        put = os.path.join(args.izlaz, f"izvestaj_{ime}.json")
        with open(put, "w", encoding="utf-8") as f:
            json.dump({"model": ime, "putanja": putanja, **rez}, f,
                      ensure_ascii=False, indent=1)
        print(f"  detaljno -> {put}")

        del m
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\nPOREDJENJE nad {len(redovi)} test uzoraka "
          f"(WER manje = bolje, tacnost vise = bolje)")
    print(f"{'model':<20}{'podudarnost':>13}{'prosecan':>11}{'zbirni':>9}"
          f"{'medijana':>11}{'>100%':>8}{'cirilica':>10}")
    print("-" * 82)
    for ime, r in master.items():
        print(f"{ime:<20}{r['tacnost']:>12.2f}%{r['wer']:>10.2f}%{r['wer_zbirni']:>8.2f}%"
              f"{r['wer_medijana']:>10.2f}%{r['wer_preko_100']:>8}{r['udeo_cirilice']:>9.1f}%")

    put = os.path.join(args.izlaz, "master_izvestaj.json")
    with open(put, "w", encoding="utf-8") as f:
        json.dump({"pickle": cfg.PKL, "n_test": len(redovi), "rezultati": master},
                  f, ensure_ascii=False, indent=1)
    print(f"\nMaster izvestaj: {put}")


if __name__ == "__main__":
    main()
