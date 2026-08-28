"""
common.py — deljene funkcije
============================

Tekst, poravnanje hipoteze i reference, fonetska distanca, ucitavanje audia,
augmentacija, i klasa `Skorer` koja radi dve stvari nad Whisper modelom:
  - `oceni_labele()`  : koliko model VERUJE postojecoj labeli (teacher forcing),
  - `dekodiraj()`     : sta model sam ispise.

Zavisi od numpy + soundfile; torch/transformers se uvoze tek kad zatrebaju.
"""

import hashlib
import json
import os
import re
from collections import Counter

import numpy as np

import config as cfg


# =====================================================================
#  TEKST
# =====================================================================

_CYR2LAT = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "ђ": "đ", "е": "e",
    "ж": "ž", "з": "z", "и": "i", "ј": "j", "к": "k", "л": "l", "љ": "lj",
    "м": "m", "н": "n", "њ": "nj", "о": "o", "п": "p", "р": "r", "с": "s",
    "т": "t", "ћ": "ć", "у": "u", "ф": "f", "х": "h", "ц": "c", "ч": "č",
    "џ": "dž", "ш": "š",
}


def cyr2lat(t: str) -> str:
    return "".join(_CYR2LAT.get(ch, ch) for ch in t)


def reci(tekst) -> list:
    """Latinica, mala slova, bez interpunkcije -> lista reci."""
    return re.sub(r"[^\w\s]", "", cyr2lat(str(tekst).lower())).split()


# =====================================================================
#  PORAVNANJE HIPOTEZE I REFERENCE
# =====================================================================

def poravnaj(ref, hyp):
    """
    Levenshtein na nivou reci sa backtrace-om.

    Vraca {wer, sub, ins, dele, n_ref, n_hyp, ops}, gde je `ops` ceo niz
    operacija redom: (tip, rec_iz_reference, rec_iz_hipoteze, indeks_u_referenci).
    Tip je "h" (pogodak), "s" (zamena), "i" (visak), "d" (nedostaje).
    Ceo niz je potreban dijagnostici — ne samo brojevi.
    """
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), dtype=np.int32)
    op = np.empty((n + 1, m + 1), dtype="<U1")
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    op[1:, 0] = "d"
    op[0, 1:] = "i"
    op[0, 0] = "h"

    for i in range(1, n + 1):
        ri = ref[i - 1]
        for j in range(1, m + 1):
            if ri == hyp[j - 1]:
                d[i, j], op[i, j] = d[i - 1, j - 1], "h"
            else:
                s, dl, ins = d[i - 1, j - 1] + 1, d[i - 1, j] + 1, d[i, j - 1] + 1
                najbolje = min(s, dl, ins)
                d[i, j] = najbolje
                op[i, j] = "s" if najbolje == s else ("d" if najbolje == dl else "i")

    i, j, ops = n, m, []
    while i > 0 or j > 0:
        o = op[i, j]
        if o == "h":
            ops.append(("h", ref[i - 1], hyp[j - 1], i - 1)); i, j = i - 1, j - 1
        elif o == "s":
            ops.append(("s", ref[i - 1], hyp[j - 1], i - 1)); i, j = i - 1, j - 1
        elif o == "d":
            ops.append(("d", ref[i - 1], None, i - 1)); i -= 1
        else:
            ops.append(("i", None, hyp[j - 1], i)); j -= 1
    ops.reverse()

    br = Counter(o[0] for o in ops)
    return {
        "wer": (br["s"] + br["i"] + br["d"]) / n if n else (1.0 if m else 0.0),
        "sub": br["s"], "ins": br["i"], "dele": br["d"],
        "n_ref": n, "n_hyp": m, "ops": ops,
    }


# =====================================================================
#  PONOVLJENI N-GRAMI
# =====================================================================

def ponavljanje_ngrama(w, duzine=cfg.NGRAM_DUZINE) -> int:
    """Najveci broj UZASTOPNIH ponavljanja bilo kog n-grama ("u redu u redu u redu" -> 3)."""
    najvise, L = 1, len(w)
    for n in duzine:
        if L < 2 * n:
            continue
        for s in range(L - n + 1):
            gram = w[s:s + n]
            r, p = 1, s + n
            while p + n <= L and w[p:p + n] == gram:
                r += 1
                p += n
            najvise = max(najvise, r)
    return najvise


# =====================================================================
#  FONETSKA DISTANCA
# =====================================================================
# Za srpski fonemski niz ide skoro direktno iz ortografije — treba samo
# spojiti digrafe u jedan glas. Prag ~0.3 normalizovane Levenshtein
# distance razdvaja blisko (akustika) od dalekog (jezicki model).

_DIGRAFI = ("dž", "lj", "nj")


def glasovi(rec: str) -> list:
    r, out, i = cyr2lat(str(rec).lower()), [], 0
    while i < len(r):
        if i + 1 < len(r) and r[i:i + 2] in _DIGRAFI:
            out.append(r[i:i + 2]); i += 2
        else:
            out.append(r[i]); i += 1
    return out


def fonetska_distanca(a: str, b: str) -> float:
    """Normalizovana Levenshtein distanca nad nizom glasova (0 = isto, 1 = skroz drugo)."""
    x, y = glasovi(a), glasovi(b)
    if not x and not y:
        return 0.0
    if not x or not y:
        return 1.0
    prev = list(range(len(y) + 1))
    for i in range(1, len(x) + 1):
        cur = [i] + [0] * len(y)
        for j in range(1, len(y) + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1,
                         prev[j - 1] + (x[i - 1] != y[j - 1]))
        prev = cur
    return prev[len(y)] / max(len(x), len(y))


# =====================================================================
#  PUTANJE, GOVORNICI, AUDIO
# =====================================================================

def ime_fajla(p) -> str:
    return os.path.basename(str(p).replace("\\", "/"))


def uid(p) -> str:
    """Stabilan ID uzorka = ime wav fajla bez ekstenzije."""
    return os.path.splitext(ime_fajla(p))[0]


def folder(p) -> str:
    d = str(p).replace("\\", "/").split("/")
    return d[-2] if len(d) >= 2 else ""


def speaker_mapa(path=cfg.SPEAKER_MAP) -> dict:
    """speaker_mapping.txt (korak 2.2) -> {ime_wav: klaster}."""
    m = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if ":" in line:
                p, l = line.rsplit(":", 1)
                m[ime_fajla(p)] = l.strip()
    return m


def putanja(p) -> str:
    """Putanja iz pickle-a -> stvarna putanja na ovoj masini."""
    orig = str(p).replace("\\", os.sep).replace("/", os.sep)
    if os.path.exists(orig):
        return orig
    return os.path.join(cfg.DATASET_ROOT, folder(p), ime_fajla(p))


def ucitaj_audio(path, sr=cfg.SR) -> np.ndarray:
    import soundfile as sf
    a, s = sf.read(path)
    if a.ndim > 1:
        a = a.mean(axis=1)
    a = a.astype(np.float32)
    return resample(a, s, sr) if s != sr else a


def resample(x, sr_in, sr_out) -> np.ndarray:
    """librosa ako postoji, inace linearna interpolacija."""
    if sr_in == sr_out:
        return x
    try:
        import librosa
        return librosa.resample(x, orig_sr=sr_in, target_sr=sr_out).astype(np.float32)
    except Exception:
        n = int(round(len(x) * sr_out / sr_in))
        if n <= 1:
            return x[:1].copy()
        return np.interp(np.linspace(0, len(x) - 1, n),
                         np.arange(len(x)), x).astype(np.float32)


def energije_okvira(x, sr=cfg.SR, okvir_ms=25):
    okvir = int(okvir_ms * sr / 1000)
    n = max(0, (len(x) - okvir) // okvir + 1)
    if n < 4:
        return np.array([])
    return np.array([float(np.mean(x[i * okvir:i * okvir + okvir].astype(np.float64) ** 2))
                     for i in range(n)])


def snr_db(x, sr=cfg.SR) -> float:
    """Gruba procena bez VAD-a: 10. percentil energije = sum, 90. = govor."""
    e = energije_okvira(x, sr)
    if e.size == 0:
        return 0.0
    sum_p, gov_p = np.percentile(e, 10), np.percentile(e, 90)
    if sum_p <= 1e-12 or gov_p <= 1e-12:
        return 40.0
    return float(10 * np.log10(gov_p / sum_p))


def udeo_tisine(x, sr=cfg.SR) -> float:
    """Udeo okvira ispod 1% medijalne energije — gruba mera koliko snimak 'cuti'."""
    e = energije_okvira(x, sr)
    if e.size == 0:
        return 0.0
    prag = 0.01 * float(np.median(e))
    return float(np.mean(e < prag))


# =====================================================================
#  SEED, AUGMENTACIJA, SPECAUGMENT
# =====================================================================

def rng(u: str, runda: int) -> np.random.Generator:
    """
    RNG zavisi SAMO od (id uzorka, runda) — ne od redosleda obrade ni broja
    procesa. Nov seed svake runde, pa isti uzorak dobija drugaciju augmentaciju.
    """
    k = f"{cfg.SEED + 1000 * runda}:{u}".encode("utf-8")
    return np.random.default_rng(
        int.from_bytes(hashlib.blake2b(k, digest_size=8).digest(), "big"))


def _rir(g, rt60, sr=cfg.SR):
    """Sinteticki impulsni odziv: beli sum sa eksponencijalnim opadanjem."""
    n = max(8, int(rt60 * sr))
    h = g.standard_normal(n) * np.exp(-(np.arange(n) / sr) / (rt60 / 6.908))
    h[0] = 1.0
    return (h / (np.abs(h).max() + 1e-9)).astype(np.float32)


def _konvoluj(x, h):
    n = 1 << (len(x) + len(h) - 2).bit_length()
    return np.fft.irfft(np.fft.rfft(x, n) * np.fft.rfft(h, n), n)[:len(x)].astype(np.float32)


def jacina(vidjen_puta: int) -> float:
    """
    Koliko jako izobliciti uzorak: 0 = nov, ulazi cist; 1 = vidjen vec 3+ puta.
    """
    return min(1.0, vidjen_puta / max(1, cfg.JACINA_MAX_VIDENO))


def augmentiraj(x, g, j=1.0):
    """
    Brzina + eho + sum, sve skalirano jacinom j.

    Parametri se izvuku nasumicno pa pomnoze sa j, pa kod j = 0 sve ispada u
    nulu samo od sebe: brzina 1.0, eho 0 s, sum na 40 dB (necujan).
    """
    p = {"jacina": round(float(j), 3)}
    if j <= 0:
        return x, p

    b = float(g.choice(cfg.BRZINE))
    f = 1.0 + j * (b - 1.0)
    if f < 1.0 and len(x) / cfg.SR / f > cfg.MAX_TRAJANJE:
        f = 1.0                                    # usporavanje bi probilo 30 s
    if abs(f - 1.0) > 1e-6:
        x = resample(x, int(round(cfg.SR * f)), cfg.SR)
    p["brzina"] = round(f, 4)

    if g.random() < cfg.P_REVERB:
        rt = j * float(g.uniform(*cfg.RT60))
        if rt > 0.02:
            x = _konvoluj(x, _rir(g, rt))
            p["rt60"] = round(rt, 3)

    if g.random() < cfg.P_SUM:
        # 40 dB = prakticno cist; sto je j vece, to je sum blizi izvucenom SNR-u.
        snr = 40.0 - j * (40.0 - float(g.uniform(*cfg.SNR_SUMA)))
        ps = float(np.mean(x.astype(np.float64) ** 2))
        if ps > 1e-12:
            x = (x + g.standard_normal(len(x)).astype(np.float32)
                 * np.sqrt(ps / 10 ** (snr / 10))).astype(np.float32)
            p["snr_suma"] = round(snr, 2)

    vrh = float(np.abs(x).max())
    if vrh > 0.99:
        x = (x / vrh * 0.99).astype(np.float32)
    return x, p


def mel_spec(g, n_frejmova, j=1.0, n_mel=80) -> dict:
    """
    SPECIFIKACIJA izmena nad mel karakteristikama (ne primenjuje ih):
    VTLP koeficijent + SpecAugment maske, sve skalirano jacinom j.

    Zasto specifikacija: ucitelj (ekstrakcija logita) i ucenik (trening) su dva
    odvojena procesa. Da svaki zove random, videli bi razlicit ulaz i
    destilacija bi ucila sum. Zato spec ide u manifest, a oba ga primenjuju
    preko primeni_spec().
    """
    a = float(g.uniform(*cfg.VTLP))
    spec = {"vtlp": round(1.0 + j * (a - 1.0), 4), "freq": [], "time": []}
    if j <= 0:
        return spec

    max_f = int(round(j * cfg.SPECAUG_FREQ_SIRINA))
    for _ in range(cfg.SPECAUG_FREQ_MASKI):
        w = int(g.integers(0, max_f + 1)) if max_f else 0
        if w:
            spec["freq"].append([int(g.integers(0, max(1, n_mel - w))), w])

    max_t = int(round(j * cfg.SPECAUG_TIME_UDEO * n_frejmova))
    for _ in range(cfg.SPECAUG_TIME_MASKI):
        w = int(g.integers(0, max_t + 1)) if max_t else 0
        if w:
            spec["time"].append([int(g.integers(0, max(1, n_frejmova - w))), w])
    return spec


def _vtlp_indeksi(n_mel, alpha, prelom=None):
    """
    Deo-po-deo linearno savijanje frekvencijske ose (VTLP).

    Do tacke preloma osa se mnozi sa alpha, iznad se linearno vraca na vrh da
    ne bi ispala van opsega. Pomeranje formanata = isti snimak zvuci kao drugi
    govornik; za mali model to radi bolje nego promena brzine.
    """
    prelom = cfg.VTLP_PRELOM if prelom is None else prelom
    F = n_mel - 1
    f = np.arange(n_mel, dtype=np.float64)
    fb = prelom * F
    gornji = F - (F - alpha * fb) * (F - f) / max(1e-9, (F - fb))
    return np.clip(np.where(f <= fb, alpha * f, gornji), 0, F)


def primeni_spec(feat, spec):
    """
    Primenjuje snimljenu specifikaciju na mel karakteristike [n_mel, T].
    Zovu je I 4.1_extract_logits.py I 4.2_train_distill.py, sa istim spec-om.
    """
    if not spec:
        return feat
    out = np.asarray(feat, dtype=np.float32)

    a = float(spec.get("vtlp", 1.0) or 1.0)
    if abs(a - 1.0) > 1e-6:
        n_mel = out.shape[0]
        idx = _vtlp_indeksi(n_mel, a)
        dole = np.floor(idx).astype(int)
        gore = np.clip(dole + 1, 0, n_mel - 1)
        w = (idx - dole).astype(np.float32)[:, None]
        out = out[dole] * (1.0 - w) + out[gore] * w

    out = out.copy()
    tiho = float(out.min())
    for s, w in spec.get("freq", []):
        out[s:s + w, :] = tiho
    for s, w in spec.get("time", []):
        out[:, s:s + w] = tiho
    return out


# =====================================================================
#  SKOROVANJE (Whisper)
# =====================================================================

class Skorer:
    """
    Omotac oko Whisper modela sa dve operacije nad istim enkoderom.

      oceni_labele(audio, tekstovi) -> koliko model veruje POSTOJECOJ labeli
                                       (teacher forcing; za filter pseudo-labela)
      dekodiraj(audio)              -> sta model sam ispise (za dijagnostiku)
    """

    def __init__(self, model_dir, device=None):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.proc = WhisperProcessor.from_pretrained(
            model_dir, language=cfg.JEZIK, task=cfg.ZADATAK)
        self.model = WhisperForConditionalGeneration.from_pretrained(model_dir)
        self.model = self.model.to(self.device).eval()
        if self.device == "cuda":
            self.model = self.model.half()

        tok = self.proc.tokenizer
        self.sot = tok.convert_tokens_to_ids("<|startoftranscript|>")
        self.eot = tok.convert_tokens_to_ids("<|endoftext|>")
        self.nospeech = tok.convert_tokens_to_ids("<|nospeech|>")
        # Tokeni teksta su ispod <|endoftext|>; sve iznad su specijalni/timestamp
        # tokeni koje ne racunamo u avg_logprob (trivijalno su predvidivi).
        self.granica_teksta = self.eot

    def _feat(self, audio_lista):
        f = np.stack([self.proc.feature_extractor(a, sampling_rate=cfg.SR).input_features[0]
                      for a in audio_lista])
        t = self.torch.from_numpy(f).to(self.device)
        return t.half() if self.device == "cuda" else t

    def _nospeech(self, enc, n):
        di = self.torch.full((n, 1), self.sot, dtype=self.torch.long, device=self.device)
        lg = self.model(encoder_outputs=enc, decoder_input_ids=di).logits[:, 0]
        return self.torch.softmax(lg.float(), -1)[:, self.nospeech]

    def oceni_labele(self, audio_lista, tekstovi):
        """
        Teacher forcing nad POSTOJECOM labelom -> prosecan logprob po tokenu teksta
        + no_speech_prob. Meri koliko model veruje toj labeli, bez dekodiranja.
        """
        torch = self.torch
        with torch.no_grad():
            enc = self.model.model.encoder(self._feat(audio_lista))

            grupe = [self.proc.tokenizer(t).input_ids for t in tekstovi]
            L = max(len(g) for g in grupe)
            lab = torch.full((len(grupe), L), -100, dtype=torch.long, device=self.device)
            for i, g in enumerate(grupe):
                lab[i, :len(g)] = torch.tensor(g, device=self.device)

            logits = self.model(encoder_outputs=enc, labels=lab).logits   # [B, L, V]
            lp = torch.log_softmax(logits.float(), -1)

            bezopasne = lab.clamp(min=0)
            uzeti = lp.gather(-1, bezopasne.unsqueeze(-1)).squeeze(-1)     # [B, L]
            maska = (lab != -100) & (lab < self.granica_teksta)
            zbir = (uzeti * maska).sum(1)
            broj = maska.sum(1).clamp(min=1)
            avg_lp = (zbir / broj).cpu().numpy()

            ns = self._nospeech(enc, len(grupe)).cpu().numpy()
        return avg_lp, ns

    def dekodiraj(self, audio_lista):
        """Greedy dekodiranje -> (hipoteze, avg_logprob, no_speech_prob)."""
        torch = self.torch
        with torch.no_grad():
            enc = self.model.model.encoder(self._feat(audio_lista))
            kw = dict(encoder_outputs=enc, max_new_tokens=cfg.MAX_NEW_TOKENS,
                      num_beams=1, do_sample=False,
                      return_dict_in_generate=True, output_scores=True)
            try:
                out = self.model.generate(language=cfg.JEZIK, task=cfg.ZADATAK, **kw)
            except TypeError:   # starije verzije transformers-a
                out = self.model.generate(
                    forced_decoder_ids=self.proc.get_decoder_prompt_ids(
                        language=cfg.JEZIK, task=cfg.ZADATAK), **kw)

            try:
                t = self.model.compute_transition_scores(
                    out.sequences, out.scores, normalize_logits=True).float().cpu().numpy()
                with np.errstate(invalid="ignore"):
                    avg_lp = np.nanmean(np.where(np.isfinite(t), t, np.nan), axis=1)
            except Exception:
                avg_lp = np.full(len(audio_lista), np.nan)

            ns = self._nospeech(enc, len(audio_lista)).cpu().numpy()
        hyp = self.proc.batch_decode(out.sequences, skip_special_tokens=True)
        return [h.strip() for h in hyp], avg_lp, ns


# =====================================================================
#  SITNICE
# =====================================================================

def kvantil(v, q):
    v = [x for x in v if x is not None and not (isinstance(x, float) and np.isnan(x))]
    return float(np.quantile(np.asarray(v, dtype=np.float64), q)) if v else None


def upisi(path, redovi):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in redovi:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def citaj(path) -> list:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def utf8():
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
