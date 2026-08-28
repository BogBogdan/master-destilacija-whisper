"""
distill_utils.py
================
Zajednički modul za Offline Knowledge Distillation (Whisper Large -> Whisper Tiny).

Sadrži:
  - Centralizovanu konfiguraciju (putanje, hiperparametri destilacije).
  - Hibridnu loss funkciju (Cross-Entropy + KL Divergencija sa temperaturom).
  - Pomoćne funkcije za rad sa Whisper procesorom i vokabularom.

Koristi se i u Programu 1 (ekstrakcija logita) i u Programu 2 (trening),
kako bi tokenizacija, dimenzije vokabulara i loss bili 100% konzistentni.
"""

import os
import torch
import torch.nn.functional as F
from transformers import WhisperProcessor, WhisperTokenizer, WhisperFeatureExtractor


# =====================================================================
#  KONFIGURACIJA
# =====================================================================

# --- Modeli ---
# NAPOMENA O VOKABULARU:
#   Whisper tiny/base/small/medium/large-v1/large-v2  -> 51865 tokena (ISTI tokenizer).
#   Whisper large-v3                                   -> 51866 tokena (+1 jezicki token).
#
#   Da bi logiti učitelja i učenika imali identičnu poslednju dimenziju,
#   logite učitelja sečemo na STUDENT_VOCAB_SIZE (51865). Ova operacija je
#   no-op za large-v2 (koji je vokabularno IDENTIČAN tiny modelu), a za
#   large-v3 uklanja poslednji (suvišni) token.
#
#   Koristimo srpski fine-tune large-v3 modela kao učitelja. large-v3 ima 51866
#   tokena (jedan više od tiny-ja), jer ubacuje <|yue|> token. To NIJE problem:
#     - tekstualni (BPE) tokeni su IDENTIČNI kao kod tiny-ja (deljeni vokabular),
#     - razlikuju se samo specijalni tokeni POSLE jezika (pomereni za 1),
#     - build_logit_aligner() remapira logite PO IMENU tokena (izbaci <|yue|>),
#     - Program 1 učitelju šalje labele tokenizovane UČITELJEVIM tokenizerom,
#       a snima labele tokenizovane TINY tokenizerom (iste dužine -> poravnato).
TEACHER_MODEL_ID = os.environ.get("TEACHER_MODEL_ID", "Sagicc/whisper-large-v3-sr-combined")
STUDENT_MODEL_ID = os.environ.get("STUDENT_MODEL_ID", "openai/whisper-tiny")

# Veličina vokabulara učenika (cilj na koji poravnavamo logite učitelja).
STUDENT_VOCAB_SIZE = 51865

# --- Jezik / zadatak ---
LANGUAGE = "serbian"   # daje prefiks <|startoftranscript|><|sr|><|transcribe|>
TASK = "transcribe"

# --- Hiperparametri destilacije (iz specifikacije) ---
ALPHA = float(os.environ.get("ALPHA", 0.5))            # balans: 0.5 * CE  +  0.5 * KD
TEMPERATURE = float(os.environ.get("TEMPERATURE", 4.0))      # T u opsegu [2.0, 7.0]; omekšava raspodelu logita

# --- Top-K snimanje logita ---
# Umesto celog vektora (51865) po tokenu, snimamo samo K najvećih logita + indekse.
# Razlog: pun vektor za velik dataset traži stotine GB; top-K smanjuje ~500x uz
# zanemarljiv gubitak (rep ispod top-K nosi <~1% verovatnoće). Program 1 meri i
# ispisuje stvarnu pokrivenost (koliko % mase top-K hvata) radi provere.
TOP_K = int(os.environ.get("TOP_K", 50))

# --- Putanje ---
PKL_DATASET_PATH = os.environ.get("PKL_DATASET_PATH", "./../serbian_multi_dataset/pickle/finalna_data_split.pkl")
LOGITS_DIR = os.environ.get("LOGITS_DIR", "./teacher_logits")      # ovde se snimaju logiti učitelja (Program 1)
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "./whisper-tiny-distilled-serbian")  # izlaz treninga (Program 2)

# Index oznaka za maskiranje gubitka na pad pozicijama (HF konvencija).
IGNORE_INDEX = -100

# Učitelj piše ćirilicom, labele su latinica, pa pri teacher forcing-u samo 22%
# mase top-50 stoji na latiničnim tokenima. Ideja je bila maskirati ćirilične
# tokene pre softmax-a i renormalizovati na ostatak.
#
# Ne radi: runda 1 daje val WER 65.85% bez maske i 134.93% sa maskom, uz izlaz
# koji degeneriše u ponovljeno "ј". Renormalizacija naduva tih 22% na 100%, pa
# cilj postane samouveren na repu učiteljeve raspodele. Ostavljeno isključeno,
# uključuje se sa MASK_CYRILLIC=1.
MASKIRAJ_CIRILICU = os.environ.get("MASK_CYRILLIC", "0") == "1"


# =====================================================================
#  PROCESOR / TOKENIZER
# =====================================================================

def build_processor(model_id: str = STUDENT_MODEL_ID) -> WhisperProcessor:
    """
    Vraća WhisperProcessor podešen za srpski + transkripciju.

    VAŽNO: I Program 1 i Program 2 koriste ISTI (tiny) tokenizer za generisanje
    labela. Time garantujemo da su token ID-jevi labela identični u obe faze,
    pa se snimljeni logiti učitelja savršeno poklapaju (po poziciji) sa
    logitima učenika tokom treninga.
    """
    return WhisperProcessor.from_pretrained(model_id, language=LANGUAGE, task=TASK)


# =====================================================================
#  PORAVNANJE VOKABULARA
# =====================================================================

def align_vocab(logits: torch.Tensor, target_size: int = STUDENT_VOCAB_SIZE) -> torch.Tensor:
    """
    PROST (ali ne i potpuno tačan) način: skraćuje poslednju dimenziju na
    `target_size` (npr. 51866 -> 51865). Problem: large-v3 ubacuje <|yue|>
    u SREDINU vokabulara, pa sečenje poslednje kolone NE poravnava specijalne
    tokene posle yue. Koristi se samo kao fallback (npr. za large-v2, gde je no-op).

    Preporuka: koristi build_logit_aligner() koje remapira kolone po imenu tokena.
    """
    if logits.shape[-1] > target_size:
        logits = logits[..., :target_size]
    return logits


def build_logit_aligner(teacher_model_id: str,
                        student_model_id: str = STUDENT_MODEL_ID,
                        student_vocab_size: int = STUDENT_VOCAB_SIZE):
    """
    Pravi funkciju koja poravnava logite UČITELJA na raspored vokabulara UČENIKA,
    mapiranjem kolona PO IMENU TOKENA (a ne po poziciji).

    Kako radi:
      - za svaku kolonu i učenika (0..51864) nađemo string tokena (npr. '<|transcribe|>'),
      - pronađemo na kojoj koloni j taj isti token stoji kod učitelja,
      - sastavimo indeks [j0, j1, ...] dužine 51865.
    Rezultat: kolona <|yue|> (koja postoji samo kod učitelja) se jednostavno
    PRESKAČE, a sve ostale kolone se vrate na tačno mesto koje očekuje učenik.
    Tako su učitelj i učenik savršeno poravnati, bez obzira gde yue sedi.

    Vraća: callable(logits) -> logits poravnati na student vokabular.
    """
    from transformers import WhisperTokenizer

    teacher_tok = WhisperTokenizer.from_pretrained(teacher_model_id, language=LANGUAGE, task=TASK)
    student_tok = WhisperTokenizer.from_pretrained(student_model_id, language=LANGUAGE, task=TASK)

    # Ako su vokabulari iste veličine (npr. large-v2 vs tiny) -> remap je identitet.
    teacher_vocab_len = len(teacher_tok)
    if teacher_vocab_len == student_vocab_size:
        print(f"[aligner] Vokabular učitelja ({teacher_vocab_len}) = učenika "
              f"({student_vocab_size}); poravnanje nije potrebno.")
        return lambda logits: logits[..., :student_vocab_size]

    # Mapiranje kolona po imenu tokena.
    index = []
    for i in range(student_vocab_size):
        tok_str = student_tok.convert_ids_to_tokens(i)
        j = teacher_tok.convert_tokens_to_ids(tok_str)
        index.append(j)
    index = torch.tensor(index, dtype=torch.long)

    print(f"[aligner] Remapiranje {teacher_vocab_len} -> {student_vocab_size} kolona "
          f"po imenu tokena (yue se preskače).")

    def _align(logits: torch.Tensor) -> torch.Tensor:
        # logits: [..., V_teacher] -> [..., V_student]
        return logits.index_select(-1, index.to(logits.device))

    return _align


# =====================================================================
#  MASKA ĆIRILICE
# =====================================================================

_JE_CIRILICA = None
_MASKA_PRIJAVLJENA = False
_MASKA_KES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cirilica_maska.pt")


def cirilicna_maska(model_id: str = STUDENT_MODEL_ID,
                    vocab_size: int = STUDENT_VOCAB_SIZE) -> torch.Tensor:
    """
    Bool tenzor [V]: True za tokene koji sadrže ćirilični znak. Whisper koristi
    bajt-BPE, pa sirov token izgleda kao 'Ð¾Ð´' i mora se dekodirati. Prolaz kroz
    ceo vokabular traje oko 30 s, pa se rezultat kešira.
    """
    global _JE_CIRILICA
    if _JE_CIRILICA is not None:
        return _JE_CIRILICA

    if os.path.exists(_MASKA_KES):
        _JE_CIRILICA = torch.load(_MASKA_KES)
        return _JE_CIRILICA

    tok = WhisperTokenizer.from_pretrained(model_id, language=LANGUAGE, task=TASK)
    maska = torch.zeros(vocab_size, dtype=torch.bool)
    for i in range(vocab_size):
        s = tok.decode([i])
        if any("Ѐ" <= c <= "ӿ" for c in s):     # ceo ćirilični blok
            maska[i] = True
    _JE_CIRILICA = maska
    try:
        torch.save(maska, _MASKA_KES)
    except Exception:
        pass
    print(f"[maska] ćiriličnih tokena: {int(maska.sum())} / {vocab_size}")
    return maska


# =====================================================================
#  HIBRIDNA LOSS FUNKCIJA
# =====================================================================

def kd_kl_loss(student_logits: torch.Tensor,
               teacher_logits: torch.Tensor,
               labels: torch.Tensor,
               temperature: float = TEMPERATURE) -> torch.Tensor:
    """
    KL Divergencija između omekšanih raspodela učenika i učitelja.

        L_KL = KL( log_softmax(z_s / T)  ||  softmax(z_t / T) )

    Računa se samo na VALIDNIM pozicijama (gde labels != -100), čime se
    ignorišu pad tokeni i (po želji) maskirane pozicije.

    student_logits: [B, L, V]  (učenik, fp16/fp32)
    teacher_logits: [B, L, V]  (učitelj, vraćen u fp32)
    labels:         [B, L]     (sa -100 na pad pozicijama)

    Vraća skalar (KL po validnom tokenu). Faktor T^2 se NE primenjuje ovde
    već u ukupnom lossu (vidi combined_distillation_loss).
    """
    # Maska validnih pozicija (ne računamo loss na pad/-100 pozicijama).
    valid_mask = labels != IGNORE_INDEX                 # [B, L] bool

    # Izdvajamo samo validne tokene -> [N, V]. Računamo u float32 radi stabilnosti.
    s = student_logits[valid_mask].float()
    t = teacher_logits[valid_mask].float()

    if s.numel() == 0:
        # Sigurnosna grana: nema validnih tokena u batch-u.
        return student_logits.sum() * 0.0

    # Omekšane raspodele.
    log_p_student = F.log_softmax(s / temperature, dim=-1)
    p_teacher = F.softmax(t / temperature, dim=-1)

    # reduction="batchmean" -> deli sa brojem redova (N validnih tokena),
    # što daje prosečnu KL divergenciju po tokenu.
    kl = F.kl_div(log_p_student, p_teacher, reduction="batchmean")
    return kl


def combined_distillation_loss(student_logits: torch.Tensor,
                               teacher_logits: torch.Tensor,
                               labels: torch.Tensor,
                               ce_loss: torch.Tensor,
                               alpha: float = ALPHA,
                               temperature: float = TEMPERATURE):
    """
    Ukupni hibridni gubitak:

        L_total = alpha * L_CE  +  (1 - alpha) * T^2 * L_KL

    Faktor T^2 je obavezan jer omekšavanje logita (deljenje sa T) skalira
    gradijente faktorom 1/T^2; množenjem sa T^2 vraćamo ih na pravu skalu.

    ce_loss: već izračunat Cross-Entropy (npr. model_outputs.loss iz HF-a),
             koji interno maskira -100 pozicije.

    Vraća: (l_total, l_ce, l_kl) radi logovanja.
    """
    l_kl = kd_kl_loss(student_logits, teacher_logits, labels, temperature)
    l_total = alpha * ce_loss + (1.0 - alpha) * (temperature ** 2) * l_kl
    return l_total, ce_loss, l_kl


# =====================================================================
#  TOP-K VARIJANTA (kad su snimljeni samo K najvećih logita učitelja)
# =====================================================================

def kd_kl_loss_topk(student_logits: torch.Tensor,
                    teacher_topk_values: torch.Tensor,
                    teacher_topk_indices: torch.Tensor,
                    labels: torch.Tensor,
                    temperature: float = TEMPERATURE) -> torch.Tensor:
    """
    KL Divergencija kada za učitelja imamo SAMO top-K logita (+ indekse).

        L_KL = KL( p_teacher_topK  ||  p_student )

    Postupak (na validnim pozicijama, labels != -100):
      1) p_teacher = softmax(topk_values / T) NAD K vrednosti (renormalizovano
         na top-K nosač; rep koji smo odbacili nosi ~0, pa je greška zanemarljiva).
      2) student log-verovatnoće računamo NAD CELIM vokabularom (učenik ima sve
         logite), pa ih "pokupimo" tačno na K indeksa učitelja.
      3) KL sumira samo preko tih K pozicija (jer je p_teacher 0 van top-K).

    student_logits:       [B, L, V]      (učenik — pun vektor)
    teacher_topk_values:  [B, L, K]      (top-K logiti učitelja, fp32)
    teacher_topk_indices: [B, L, K]      (indeksi tih logita u student vokabularu)
    labels:               [B, L]         (sa -100 na pad pozicijama)
    """
    valid_mask = labels != IGNORE_INDEX                      # [B, L]

    s_all = student_logits[valid_mask].float()               # [N, V]
    tk_val = teacher_topk_values[valid_mask].float()         # [N, K]
    tk_idx = teacher_topk_indices[valid_mask].long()         # [N, K]

    if s_all.numel() == 0:
        return student_logits.sum() * 0.0

    # 0) Ćirilični tokeni van igre (vidi MASKIRAJ_CIRILICU gore).
    if MASKIRAJ_CIRILICU:
        cir = cirilicna_maska().to(tk_idx.device)
        latinicno = ~cir[tk_idx]                             # [N, K]
        ima_latinice = latinicno.any(dim=-1)                 # [N]

        global _MASKA_PRIJAVLJENA
        if not _MASKA_PRIJAVLJENA:
            _MASKA_PRIJAVLJENA = True
            p_sirovo = F.softmax(tk_val / temperature, dim=-1)
            print(f"[maska] masa na latinici: "
                  f"{100 * float((p_sirovo * latinicno).sum(-1).mean()):.1f}%  |  "
                  f"pozicija bez ijednog latiničnog tokena: "
                  f"{100 * float((~ima_latinice).float().mean()):.1f}% (izbacuju se iz KL)")

        if not bool(ima_latinice.all()):
            s_all = s_all[ima_latinice]
            tk_val = tk_val[ima_latinice]
            tk_idx = tk_idx[ima_latinice]
            latinicno = latinicno[ima_latinice]
            if s_all.numel() == 0:
                return student_logits.sum() * 0.0

        tk_val = tk_val.masked_fill(~latinicno, float("-inf"))

    # 1) Raspodela učitelja nad top-K (renormalizovano sa temperaturom).
    p_teacher = F.softmax(tk_val / temperature, dim=-1)      # [N, K]

    # 2) Student log-softmax nad CELIM vokabularom, pa "gather" na K indeksa.
    log_p_student_full = F.log_softmax(s_all / temperature, dim=-1)   # [N, V]
    log_p_student_topk = torch.gather(log_p_student_full, 1, tk_idx)  # [N, K]

    # 3) KL po validnom tokenu (prosek). F.kl_div: input=log-prob, target=prob.
    kl = F.kl_div(log_p_student_topk, p_teacher, reduction="batchmean")
    return kl


def combined_distillation_loss_topk(student_logits: torch.Tensor,
                                    teacher_topk_values: torch.Tensor,
                                    teacher_topk_indices: torch.Tensor,
                                    labels: torch.Tensor,
                                    ce_loss: torch.Tensor,
                                    alpha: float = ALPHA,
                                    temperature: float = TEMPERATURE):
    """Hibridni loss kao combined_distillation_loss, ali sa top-K logitima učitelja."""
    l_kl = kd_kl_loss_topk(student_logits, teacher_topk_values,
                           teacher_topk_indices, labels, temperature)
    l_total = alpha * ce_loss + (1.0 - alpha) * (temperature ** 2) * l_kl
    return l_total, ce_loss, l_kl
