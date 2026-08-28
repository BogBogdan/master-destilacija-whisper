# Ponovno učenje na greškama

Tri skripte. Prva jednom, druge dve u petlji, po jednom u svakoj rundi.

```
1_pripremi.py     jednom   jedan bazen (train + train_extra), filtriraj labele
   ↓
┌─ 2_runda.py       ×4     napravi train za rundu + augmentacija
│  ↓
│  4.1_extract_logits.py   logiti učitelja NA TOM audiu
│  ↓
│  4.2_train_distill.py    2 epohe
│  ↓
└─ 3_dijagnostika.py       val WER + WER po uzorku → ulaz za sledeću rundu
```

## Osnovna ideja

Postoji **jedan bazen** od 41.082 uzorka. Podela na `train` i `train_extra` je
samo trag početnog nasumičnog deljenja i dalje ne znači ništa — svake runde se
train pravi iznova iz celog bazena.

## Redosled

```bash
python 1_pripremi.py
#   → pročitaj podaci/rucni_pregled.txt

# runda 1 — kreće od destilovanog modela
python 2_runda.py --runda 1
#   → logiti (vidi „Između koraka 2 i 3"), pa trening:
cd ../destilation && python 4.2_train_distill.py \
    --od-modela ./whisper-tiny-distilled-serbian \
    --logiti ../final_error_relearning/podaci/logiti/runda1 \
    --izlaz  ../final_error_relearning/podaci/model_runda1 && cd -
python 3_dijagnostika.py --runda 1 --model podaci/model_runda1
python 3_dijagnostika.py --runda 1 --skoruj-bazen

# runda 2 — NASTAVLJA od modela runde 1
python 2_runda.py --runda 2 --skorovi podaci/bazen_skorovi_r1.jsonl
cd ../destilation && python 4.2_train_distill.py \
    --od-modela ../final_error_relearning/podaci/model_runda1 \
    --logiti ../final_error_relearning/podaci/logiti/runda2 \
    --izlaz  ../final_error_relearning/podaci/model_runda2 && cd -
python 3_dijagnostika.py --runda 2 --model podaci/model_runda2
python 3_dijagnostika.py --runda 2 --skoruj-bazen

# runde 3 i 4 isto: --od-modela uvek pokazuje na model PRETHODNE runde

# na kraju, jednom
python 3_dijagnostika.py --runda 4 --skup test
python 3_dijagnostika.py --runda 4 --skup unseen
cd ../destilation && python test_all_models.py     # sve runde na test skupu
```

> **`--od-modela` je obavezan.** Bez njega trening kreće od praznog
> `openai/whisper-tiny`, pa runda N ne vidi ništa iz rundi 1…N−1 i cela petlja
> gubi smisao. Svaki model zapiše `poreklo.json` sa tim od čega je krenuo —
> tu se posle proverava da li se lanac stvarno nastavljao.

Staje se ranije od 4 runde ako `3_dijagnostika.py` javi da validacioni WER više ne pada.

## Podešavanje

```bash
export DATASET_ROOT=/putanja/do/datasets
export STUDENT_MODEL_DIR=/putanja/do/whisper-tiny-distilled-serbian
```

`STUDENT_MODEL_DIR` koriste skripte za merenje (`config.py` → `cfg.UCENIK`).
Trening od njega **ne zavisi** — njemu se model prosleđuje preko `--od-modela`.

## Korak 1 — priprema bazena (jednom)

Nijedna labela nije ručno proverena, pa filter ide preko celog bazena:

- **strukturno:** ponovljen n-gram ≥ 3 puta, manje od 3 reči, trajanje i odnos
  znak/sekunda van fizičkih granica;
- **kvantilno, unutar bazena:** donjih 5% `avg_logprob`, gornjih 5% `no_speech_prob`,
  repovi 1% odnosa znak/sekunda.

`avg_logprob` se dobija **teacher forcing-om nad postojećom labelom** — koliko
učitelj veruje toj labeli — a ne ponovnim dekodiranjem.

| fajl | šta je |
|---|---|
| `podaci/bazen.jsonl` | ceo bazen sa metrikama i `prosao` |
| `podaci/rucni_pregled.txt` | **40 najgorih koji su PROŠLI filter** |
| `podaci/odbaceno_primeri.txt` | 100 odbačenih — da vidiš da filter nije prestrog |

## Korak 2 — train za rundu

Po svakom govorniku posebno:

| slučaj | šta se uzima |
|---|---|
| < 500 uzoraka | **svi** — nema šta da se seče |
| ≥ 500 uzoraka | 500: **70% onih koje model zna** (najniži WER) + **30% loših** (najviši WER) |

Runda 1 je sve nasumično, jer još nema izmerenog WER-a.

Na tvojim podacima: 208 govornika ima manje od 500, 12 ide na kapu → **19.180
uzoraka po rundi**. Bez kape bi klaster 229 sam nosio 7.255.

### Augmentacija ide po tome koliko je puta uzorak već viđen

Evidencija je u `podaci/videno.json`:

```json
{"uzorak_0186_c59b44": {"puta": 2, "runde": [1, 3]}}
```

Iz nje izlazi jačina:

```
j = min(1, viđen_puta / 3)

0 puta  →  j = 0.00  →  čist snimak, bez ikakve izmene
1 put   →  j = 0.33  →  blaga
2 puta  →  j = 0.67  →  jača
3+      →  j = 1.00  →  puna
```

Svi parametri se izvuku nasumično pa pomnože sa `j`, pa kod `j = 0` sve ispada
u nulu bez ijednog `if`-a:

```
brzina  = 1 + j·(b − 1)        b ~ {0.9 … 1.1}
rt60    = j · r                r ~ [0.15, 0.6] s
snr     = 40 − j·(40 − s)      s ~ [8, 25] dB      (40 dB = nečujno)
vtlp α  = 1 + j·(a − 1)        a ~ [0.9, 1.1]
maske   = j · puna_širina
```

Ne gleda se ni veličina govornika ni uloga uzorka — samo koliko ga je model
već čuo. Nov uzorak ulazi netaknut, ponovljeni se sve više izobličava.

### Šta zapravo pomera Whisper tiny

Mel je uvek 80×3000, dopunjen do 30 s, pa promena trajanja malo menja ono što
model vidi. Po stvarnom efektu:

| izmena | efekat | gde se primenjuje |
|---|---|---|
| maskiranje mela (SpecAugment) | **najjači** | na karakteristikama |
| šum na kontrolisanom SNR-u | jak | na talasu |
| eho (RT60) | jak | na talasu |
| VTLP — savijanje frekvencijske ose | srednji, pomera formante | na karakteristikama |
| brzina / trajanje | slab | na talasu |

Šum, eho i brzina menjaju wav i pišu se na disk. VTLP i maske idu na mel, pa se
ne mogu upisati u wav — oni idu u manifest kao specifikacija:

```json
{"vtlp": 1.031, "freq": [[22, 8]], "time": [[110, 6]]}
```

## Između koraka 2 i 3 — logiti i trening

Logiti se generišu **na tačno onom audiu koji student vidi**, i nikad se ne
recikliraju iz prethodne runde. Skripta upozori ako u folderu logita te runde
već ima fajlova.

### Patch za `destilation/4.1_extract_logits.py`

```python
import sys; sys.path.insert(0, "../final_error_relearning")
import common as c

PKL_DATASET_PATH = "../final_error_relearning/podaci/runda1.pkl"
LOGITS_DIR = "../final_error_relearning/podaci/logiti/runda1"

SPEC = {m["uid"]: m["spec"] for m in
        c.citaj("../final_error_relearning/podaci/runda1_manifest.jsonl")}

# u AudioTextDataset.__getitem__, odmah posle feature_extractor-a:
feat = processor.feature_extractor(audio, sampling_rate=16000).input_features[0]
feat = c.primeni_spec(feat, SPEC.get(c.uid(item["path"])))

# u manifest entry, da ga 4.2 dobije bez ponovnog čitanja:
manifest[i]["spec"] = SPEC.get(c.uid(batch["path"][j]))
```

### Patch za `destilation/4.2_train_distill.py`

```python
import sys; sys.path.insert(0, "../final_error_relearning")
import common as c

feat = processor.feature_extractor(audio, sampling_rate=16000).input_features[0]
feat = c.primeni_spec(feat, entry.get("spec"))    # ISTA izmena kao kod učitelja
```

VTLP i maske idu na mel karakteristike, a učitelj i učenik su dva odvojena
procesa. Da svaki zove random, videli bi različit ulaz i destilacija bi učila šum.

**Ostalo je već ispravno:** teacher forcing na istim tokenima, `T²` skaliranje u
`combined_distillation_loss_topk`. Jedina izmena: `TOP_K = 50` u `distill_utils.py`
(sada je 100). Ako menjaš `TEMPERATURE` između rundi, moraš ponovo da izvučeš
logite — pokrivenost top-K se meri na toj temperaturi.

Trening: `--epohe 2` po rundi, 4 runde, uvek `--od-modela <prethodna runda>`.

### Otvoreno: učitelj piše ćirilicom, labele su latinica

Učitelj (`Sagicc/whisper-large-v3-sr-combined`) piše ćirilicom, a reference su
latinica. U lossu se to sudara:

```
L = 0.5·CE + 0.5·T²·KL = 0.5·CE + 8·KL        (T = 4)
```

CE vuče latinicu, KL vuče ćirilicu i to sa 16× većim koeficijentom — izlaz
ispada mešan (`to je велика и компликована тема`). Nije rešeno; opcije su
maskiranje ćiriličnih tokena u učiteljevoj raspodeli unutar `kd_kl_loss_topk`,
ili spuštanje `TEMPERATURE`. `test_all_models.py` meri udeo ćirilice po modelu.

## Korak 3 — dijagnostika

Poravnava hipotezu i referencu i svaku grešku svrstava:

| greška | kategorija | šta znači |
|---|---|---|
| supstitucija, fonetska distanca ≤ 0.30 | `akustika` | model nije čuo |
| distanca > 0.30, reč postoji u korpusu | `jezicki_model` | dekoder gura verovatniju reč |
| distanca > 0.30, reč ne postoji | `nepoznata_rec` | izmišljena reč |
| insertion uz petlju ili tišinu | `halucinacija` | učitelj halucinira |
| deletion na kraju iskaza | `truncation` | dekodiranje prekinuto |
| deletion u sredini | `tih_segment` | prošao tih deo |

Fonemski niz za srpski ide direktno iz ortografije — spajaju se samo digrafi
`lj`, `nj`, `dž`. Ispisuje WER po kategoriji, po govorniku i po SNR-u.

Šta se radi sa nalazom:

- **akustika dominira** → jača augmentacija, raznovrsniji uslovi snimanja;
- **jezičke greške dominiraju** → tekstualna raznolikost; dodavanje audia neće pomoći;
- **halucinacije dominiraju** → pooštri filter na labelama, **ne dodaji podatke**;
- **deletion dominira** → granice sečenja i tihi segmenti.

`--skoruj-bazen` pušta studenta preko celog bazena i upiše WER po uzorku — to je
ulaz za izbor 70/30 u sledećoj rundi.

## Napomene

- Prag 0.30 je čista normalizovana Levenshtein distanca, pa jedna izmena u
  troglasnoj reči daje 0.33 — `šta→sta` pada u „daleko". Ako smeta,
  `PRAG_FONETSKI = 0.35`.
- `snr_db` i `udeo_tisine` su grube procene iz energije okvira, bez VAD-a.
- Reverb je sintetički (eksponencijalno opadajući šum). Ako imaš snimljene
  impulsne odzive, zameni `_rir()` u `common.py`.
- Testirano ovde: sastav runde, skaliranje jačine, VTLP, maske, fonetska
  distanca, klasifikacija grešaka. **Nije testirano:** delovi koji traže audio i
  model — pusti ih prvo sa `--limit 300`.
