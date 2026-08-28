# Destilacija znanja za Whisper Tiny na srpskom jeziku

Kod uz master rad o optimizaciji malih modela za automatsko prepoznavanje govora
na srpskom jeziku. Whisper Tiny (39 M parametara) se obučava na tri načina —
finim podešavanjem, destilacijom znanja iz modela Whisper Large-v3, i iterativnim
ponovnim učenjem na sopstvenim greškama — pa se ta tri pristupa mere istim
postupkom nad istim test skupom.

## Rezultati

Test skup: 2.239 uzoraka koje nijedan model nije video tokom obučavanja. Pre
poređenja tekst se normalizuje na mala slova, bez interpunkcije, sa pismom
svedenim na latinicu.

| model | parametara | podudarnost | prosečan WER | zbirni WER | medijana WER | WER > 100 % |
|---|---|---|---|---|---|---|
| whisper-tiny, bez treninga | 39 M | 29,01 % | 95,25 % | 90,21 % | 77,8 % | 171 |
| whisper-tiny, fino podešavanje | 39 M | 76,14 % | 56,80 % | 39,62 % | 23,1 % | 85 |
| whisper-tiny, destilacija | 39 M | 74,64 % | 39,80 % | 36,25 % | 26,7 % | 39 |
| whisper-tiny, destilacija + 1 runda | 39 M | 74,77 % | 38,19 % | 35,81 % | 25,9 % | 47 |
| **whisper-tiny, destilacija + 2 runde** | 39 M | **76,03 %** | **35,71 %** | **33,68 %** | **24,4 %** | **38** |
| whisper-large-v3, učitelj | 1.550 M | 81,40 % | 30,01 % | 26,11 % | 17,6 % | 22 |

Podudarnost je udeo poklapanja na nivou reči (`difflib.SequenceMatcher`), veće je
bolje. Zbirni WER je ukupan broj grešaka podeljen ukupnim brojem reči i otporniji
je na kratke iskaze od proseka po uzorku, koji jedan degenerisan primer može da
podigne za desetine poena. Kolona `WER > 100 %` broji uzorke na kojima je
hipoteza duža od reference, što po pravilu znači da je dekodiranje upalo u petlju.

Učenik posle dve runde dostiže 93 % tačnosti učitelja uz 40 puta manje parametara.

### Osetljivost na odnos članova gubitka

Hibridni gubitak destilacije glasi:

```
L = α · L_CE + (1 − α) · T² · L_KL
```

Faktor `T²` nadoknađuje smanjenje gradijenata koje nastaje deljenjem logita
temperaturom, ali pri višim temperaturama daje destilacionom članu nesrazmernu
težinu. Sa `α = 0,5` i `T = 4` odnos je `0,5 · CE` prema `8 · KL`, dakle učitelj
nadglasava referentne labele šesnaest naprema jedan:

| postavka | test WER | podudarnost |
|---|---|---|
| α = 0,5, T = 4 | 72,99 % | 52,87 % |
| α = 0,9, T = 1 | 38,19 % | 74,77 % |

Ista runda, isti podaci, isti polazni model — razlika dolazi isključivo od dva
broja u funkciji gubitka.

## Modeli

Obučeni modeli su na Hugging Face-u:

- [BogdanTomic/whisper-tiny-sr-finetuned](https://huggingface.co/BogdanTomic/whisper-tiny-sr-finetuned) — fino podešavanje
- [BogdanTomic/whisper-tiny-sr-distilled](https://huggingface.co/BogdanTomic/whisper-tiny-sr-distilled) — destilacija
- [BogdanTomic/whisper-tiny-sr-distilled-iterative](https://huggingface.co/BogdanTomic/whisper-tiny-sr-distilled-iterative) — destilacija + dve runde

```python
from transformers import pipeline

pipe = pipeline("automatic-speech-recognition",
                model="BogdanTomic/whisper-tiny-sr-distilled-iterative")
print(pipe("snimak.wav", generate_kwargs={"language": "serbian",
                                          "task": "transcribe"})["text"])
```

Učitelj je [Sagicc/whisper-large-v3-sr-combined](https://huggingface.co/Sagicc/whisper-large-v3-sr-combined).

## Struktura

### Priprema korpusa — `datafilters/`

| skripta | šta radi |
|---|---|
| `1.1_grupisanje_i_pregled_podataka.py` | grupisanje sirovih snimaka i pregled korpusa |
| `2.1_podela_uzoraka_po_glasu.py` | ECAPA-TDNN vektori boje glasa za svaki snimak |
| `2.2_grupisanje_uzoraka_po_glasu.py` | klasterovanje vektora, mapiranje snimak → govornik |
| `2.3_uklanjanje_podataka_sa_najmanje_govornika.py` | uklanjanje klastera sa premalo materijala |
| `2.4_secenje_prevelikih_podataka_govornika.py` | ograničavanje dominantnih govornika |
| `3.1_stratifikacija.py` | podela na train / val / test uz ravnomernu raspodelu govornika |
| `3.2_force_alignment.py` | prisilno poravnanje zvuka i teksta, skor poravnanja |
| `3.3_string_comparation.py` | provera konzistentnosti transkripta preko SequenceMatcher-a |
| `3.4_test_single_force_alignment.py` | provera poravnanja nad pojedinačnim snimkom |

### Prikaz podataka — `data_display/`

Grafici raspodele trajanja, izvora, govornika i skorova poravnanja.

### Fino podešavanje — `finetuning/`

| skripta | šta radi |
|---|---|
| `4.1_train.py` | fino podešavanje whisper-tiny, 5 epoha, lr 1e-5 |
| `4.2_test.py` | merenje podudarnosti nad test skupom |
| `4.3_test_large_model.py` | merenje velikog modela (zastarelo, koristi drugi model od učitelja) |

### Destilacija — `destilation/`

| skripta | šta radi |
|---|---|
| `distill_utils.py` | konfiguracija, hibridni gubitak, poravnanje rečnika učitelja i učenika |
| `4.0_extract_all_logits.py` | jednokratno izdvajanje logita učitelja nad celim bazenom |
| `4.1.1_prepare_logits.py` | manifest runde iz keširanih logita, bez pokretanja učitelja |
| `4.2_train_distill.py` | obučavanje učenika hibridnim gubitkom |
| `test_all_models.py` | merenje svih modela po rundama nad test skupom |
| `izmeri_model.py` | merenje jednog modela zadatog putanjom ili HF identifikatorom |
| `test_distilled.py` | starije merenje destilovanog modela |
| `4.1_destilacija.py`, `4.1_extract_logits.py`, `online_distill.py`, `diag.py` | ranije verzije, zadržane radi traga o razvoju |

Logiti učitelja se ne čuvaju kao pun vektor od 51.865 vrednosti po poziciji nego
samo 50 najvećih sa indeksima, čime je utrošak prostora smanjen oko petsto puta
uz zanemarljiv gubitak informacije.

Rečnici učitelja i učenika razlikuju se u jednom tokenu — whisper-large-v3 ima
51.866 tokena jer uvodi `<|yue|>` u sredinu rečnika, pa su svi specijalni tokeni
posle njega pomereni. Zbog toga se kolone logita preslikavaju po imenu tokena, a
ne po poziciji.

### Iterativno učenje na greškama — `final_error_relearning/`

| skripta | šta radi |
|---|---|
| `1_pripremi.py` | jedan bazen od train + train_extra, strukturni filter labela |
| `2_runda.py` | sastav runde po pravilu 70/30 i augmentacija |
| `3_dijagnostika.py` | WER po uzorku i klasifikacija grešaka po kategorijama |
| `common.py` | poravnanje, fonetska distanca, augmentacija, omotač oko Whisper modela |
| `config.py` | sva podešavanja na jednom mestu |
| `pokreni_runde.sh` | ceo lanac rundi, jedna za drugom |

Detaljan opis postupka je u [`final_error_relearning/README.md`](final_error_relearning/README.md).

Greške se svrstavaju u sedam kategorija — akustika, jezički model, nepoznata reč,
halucinacija, opšta umetanja, prekid i tih segment — na osnovu poravnanja hipoteze
i reference i normalizovanog rastojanja nad nizom glasova. Izbor uzoraka za
narednu rundu prati tu raspodelu, pa se najviše smanjuju baš one kategorije na
koje je usmeren:

| kategorija | runda 1 | runda 5 | promena |
|---|---|---|---|
| halucinacija | 7.768 | 4.687 | −39,7 % |
| tih segment | 4.290 | 3.725 | −13,2 % |
| nepoznata reč | 7.866 | 6.930 | −11,9 % |
| prekid | 2.048 | 1.863 | −9,0 % |
| jezički model | 12.441 | 11.829 | −4,9 % |
| akustika | 6.851 | 7.016 | +2,4 % |
| **ukupno** | **44.171** | **39.676** | **−10,2 %** |

Akustičke greške ostaju nepromenjene, što je očekivano: njih ne rešava izbor
uzoraka nego kvalitet snimka.

## Pokretanje

```bash
pip install -r requirements.txt
```

Priprema korpusa ide redom brojeva u `datafilters/`. Zatim:

```bash
# fino podešavanje
cd finetuning && python 4.1_train.py && python 4.2_test.py

# destilacija: jednom se izdvoje logiti učitelja, pa se obučava učenik
cd destilation
python 4.0_extract_all_logits.py
python 4.2_train_distill.py --od-modela openai/whisper-tiny \
    --logiti ../final_error_relearning/podaci/logiti/bazen \
    --izlaz ./whisper-tiny-distilled-serbian --epohe 2

# iterativno učenje na greškama
cd ../final_error_relearning
python 1_pripremi.py
bash pokreni_runde.sh

# merenje
cd ../destilation && python test_all_models.py
```

Putanje do podataka i modela zadaju se u `final_error_relearning/config.py` ili
preko promenljivih okruženja `DATASET_ROOT`, `TEACHER_MODEL_ID`, `PKL_DATASET_PATH`.

## Podaci

Korpus od oko 200 sati govora na srpskom jeziku prikupljen je iz javno dostupnih
izvora. Konačan skup ima 41.082 uzorka za obučavanje, uz odvojene validacioni
(2.219) i test skup (2.239).

**Korpus, transkripti i vektori boje glasa nisu deo ovog repozitorijuma** — zbog
autorskih prava nad izvornim snimcima i zaštite podataka o ličnosti govornika. U
repozitorijumu je samo kod, tako da je postupak ponovljiv nad drugim materijalom.
