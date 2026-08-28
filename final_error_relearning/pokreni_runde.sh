#!/usr/bin/env bash
# Petlja ponovnog ucenja na greskama, sve runde jedna za drugom.
# Svaka runda nastavlja od modela prethodne; runda 1 krece od destilovanog.
#
#   bash pokreni_runde.sh          # runde 1..5
#   bash pokreni_runde.sh 3        # nastavi od runde 3

set -euo pipefail

FER="$HOME/master-rad/final_error_relearning"
DEST="$HOME/master-rad/destilation"
PODACI="$FER/podaci"
BAZEN_LOGITI="$PODACI/logiti/bazen"
POLAZNI="${POLAZNI:-$DEST/whisper-tiny-distilled-serbian}"
EPOHA="${EPOHA:-2}"
POSLEDNJA="${POSLEDNJA:-5}"
OD_RUNDE="${1:-1}"

for p in "$FER" "$DEST" "$PODACI/bazen.jsonl" "$BAZEN_LOGITI" "$POLAZNI"; do
    [ -e "$p" ] || { echo "GRESKA: ne postoji $p"; exit 1; }
done
echo "Logiti bazena: $(ls "$BAZEN_LOGITI" | wc -l) fajlova"

# Evidencija vidjenog odredjuje jacinu augmentacije, pa mora biti prazna na pocetku.
if [ "$OD_RUNDE" -eq 1 ] && [ -f "$PODACI/videno.json" ]; then
    echo "GRESKA: podaci/videno.json postoji, a krecemo od runde 1."
    echo "        mv $PODACI/videno.json $PODACI/videno.json.staro"
    exit 1
fi

for N in $(seq "$OD_RUNDE" "$POSLEDNJA"); do
    PRETHODNA=$((N - 1))
    if [ "$N" -eq 1 ]; then
        OD_MODELA="$POLAZNI"
    else
        OD_MODELA="$PODACI/model_runda$PRETHODNA"
        [ -d "$OD_MODELA" ] || { echo "GRESKA: nema $OD_MODELA"; exit 1; }
    fi

    echo
    echo "===== RUNDA $N (krece od: $OD_MODELA) ====="

    cd "$FER"
    SKOROVI="$PODACI/bazen_skorovi_r$PRETHODNA.jsonl"
    if [ "$N" -eq 1 ]; then
        python 2_runda.py --runda 1
    elif [ -f "$SKOROVI" ]; then
        python 2_runda.py --runda "$N" --skorovi "$SKOROVI"
    else
        echo "GRESKA: nema $SKOROVI, izbor 70/30 bi bio nasumican."
        echo "        pusti prvo: python 3_dijagnostika.py --runda $PRETHODNA \\"
        echo "                      --model $PODACI/model_runda$PRETHODNA --skoruj-bazen"
        exit 1
    fi

    cd "$DEST"
    python 4.1.1_prepare_logits.py \
        --runda "$N" \
        --pkl   "$PODACI/runda$N.pkl" \
        --bazen "$BAZEN_LOGITI" \
        --izlaz "$PODACI/logiti/runda$N"

    python 4.2_train_distill.py \
        --od-modela "$OD_MODELA" \
        --logiti    "$PODACI/logiti/runda$N" \
        --izlaz     "$PODACI/model_runda$N" \
        --epohe     "$EPOHA"

    cd "$FER"
    python 3_dijagnostika.py --runda "$N" --model "$PODACI/model_runda$N"
    python 3_dijagnostika.py --runda "$N" --model "$PODACI/model_runda$N" --skoruj-bazen

    echo "RUNDA $N gotova -> $PODACI/model_runda$N"
done

echo
echo "===== SVE RUNDE GOTOVE, test svih modela ====="
cd "$DEST"
python test_all_models.py
