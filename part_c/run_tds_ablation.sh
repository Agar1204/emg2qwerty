#!/usr/bin/env bash
# Part C — TDS channel-ablation sweep on single_user (subject 89335547).
#
# Prerequisites (checked at start of this script):
#   - lightning.py uses TDSConvEncoder (not GRU)
#   - config/model/tds_conv_ctc.yaml has padding: [1800, 200]
#
#   16ch: [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]
#    8ch: [0,2,4,6,8,10,12,14]
#    4ch: [0,4,8,12]
#    2ch: [0,8]
#
# Each run trains for 130 epochs, then evaluates its best checkpoint with
# greedy CTC decoding. A val/CER + test/CER summary is written to
# logs/ablation_tds_summary.tsv and printed at the end.
#
# Usage (from the repo root):
#   ./part_c/run_tds_ablation.sh 2>&1 | tee part_c/part_c_tds_ablation_130.txt
#   ./part_c/run_tds_ablation.sh --skip-16
#   SKIP_16CH=1 ./part_c/run_tds_ablation.sh
#   DISABLE_BAND_ROTATION=0 ./part_c/run_tds_ablation.sh   # keep RandomBandRotation
#
# RandomChannelDropout stays at p=0 (no-op) for this sweep. Part 2 enables
# it separately with random_channel_dropout.p=0.1.
#
# Run on a GPU machine, inside your .venv / conda env. This script cds to
# the repo root, so the paths below still resolve after it lives in part_c/.
# Delete existing logs/ablation_tds_*ch dirs before a clean re-run.

set -euo pipefail

cd "$(dirname "$0")/.."

SKIP_16CH="${SKIP_16CH:-0}"
DISABLE_BAND_ROTATION="${DISABLE_BAND_ROTATION:-1}"
MAX_EPOCHS="${MAX_EPOCHS:-130}"

usage() {
    echo "Usage: $0 [--skip-16|--skip-baseline]"
    echo "  Pipe the full sweep log with:"
    echo "    ./part_c/run_tds_ablation.sh 2>&1 | tee part_c/part_c_tds_ablation_130.txt"
}

for arg in "$@"; do
    case "$arg" in
        --skip-16|--skip-baseline)
            SKIP_16CH=1
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $arg" >&2
            usage >&2
            exit 2
            ;;
    esac
done

# Guardrails: fail fast if the repo is still configured for GRU.
if ! grep -qE '^[[:space:]]*encoder_type = TDSConvEncoder\(' emg2qwerty/lightning.py; then
    echo "ERROR: TDSConvEncoder is not the active encoder in emg2qwerty/lightning.py" >&2
    echo "       Uncomment the TDSConvEncoder block before running this sweep." >&2
    exit 1
fi
if grep -qE '^[[:space:]]*encoder_type = GRUEncoder\(' emg2qwerty/lightning.py; then
    echo "ERROR: GRUEncoder is still active in emg2qwerty/lightning.py" >&2
    echo "       Comment it out so only TDSConvEncoder runs." >&2
    exit 1
fi
if ! grep -qE '^[[:space:]]*padding:[[:space:]]*\[1800,[[:space:]]*200\]' config/model/tds_conv_ctc.yaml; then
    echo "ERROR: expected padding: [1800, 200] in config/model/tds_conv_ctc.yaml for TDS" >&2
    exit 1
fi

ROTATION_ARGS=()
if [[ "$DISABLE_BAND_ROTATION" == "1" ]]; then
    ROTATION_ARGS+=("band_rotation.transform.offsets=[0]")
fi

SUMMARY_FILE="logs/ablation_tds_summary.tsv"
mkdir -p logs
printf "channels\tval_CER\ttest_CER\tcheckpoint\n" > "$SUMMARY_FILE"

echo "Part C TDS ablation sweep: max_epochs=${MAX_EPOCHS}, user=single_user"
echo "Band rotation disabled: ${DISABLE_BAND_ROTATION} (1=offsets=[0])"
echo "RandomChannelDropout: p=0 (no-op for this sweep)"
echo ""

extract_metric() {
    local metric="$1" file="$2" value=""
    if [[ -f "$file" ]]; then
        value=$(grep -oE "'${metric}': [0-9]+(\.[0-9]*)?([eE][-+]?[0-9]+)?" "$file" \
            | tail -n 1 \
            | grep -oE "[0-9]+(\.[0-9]*)?([eE][-+]?[0-9]+)?$" || true)
    fi
    printf "%s" "${value:-NA}"
}

find_best_ckpt() {
    local ckpt_dir="$1/checkpoints"
    local best=""
    if [[ -d "$ckpt_dir" ]]; then
        best=$(find "$ckpt_dir" -maxdepth 1 -type f -name 'epoch=*.ckpt' \
            | sort -V | tail -n 1 || true)
    fi
    if [[ -z "$best" ]]; then
        echo "ERROR: no epoch=*.ckpt checkpoint found in $ckpt_dir" >&2
        return 1
    fi
    printf "%s\n" "$best"
}

run_ablation() {
    local n_channels="$1"
    local keep_channels="$2"

    local out_dir="logs/ablation_tds_${n_channels}ch"
    local test_out_dir="logs/ablation_tds_${n_channels}ch_test"
    local train_log="logs/ablation_tds_${n_channels}ch.train.log"
    local test_log="logs/ablation_tds_${n_channels}ch.test.log"

    echo "=================================================================="
    echo "TDS ablation: ${n_channels} channels  keep_channels=${keep_channels}"
    echo "Output dir: ${out_dir}"
    echo "=================================================================="

    python -m emg2qwerty.train \
        user=single_user \
        trainer.accelerator=gpu \
        trainer.devices=1 \
        trainer.max_epochs="$MAX_EPOCHS" \
        channel_ablation.keep_channels="$keep_channels" \
        random_channel_dropout.p=0.0 \
        ${ROTATION_ARGS[@]+"${ROTATION_ARGS[@]}"} \
        hydra.run.dir="$out_dir" \
        2>&1 | tee "$train_log"

    local BEST_CKPT
    BEST_CKPT=$(find_best_ckpt "$out_dir")
    if [[ "$BEST_CKPT" != /* ]]; then
        BEST_CKPT="$PWD/$BEST_CKPT"
    fi
    echo "Best checkpoint: $BEST_CKPT"

    # checkpoint="\"$BEST_CKPT\"" keeps Hydra from splitting on '=' in
    # filenames like epoch=129-step=....ckpt
    python -m emg2qwerty.train \
        user=single_user \
        train=False \
        trainer.accelerator=gpu \
        trainer.devices=1 \
        decoder=ctc_greedy \
        channel_ablation.keep_channels="$keep_channels" \
        random_channel_dropout.p=0.0 \
        checkpoint="\"$BEST_CKPT\"" \
        hydra.run.dir="$test_out_dir" \
        2>&1 | tee "$test_log"

    local val_cer test_cer
    val_cer=$(extract_metric "val/CER" "$train_log")
    test_cer=$(extract_metric "test/CER" "$test_log")
    printf "%s\t%s\t%s\t%s\n" \
        "$n_channels" "$val_cer" "$test_cer" "$BEST_CKPT" >> "$SUMMARY_FILE"
    echo ">> ${n_channels}ch: val/CER=${val_cer}  test/CER=${test_cer}"
}

if [[ "$SKIP_16CH" != "1" ]]; then
    run_ablation 16 "[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]"
else
    echo "Skipping 16-channel baseline (--skip-16 / SKIP_16CH=1)."
fi
run_ablation 8 "[0,2,4,6,8,10,12,14]"
run_ablation 4 "[0,4,8,12]"
run_ablation 2 "[0,8]"

echo ""
echo "=================================================================="
echo "Part C TDS channel ablation summary (${MAX_EPOCHS} epochs, user=single_user)"
echo "Summary file: $SUMMARY_FILE"
echo "=================================================================="
cat "$SUMMARY_FILE"
