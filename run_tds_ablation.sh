#!/usr/bin/env bash
# TDS channel-ablation sweep on single_user (subject 89335547), 40 epochs.
#
#   16ch: [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]
#    8ch: [0,2,4,6,8,10,12,14]
#    4ch: [0,4,8,12]
#    2ch: [0,8]
#
# Each run trains, then immediately evaluates its best checkpoint on the
# test set with greedy CTC decoding. A val/CER + test/CER summary is
# written to logs/ablation_tds_summary.tsv and printed at the end.
#
# Usage:
#   ./run_tds_ablation.sh                  # full sweep, incl. 16ch baseline
#   ./run_tds_ablation.sh --skip-16        # skip 16ch (teammate ran it)
#   SKIP_16CH=1 ./run_tds_ablation.sh      # same, via environment
#   DISABLE_BAND_ROTATION=0 ./run_tds_ablation.sh
#                                          # keep RandomBandRotation as-is
#
# Strict-ablation note: ChannelAblation is placed AFTER RandomBandRotation
# in config/transforms/log_spectrogram.yaml, so masked indices stay zero.
# However, the roll can move a neighbouring (dropped) electrode into a
# kept index before masking. To ablate physical electrodes strictly, this
# script disables train-time band rotation (offsets=[0]) for *every* run
# in the sweep -- including the 16ch control -- so channel count is the
# only thing that varies. Set DISABLE_BAND_ROTATION=0 to restore the
# original baseline augmentation instead.
#
# Run from the repo root, in the emg2qwerty conda env, on a GPU machine.
# Re-running into an existing logs/ablation_tds_*ch directory will reuse
# that Hydra output dir; delete it first for a clean re-run.

set -euo pipefail
set -o pipefail

SKIP_16CH="${SKIP_16CH:-0}"
DISABLE_BAND_ROTATION="${DISABLE_BAND_ROTATION:-1}"

usage() {
    echo "Usage: $0 [--skip-16|--skip-baseline]"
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

# Extra Hydra override(s) shared by all training runs in the sweep.
ROTATION_ARGS=()
if [[ "$DISABLE_BAND_ROTATION" == "1" ]]; then
    ROTATION_ARGS+=("band_rotation.transform.offsets=[0]")
fi

SUMMARY_FILE="logs/ablation_tds_summary.tsv"
mkdir -p logs
printf "channels\tval_CER\ttest_CER\tcheckpoint\n" > "$SUMMARY_FILE"

# Print the last '<metric>': <number> occurrence in a log file (or NA).
extract_metric() {
    local metric="$1" file="$2" value=""
    if [[ -f "$file" ]]; then
        value=$(grep -oE "'${metric}': [0-9]+(\.[0-9]*)?([eE][-+]?[0-9]+)?" "$file" \
            | tail -n 1 \
            | grep -oE "[0-9]+(\.[0-9]*)?([eE][-+]?[0-9]+)?$" || true)
    fi
    printf "%s" "${value:-NA}"
}

# The ModelCheckpoint callback monitors val/CER (save_top_k=1, plus
# save_last -> last.ckpt), so the epoch=*.ckpt file in the run's
# checkpoints/ dir is the best (lowest val/CER) checkpoint.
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

    # ---- Train (40 epochs) ----
    # NOTE: ${ROTATION_ARGS[@]+...} is the set -u-safe empty-array expansion.
    python -m emg2qwerty.train \
        user=single_user \
        trainer.accelerator=gpu \
        trainer.devices=1 \
        trainer.max_epochs=40 \
        channel_ablation.keep_channels="$keep_channels" \
        ${ROTATION_ARGS[@]+"${ROTATION_ARGS[@]}"} \
        hydra.run.dir="$out_dir" \
        2>&1 | tee "$train_log"

    # ---- Find best checkpoint ----
    local BEST_CKPT
    BEST_CKPT=$(find_best_ckpt "$out_dir")
    # Make absolute: the test run may execute from a different Hydra cwd.
    if [[ "$BEST_CKPT" != /* ]]; then
        BEST_CKPT="$PWD/$BEST_CKPT"
    fi
    echo "Best checkpoint: $BEST_CKPT"

    # ---- Test evaluation (greedy CTC) on the best checkpoint ----
    # checkpoint="\"$BEST_CKPT\"" : the embedded quotes stop Hydra from
    # mis-parsing the '=' signs in e.g. epoch=39-step=....ckpt filenames.
    # The same channel_ablation override is passed so test-time masking
    # matches training (val/test transforms include ChannelAblation).
    python -m emg2qwerty.train \
        user=single_user \
        train=False \
        trainer.accelerator=gpu \
        trainer.devices=1 \
        decoder=ctc_greedy \
        channel_ablation.keep_channels="$keep_channels" \
        checkpoint="\"$BEST_CKPT\"" \
        hydra.run.dir="$test_out_dir" \
        2>&1 | tee "$test_log"

    # ---- Record summary (val from training, test from test eval) ----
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
echo "TDS channel ablation summary (40 epochs, user=single_user)"
echo "Summary file: $SUMMARY_FILE"
echo "=================================================================="
cat "$SUMMARY_FILE"
