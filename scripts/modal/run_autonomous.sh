#!/bin/bash
# Autonomous Modal runner: preflight -> single variant -> report
# Logs everything to /home/ff235/dev/podcast_ai/output/modal_run.log

set -euo pipefail
LOG="/home/ff235/dev/podcast_ai/output/modal_run.log"
SCRIPT="/home/ff235/dev/podcast_ai/scripts/modal/longform.py"
cd /home/ff235/dev/podcast_ai

mkdir -p output
echo "=== AUTONOMOUS MODAL RUN ===" > "$LOG"
echo "Started: $(date)" >> "$LOG"

# Step 1: Wait for any in-progress preflight to finish, or run one
echo "[$(date +%H:%M:%S)] Step 1: Preflight check" >> "$LOG"
modal run "$SCRIPT" --check >> "$LOG" 2>&1
PREFLIGHT_EXIT=$?

if [ $PREFLIGHT_EXIT -ne 0 ]; then
    echo "[$(date +%H:%M:%S)] PREFLIGHT FAILED (exit $PREFLIGHT_EXIT). Stopping." >> "$LOG"
    echo "RESULT: PREFLIGHT_FAILED" >> "$LOG"
    exit 1
fi

# Check if preflight actually passed
if grep -q "PREFLIGHT PASSED\|'status': 'ok'" "$LOG"; then
    echo "[$(date +%H:%M:%S)] Preflight passed. Proceeding to GPU jobs." >> "$LOG"
else
    echo "[$(date +%H:%M:%S)] Preflight output unclear. Check log. Stopping." >> "$LOG"
    echo "RESULT: PREFLIGHT_UNCLEAR" >> "$LOG"
    exit 1
fi

# Step 2: Run all 4 chunked variants sequentially
VARIANTS="calm_audio_tags calm_text_tags dramatic_audio_tags dramatic_text_tags"
for VARIANT in $VARIANTS; do
    echo "" >> "$LOG"
    echo "[$(date +%H:%M:%S)] Running $VARIANT on A10G (~\$0.18, ~10 min)" >> "$LOG"
    modal run "$SCRIPT" --variant "$VARIANT" >> "$LOG" 2>&1
    VARIANT_EXIT=$?

    if [ $VARIANT_EXIT -ne 0 ]; then
        echo "[$(date +%H:%M:%S)] $VARIANT FAILED (exit $VARIANT_EXIT)." >> "$LOG"
        echo "RESULT: ${VARIANT}_FAILED" >> "$LOG"
        # Continue with next variant instead of stopping
        continue
    fi

    # Check for success
    if grep -q "'status': 'ok'" "$LOG"; then
        echo "[$(date +%H:%M:%S)] $VARIANT SUCCEEDED." >> "$LOG"
    else
        echo "[$(date +%H:%M:%S)] $VARIANT completed but status unclear." >> "$LOG"
    fi
done

# Download all results
echo "" >> "$LOG"
echo "[$(date +%H:%M:%S)] Downloading results..." >> "$LOG"
mkdir -p /home/ff235/dev/podcast_ai/output/longform_test_modal_chunked
modal volume get fish-speech-data output/chunked/ /home/ff235/dev/podcast_ai/output/longform_test_modal_chunked/ >> "$LOG" 2>&1

echo "" >> "$LOG"
echo "[$(date +%H:%M:%S)] Final volume contents:" >> "$LOG"
modal volume ls fish-speech-data output/chunked/ >> "$LOG" 2>&1

echo "RESULT: ALL_DONE" >> "$LOG"
echo "Finished: $(date)" >> "$LOG"
