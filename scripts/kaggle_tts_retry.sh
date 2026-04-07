#!/bin/bash
# Kaggle TTS benchmark with P100 retry — reuses suroor_ai's proven pattern.
# Automatically re-pushes if P100 assigned. Max 10 retries, 3-min intervals.
#
# Usage: bash scripts/kaggle_tts_retry.sh

set -euo pipefail

KERNEL="deepskypartners/podcast-ai-tts-benchmark"
NOTEBOOK_DIR="notebooks/kaggle"
OUTPUT_DIR="output/kaggle_benchmark"
MAX_RETRIES=10
CHECK_INTERVAL=180  # 3 minutes
KAGGLE="kaggle"

log() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*"; }

mkdir -p "$OUTPUT_DIR"

# Initial push
log "Pushing kernel (initial)..."
cd "$NOTEBOOK_DIR"
$KAGGLE kernels push --accelerator NvidiaTeslaT4 2>/dev/null || {
    log "Initial push failed (rate limit?). Waiting 60s..."
    sleep 60
    $KAGGLE kernels push --accelerator NvidiaTeslaT4 2>/dev/null || { log "Push failed again"; exit 1; }
}
cd - > /dev/null
log "Pushed. Waiting ${CHECK_INTERVAL}s for startup..."
sleep $CHECK_INTERVAL

for attempt in $(seq 1 $MAX_RETRIES); do
    status=$($KAGGLE kernels status $KERNEL 2>/dev/null | grep -oP 'status "\K[^"]+' || echo "UNKNOWN")
    log "[$attempt/$MAX_RETRIES] Status: $status"

    if [[ "$status" == *"RUNNING"* || "$status" == *"QUEUED"* ]]; then
        log "Still running/queued, waiting ${CHECK_INTERVAL}s..."
        sleep $CHECK_INTERVAL
        continue
    fi

    if [[ "$status" == *"COMPLETE"* || "$status" == *"complete"* ]]; then
        log "Kernel finished. Downloading outputs..."
        mkdir -p "$OUTPUT_DIR"
        $KAGGLE kernels output $KERNEL -p "$OUTPUT_DIR" 2>/dev/null

        # Check if it was a P100 abort
        if [[ -f "$OUTPUT_DIR/state.json" ]] && grep -q '"aborted"' "$OUTPUT_DIR/state.json"; then
            log "P100 abort detected. Re-pushing..."
        else
            log "Real completion! Results:"
            cat "$OUTPUT_DIR/state.json" 2>/dev/null
            log "Audio files:"
            ls -la "$OUTPUT_DIR/audio/" 2>/dev/null || log "No audio directory"
            exit 0
        fi
    fi

    if [[ "$status" == *"ERROR"* || "$status" == *"error"* ]]; then
        log "Error detected. Downloading logs..."
        mkdir -p "/tmp/tts_attempt_$attempt"
        $KAGGLE kernels output $KERNEL -p "/tmp/tts_attempt_$attempt" 2>/dev/null

        # Check if P100 abort
        if [[ -f "/tmp/tts_attempt_$attempt/state.json" ]] && grep -q "capability 6.0" "/tmp/tts_attempt_$attempt/state.json"; then
            log "P100 assigned. Re-pushing (attempt $attempt)..."
        else
            log "Non-P100 error. Check /tmp/tts_attempt_$attempt/"
            cat "/tmp/tts_attempt_$attempt/state.json" 2>/dev/null
            tail -20 "/tmp/tts_attempt_$attempt/"*.log 2>/dev/null
            exit 1
        fi
    fi

    # Re-push
    log "Re-pushing kernel..."
    cd "$NOTEBOOK_DIR"
    if $KAGGLE kernels push --accelerator NvidiaTeslaT4 2>/dev/null; then
        log "Pushed v$((attempt+1)), waiting ${CHECK_INTERVAL}s..."
    else
        log "Push failed (rate limit?), waiting 60s..."
        sleep 60
        $KAGGLE kernels push --accelerator NvidiaTeslaT4 2>/dev/null || { log "Push failed"; exit 1; }
    fi
    cd - > /dev/null
    sleep $CHECK_INTERVAL
done

log "Exhausted $MAX_RETRIES retries"
exit 1
