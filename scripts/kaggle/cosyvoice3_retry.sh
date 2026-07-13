#!/usr/bin/env bash
# Retry CosyVoice 3 Kaggle kernel until it gets a T4 (not P100) and completes.
# Checks every 3 minutes. Max 10 retries.
set -euo pipefail

KAGGLE=/home/ff235/miniconda3/bin/kaggle
KERNEL=deepskypartners/podcast-ai-phase1-cosyvoice3
NOTEBOOK_DIR=/tmp/kaggle_cosyvoice3_kernel
OUTPUT_DIR=/home/ff235/dev/podcast_ai/output/phase1_cosyvoice3_results
MAX_RETRIES=10
CHECK_INTERVAL=180  # 3 minutes

log() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*"; }

mkdir -p "$OUTPUT_DIR"

for attempt in $(seq 1 $MAX_RETRIES); do
    log "=== Attempt $attempt/$MAX_RETRIES ==="

    status=$($KAGGLE kernels status $KERNEL 2>/dev/null | grep -oP 'status "\K[^"]+' || echo "UNKNOWN")
    log "Status: $status"

    if [[ "$status" == *"RUNNING"* || "$status" == *"QUEUED"* ]]; then
        log "Still running/queued, waiting ${CHECK_INTERVAL}s..."
        sleep $CHECK_INTERVAL
        continue
    fi

    if [[ "$status" == *"COMPLETE"* ]]; then
        log "Completed — downloading outputs..."
        $KAGGLE kernels output $KERNEL -p "$OUTPUT_DIR" 2>/dev/null

        # Check for P100 abort (preflight writes nothing; check log for sm_60)
        LOGFILE="$OUTPUT_DIR/podcast-ai-phase1-cosyvoice3.log"
        if [[ -f "$LOGFILE" ]] && python3 -c "
import json, sys
entries = json.load(open('$LOGFILE'))
text = ''.join(e['data'] for e in entries)
sys.exit(0 if 'P100' in text or 'sm_60' in text or 'PRE-FLIGHT PASSED' not in text else 1)
" 2>/dev/null; then
            log "P100 abort detected in COMPLETE run. Re-pushing..."
        else
            log "Real completion! Outputs in $OUTPUT_DIR"
            exit 0
        fi
    fi

    if [[ "$status" == *"ERROR"* ]]; then
        TMPDIR=/tmp/cosyvoice_attempt_$attempt
        mkdir -p "$TMPDIR"
        $KAGGLE kernels output $KERNEL -p "$TMPDIR" 2>/dev/null
        LOGFILE="$TMPDIR/podcast-ai-phase1-cosyvoice3.log"

        # P100 abort: our preflight check raises AssertionError mentioning sm_60
        if [[ -f "$LOGFILE" ]] && python3 -c "
import json, sys
entries = json.load(open('$LOGFILE'))
text = ''.join(e['data'] for e in entries)
sys.exit(0 if 'sm_60' in text or 'capability 6.0' in text or 'too old' in text else 1)
" 2>/dev/null; then
            log "P100 assigned (attempt $attempt). Re-pushing to get T4..."
        else
            log "Non-P100 error. Check $TMPDIR"
            python3 -c "
import json
entries = json.load(open('$TMPDIR/podcast-ai-phase1-cosyvoice3.log'))
for e in entries[-20:]: print(e['data'], end='')
" 2>/dev/null || cat "$TMPDIR/podcast-ai-phase1-cosyvoice3.log" 2>/dev/null | tail -20
            log "Stopping retries — investigate the error."
            exit 1
        fi
    fi

    # Re-push requesting T4 — pass as CLI flag (metadata field is ignored by Kaggle)
    log "Pushing requesting T4 (--accelerator NvidiaTeslaT4)..."
    cd "$NOTEBOOK_DIR"
    if $KAGGLE kernels push --accelerator NvidiaTeslaT4 2>/dev/null; then
        log "Pushed — waiting ${CHECK_INTERVAL}s..."
    else
        log "Push failed (503?), retrying in 30s..."
        sleep 30
        $KAGGLE kernels push --accelerator NvidiaTeslaT4 2>/dev/null || { log "Push failed again"; exit 1; }
    fi
    sleep $CHECK_INTERVAL
done

log "Exhausted $MAX_RETRIES retries without getting a T4. Giving up."
exit 1
