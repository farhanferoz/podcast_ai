#!/bin/bash
# Monitor Kaggle TTS benchmark kernel and download results when done.
# Usage: bash scripts/monitor_kaggle.sh

KERNEL="deepskypartners/podcast-ai-tts-benchmark"
OUTPUT_DIR="output/kaggle_benchmark"
MAX_CHECKS=20
INTERVAL=180  # 3 minutes

log() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*"; }

mkdir -p "$OUTPUT_DIR"

for i in $(seq 1 $MAX_CHECKS); do
    STATUS=$(kaggle kernels status "$KERNEL" 2>/dev/null | grep -oP 'status "\K[^"]+' || echo "unknown")
    log "[$i/$MAX_CHECKS] Kernel status: $STATUS"

    case "$STATUS" in
        *complete*)
            log "Kernel COMPLETE — downloading outputs..."
            kaggle kernels output "$KERNEL" -p "$OUTPUT_DIR" 2>/dev/null
            log "Outputs saved to $OUTPUT_DIR/"
            if [ -f "$OUTPUT_DIR/state.json" ]; then
                log "Results:"
                cat "$OUTPUT_DIR/state.json"
            fi
            exit 0
            ;;
        *error*|*cancel*)
            log "Kernel FAILED ($STATUS) — downloading logs..."
            kaggle kernels output "$KERNEL" -p "$OUTPUT_DIR" 2>/dev/null
            if [ -f "$OUTPUT_DIR/state.json" ]; then
                cat "$OUTPUT_DIR/state.json"
            fi
            exit 1
            ;;
        *)
            log "Waiting ${INTERVAL}s..."
            sleep $INTERVAL
            ;;
    esac
done

log "Timed out after $MAX_CHECKS checks"
exit 1
