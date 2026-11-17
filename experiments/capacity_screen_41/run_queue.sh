#!/bin/bash
# b-913l.4.1: one stream. usage: run_queue.sh DEV ARM:SEED ...   (pairs on one device: P8 then F8 per seed)
dev=$1; shift
for c in "$@"; do bash "$(dirname "$0")/cap41_cell.sh" $dev ${c%%:*} ${c##*:}; done
