#!/bin/bash
# usage: m2_sync.sh <local-copy>  -- append new bytes from the seat rollout (read-only on the M2)
L="$1"
off=$(stat -f %z "$L")
ssh -o BatchMode=yes -o ConnectTimeout=10 m2-macbook-pro.local "tail -c +$((off+1)) /Users/scott/.codex/sessions/2026/10/27/rollout-2026-10-27T19-38-37-01a1805f-b109-7750-a8dd-995b29f7a6b2.jsonl" >> "$L"
stat -f 'local size %z' "$L"
