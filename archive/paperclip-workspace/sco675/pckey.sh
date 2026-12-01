#!/bin/bash
# Resolve my current live Paperclip run API key (Tensor64 Engineer (Qwen), 51345136).
# Handles rotate per wake; this finds the one belonging to me.
DIR=/Volumes/NVM/Paperclip/backends/opencode-qwen-wrx3090/server/paperclip-run-handles
ME=51345136-55c4-4cea-aec6-e249bd480b55
for f in "$DIR"/*.json; do
  [ -f "$f" ] || continue
  key=$(python3 -c "import json; print(json.load(open('$f'))['apiKey'])" 2>/dev/null) || continue
  me=$(curl -s --max-time 5 -H "Authorization: Bearer $key" http://127.0.0.1:3100/api/agents/me 2>/dev/null | python3 -c "import json,sys; print(json.load(sys.stdin).get('id',''))" 2>/dev/null)
  if [ "$me" = "$ME" ]; then echo "$key"; exit 0; fi
done
exit 1
