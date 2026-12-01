#!/bin/zsh
# usage: api.sh METHOD PATH [json-body]
m=$1; p=$2; b=$3
if [ -n "$b" ]; then
  curl -sS -X "$m" -H "Authorization: Bearer $PAPERCLIP_API_KEY" -H "X-Paperclip-Run-Id: $PAPERCLIP_RUN_ID" -H 'Content-Type: application/json' --data "$b" "$PAPERCLIP_API_URL$p"
else
  curl -sS -X "$m" -H "Authorization: Bearer $PAPERCLIP_API_KEY" -H "X-Paperclip-Run-Id: $PAPERCLIP_RUN_ID" -H 'Content-Type: application/json' "$PAPERCLIP_API_URL$p"
fi
