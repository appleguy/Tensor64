#!/bin/bash
C=/Users/scott/.codex/plugins/cache/openai-bundled/chrome
echo "== plugin versions on disk"; ls -la --time-style=+%FT%T "$C" 2>/dev/null || ls -lat "$C"
echo "-- latest -> "; readlink "$C/latest" 2>/dev/null; ls -ld "$C/latest"
for d in "$C"/*/; do v=$(basename "$d"); [ -f "$d/.codex-plugin/plugin.json" ] && echo "$v: $(python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('version'))" "$d/.codex-plugin/plugin.json")"; done
echo "== extension-host binaries (hash prefix)"
for b in "$C"/*/extension-host/macos/arm64/"ChatGPT for Chrome"; do echo "$(shasum -a 256 "$b" | cut -c1-16)  $b"; done
echo "== chrome-native-hosts-v2.json"
cat /Users/scott/.codex/chrome-native-hosts-v2.json 2>&1 | python3 -c "
import sys,json,re
raw=sys.stdin.read()
try:
    d=json.loads(raw); print(json.dumps(d,indent=1)[:1900])
except Exception: print(raw[:1900])"
echo "== /tmp/codex-browser-use"
ls -la /tmp/codex-browser-use 2>&1 | head -20
echo "== sockets owner"
for s in /tmp/codex-browser-use/*.sock; do [ -S "$s" ] && echo "socket $s"; done
echo "== processes that hold those sockets"
lsof -nP -U 2>/dev/null | grep codex-browser-use | cut -c1-180 | head -12
echo "== ChatGPT.app / codex versions"
defaults read /Applications/ChatGPT.app/Contents/Info CFBundleShortVersionString 2>&1
ls -la /Applications/ChatGPT.app/Contents/Info.plist
echo "== extension manifest version installed"
cat "/Users/scott/Library/Application Support/Google/Chrome/Default/Extensions/hehggadaopoacecdllhhajmbjkdcmajg/1.26.1020.11845_0/manifest.json" 2>/dev/null | python3 -c "import sys,json;d=json.load(sys.stdin);print({k:d.get(k) for k in ('name','version','minimum_chrome_version')})"
