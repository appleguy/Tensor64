#!/bin/bash
P=/Users/scott/.codex/plugins/cache/openai-bundled/chrome/latest
echo "== docs mentioning host availability"
grep -rIl -i -E "browser access host|host is unavailable|native messaging|extension host" "$P/docs" "$P/skills" "$P/scripts" "$P/.codex-plugin" 2>/dev/null | head -20
echo "== key lines"
grep -rIh -i -E "browser access host|host is unavailable|unavailable" "$P/docs" "$P/scripts" 2>/dev/null | sort -u | cut -c1-260 | head -30
echo "== native messaging manifests (Chrome)"
ls -la "/Users/scott/Library/Application Support/Google/Chrome/NativeMessagingHosts/" 2>&1 | head
for f in "/Users/scott/Library/Application Support/Google/Chrome/NativeMessagingHosts/"*.json; do [ -f "$f" ] && { echo "-- $f"; cat "$f" | head -20; }; done 2>/dev/null
echo "== extension install state"
ID=hehggadaopoacecdllhhajmbjkdcmajg
for prof in "/Users/scott/Library/Application Support/Google/Chrome/"{Default,Profile*}; do
  [ -d "$prof/Extensions/$ID" ] && { echo "installed in: $prof -> $(ls "$prof/Extensions/$ID")"; }
done
python3 - <<'PY'
import json,glob,os
base="/Users/scott/Library/Application Support/Google/Chrome/"
for prefs in glob.glob(base+"*/Secure Preferences")+glob.glob(base+"*/Preferences"):
    try: d=json.load(open(prefs))
    except Exception as e: continue
    s=d.get("extensions",{}).get("settings",{}).get("hehggadaopoacecdllhhajmbjkdcmajg")
    if s: print(os.path.basename(os.path.dirname(prefs)),os.path.basename(prefs),"state=",s.get("state"),"disable_reasons=",s.get("disable_reasons"),"location=",s.get("location"),"version=",(s.get("manifest") or {}).get("version"))
PY
echo "== host process sockets/files (pid of ChatGPT for Chrome)"
pid=$(pgrep -f "ChatGPT for Chrome chrome-extension" | head -1); echo "pid=$pid"
[ -n "$pid" ] && { ps -o pid,lstart,etime,ppid,command -p $pid | cut -c1-220; lsof -nP -p $pid 2>/dev/null | grep -E "unix|TCP|sock|\.codex|/tmp|/var/folders" | cut -c1-200 | head -12; }
echo "== codex/cua sockets"
ls -la /tmp 2>/dev/null | grep -i -E "codex|cua|chrome|browser" | head; ls -la "$HOME/.codex" 2>/dev/null | grep -i -E "sock|browser|chrome|cua" | head
