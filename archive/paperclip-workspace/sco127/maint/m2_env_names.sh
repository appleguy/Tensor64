#!/bin/bash
# Names only: report which BROWSER_USE_* / CUA_* / CODEX_* variable NAMES exist in each process env. Values are never printed.
export PATH=/opt/homebrew/bin:$PATH
echo "== process tree candidates (pid ppid etime comm)"
ps -axo pid,ppid,etime,command | grep -E "codex|node_repl|cua_node|SkyComputerUse" | grep -v -E "grep|Codex \(|crashpad" | cut -c1-170 | head -30
echo "== tmux panes"
tmux list-panes -a -F '#{session_name} #{pane_pid} #{pane_current_command}' 2>&1 | head
echo "== env NAMES per interesting pid"
for pid in $(ps -axo pid,command | grep -E "node_repl|/codex( |$)|codex app-server|codex --|SkyComputerUseService" | grep -v grep | awk '{print $1}'); do
  names=$(ps -Ewwp "$pid" -o command= 2>/dev/null | tr ' ' '\n' | grep -o -E '^(BROWSER_USE_[A-Z_]+|CUA_[A-Z_]+|CODEX_[A-Z_]+|OPENRIG_[A-Z_]+)=' | sort -u | tr -d '=' | tr '\n' ' ')
  echo "pid $pid: $(ps -o etime=,comm= -p $pid | tr -s ' ') :: $names" | cut -c1-420
done
