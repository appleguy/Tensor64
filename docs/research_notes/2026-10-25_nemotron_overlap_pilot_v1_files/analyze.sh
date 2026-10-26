#!/bin/zsh
# usage: analyze.sh LABEL ; per-control and per-domain pilot tables from run_LABEL/m1.json (13-word) and m2.json (8-word).
P=/Volumes/NVM/AI_Agent_Runtime/tmp/t64-codesign/overlap_pilot
R=$P/run_$1
L=$R/ledger.jsonl
mapref='def loc($led): (capture("^(?<f>[^:]+):(?<l>[0-9]+) \\((?<c>[0-9]+)\\)$")) as $m | ($m.f|capture("c[01]_(?<p>[0-9]+)").p|tonumber) as $p | ($m.l|tonumber) as $ln | ($led|map(select(.pipe==$p and .start_line<=$ln and $ln<.start_line+.lines))|.[0]) as $e | ($e.object|split("/")[-1]) + ":" + (($ln-$e.start_line+1)|tostring) + " (rows " + $m.c + ")";'
echo "== C1 positive, 13-word pass (need matched >= 80 for all 20; first_ref should equal the source object:line)"
jq -r --slurpfile led $L "$mapref"' .[] | select(.domain=="ctrl_c1") | [.id, .distinct_shingles, .matched, (if .first_ref=="" then "-" else (.first_ref | loc($led)) end)] | @tsv' $R/m1.json | column -t
echo "== C2a first half only: 8-word pass (need frac >= 0.99) and 13-word pass matched"
jq -r '.[] | select(.domain=="ctrl_c2a") | [.id, .distinct_shingles, .matched, (.frac*1000|round/1000)] | @tsv' $R/m2.json | column -t
jq -r '.[] | select(.domain=="ctrl_c2a") | [.id, .distinct_shingles, .matched, (.frac*1000|round/1000), (if .matched>=80 then "M1 flag" else "no M1" end) ] | @tsv' $R/m1.json | column -t
echo "== C2b first half real, second half shuffled: 8-word frac (band 0.40 to 0.55) and 13-word frac"
paste <(jq -r '.[] | select(.domain=="ctrl_c2b") | [.id, .distinct_shingles, .matched, (.frac*1000|round/1000)] | @tsv' $R/m2.json) <(jq -r '.[] | select(.domain=="ctrl_c2b") | [.distinct_shingles, .matched, (.frac*1000|round/1000)] | @tsv' $R/m1.json) | column -t
echo "== C3 shuffled: 13-word matched (need 0) and 8-word frac (need < 0.02)"
paste <(jq -r '.[] | select(.domain=="ctrl_c3") | [.id, .matched] | @tsv' $R/m1.json) <(jq -r '.[] | select(.domain=="ctrl_c3") | [.matched, (.frac*10000|round/10000)] | @tsv' $R/m2.json) | column -t
echo "== real sets (DESCRIPTIVE ONLY): per domain docs, M1 flagged (matched>=80), M2 >=1 window, M2 frac>=0.5"
jq -r -s '
  (.[0]) as $a | (.[1]) as $b
  | [range(0; $a|length)] | map({d: $a[.].domain, m1: $a[.].matched, t1: $a[.].distinct_shingles, m2: $b[.].matched, f2: $b[.].frac})
  | map(select((.d|startswith("ctrl_")|not) and (.d|startswith("q16")|not)))
  | group_by(.d)[] | [.[0].d, length, (map(select(.m1>=80))|length), (map(select(.m2>=1))|length), (map(select(.f2>=0.5))|length), (map(select(.t1==0))|length)] | @tsv' $R/m1.json $R/m2.json | (echo "domain\tdocs\tM1flag\tM2any\tM2ge50\tno13windows"; cat) | column -t
