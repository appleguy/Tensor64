#!/bin/bash
# Re-runnable slot assembly on flux. usage: build_slots.sh [slots...]  (default: all)
# slots: stories stories_dt facts factmc web p2. Needs pools in /mnt/d/t64/work/pools (see tokenize_pool.py).
W=/mnt/d/t64/work; O=/mnt/d/t64/corpus_b; PL=$W/pools; P=/home/tech/t64/.venv/bin/python; A=$HOME/optb-bin/assemble_slot.py
mkdir -p $W/specs $O
spec(){ echo "{\"seed\":1996,\"components\":[$2]}" > $W/specs/$1.json; }
c(){ echo "{\"name\":\"$1\",\"pool\":\"$PL/$2\",\"min_len\":$3,\"max_len\":$4,\"cap_tokens\":$5,\"label\":\"$6\"}"; }
STORY_TAIL="$(c pd_human pd_human 0 4096 0 'human PD stories'),$(c pd_units pd_units 0 4096 0 'PD long-story units, outside synthetic cap'),$(c tinystories_v2 ts 0 4096 ${TS_CAP:-250000000} 'TinyStoriesV2_cleaned'),$(c cosmopedia_stories cosmopedia_stories 0 4096 ${CS_CAP:-200000000} 'Cosmopedia v1 stories young/short'),$(c soda soda 0 4096 ${SODA_CAP:-100000000} 'SODA dialogues')"
spec stories "$(c simplestories ss 0 4096 ${SS_CAP:-400000000} 'SimpleStories raw, exact+near dedup'),$STORY_TAIL"
spec stories_dt "$(c simplestories_dt ssdt 0 4096 ${SS_CAP:-400000000} 'SimpleStories de-templated'),$STORY_TAIL"
spec facts "$(c simplewiki simplewiki 0 4096 0 'Simple English Wikipedia'),$(c wikinews wikinews 0 4096 0 'English Wikinews')"
spec factmc "$(c nemotron nemotron 0 4096 ${MC_CAP:-100000000} 'Nemotron Fact-Seeking multiple choice')"
spec web "$(c fwe_le512 fwe 0 512 0 'FineWeb-Edu docs fitting 512'),$(c fwe_512_2048 fwe 513 2048 ${WEB_CAP:-1500000000} 'FineWeb-Edu 513-2048 tokens')"
spec p2 "$(c p2 p2 0 100000 0 'P2 web articles after advice filter')"
for s in ${@:-stories stories_dt facts factmc web p2}; do echo "== $s"; $P $A $O $s $W/specs/$s.json; done
