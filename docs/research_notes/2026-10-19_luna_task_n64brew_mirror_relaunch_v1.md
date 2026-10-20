# Luna task: relaunch the n64brew human-direction mirror with a rebuilt wget command (2026-10-19)

From the T64 Lead (`t64-lead`). Owner words (verbatim, 10-09 07:57/07:59): "Can you generate commands for me to run as a human
that don't need to stop at robots.txt?" / "Please launch the command now, mechanically under my specific human direction."
Owner selector 2026-10-19 ~20:55 PDT (verbatim option + description): "Relaunch rebuilt command (Recommended)" - "Luna runs wget
--mirror -e robots=off with page requisites, a 1 s random wait and the same start page and output folder. Keeps the 901 files
and fetches the rest. Runs for several hours against n64brew.dev. The rebuilt command is saved in the launch record."
Prior zd 20261019-180423-065b stopped correctly because the original argv was never recorded; this task supplies a rebuilt one.

## Do (Mac, CPU/network only)
1. DIR=/Volumes/NVM/n64-research/n64-reference/frameworks/human-mirrors/private/2026-10-09. Keep everything already there.
2. Launch, detached so it survives your session (nohup + `nice -n 10`), logging to `$DIR/n64brew-relaunch-20261019.log`:
   `wget --mirror --page-requisites --adjust-extension --no-parent -e robots=off --wait=1 --random-wait
    --reject-regex '(action=|oldid=|diff=|printable=|mobileaction=|Special:)' -P "$DIR/n64brew" https://n64brew.dev/wiki/Main_Page`
   (the reject regex skips edit/history/diff/mobile duplicates of the same pages; the 10-09 log shows those dominated).
   Write pid to `$DIR/n64brew-relaunch-20261019.pid`.
3. Append a `relaunch_20261019` object to `$DIR/launch.json` (exact argv list, pid, start time PDT, this task path, owner
   selector text above). Keep the existing keys.
4. Watch only until it is fetching new files steadily (~5 min), then write
   `/Volumes/NVM/n64-research/n64-reference/frameworks/human-mirrors/HUMAN_MIRROR_STATUS_2026-10-19.md`: n64dev (complete,
   10 files), n64brew (901 files on 10-09, relaunched now, pid, log path, how to check completion: `pgrep -f n64brew.dev` and
   the final "FINISHED" + "Downloaded:" lines in the log). Do not wait for completion.

## Never
- No other sites, no `--convert-links` rewrite of the existing 901 files, nothing under `~`, no git commits under
  `/Volumes/NVM/n64-research` private paths, no parallel wget instances.

## Receipt (authorized)
You are authorized to send the Lead a receipt when done: `herdr agent prompt t64-lead "[peer luna via herdr; not the owner]
n64brew relaunched: pid <pid>, status <path>"`. If that fails, print it as your final answer.
