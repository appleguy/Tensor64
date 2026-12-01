import pathlib,json,subprocess
root=pathlib.Path('/Volumes/NVM/Paperclip/workspaces/tensor64/senior-review-20261031/glm-maya-l-xhigh-review')
path=root/'XHIGH_STATUS.md'
original=path.read_text()
old='**Status: RUNNING, NOT DELIVERED.**'
assert original.count(old)==1
backup=root/'XHIGH_STATUS.before-complete-20261031.md'
if backup.exists():raise RuntimeError('backup already exists')
backup.write_text(original)
new=original.replace(old,'**Status: COMPLETED AND PUBLISHED.**',1)
new+='\n\n## Verified completion\n\nThe native OpenCode xhigh session ended with a final STOP after a prior 8192-token reasoning-only length continuation. The final standalone five-section response is 4256 output tokens, 13004 bytes, SHA256 5294dac67ed5d2a300be609af18a35dd7c8ddc6810945ee3e54fda0f45237205. Only its final text was published, not private reasoning. See https://Scotts-Mac-Pro.local/SCO/issues/SCO-335#document-senior-review-glm-maya-l-xhigh-v1. The OpenCode live window stays attached and the official Paperclip GLM agent stays paused.\n'
path.write_text(new)
get=subprocess.run(['pc','issue','document:get','SCO-335','senior-review-glm-maya-l-xhigh-status','--json'],capture_output=True,text=True)
if get.returncode:raise RuntimeError(get.stderr)
rev=json.loads(get.stdout).get('latestRevisionId')
if not rev:raise RuntimeError('missing revision')
put=subprocess.run(['pc','issue','document:put','SCO-335','senior-review-glm-maya-l-xhigh-status','--base-revision-id',rev,'--title','GLM Maya-L xhigh: completed native OpenCode review','--body-file',str(path),'--change-summary','Verified final xhigh response and published review','--json'],capture_output=True,text=True)
print('STATUS_UPDATE_EXIT',put.returncode,'ERR',put.stderr[-400:])
if put.returncode:raise SystemExit(put.returncode)