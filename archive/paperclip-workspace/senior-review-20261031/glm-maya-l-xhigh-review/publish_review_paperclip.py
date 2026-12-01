import subprocess,json
args=["pc","issue","document:put","SCO-335","senior-review-glm-maya-l-xhigh-v1",
"--title","GLM Maya-L xhigh Tensor64 senior architecture review (frozen evidence)",
"--body-file","/Volumes/NVM/Paperclip/workspaces/tensor64/senior-review-20261031/glm-maya-l-xhigh-review/GLM_MAYA_L_XHIGH_REVIEW_v1.md",
"--change-summary","Completed native OpenCode xhigh independent review; final stop verified; no private reasoning published",
"--json"]
r=subprocess.run(args,capture_output=True,text=True)
print("EXIT",r.returncode,"OUTPUT",r.stdout[-1400:],"ERROR",r.stderr[-800:])
if r.returncode:raise SystemExit(r.returncode)
