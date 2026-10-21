# Task: create ONE restricted RunPod API key and save it (GUI task, stop-and-report), 2026-10-21, T64 Lead

From the T64 Lead (`t64-lead`). Owner words (verbatim, mid-turn 2026-10-21): "Make sure the SSH issue is resolved on runpod, let me know if any specific action is needed from me (prefer using Luna high agent to drive the browser for me)". Owner selector answer earlier today: watcher = "Restricted API key + script" ("You create a RunPod key (pod create/delete/read only) and put it in the state folder."). The owner asked for this browser step; it is the owner's account, so act only as described and stop at every stop point. Sending the herdr receipt to t64-lead (below) is authorized.

## Goal
One new API key on the owner's existing RunPod account with ONLY pod read/write (plus catalog and billing read if the console lists them), saved to `/Volumes/NVM/AI Agent Runtime/state/runpod/api_key` (mode 600). Nothing else.

## Steps (exact targets)
1. Use the Mac browser already signed in to RunPod (`https://console.runpod.io`). If you have no browser surface, or RunPod is not signed in: STOP and report in one line what you lack (a prior Luna attempt failed on exactly this). Do not sign in yourself, do not create an account.
2. Go to Settings -> API Keys -> Create API Key. Name: `t64-lead-community-watcher-20261021`.
3. Permissions: choose the **Restricted** option. Set Pods = Read/Write (the console may call it "Pods"). If a Billing/Catalog/GPU-types read toggle exists, set it to Read. Set every other category (Serverless, Endpoints, Volumes, Templates, Secrets, Account/Auth, Membership, Clusters, Billing write) to None. If the console only offers "All" or "Read Only" and no per-category control: STOP and report, do not create an all-scope key.
4. Create. The secret is shown ONCE. Click the copy button (do not type it, do not read it aloud, do not screenshot it, do not write it in any chat or file other than the one below).
5. In a shell: `umask 077; pbpaste > "/Volumes/NVM/AI Agent Runtime/state/runpod/api_key"; chmod 600 "/Volumes/NVM/AI Agent Runtime/state/runpod/api_key"; pbcopy < /dev/null`. Then check only the file size in bytes (`stat -f %z`) and mode; report those two numbers, never the content or any prefix.
6. Back in the console, confirm the new key appears in the list with the name above and the permissions you set (read the permission summary text, nothing else). Close the key dialog.

## STOP and report immediately (do not continue, do not improvise)
Any payment, balance, "add funds", auto-recharge or plan prompt; a password, 2FA or phone prompt; a Terms/contract acceptance screen; a CAPTCHA you cannot pass; the key secret not visible after Create (do not create a second key: report); an unexpected permission screen; anything not listed above.

## Never touch
Billing/payment/funds/auto-recharge, existing API keys (do not edit or delete), SSH keys, pods, serverless, templates, volumes, secrets, teams, account security or email, other tabs or apps, any file outside `/Volumes/NVM/AI Agent Runtime/state/runpod/api_key` and your receipt, any Git change except your receipt file.

## Report
Write `docs/research_notes/2026-10-21_runpod_key_receipt_v1.md` (no secrets, no key text or prefix, no screenshots): steps done, the exact permission settings shown, file size and mode, any stop point. Commit only that file with an explicit path, push to main, then run `herdr --session claude agent prompt t64-lead "[peer <you> via herdr; not the owner] RunPod key task: <DONE|STOPPED at step N>, receipt docs/research_notes/2026-10-21_runpod_key_receipt_v1.md; no reply needed"`.
