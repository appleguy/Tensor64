# Tensor64 Opus 5.5 xhigh senior review: environment gate, not delivered

**Current status:** BLOCKED, **zero accepted Opus inference turns**. Source packet SHA-256 remains `4b0af354d4d41180674a68169b155eab3f3fd533dcd96a481e9d40f1a65096d6`, the same as the completed Argon High review. User requested **Claude Opus 5.5 at xhigh**; do not substitute Opus High and relabel it.

AGY subscription route (read-only plan/sandbox) exposes `claude-opus-5-5-high` but it rejects `--effort xhigh` even with unqualified model alias. Both argument-selection errors occurred before an actual turn. Exact retry receipts (private raw JSON unchanged):

- v1: model `claude-opus-5-5-high`, effort `xhigh`, rc 1, raw bytes 367, raw SHA-256 `53f4daed52d87f15bc42308c0fc4169a82b69c50b3bb85ee42f3260495042c14`. CLI error: `error: invalid model selection (--model "claude-opus-5-5-high" --effort "xhigh"): --model claude-opus-5-5-high conflicts with --effort=xhigh`.
- v2: model `claude-opus-5-5-high`, effort `xhigh`, rc 1, raw bytes 374, raw SHA-256 `1f8f9b854f3759843e2d0d3bdf031920c4af1b3cdb81465d4468fe9993812586`. CLI error: `error: invalid model selection (--model "claude-opus-5-5" --effort "xhigh"): claude-opus-5-5 has no "xhigh" effort (available: low, medium, high)`.

Direct local Claude Code CLI supports `--model claude-opus-5-5 --effort xhigh`, but Mac Pro's dedicated Paperclip Claude subscription OAuth remains expired: `claude auth status` returns `loggedIn=false`. The existing Mac Pro Claude auth-login process is waiting for browser sign-in; it was not replaced or interrupted. No Anthropic API-billed provider, cloud fallback, GPU or external ChatGPT/Web send was used.

A source-pinned one-shot direct Claude subscription script is ready at `/Volumes/NVM/Paperclip/workspaces/tensor64/senior-review-20261031/run_opus_xhigh_claude_after_login.py`. It **fails before inference** without authenticated subscription login, preserves original source hash and refuses overwriting any ambiguous result. It was run once only for admission and returned `blocked_no_subscription_oauth`, providerSend=false. After the owner completes the already-open subscription sign-in, verify `loggedIn=true`, then run exactly one Opus 5.5 xhigh review; preserve request/reply hashes and post the full advisory under this SAME SCO-335. Do not claim review completed until actual xhigh invocation and reply are evidenced.

Link for owner in ChatGPT must use **https://Scotts-Mac-Pro.local/SCO/issues/SCO-335**. Retain exact immutable errors and Argon evidence; no extra provider resends while auth is unchanged.
