# CE fork chat diagnostic

Single reviewed CE TRAIN example `p-fed850458aba966c-001` from `tokenizer_control_v1/ce-kept-v2/kept.jsonl` (not the panel). CPU, BelowNormal, four threads, QAT enabled and eval mode. The running panel generator was not modified.

- Seed 1996 p1-16k CE `wrx-ce-1996-p1-16k/final.pt` SHA-256 `0cee51f14b0c49d31d4282bc71930923190db7d97e0f95c710e8c0c23aa53db2`.
- Tokenizer SHA-256 `21e89114cd76327fb4e310f298cd1b9942c6ddc57eb0d2217dbf992c6ed83f4c` matched checkpoint binding; control IDs are `[0,1,2,3,4,5,6,7,8]`.
- Generator prefix equals `templates.chat()` prefix: 18 IDs; first two `[0,5]`, last two `[2,6]`. No 256-token context clipping; initial left context `[3,3]`.
- First eight greedy IDs: `[1947,266,4355,20,270,345,66,7258]`; pieces `For`, `Ġa`, `Ġbattery`, `,`, `Ġthe`, `ĠA`, `Z`, `box`. Both independently loaded tokenizer decoders: `For a battery, the AZbox`. Re-encoding that text returns the same IDs.

Top five `(ID, logit)` by greedy step:
1. `(1947,14.3666) (8314,13.0959) (1323,12.9256) (6087,12.3496) (9583,12.3356)`
2. `(266,9.6766) (270,8.8446) (1621,8.7423) (1960,8.6440) (6165,8.6193)`
3. `(4355,7.2020) (767,7.1024) (3477,7.0086) (5038,6.9939) (2003,6.9693)`
4. `(20,10.2846) (21,9.7122) (1670,7.3661) (3061,6.9077) (3580,6.7171)`
5. `(270,11.4741) (266,9.5595) (331,9.0331) (352,8.7196) (1960,8.0962)`
6. `(345,9.2411) (458,8.7096) (355,8.5316) (491,8.4704) (368,8.3687)`
7. `(66,12.8228) (60,12.3319) (46,12.0294) (42,10.8275) (56,10.7898)`
8. `(7258,13.2212) (3953,8.8342) (7040,8.4714) (11215,8.3679) (5516,8.1979)`

Teacher-forced reviewed answer: 46 tokens, mean answer NLL 1.9897 nats/token; EOS NLL 0.0142. Free greedy first-eight mean NLL 1.6708 nats/token (not directly comparable as the target texts differ).

**Verdict: provisionally chat-undertrained, not a demonstrated template, decoder, or context bug.** The free continuation introduces an unrelated battery even on this training example; prefix, controls, decoder output and short context agree. One example and eight tokens do not establish the cause or exclude other conditioning errors.

Previous panel recount: 0/140 answers had initial prefix length plus generated token count greater than 256. The live generator retains the original prompt-only clipping flag; a future-run context flag was committed separately.
