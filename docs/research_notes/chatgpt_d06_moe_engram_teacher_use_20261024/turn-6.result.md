# Turn 6: prime-rounded ROWS12 invalidates nominal CDB3 export geometry

**Audit of turn 5:** The SOL11 trained-checkpoint export bridge and 8K-vs-Q16 sentinel cautions remain correct. The serious missed defect is that `EngramV2.__init__` **always applies `next_prime` to requested table rows**, while the X5v6 `ROWS12` C runtime and sector manifest use **unrounded** table sizes. A trained CDB3 Engram table cannot be exported correctly to that C layout by merely converting its row encoding; its hash moduli, table boundaries and physical SD addresses diverge.

**Verified arithmetic from current source:**

| Field | C/nominal ROWS12 | Trained `EngramV2` effective |
|---|---:|---:|
| Bigram rows/head | 1,179,648 | **1,179,649** |
| Trigram rows/head | 1,966,080 | **1,966,123** |
| Total table parameters | 805,306,368 | **805,317,632** |
| Packed15 sectors | 838,864 | **838,876** |
| SD allocation | 429,498,368 B | **429,504,512 B** |
| Last LBA, base 8192 | 847055 | **847067** |

**Next valuable step delivered:** Full draft `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-153031-ab1f/turn-6.rows12_prime_reconciliation_draft.md` defines **G0**, an effective-row-count and tokenizer/hash/deployment preregistration with synthetic hash/sector/codec vectors, hard fail conditions and three mutually exclusive choices: (1) adapt C to prime-sized trained tables (**preferred for checkpoint reuse**); (2) change model modulo policy and retrain for composite C tables; (3) use the smaller, already prime-aligned SOL11 base layout for a distinct quality trial. It also documents that the October 24 **Q16 head screen is dense CE-only, with no Engram or MoE** and a reported 16,384-token SHA-pinned tokenizer; it cannot serve as an Engram-on CE control without a *new*, matched extension.

**Evidence:** direct repository source/note reads and independent stdlib arithmetic only. No new CPU fixture/test, model/checkpoint read, GPU, teacher inference, physical hardware operation, repository file edit or commit. The SOL11 converter and the Q16 Engram/KD quality experiments remain unimplemented/ungated; no result is claimed from them.

STATUS: CONTINUE
