# Fixed-95 descriptive blind review protocol

Freeze this protocol and the generation hashes before ratings. The full planned
cohort is sqce and sqmix, seeds 11–18, all 95 questions: 1,520 responses. All
responses, including empty or malformed ones, remain eligible. Independent
readers each rate every item in `review/items.jsonl` without access to `key/`,
filenames, generation metadata, other ratings, or reference answers. Random item
IDs and ordering conceal run labels; repeated responses or recognizable language
may still reveal associations. Distribute only `review/` to readers. Keep source
and key private and freeze the packet hash before rating.

For each item record item_id and independently mark:

* **Responsiveness:** yes, no, or unclear: does the response address the request?
* **Coherence:** yes, no, or unclear: is it internally intelligible and complete
  enough to interpret? Empty responses are no.
* **Repetition:** yes, no, or unclear: is there disruptive repetition or looping?
* **Abstain/comment:** optional, with reason; do not infer correctness.

Readers may use only question and response. These are descriptive annotations,
not factuality, teacher selection, or model safety scores. The references are
unverified and omitted. The questions were previously used for development and
selection: this is not a clean holdout. Per-item ratings must be complete before
unblinding; preserve missing/unclear and assess reader agreement. Predeclare any
later endpoint and analysis, retain seed as the paired training unit, and do not
transfer loop thresholds to these subjective judgments. Historical generation
execution and some checkpoint identities are not fully authenticated. A later
correctness study requires separately adjudicated references and its own protocol.
