# Retro / N64 fact bank v1

`families.jsonl` is a citation-bearing authoring bank for the retro-games-and-hardware topic. Each JSONL row is one concept family with a stable short ID, 3–6 atomic fact cards, two visitor-style questions, and one child-friendly phrasing hint.

Each fact card includes `claim`, `citation`, `rights_label`, `confidence`, and `evidence_class`. File citations use absolute NVM paths and inclusive line ranges; URL citations are used only where an already-reviewed source summary has a URL locator. The file paths are local evidence pointers, not copies of corpus source text.

## Source and evidence policy

- CC BY 4.0 Copetti architecture article: cite as Rodrigo Copetti, “Nintendo 64 Architecture — A Practical Analysis,” 2026-08-19 edition, pinned text source `47e6184`, CC BY 4.0. Facts are paraphrased; imagery and long passages are not included. This is secondary technical synthesis, not a vendor specification.
- MIT N64brew Game Jam 2024 selected files: cite only the tracked, rights-reviewed project files. Design statements describe this example or its README recommendations; they do not claim universal design laws or prove a build/run.
- Nintendo official history/support pages: facts are restated from the existing bounded, source-reviewed Tensor64 authoring packet and retain its publisher-paraphrase rights label. Do not expand beyond the packet's actual supported statements.
- Tensor64 project docs and PHYS-backed reports: distinguish measured physical results from target specifications, analytical estimates, source predictions, and ideas. A project estimate is never reported as a console measurement.
- Emulator behavior is excluded from unqualified hardware claims. If an emulator implementation is used, the card must say so in `evidence_class` and in the claim itself.

Rights labels used in the cards are `CC-BY-4.0 factual paraphrase; Rodrigo Copetti attribution in README`, `MIT source/README paraphrase; N64brew Game Jam 2024`, `Nintendo factual paraphrase only; bounded reviewed summary`, `Tensor64 internal project specification`, `Tensor64 internal physical-measurement report`, and `Tensor64 internal persona policy`. They identify the basis for each paraphrase; no source wording is reproduced at length.

## Schema

```json
{
  "id": "RETRO-0001",
  "concept": "short concept name",
  "topic": "n64_hardware | retro_history | game_design | tensor64_ultra",
  "fact_cards": [
    {
      "claim": "One atomic, paraphrased claim.",
      "citation": {"path": "/absolute/path/to/source.md", "lines": "12-14"},
      "rights_label": "CC-BY-4.0 factual paraphrase; attribution in README",
      "confidence": "high | medium | low",
      "evidence_class": "documented_secondary | source_derived | physical_measurement | project_specification | project_analysis | project_persona_policy | publisher_fact_paraphrase | design_example"
    }
  ],
  "visitor_questions": ["...", "..."],
  "child_friendly_hint": "..."
}
```

See [GAPS.md](GAPS.md) for topics where Ultra should answer that her sources do not establish the requested detail.
