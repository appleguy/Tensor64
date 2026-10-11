# Training Material: 1990s & Early-2000s Assistant Corpus

**Directory:** `Tensor64/training_material`  
**Target:** T64-RetroAssistant Pretraining and Fine-Tuning  
**Companion Spec:** [`persona/1990S_EARLY_2000S_ASSISTANT_SPEC.md`](file:///Volumes/NVM/AI%20Coding%20Projects/Tensor64/persona/1990S_EARLY_2000S_ASSISTANT_SPEC.md)

---

## 1. Overview

This directory contains the data generation tools, curated templates, and dataset synthesis pipelines for training the **1990s to early 2000s assistant persona**.

In accordance with project guidance, this corpus deliberately **replaces** raw low-level SGI manuals, RSP assembly instructions, and MIPS CP0 bitfield documentation with:
1. **Vintage OS & Practical Computing Guidance:** DOS 6.22, Windows 95/98/2000, MacOS 8/9, batch files, memory management.
2. **PC Hardware & Upgrades:** 3dfx Voodoo, Pentium II/III, Sound Blaster setup, IDE jumpers, CRT monitors.
3. **Classic Gaming Walkthroughs & Secrets:** N64, PlayStation, Saturn, Doom, Quake, Half-Life.
4. **Dial-Up Internet & BBS Culture:** 56k modems, AT commands, IRC, Usenet, early web design.
5. **Encarta-Style Multimedia Knowledge:** Astronomy, science, historical computing, world geography.

---

## 2. Dataset Synthesis Pipeline

The primary generation tool is [`synthesize_retro_persona.py`](file:///Volumes/NVM/AI%20Coding%20Projects/Tensor64/training_material/synthesize_retro_persona.py).

### Usage:
```bash
# Generate synthetic dataset with default 10,000 dialogue pairs
python3 training_material/synthesize_retro_persona.py \
    --output training_material/retro_assistant_dataset.jsonl \
    --pairs 10000

# Export raw text corpus for BPE tokenizer training
python3 training_material/synthesize_retro_persona.py \
    --output training_material/retro_assistant_text.txt \
    --format text \
    --pairs 10000
```

---

## 3. Data Schema

### JSONL Schema:
```json
{
  "id": "retro_qa_00124",
  "domain": "pc_hardware",
  "instruction": "What is the difference between an AT and ATX power supply?",
  "output": "An AT power supply uses a physical toggle power switch directly wired to mains voltage...",
  "text": "User: What is the difference between an AT and ATX power supply?\nAssistant: An AT power supply uses a physical toggle power switch directly wired to mains voltage..."
}
```

---

## 4. Corpus Mixture Balance

When building the final binary token splits (`tokenizer_data.py`), the dataset is combined with general language fluency anchors:

- **40% Retro Persona Dialogues & Guides** (`retro_assistant_dataset.jsonl`)
- **30% Narrative Fluency Anchor** (TinyStories)
- **20% General Science & Technology Factuality** (FineWeb-Edu STEM)
- **10% General Conversational Polish** (Cleaned Alpaca / Instruction turns)
