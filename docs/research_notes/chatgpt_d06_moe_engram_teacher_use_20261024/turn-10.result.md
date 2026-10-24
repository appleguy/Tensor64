# Turn 10: compiled-ELF byte identity, not another self-attested JSON field

**Audit:** Turn 9's checkpoint-schema fix and 10 synthetic rejection controls remain valid, but its strongest verdict is still **metadata consistency**, not proof that any checkpoint/ELF/ROM/bank file exists or has the claimed bytes. A set of matching invented SHA-256 strings can still pass. A different source of truth is needed before a CDB3 trained Engram export can be admitted.

**Next valuable step delivered:** Full analysis at `turn-10.compiled_elf_byte_identity_handoff_draft.md`; two **task-local Python drafts**:
- `turn-10.elf_profile_extractor_DRAFT.py`: defines a **proposed**, not currently implemented, 96-byte big-endian `T64EGP01` profile in an allocated/read-only `.t64engram_profile` ELF section; parses real input ELF **bytes** as ELF32/ELF64, checks profile CRC, **effective prime moduli** `[1179649,1966123]`, **838876** sectors, **LBA 8192–847067**, codec flags and nonzero tokenizer SHA, and hashes the input ELF itself.
- `turn-10.synthetic_elf_profile_tests_DRAFT.py`: **executed CPU-only, no repository imports**. **PASS:** two valid *in-memory synthetic* ELF fixtures (big-endian ELF32 and little-endian ELF64), eight targeted parser rejections (corrupt CRC, stale composite divisor, missing tokenizer binding, bad length, duplicate section, bad ELF magic, unallocated section, bad section offset), and one independent ELF-byte hash drift check.

**Important limits:** A synthetically valid profile section is **not** evidence that the compiled C hash functions use those values, that the profile survives into the actual ROM, that checkpoint tensor shapes match, or that a trained SOL11 INT4 bank exists. The source handoff requires a new opt-in prime build profile while preserving old ROWS12 physical receipts; a genuinely extracted final-ELF profile, independently hashed input files, compiled C witness parity, and ROM/bank/teacher-quality checks are all separate later gates. The independent Q16 dense CE screen remains unblocked.

**Evidence:** Read-only repository/source review from prior turns, two task-local draft files and a **synthetic-only CPU test** this turn. **No repository edit/commit, real checkpoint/tokenizer/ELF/ROM read, GPU, teacher inference, actual SD or console access.**

STATUS: CONTINUE
