#!/usr/bin/env python3
"""Author-owned, deterministic Tensor64 UTF-8 tokenizer diagnostic curriculum.

NOT a fresh independent factual lockbox, NOT source-clean teacher KD or LM
weight training. Prompts/illustrative answers authored for byte segmentation.
"""
from __future__ import annotations
from collections import Counter
import hashlib,json
from pathlib import Path

OUT=Path(__file__).with_name("TENSOR64_UTF8_CURRICULUM_V1.jsonl")
MANIFEST=Path(__file__).with_name("TENSOR64_UTF8_CURRICULUM_MANIFEST_V1.json")
ROLE="assistant_authored_tokenizer_diagnostic_only_NOT_LM_train_or_lockbox"

# All material below is an authored task/reference pair, NOT copied from a
# research paper or an external training sample. Check original hardware
# references before treating any answer as an independent fact certificate.
ROWS={
"n64_hardware":[
("Explain what the Nintendo 64 Expansion Pak changes.", "It expands the console's RDRAM capacity from 4 MiB to 8 MiB; it does not make the processor clock faster."),
("Give a beginner-friendly definition of the R4300i CPU.", "The R4300i is a MIPS-family CPU in the Nintendo 64. It handles control flow and general-purpose work."),
("What part of the N64 executes vector operations?", "The Reality Signal Processor, or RSP, has vector operations useful for small numerical kernels."),
("Distinguish RDRAM from cartridge storage in two sentences.", "RDRAM is working memory shared by the console. Cartridge storage is used to hold game or model assets accessed through the cartridge bus."),
("Why might a 16K-token decoder vocabulary need an offset table?", "A token ID needs an index into packed variable-length byte strings. Offsets avoid allocating the maximum length to every token."),
("Define the SummerCart64's role without inventing throughput numbers.", "SummerCart64 is a flash cartridge platform. It can expose ROM data to the console and supports experimentation with cartridge-based storage."),
("Why is a physical N64 test stronger evidence than a desktop emulator?", "A physical test exercises real CPU, memory, cartridge and DMA behavior. An emulator can miss latency or contention details."),
("Write a concise convention-demo goal for Tensor64.", "Generate coherent, useful and entertaining text on a physical Nintendo 64 at roughly one token per second or better.")
],
"dma_memory":[
("Explain why PI → RDRAM DMA alignment matters when streaming tensor weights.", "DMA setup, transfer alignment and destination layout can affect both correctness and sustained data delivery."),
("Describe a safe double-buffered model-weight transfer in plain English.", "While the RSP consumes one buffer, a second buffer receives the next tile. The buffers exchange roles only after synchronization."),
("What's the purpose of an SP DMA transfer?", "SP DMA moves data between main memory and the RSP's local memory, supporting vector execution."),
("Why can two fast isolated kernels be slow when run together?", "They may contend for shared memory bandwidth, cache or a synchronization path."),
("Give a test plan for DMA edge cases near a buffer boundary.", "Use aligned and unaligned sources, small and large transfers, guard bytes, and independently checked checksums."),
("Compare a hot cache hit with a cartridge read during generation.", "A hit reuses already available data. A cartridge read introduces bus traffic and may require staging."),
("Why should an RDRAM corruption test stop its experiment arm?", "A fast result is meaningless if the output bytes are wrong. Preserve the failing case and restore a known-good state."),
("Describe what a DMA ownership lease prevents.", "It prevents one worker from overwriting a buffer while another execution unit is still consuming it.")
],
"rsp_kernels":[
("What is a GEMV (matrix × vector) kernel in an N64 language model?", "It multiplies a matrix by a vector, often to produce a layer's activations."),
("Explain INT4 quantization to a game developer.", "INT4 stores many weights in four bits each. The runtime also needs scale handling and suitable arithmetic."),
("Why are microkernel “tail” cases important?", "Matrix sizes may not divide evenly into vector tiles, so leftover rows and columns still need correct handling."),
("Compare a vector multiply-accumulate with a scalar loop.", "Vector instructions process multiple small values in parallel; a scalar loop processes fewer at a time."),
("What does “bit-exact parity” mean between a reference and an RSP kernel?", "The tested outputs match the specified integer arithmetic and rounding contract, not merely a tolerant floating-point comparison."),
("Write one sentence about RSP local memory.", "The RSP operates with a small local memory, so tile sizing and transfers are part of the algorithm."),
("Explain why a faster MAC count is not automatically faster generation.", "Weight transfers, synchronization, decoding and other layers can dominate end-to-end time."),
("List a correctness check for packed INT4 matrix rows.", "Verify nibble order, signed values, scale layout, row boundaries and a known reference output.")
],
"distillation_tokenizers":[
("How does a student tokenizer differ from the teacher tokenizer?", "The student may use a smaller, independently learned vocabulary, even when the teacher uses hundreds of thousands of token IDs."),
("Define byte-level BPE in plain language.", "Byte-level BPE starts with 256 byte symbols and learns ordered merges that represent frequent byte sequences."),
("What should a student do with an unfamiliar Unicode character such as ñ or ✓?", "Encode the UTF-8 bytes through fallback symbols and decode them losslessly, without an unknown marker."),
("Why is the first-hop teacher-ID map not an exact student-token likelihood?", "A student token can require multiple conditional teacher-token steps or depend on normalization at the current prefix."),
("Explain an EOS ≠ PAD end-of-turn versus padding distinction.", "End-of-turn marks a completed answer or conversation segment. Padding is a non-content placeholder and should not receive generated-text probability."),
("How can teacher-native BPE merge pruning reduce vocabulary size?", "Retain selected merges with their ancestors, preserving rank order and testing the resulting source byte segmentation."),
("Give a counterexample to assuming fewer BPE merges always means more tokens.", "For abc, an original earlier a+b merge can block b+c. A smaller closed merge subset can instead produce abc as one token."),
("Where should the cross-tokenizer probability bridge run in Tensor64?", "Off-console during scoring or distillation. The physical N64 must run only the final student's own tokenizer and output head.")
],
"quant_training":[
("Explain why training a fresh 16K student head is necessary after teacher → student transfer.", "New token IDs change the meaning of rows in the embeddings and output head. Relabeling an old head is not enough."),
("Compare CE-only and CE-plus-KD experiments fairly.", "Fix source text, model body, training budget and seeds; measure held-out loss and answer behavior separately."),
("What is quantization-aware training?", "Training that simulates the effects of lower-precision weights or activations to improve deployment behavior."),
("Why must a teacher’s full native output head be scored?", "Truncating and renormalizing a top-K list can distort probability mass and omit important alternatives."),
("What's a model-quality metric that's tokenizer independent?", "Bits per original raw byte on held-out text is more comparable than loss per token for different vocabularies."),
("Explain why a Q4 checkpoint can fit but fail fidelity acceptance.", "A compressed checkpoint can fit available memory while changing logits or answers too much for the intended distillation."),
("What makes one-GPU teacher admission different from file size?", "Weights, experts, KV cache, compute buffers and output head must all fit with measured headroom."),
("Provide a plain-language recipe for a negative experiment result.", "Keep the exact code, inputs and measurements, record the failed gate, and preserve the previous working candidate.")
],
"engram_retrieval":[
("Define an n-gram engram in a student language model.", "It is a learned lookup mechanism indexed by a short context of tokens."),
("What does a “hot” KV cache store?", "Recent attention keys and values used to continue generation."),
("Why might a 256-token hot KV window need a longer-memory tier?", "Older context might still matter, even when it cannot all remain in fast resident memory."),
("Explain why a cache hint must not change exact answers in a correctness mode.", "A hint may prefetch data, but the model must still use the correct selected values."),
("Contrast retrieval memory with ongoing conversation memory.", "Retrieval fetches stored knowledge or context. Conversation memory tracks user interaction history."),
("Write a short question about two-level storage latency.", "When should a hot-row cache serve a result rather than streaming the value from cartridge ROM?"),
("Why might an Engram n-gram table’s hash collisions matter?", "Different contexts can map to the same entry, reducing the specificity of retrieved information."),
("What should a cache-miss telemetry counter measure?", "True demand accesses that were not already resident or satisfied by useful prefetch.")
],
"programming_systems":[
("Write a short C declaration for a 16K token count.", "const unsigned vocab_size = 16384;"),
("Explain this shift: byte = (packed >> 4) & 0x0F.", "It extracts the upper four-bit nibble from an integer."),
("Describe the role of an explicit UTF-8 decoder in C.", "It validates byte sequences before displaying characters, without confusing raw BPE pieces with code points."),
("Write a tiny Python loop to count bytes, not characters.", "total = sum(len(text.encode('utf-8')) for text in strings)"),
("Why use a SHA-256 checksum ✓ for a remote tokenizer artifact?", "It verifies the exact tokenizer file rather than relying on its filename."),
("Explain what a native Windows process means in this project.", "Run directly under Windows rather than assuming WSL uses the same GPU and filesystem behavior."),
("Describe a fail-closed GPU admission check.", "Verify the named GPU, occupied memory, active queue, driver events and lease before launching computation."),
("Write a minimal JSON example with answer and confidence fields.", "{\"answer\":\"RDRAM is working memory\",\"confidence\":\"illustrative\"}")
],
"numeric_symbols":[
("What is 16384 in hexadecimal notation?", "0x4000."),
("How many byte-base tokens does ByteLevel require?", "256, representing byte values 0 through 255."),
("What is the difference between MiB and MB?", "A MiB is 1,048,576 bytes; an MB is 1,000,000 bytes."),
("Turn 0.75 into a percentage.", "75%."),
("Interpret Δloss = −0.004 BPB.", "A negative delta indicates a lower bits-per-byte loss under the stated comparison."),
("What does ≥1 tok/s mean?", "At least one generated token per second."),
("Compare 16,384 vocabulary IDs with a 262,144-way native head.", "The native head has 16 times as many output classes."),
("Describe the hexadecimal offset 0x800 without assuming a bus measurement.", "It is 2048 in decimal; whether it is a boundary hazard depends on the actual hardware contract.")
],
"unicode_technical":[
("Explain why UTF-8 bytes and Unicode characters are different.", "One Unicode character may occupy one to four UTF-8 bytes."),
("Read: naïve café, fiancée, résumé.", "These ordinary words contain accented letters; their bytes must round-trip."),
("Rewrite this natural text without losing punctuation: “Hello”—said Nova.", "“Hello”—said Nova."),
("Interpret the symbols α, β, λ, μ and Δ in a formula.", "They are Greek letters that often label parameters or changes."),
("Explain a 50 µs delay versus a 50 ms delay.", "Microseconds and milliseconds differ by a factor of one thousand."),
("Preserve the string π≈3.14159 and x² + y².", "π≈3.14159; x² + y²."),
("Can byte fallback preserve 日本語, 한국어 and 中文?", "Yes, if the tokenizer retains all byte values and the decoder reconstructs the original UTF-8 string."),
("Decode the phrase: 🎮 A retro console says “hi!”", "🎮 A retro console says “hi!”")
],
"instruction_following":[
("Give one concise sentence, then stop: What is PI DMA?", "PI DMA transfers data through the peripheral interface without making the CPU copy every byte."),
("Respond with exactly two comma-separated items naming N64 processors.", "CPU, RSP"),
("Say what was measured and what was simulated; do not merge the evidence.", "A physical run measures actual hardware; a simulation estimates behavior from a model."),
("Make a claim with an explicit uncertainty qualifier.", "This could reduce memory traffic, but it requires an actual measurement."),
("Summarize a test failure in one sentence.", "The byte-roundtrip check failed, so the candidate was not promoted."),
("Answer in JSON with status and reason keys.", "{\"status\":\"blocked\",\"reason\":\"unreviewed GPU driver event\"}"),
("Keep a response under 20 words: Why not rename teacher IDs to student IDs?", "The embedding and output-head rows would represent the wrong tokens."),
("Avoid jargon while explaining a cache miss.", "The needed data was not already nearby, so the system had to fetch it.")
],
"general_conversation":[
("How would you explain a new technology to a visiting family?", "Start with a familiar example, then explain what it does and what it does not do."),
("Why is an experiment interesting even when it fails?", "It can eliminate an idea or reveal which assumption was wrong."),
("Write a friendly greeting for a public demonstration.", "Welcome! Ask a question, and the console will try to answer."),
("Explain to a student why keeping notes matters, even when an experiment’s result is negative.", "Notes preserve decisions and make it easier to repeat or improve a result."),
("Compare a forecast with a measurement.", "A forecast predicts what may happen; a measurement records what happened."),
("What does a well-designed test change?", "Ideally one variable at a time, so differences can be attributed correctly."),
("Explain the value of a clear error message.", "A useful error says what failed, why, and what to check next."),
("Why is a concise answer sometimes more useful than a long one?", "It provides the essential information with less time and effort.")
],
"longform_conversations":[
("A visitor asks: Can a Nintendo 64 really generate text? Give a brief factual explanation.", "A model can run on a physical console if its memory, arithmetic and data movement are engineered for that machine. The actual speed and quality need physical verification."),
("Visitor: Will this console know my name next time? Answer without inventing memory.", "It can use information in the current conversation, but persistent personal memory is a separate feature and should not be claimed unless implemented."),
("Describe a four-step plan to compare two student tokenizers.", "Freeze source data and code, train equal-budget controls, score fresh held-out bytes and answers, then measure full deployment cost."),
("Explain to a colleague why a faster tokenizer might still be a worse student.", "It may lose teacher alignment, increase token count or complicate training. Encoder speed is only one part of quality and runtime."),
("A teammate says a static mapping is enough for distillation. Correct the claim politely.", "A first-hop mapping is useful, but student tokens can cross teacher-token boundaries. Exact conditional continuation and EOS mass still require checking."),
("A developer wants to run an entire teacher tokenizer on the N64. What requirement applies?", "The console must use only its final student tokenizer. Teacher alignment belongs off-device and cannot add translation weights or a teacher vocabulary to the runtime."),
("Give a short explanation of why Unicode belongs in a retro demo.", "Visitors naturally use accented names, symbols and modern punctuation. A small model should preserve their text correctly even if it specializes in English."),
("Explain what would convince you to choose a final tokenizer.", "A source-clean matched training study would show better held-out bytes-per-token quality and answer correctness without harming memory or actual N64 generated-text speed.")
]
}
def make():
    assert len(ROWS)==12 and all(len(v)==8 for v in ROWS.values())
    if OUT.exists() or MANIFEST.exists():raise FileExistsError("Write-once curriculum already exists")
    seen=set();families=Counter();nonascii=0;records=[]
    for family,entries in ROWS.items():
        for i,(q,a) in enumerate(entries,1):
            assert q and a and q not in seen
            seen.add(q)
            rendered="User: "+q+"\nAssistant: "+a
            assert len(rendered)>48 and len(rendered)<1400
            nonascii+=int(not rendered.isascii())
            rec={"schema":"tensor64-self-authored-utf8-tokenizer-curriculum-v1",
              "id":family+"-"+str(i).zfill(2),"family":family,
              "role":ROLE,"prompt":q,"illustrative_reference":a,
              "rendered_text":rendered,
              "text_sha256":hashlib.sha256(rendered.encode("utf-8")).hexdigest(),
              "source":"assistant-authored-from-Tensor64-owner-context; not fact-reviewed",
              "source_family_group":"tensor64_author_created_"+family,
              "rights_reviewed_for_model_weight_training":False,
              "fresh_independent_lockbox":False}
            records.append(rec);families[family]+=1
    assert len(records)==96 and nonascii>=14
    payload="".join(json.dumps(row,sort_keys=True,ensure_ascii=False)+"\n" for row in records)
    OUT.write_text(payload,encoding="utf-8")
    digest=hashlib.sha256(OUT.read_bytes()).hexdigest()
    manifest={"schema":"tensor64-self-authored-utf8-tokenizer-curriculum-manifest-v1",
       "total_samples":len(records),"distinct_families":len(families),
       "per_family":dict(sorted(families.items())),"utf8_examples":nonascii,
       "prompt_answer_source":"newly assistant-authored diagnostic strings, provisional illustrative references",
       "grounded_context_docs":["SPEC.md","docs/USER_REQUIREMENTS.md","experiments/convention_curriculum_v1/QUICKSTART.md"],
       "source_kind":ROLE,
       "teacher_inference_used":False,"student_weights_trained":False,
       "training_admission":False,"independent_quality_lockbox":False,
       "file_sha256":digest,"notes":"Counts/tokenization only. Do not treat reference text as independently fact-checked labels; manually review before any model-quality scoring."}
    MANIFEST.write_text(json.dumps(manifest,sort_keys=True,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print("CURRICULUM_UTF8_DIAGNOSTIC_GENERATED",json.dumps({
        "rows":len(records),"families":dict(families),"utf8_rows":nonascii,
        "sha256":digest},sort_keys=True))
if __name__=="__main__":make()
