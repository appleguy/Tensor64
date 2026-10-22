# Neural Life: owner direction, visual feedback, and decision history

**Owner guidance current through 2026-10-21 (Pacific time).**
**Audience:** future Tensor64 Neural Life, Neural Dream Sculpture, Neural Composer, co-design, and physical-console agents.

This document preserves **the owner's requests and direct observations**, including decisions that are easy to lose when an experiment is superseded. Read it **before proposing another Neural Life variant**. It supplements, but does not override, the repository's root `AGENTS.md`, hardware ownership rules, and physical-evidence requirements.

**Attribution:** Quoted text below is from the owner's messages. Unquoted design notes, acceptance interpretations, performance numbers, and suggested implementation approaches are labeled as such; do **not** present an agent's engineering idea as an owner requirement. The principal conversations occurred October 20–21, 2026. Detailed ROM evidence remains in the version-specific reports linked below.

## 1. The owner's goal and priority order

The October 21 launch request called for a **real-time, neural artificial-life visualizer running on the original Nintendo 64**: a mesmerizing, continuously evolving alien ecosystem that **grows, moves, repairs itself, competes, transforms, and responds to the player**. The decisive priority was: **"Prioritize compelling visual results over demonstrating neural-network complexity."**

Interpret this as the following owner-directed priority order:

1. **Compelling, visibly living art.** Organic, psychedelic, richly colored, surprising, continuously evolving organisms and colonies matter more than an elaborate but invisible neural architecture. Seek dramatic changes at both fine and large scales: membranes, filaments, competitive boundaries, growth, recovery, wavefronts, pigmentation and coherent motion. Changes should look better on the actual TV, not merely produce more complicated simulation metrics.
2. **Intrinsically finer patterns, not cosmetic blur.** Explicit recent redirection: **"Let's not worry about blurring the pixels necessarily, let's make the simulation itself more interesting, drive for higher intrinsic resolution, and being able to display filament structures."** The user rejected spending the next iteration on softening enlarged pixel boundaries alone. Prioritize higher-resolution simulated structure and *coherent* filament propagation, not per-pixel decorative edge stitches.
3. **Actual original-N64 responsiveness and speed.** Optimize visible temporal evolution, not just maximum frame-submission rate: the colony's growth cadence and microdomain dynamics both matter. Pursue efficient update schedules and hardware-specific code.
4. **Use hardware effectively with measured evidence.** The owner explicitly asked to **"ensure that we are actually using all of the CPU as well as the RSP, and that we are maximizing caches, cache control, RDRAM bandwidth, etc."** This is an optimization goal, not permission to claim RSP work when the RSP is idle. Investigate genuinely useful RSP simulation kernels, correct SP DMA/cache synchronization and overlap; demonstrate benefit against a comparable physical N64 baseline.
5. **Keep it independent and easy to integrate.** Reuse proven Neural Dream Sculpture **2D/2.5D rendering, texture/palette cycling, feedback and measurement techniques** with coordination. Maintain a standalone build and clear integration boundary; no shared-file changes without explicit ownership coordination. There may be **future** neural-music/Composer integration, but the owner's **current** instruction is to focus on innovative visuals, not audiovisual integration.

The original launch suggested exploring a compact 32×32 or 64×64 NCA with ~8–16 state channels, ~1K–8K quantized learned parameters, and comparing learned/procedural/hybrid baselines. Approximate 5–10 simulation updates/s and 30–60 rendered FPS were **initial aspirations**, not measured requirements or promises that every later build must meet. Architecture, resolution and algorithm choices may change when they yield better visual results. The existing tiny 32×32 eight-channel neural+procedural hybrid does **not** make the fine procedural tissue itself learned.

## 2. Visual design rules the owner has explicitly established

- **No diagnostic color bars or progress strip in the artwork.** User: **"You can remove the color bars at the top as well as the progress bar at the bottom."** They were useful for early video diagnosis, but should not ship in art variants.
- **Always make the ROM version identifiable on-screen.** User: **"Maybe the screen can show me what version is displaying."** The label allows direct viewer feedback rather than inferring the active build from host logs.
- **Prefer version glyphs made from a small number of fixed-color simulation/display cells.** User, about v15: **"The version indicator flashes a lot, I wonder if it is consuming performance as well. Maybe you can render it by setting a few of the cells to a fixed value."** The v16 static cell-glyph technique fixed the flicker on the real TV. Preserve constant label colors, stable positioning and low overhead, not an animated translucent text plate. Make the label truthfully match the compiled variant (e.g. `V17`).
- **Do not reintroduce the old discontinuous single-pixel cell-boundary filaments.** User: **"It looks pretty good overall, but there are some slightly odd artifacts between the cells. This is V15"** They explicitly confirmed **v16 fixed the edge filaments**. New organic tendrils must be *intrinsic*, spatially coherent, and assessed on screen. Do not equate edge sparkle with organic fine detail.
- **Preserve evolving macro organisms while improving fine detail.** The owner preferred the significant visual jump to 64×48 fine domains and requested even finer-scale patterns. More frames with much slower world development are not automatically a better experience.
- **Control should meaningfully affect the world.** User's initial goal included interaction, growth and self-repair. Preserve/extend the existing D-pad point, A nutrient, B damage, Z heat, R ecology family, and START reset when practical; do not convert the artwork into an inert animation.

## 3. Exact owner feedback and version acceptance

| Version / phase | Owner input or observation | What future agents should conclude |
| --- | --- | --- |
| Early visible-video experiments (v10–v11 and prior RDP builds) | **"I saw it launch into 240P mode, but it is still black."** Asked for an older working ROM and a *deep comparison* rather than blind tweaking. | USB guest logs and RDP framebuffer reads are **not evidence of a visible TV picture**. Compare a known-good ROM and ask for actual viewer confirmation. |
| Known-good ML video test / reset | Requested an older ML benchmark ROM; later **"I just reset the console. Please try it again and leave it running for at least 10 minutes."** Then **"Great, the video output is working. Maybe I just needed the reset."** | A physical console reset restored visible SOL5 output in that episode, and v11 became visible afterward. Residual RDRAM timing state was a hypothesis, **not a confirmed root cause**. The 10-minute duration was a **specific requested viewing session**, not a standing instruction to monopolize the shared N64. |
| v11 after reset | **"I could see all the output this time. It is quite slow."** | Physical TV visibility achieved. Improve speed without hiding failures or replacing real-N64 evidence with Ares timings. |
| v13, first 64×48 microdomains and cached CPU framebuffer | **"Wow, the latest ROM that is now running on the console is a significant improvement. Great work! Keep it up. It is both more visually interesting and more performant."** Requested finer-grain domains; bars removed. | **This compliment was about v13.** The owner later explicitly questioned whether it was v13 or v14; conversation sequence confirms **v13 was on the console at the time**, v14 was launched later. v13 became a positive aesthetic baseline (physical 8.431 FPS). |
| v14, decoupled macro/micro cadence | No independently confirmed owner comparison of v14's appearance. Measured ~10.029 FPS physically, faster than v13 but with slower macro updates. | **Do not** assign the v13 compliment to v14. Higher FPS does not constitute owner preference or verified aesthetic improvement. |
| v15, bright edge filaments and per-frame translucent text plate | **"The version indicator flashes a lot ... [there are] slightly odd artifacts between the cells. ... This is V15."** Also said overall image looked good. | Two specific quality regressions: flickering version indicator and unnatural inter-cell edge artifacts. Physical ~8.846 FPS. Preserve this feedback even though the build runs without crashing. |
| v16, constant-color cell version and no discontinuous edge highlights | **"V16 looks great, it did fix both the label and the edge filaments and runs pretty well."** | **Latest owner-accepted and TV-verified overall visual baseline** as of this document. Physical ~9.346 FPS. Preserve its exact ROM/build flags, and use it as rollback/comparison; newer versions are not accepted solely by being newer. |
| v17, intrinsic 128×120 fine field with time-sliced rendering | Owner: **"Let's not worry about blurring the pixels necessarily ... make the simulation itself more interesting, drive for higher intrinsic resolution, and being able to display filament structures."** Also requested partial screen updates and CPU/RSP/cache/RDRAM optimization. | v17 is an **answer to the requested direction**, but only build/host/Ares checked. **No owner TV review or physical FPS yet.** Ares is not hardware timing proof; RSP is currently inactive. |

**Most important correction:** Do **not** describe v14 as the build the owner praised, and do **not** describe the software-only v17 as the latest visually validated ROM. V16 was explicitly accepted; v13 was explicitly praised; v15 was accepted as broadly interesting but rejected on two visual defects.

Version-specific evidence:

- [v13 visible microdomains](MICRODOMAINS_V13_PHYSICAL_2026-10-21.md)
- [v14 faster-cadence experiment](CADENCE_V14_PHYSICAL_2026-10-21.md)
- [v15 flicker and seam feedback](FILAMENTS_V15_PHYSICAL_2026-10-21.md)
- [v16 owner-accepted fixed-cell badge](CELLS_V16_PHYSICAL_2026-10-21.md)
- [v17 high-resolution software-only implementation](INTRINSIC_V17_SOFTWARE_2026-10-21.md)
- [Older video-control comparisons](VIDEO_AB_CONTROL_2026-10-21.md)

## 4. Hardware, experimentation and console-sharing direction

- The user wants to **see real graphics on the actual N64**, not merely in Ares. The early black-screen episodes were real owner observations despite healthy USB progress.
- When the owner says they missed a run, re-run it for a clearly communicated, bounded **viewing window**. Allow enough time to inspect motion and label, but respect the shared console reservation. The user explicitly approved physical tests, while also asking in the Neural Dream lane to **free the console after all information has been collected** rather than leaving a screensaver running indefinitely.
- **Obtain active SC64 ownership release, lock and reservation** before uploading. Park and relinquish the console when a bounded run finishes. Respect active Lane H / co-design / SOL5 and Composer captures. Do not preempt ongoing ML benchmarks simply to show Neural Life.
- After Neural Life v16 ended and released the N64, the co-design lane automatically ran an X5 model benchmark. The owner saw **"SOL5" on the television**. This was the other lane's default screen title, **not Neural Life accidentally reverting**. Future agents should identify the active ROM and screen label before concluding a ROM upload failed.
- **Keep distinct evidence classes:** host unit tests; Ares functional emulation; USB frame markers and RDP framebuffer pixels; **owner-observed actual TV output**; physical CPU/RSP/RDP/cache/VI/PI telemetry. Do not claim external video capture or actual physical FPS from emulator progress or generic guest frame counters.
- Physical test plans should preserve ROM SHA, exact build options, owner observation, raw debug/logs, meaningful frame/simulation cadence, cache/DMA correctness, console teardown, and what remains unverified. Original evidence and any private assets stay in the designated private Tensor64 working store, not added to Git.
- Preserve **one cached 256×240 RGB5551 VI framebuffer (~120 KiB), no Z buffer** as the verified low-memory visual reference. Other layouts/engines may be investigated, but must not silently worsen constrained Tensor64 language-model coexistence, allocate unnecessary framebuffer duplication, or replace the known-good display path without real-N64 verification.
- The owner explicitly requested **continued Neural Life software development even without the console**, including host/emulator-only iterations. An occupied SC64 is a reason to postpone physical qualification, **not** a reason to stop useful independent graphics/simulation work. Clearly disclose the qualification gap.
- Favor isolated changes, minimal integration layers, host/Ares verification prior to physical capture, commit/push scoped verified increments and preservation of all other agents' modifications.

## 5. Current steering questions for the next agent

The owner has already answered the *why*: **make it look more alien, interesting and alive**, with small patterns and genuine filaments, while getting as much useful throughput as the hardware allows. Start with these concrete questions, not another generic preferences questionnaire.

1. Does the 128×120 v17 cellular state actually make better structures on the **TV** than the accepted 64×48 v16, including long-term colony formation, repair, competition and response to controls?
2. What is the physical rate of **full fine-state generations**, not merely partial-band screen submissions? Is the apparent motion delightful or visually staggered/torn when two/four bands show different simulation generations?
3. Can update/display work be phased so expensive macro steps and RSP tissue kernels execute concurrently with previously completed CPU painting, with **measured** benefit and verified cache/DMEM/VI correctness?
4. Can a small RSP microcode tile update match the CPU oracle byte-for-byte over long runs and **genuinely** offload useful computation? Do not advertise "CPU + RSP" until tested and invoked.
5. Can larger chemical domains continue to evolve at a satisfying pace while fine domains become richer, without reinstating the v15 artificial seam or blinking title defects?

**Promotion rule:** promote a new version only after a clean build, functional tests, available physical testing, a real TV-visible visual assessment, and suitable objective performance measurements. If hardware is unavailable, continue software-only work, clearly label the uncertainty, and leave **v16** as the approved comparison build.
