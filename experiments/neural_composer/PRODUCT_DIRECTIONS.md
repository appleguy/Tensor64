# Neural Composer: product directions

## Interaction concepts

1. **Eight-note jam (prototype).** Tap a few notes on a small keyboard, choose a
   scene, then hear the model answer with a four-voice chip ensemble. Branch
   three takes and keep the one that feels right. The immediate reward is
   audible, and the user's own motif stays at the center.
2. **Call and response.** Record or play a two-bar phrase; the composer answers
   with a matching phrase. Swap who leads, trade motifs, and stack the best
   answer under the original. A good next step once input timing and phrase
   boundaries are learned.
3. **Forking soundtrack.** Each continuation becomes a card on a branching
   timeline. Compare alternate futures, pin a favorite motif, and ask for a
   bridge back to it. This makes iteration feel like exploring a game level.
4. **Scene director.** Pick a tiny scene (overworld, moonlit cave, boss reveal)
   and a feeling (cozy, curious, urgent); the system proposes tempo, texture,
   and melodic constraints. Show the musical consequences of each control,
   then let the user override them.
5. **Remix wheel.** Preserve the seed and spin one dimension at a time:
   rhythm, register, harmony, or energy. This is easier to understand than a
   single opaque “creativity” slider, and it gives each variation a reason.
6. **Pocket game maker.** Turn a melody into a tiny title screen or level card
   with looping music, pixel scenery, and a simple game-state change. A strong
   future pairing with Neural Dream Sculpture, after independent audio/video
   checks.
7. **Hum or controller input.** Capture a hummed line, MIDI keyboard, gamepad,
   or phone touch gestures. These broaden access, but pitch tracking, browser
   device support, and low-latency capture need separate prototypes.

## Feasible first slice

The prototype in `ux_demo/` implements the eight-note jam as a local browser
page. Users can click or use a QWERTY keyboard, hear their seed immediately,
load a private browser-exported GRU checkpoint, and generate three
continuations. The output is a synthesized pulse/triangle/noise ensemble with
short envelopes, stereo placement, and a small echo send. There are no external
audio assets.

The demo's current GRU was trained on NES-MDB-derived four-voice scores. It
predicts note changes and pitches; it does **not** directly condition on the
scene names or understand the displayed key lock. Scene presets set playback
tempo and sampling temperature, while the optional key lock snaps generated
notes into C major. Treat these as interaction controls for this experiment,
not as evidence of learned style control or listener preference.

## Product choices to validate

- Is a one-bar, eight-note seed enough to feel personally authored?
- Are three short branches more inviting than one longer continuation?
- Does the chip ensemble feel warm and musical after layering, envelopes, and
  echo, or should a later version add a small sampled instrument bank?
- Do people understand that scene presets currently change playback and
  sampling behavior, while the model itself is not scene-conditioned?
- Would people rather enter notes by tapping keys, drawing a piano roll,
  singing, or connecting a MIDI instrument?

The prototype answers interaction and sound-design questions only. It does not
establish model quality, physical N64 timing, or preference; those need separate
listening and hardware evidence.
