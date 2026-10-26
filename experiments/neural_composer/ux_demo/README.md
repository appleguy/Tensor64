# Eight-note Jam prototype

Open `index.html` in a modern browser. Click eight notes on the on-screen keys,
or use `A W S E D F T G Y H U J` for C through B. Use the octave buttons to
move the keyboard. Click a note slot to replace it. **Play seed** works before
loading a model.

For model continuations, choose the private browser model JSON made by
`export_browser_model.py`, then choose **Make 3 answers**. The page runs the
small GRU locally in JavaScript; audio and prompts stay in the browser.

## Train and export the demo checkpoint

From the Tensor64 repository root:

```sh
/Volumes/NVM/Tensor64-Private/working/neural_composer_cpu_venv/bin/python \
  -m experiments.neural_composer.listen_pilot \
  --manifest /Volumes/NVM/Tensor64-Private/working/neural_composer_data_20261020/derived/manifest.json \
  --output /Volumes/NVM/Tensor64-Private/working/neural_composer_ux_demo_20261026/training \
  --frames 192 --train-steps 192

python3 -m experiments.neural_composer.ux_demo.export_browser_model \
  --checkpoint /Volumes/NVM/Tensor64-Private/working/neural_composer_ux_demo_20261026/training/event_gru64_private.pt \
  --out /Volumes/NVM/Tensor64-Private/working/neural_composer_ux_demo_20261026/event_gru64_browser.json
```

This reuses the project's CPU-only training path. The checkpoint and generated
audio/model JSON belong in the private working directory; the repository holds
only the prototype and export code.

## Known limits

- This is a browser interaction prototype, not an N64 client.
- The 24 Hz model score is played at a selected tempo. Scene presets currently
  set tempo and sampling temperature; they do not condition the model.
- The optional key lock is a post-generation C-major filter.
- The Web Audio chip ensemble is a designed procedural patch, not an NES APU
  emulator or sampled soundfont.
