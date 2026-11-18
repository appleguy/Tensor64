# Falcon layer trace

Native oracle: `python3 scripts/run_falcon_native_oracle.py build/falcon_sd/falcon.t64f --output-dir <NEW_DIR> --tokens 32`; compare generated layer_crc.txt with host_layer_crc_32.txt. 32 native token IDs and logits CRCs matched the existing oracle. CRCs describe input and residual boundaries, not individual primitive operations.

Build guest from repository root with N64_INST and PATH set: `make -j8 -C benchmarks/n64 BUILD_DIR=build/falcon_trace ROM_TARGET=falcon_sd_trace MODEL_FALCON_DECODER=1 MODEL_FALCON_SD_BANK=1 MODEL_FALCON_SD_PACK_BYTES=52104960 MODEL_FALCON_TOKEN_CRC=1 MODEL_FALCON_LAYER_CRC=1 MODEL_WEIGHTS_FILE="$PWD/build/falcon_sd/falcon.t64f" MODEL_RSP=1 SMOL_MAX_NEW=32 SMOL_PROMPT_TRUNC=1 falcon_sd_trace.z64`.

After console restored, invoke the Falcon physical runner with `--rom benchmarks/n64/falcon_sd_trace.z64 --tokens 32 --layer-expected benchmarks/n64/falcon_sd_crc/host_layer_crc_32.txt` and the remaining SD/verify/oracle/output options from its help. Tracing is inside decode windows; do not treat timings as performance measurements. Original physical ROM under Ares returned sd_card_init=1, not a comparable SD execution.

Layer tracing is opt-in independently of the token CRC. For a token-only
SRAM parity ROM, set only `MODEL_FALCON_TOKEN_CRC=1`; the residual lines
are not part of the token tape and consume scarce save space.
