CC ?= clang
PYTHON ?= python3
BUILD_DIR ?= /Volumes/NVM/AI_Agent_Runtime/tmp/t64-monad57m
PACK ?= /Volumes/NVM/Tensor64-Private/working/monad57m/monad57m-int4.bin
CFLAGS ?= -std=c11 -O3 -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math

.PHONY: host check check-kv-int8
host: $(BUILD_DIR)/sampler

$(BUILD_DIR)/sampler: sampler.c
	mkdir -p "$(BUILD_DIR)"
	$(CC) $(CFLAGS) "$<" -lm -o "$@"

check: host check-kv-int8
	"$(BUILD_DIR)/sampler" "$(PACK)" prompt_tokens.txt 128 > "$(BUILD_DIR)/oracle-1.jsonl"
	"$(BUILD_DIR)/sampler" "$(PACK)" prompt_tokens.txt 128 > "$(BUILD_DIR)/oracle-2.jsonl"
	cmp "$(BUILD_DIR)/oracle-1.jsonl" "$(BUILD_DIR)/oracle-2.jsonl"
	cmp expected_c_int4.jsonl "$(BUILD_DIR)/oracle-1.jsonl"
	$(PYTHON) verify.py --fp32 fp32_expected.json --int4 "$(BUILD_DIR)/oracle-1.jsonl"

check-kv-int8: host
	"$(BUILD_DIR)/sampler" "$(PACK)" prompt_tokens.txt 128 --kv-int8 > "$(BUILD_DIR)/oracle-kv-int8-1.jsonl"
	"$(BUILD_DIR)/sampler" "$(PACK)" prompt_tokens.txt 128 --kv-int8 > "$(BUILD_DIR)/oracle-kv-int8-2.jsonl"
	cmp "$(BUILD_DIR)/oracle-kv-int8-1.jsonl" "$(BUILD_DIR)/oracle-kv-int8-2.jsonl"
	cmp expected_c_int4_kvint8.jsonl "$(BUILD_DIR)/oracle-kv-int8-1.jsonl"
	$(PYTHON) verify.py --fp32 fp32_expected.json --int4 "$(BUILD_DIR)/oracle-kv-int8-1.jsonl"

