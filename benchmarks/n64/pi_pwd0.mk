# Include after n64.mk. Set PWD0_REQUIRE_ARM for ROMs with PWD0 payload DMA.
PWD0_PLATFORM := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
PYTHON ?= python3
PWD0_N64_TOOL := $(N64_TOOL)
N64_TOOL = $(PYTHON) -B $(PWD0_PLATFORM)/pi_pwd0.py $(PWD0_N64_TOOL) $(N64_NM) $< $(if $(PWD0_REQUIRE_ARM),armed,boot)
