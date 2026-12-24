# Tensor64 N1 project entry points. No login-shell or GPU-service changes.
.DEFAULT_GOAL := help
SHELL := /bin/sh
override UV_PROJECT_ENVIRONMENT := $(CURDIR)/.venv-n1
export UV_PROJECT_ENVIRONMENT
export UV_LINK_MODE := copy
export UV_CONCURRENT_DOWNLOADS := 4
export UV_CONCURRENT_BUILDS := 2
export KERAS_BACKEND := torch
export KERAS_HOME := $(CURDIR)/.cache/keras
export MPLCONFIGDIR := $(CURDIR)/.cache/matplotlib
export PYTHONDONTWRITEBYTECODE := 1
export PYTHONNOUSERSITE := 1
export OMP_NUM_THREADS := 2
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
export PATH := $(UV_PROJECT_ENVIRONMENT)/bin:$(PATH)
unexport PYTHONPATH
PYTHON ?= $(UV_PROJECT_ENVIRONMENT)/bin/python
SNAKEMAKE = "$(PYTHON)" -m snakemake
TENSOR64 := $(abspath ../../../..)
SNAPSHOT ?=
PRODUCTION ?= $(wildcard evidence/production-summary.json)
TICK ?= $(wildcard ../tick-releases/62bde388b4491726)
OUT ?=
GRAPH_REVISION := $(if $(wildcard deploy.json),installed,$(shell git log -1 --format=%h -- n1stack))
RELEASE ?= dist/n1-v1-$(GRAPH_REVISION)
CORES ?= 2
export N1_HOME ?= $(abspath ..)
export MLFLOW_DISABLE_TELEMETRY := true
export MLFLOW_DISABLE_AGENT_HINT := 1
COORD = $(if $(wildcard deploy.json),$(N1_HOME)/venv-coord/bin/python,$(PYTHON))
TARGET ?= report
export CE_ONLY ?= 1
export SUSTAINED ?= 0
export CE_REFERENCE ?=
export COMPASS_SCREEN ?=
export TRAIN_SLOTS ?= 1
export COMPASS_TARGET ?= 4096
export PAIR DATA CACHE
COMPASS_RUN = cd "$(N1_HOME)" && PYTHONPATH="$(CURDIR)" "$(COORD)" -B -m snakemake -s "$(CURDIR)/workflow/compass.smk" --cores 2 --scheduler greedy --config "pair=$$PAIR" "target=$$COMPASS_TARGET" "train_slots=$$TRAIN_SLOTS" "ordinary=$$CE_ONLY" "reference=$${CE_REFERENCE:-none}" "screen=$${COMPASS_SCREEN:-none}" "sustained=$$SUSTAINED"
# Keep caches, Snakemake metadata and intermediate files outside sealed packages.
ifneq ($(wildcard deploy.json),)
export KERAS_HOME := $(N1_HOME)/.cache/keras
export MPLCONFIGDIR := $(N1_HOME)/.cache/matplotlib
endif
PIPELINE = cd "$(if $(wildcard deploy.json),$(N1_HOME),$(CURDIR))" && PYTHONPATH="$(CURDIR)" "$(COORD)" -B -m snakemake -s "$(CURDIR)/workflow/production.smk" --cores 1 --scheduler greedy --resources slot=1 --config target="$(TARGET)"
TICK_OUT ?= $(abspath ../tick-releases)
PACKAGE ?= dist/n1-$(shell git rev-parse --short HEAD).tar
# Set CONFIG to a local Snakemake config file for a nonstandard input layout.
CONFIG ?= $(wildcard profiles/local/paths.yaml)
export N1_CONFIG := $(CONFIG)
STUDY_CONFIG = $(if $(CONFIG),--configfile "$(CONFIG)") $(if $(OUT),--config "out=$(OUT)")
preflight check dry-run study release page: export CUDA_VISIBLE_DEVICES :=
export N1_RELEASE := $(RELEASE)

.PHONY: help setup setup-archive ci check check-full preflight dry-run graph-dry-run study release verify-release page tick check-tick package production install-check
.PHONY: compass-issue compass-check compass-dry-run compass compass-verify
help:
	@printf '%s\n' 'make setup          Install the locked project environment' \
	  'make setup-archive  Include ONNX for explicitly rebuilding historic explorer data' \
	  'make check          Run offline checks' 'make preflight      Check the local study inputs and runtime' \
	  'make check-full     Include archived comparisons and M19 replay' \
	  'make dry-run        Show the production control workflow without submissions' \
	  'make graph-dry-run  Show the offline graph workflow' 'make study          Run offline graph checks on three arms' \
	  'make package        Seal a verified release with the committed training stack' \
	  'make production     Run or recover the control on the installed coordinator' \
	  'make compass-issue  Bind the ordinary arm to DATA. CACHE is reserved. CE_ONLY defaults to 1.' \
	  'make compass-dry-run PAIR=<digest>   Preview Compass to the requested COMPASS_TARGET' \
	  'Continue an independently scored control with CE_REFERENCE=<digest> and COMPASS_TARGET=8192 or 16384.' \
	  'make compass PAIR=<digest>           Execute and verify. Default first look is 4096.' \
	  'make release        Publish checked graphs into a new local folder' \
	  'make verify-release Verify an existing local release' 'make page           Build the report locally' \
	  'make tick           Run the N1 simulator on the checked graphs' 'make ci             Run the local test suite and verify archived evidence'

setup-archive: EXTRA_GROUP := --group archive
setup setup-archive:
	uv sync --locked --group training $(EXTRA_GROUP)
	uv pip check --python "$(UV_PROJECT_ENVIRONMENT)/bin/python"

check:
	"$(PYTHON)" -m unittest discover -s tests -p 'test_*.py'
	"$(PYTHON)" -m unittest discover -s bench -p 'test_*.py'
	"$(PYTHON)" -m unittest discover -s experiments -p 'test_*.py'
	@if test -d proof/run/prior/l1 || test -n "$(N1_EXTERNAL_PLANNER_TESTS)"; then \
		"$(PYTHON)" -m unittest discover -s training/tests -p 'test_*.py'; \
	else \
		echo 'External trainer snapshot absent. Run make check-full with the frozen library and job 42 log for model and schedule parity.'; \
		"$(PYTHON)" -m unittest training.tests.test_fit.CliTest training.tests.test_fit.ReceiptTest training.tests.test_fit.IdentityTest; \
	fi

ci: check
	uv lock --check --offline
	"$(PYTHON)" -m n1stack.release --out evidence/v1 --verify

check-full: export N1_EXTERNAL_PLANNER_TESTS := 1
check-full: preflight check

preflight:
	"$(PYTHON)" -m n1stack.preflight $(if $(CONFIG),--config "$(CONFIG)")

graph-dry-run: preflight
	$(SNAKEMAKE) --dry-run --cores "$(CORES)" $(STUDY_CONFIG)

dry-run:
	$(PIPELINE) --dry-run

package: verify-release
	"$(PYTHON)" -m experiments.package --source "$(if $(OUT),$(OUT),proof/run/contract-v1)" --release "$(RELEASE)" --out "$(PACKAGE)"

install-check:
	@test -f deploy.json || { echo 'Run this target from the installed coordinator package.' >&2; exit 2; }
	"$(COORD)" -B -m experiments.deployment --home "$(N1_HOME)" --root "$(CURDIR)"

production: install-check
	"$(COORD)" -B -m experiments.production --home "$(N1_HOME)" --check-existing
	$(PIPELINE) --keep-going --rerun-incomplete --printshellcmds
	"$(COORD)" -B -m experiments.production --home "$(N1_HOME)" --verify-target "$(TARGET)"

compass-check:
	@test -f deploy.json && { test "$$CE_ONLY" = 0 || test "$$CE_ONLY" = 1; }
	@test "$$SUSTAINED" = 0 || { test "$$SUSTAINED" = 1 && test "$$CE_ONLY" = 1 && test -z "$$COMPASS_SCREEN$$CE_REFERENCE$$CACHE" && test "$$COMPASS_TARGET" != 4096; }
	@test -z "$$COMPASS_SCREEN" || { test "$$CE_ONLY" = 1 && test "$$COMPASS_TARGET" = 4096 && test -z "$$CE_REFERENCE"; }
	@"$(COORD)" -B -m experiments.deployment --home "$(N1_HOME)" --root "$(CURDIR)" --compass >/dev/null

compass-issue: compass-check
	@test -z "$$CE_REFERENCE" && test -n "$$DATA" && { test -n "$$CACHE" || test "$$SUSTAINED" = 1; }
	@"$(COORD)" -B -m experiments.compass --data "$$DATA" $(if $(filter 1,$(SUSTAINED)),--sustained,--cache "$$CACHE") $(if $(filter 1,$(CE_ONLY)),--ce-only) $(if $(COMPASS_SCREEN),--screen "$$COMPASS_SCREEN")

compass-verify: compass-check
	@"$(COORD)" -B -c 'import os,re,sys; sys.exit(0 if re.fullmatch("[a-f0-9]{64}",os.environ["PAIR"]) else "Invalid PAIR")'
	@if test -n "$$CE_REFERENCE"; then \
		test "$$CE_ONLY" = 1 && { test "$$COMPASS_TARGET" = 8192 || test "$$COMPASS_TARGET" = 16384; } && \
		"$(COORD)" -B -m experiments.production --home "$(N1_HOME)" --arm-dir "$(N1_HOME)/compass/$$PAIR/ce" --ce-reference "$$CE_REFERENCE" --check-existing; \
	elif test "$$CE_ONLY" = 1; then \
		{ test "$$COMPASS_TARGET" = 4096 || test "$$SUSTAINED" = 1; } && "$(COORD)" -B -m experiments.production --home "$(N1_HOME)" --arm-dir "$(N1_HOME)/compass/$$PAIR/ce" --check-existing; \
	else \
		"$(COORD)" -B -m experiments.matched --home "$(N1_HOME)" --pair "$$PAIR"; \
	fi

compass-dry-run: compass-verify
	$(COMPASS_RUN) --dry-run --printshellcmds

compass: compass-verify
	$(COMPASS_RUN) --rerun-incomplete --printshellcmds
	@if test -n "$$COMPASS_SCREEN" || test "$$SUSTAINED" = 1; then \
		"$(COORD)" -B -m experiments.production --home "$(N1_HOME)" --arm-dir "$(N1_HOME)/compass/$$PAIR/ce" --verify-target "look$$COMPASS_TARGET"; \
	elif test -n "$$CE_REFERENCE"; then \
		"$(COORD)" -B -m experiments.production --home "$(N1_HOME)" --arm-dir "$(N1_HOME)/compass/$$PAIR/ce" --ce-reference "$$CE_REFERENCE" --verify-target "look$$COMPASS_TARGET"; \
	elif test "$$CE_ONLY" = 1; then \
		"$(COORD)" -B -m experiments.production --home "$(N1_HOME)" --arm-dir "$(N1_HOME)/compass/$$PAIR/ce" --verify-target train4096; \
	else \
		"$(COORD)" -B -m experiments.matched --home "$(N1_HOME)" --pair "$$PAIR" --target "$$COMPASS_TARGET"; \
	fi

study: preflight
	$(SNAKEMAKE) --cores "$(CORES)" $(STUDY_CONFIG)

release: preflight
	$(SNAKEMAKE) publish_release --cores "$(CORES)" $(STUDY_CONFIG)

verify-release:
	"$(PYTHON)" -m n1stack.release --out "$(RELEASE)" --verify

page:
	"$(PYTHON)" bench/n1_page.py
	"$(PYTHON)" proof/page.py $(if $(SNAPSHOT),--snapshot "$(SNAPSHOT)") $(if $(TICK),--tick "$(TICK)") $(if $(PRODUCTION),--production "$(PRODUCTION)") --out "$(TENSOR64)/reporting/hub/20261219/onnx.html"

tick: verify-release
	"$(PYTHON)" -m bench.tick_release --release "$(RELEASE)" --out "$(TICK_OUT)"

check-tick:
	cd "$(TENSOR64)/repo" && "$(PYTHON)" -m unittest codesign.event_sim.test_n1_keras codesign.event_sim.test_n1_routes
