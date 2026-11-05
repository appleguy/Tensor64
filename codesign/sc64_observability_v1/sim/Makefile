SHELL := /bin/bash
.DEFAULT_GOAL := test
RTL := work/on/fw/rtl
MOCK := work/base/fw/tests/mocks
INC := $(addprefix -I,$(RTL) $(RTL)/memory $(RTL)/n64 $(RTL)/fifo $(RTL)/usb $(RTL)/vendor $(MOCK) $(MOCK)/vendor)
IFACES := $(RTL)/memory/mem_bus.sv $(RTL)/memory/dma_scb.sv $(RTL)/n64/n64_scb.sv $(RTL)/n64/n64_reg_bus.sv $(RTL)/fifo/fifo_bus.sv
PATH_RTL := $(RTL)/memory/memory_arbiter.sv $(RTL)/memory/memory_dma.sv $(RTL)/memory/memory_sdram.sv $(RTL)/n64/n64_pi.sv $(RTL)/n64/n64_pi_fifo.sv
MOCKS := $(MOCK)/dma_controller_mock.sv $(MOCK)/fifo_mock.sv $(MOCK)/fifo_bus_fifo_mock.sv $(MOCK)/memory_sdram_mock.sv
VF := --cc --exe --build --assert -Wno-fatal --timescale 10ns/1ns -j 8 -CFLAGS '-O3 -mcpu=apple-m2 -std=c++17'

work/.ready: prepare.sh observe.sv
	bash prepare.sh
	touch $@

build/path/Vobserved_path: path.sv bench.cpp scoreboard.h work/.ready
	verilator $(VF) $(INC) --top-module observed_path --Mdir build/path $(IFACES) $(PATH_RTL) $(MOCKS) work/on/fw/rtl/sc64_observe.sv path.sv $(abspath bench.cpp) > build/path-build.log 2> build/path-build.err

build/unit/Vunit_top: unit_top.sv unit.cpp scoreboard.h work/.ready
	verilator $(VF) --top-module unit_top --Mdir build/unit work/on/fw/rtl/sc64_observe.sv unit_top.sv $(abspath unit.cpp) > build/unit-build.log 2> build/unit-build.err

build/production/Vunit_top: unit_top.sv unit.cpp scoreboard.h work/.ready
	verilator $(VF) -CFLAGS '-DTEST_WIDTH=32 -DTEST_AGE_WIDTH=16' -GWIDTH=32 -GAGE_WIDTH=16 --top-module unit_top --Mdir build/production work/on/fw/rtl/sc64_observe.sv unit_top.sv $(abspath unit.cpp) > build/production-build.log 2> build/production-build.err

test: build/path/Vobserved_path build/unit/Vunit_top build/production/Vunit_top
	build/unit/Vunit_top > build/unit.log
	cat build/unit.log
	build/production/Vunit_top > build/production.log
	cat build/production.log
	build/path/Vobserved_path 1 1000000 > build/seed1.log
	cat build/seed1.log
	build/path/Vobserved_path 27 1000000 > build/seed27.log
	cat build/seed27.log
	build/path/Vobserved_path 1996 1000000 > build/seed1996.log
	cat build/seed1996.log

observer-estimate: work/.ready
	yosys -Q -T -q -p 'read_verilog -sv observe.sv; hierarchy -top sc64_observe; synth_lattice -family xo2 -top sc64_observe -json build/observer-sdram.json' -l build/observer-sdram.log > build/observer-sdram.stdout 2> build/observer-sdram.err

observer-full-estimate: work/.ready
	yosys -Q -T -q -p 'read_verilog -sv observe.sv; chparam -set TARGETS 7 sc64_observe; hierarchy -top sc64_observe; synth_lattice -family xo2 -top sc64_observe -json build/observer-full.json' -l build/observer-full.log > build/observer-full.stdout 2> build/observer-full.err

build/netdepth: go/main.go go/go.mod
	cd go && GOARM64=v8.5 CGO_ENABLED=0 go build -o ../build/netdepth .

observer-depth: build/netdepth
	test -f build/observer-sdram.json
	build/netdepth build/observer-sdram.json > build/observer-depth.json

# Strict frontend diagnostic, not a resource estimate. The installed native
# frontend currently fails this before synthesis; do not remove -noautowire.
frontend-check: work/.ready
	yosys -Q -T -p 'read_verilog -sv -defer -noautowire $(RTL)/memory/mem_bus.sv $(RTL)/memory/memory_sdram.sv frontend_probe.sv; hierarchy -check -top frontend_probe; proc; check -assert; write_json build/frontend-bound.json' > build/frontend-bound.log 2> build/frontend-bound.err

.PHONY: test observer-estimate observer-full-estimate observer-depth frontend-check
