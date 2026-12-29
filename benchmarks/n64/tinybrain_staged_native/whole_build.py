"""Native-only 205-sector whole-band reserve with the TBND decoder."""
import sys
import build

if __name__ == "__main__":
    build.MAC="/Volumes/NVM/T64-build/tinybrain-staged-whole-20261228"
    build.NAME="tinybrain_staged_whole"
    build.TRANSPORT="52280d409531aac7d1c132c7e01ff4c79c6c65f2"
    build.CONTROLLER="0fc1b17c9b895370328f559c6761c78a718a9828"
    {"build": lambda: build.build(direct=True, whole=True), "ares": lambda: build.ares("TBNW")}[sys.argv[1]]()

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24
