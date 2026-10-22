"""SOL11 real Engram v2 SD capacity accounting, independent of read traffic.

ROM: benchmarks/n64/heldout_x5_v6/x5v6_engram_real.h
rows_o2=98317 rows_o3=163841, heads=4, dhead=64, INT4=34 B.
One 512-byte sector holds 4 independently addressed 128-byte entries;
LBA starts at 8192 (4 MiB reserved). See real v2 build manifest
engram_layout start_lba=8192, last_lba=270355.
"""
from __future__ import annotations

import math

DEFAULT_ROWS=(98317,163841)
DEFAULT_ORDERS=(2,3)
DEFAULT_HEADS=4
DEFAULT_DHEAD=64
DEFAULT_BITS=4
START_LBA=8192
SECTOR=512
SLOTS_PER_SECTOR=4
SLOT_BYTES=128
SD_CAP=512*1024*1024

def layout(config):
    orders=tuple(config["engram_orders"])
    rows=tuple(config["engram_rows"])
    heads=config["engram_heads"]
    dhead=config["engram_dhead"]
    bits=config["engram_bits"]
    entry=(dhead*bits+7)//8+2
    tables=[{"order":order,"heads":heads,"rows_per_head":count,
             "sectors_per_head":(count+3)//4,
             "physical_sector_bytes_per_head":((count+3)//4)*SECTOR,
             "useful_row_bytes":entry} for order,count in zip(orders,rows)]
    lookup=config["engram_reads"]
    sectors=sum(t["sectors_per_head"]*heads for t in tables) if lookup else 0
    table_bytes=sectors*SECTOR
    reserve=START_LBA*SECTOR if lookup else 0
    required=table_bytes+reserve
    # Per token physically transfer one sector (not one entry) per lookup.
    read=lookup*SECTOR
    parameters=sum(rows)*heads*dhead if lookup else 0
    return {
      "tables":tables,"orders":list(orders),"rows_per_order":list(rows),
      "heads":heads,"dhead":dhead,"bits":bits,
      "entries_per_sector":SLOTS_PER_SECTOR,"entry_bytes":entry,
      "table_image_bytes":table_bytes,"prefix_reserve_bytes":reserve,
      "SD_required_bytes":required,"SD_budget_bytes":SD_CAP,
      "SD_reads_per_token":lookup,"SD_bytes_read_per_token":read,
      "engram_parameters":parameters,
      "physical_last_lba_inclusive":START_LBA+sectors-1,
      "layout_source":"benchmarks/n64/heldout_x5_v6/x5v6_engram_real.h: X5R_ROWS_O2/O3, X5R_BASE_LBA, x5r_lba; scripts/build_heldout_x5_v6.py manifest engram_layout; 128B slot in 512B sector",
      "matches_console_v2_default":(orders==DEFAULT_ORDERS and rows==DEFAULT_ROWS and heads==DEFAULT_HEADS and dhead==DEFAULT_DHEAD and bits==DEFAULT_BITS),
      "timing_class_unchanged_by_rows_only":orders==DEFAULT_ORDERS and heads==DEFAULT_HEADS and dhead==DEFAULT_DHEAD and bits==DEFAULT_BITS,
    }

def validate_shape(c):
    reasons=[]
    orders,rows=c["engram_orders"],c["engram_rows"]
    if not orders or not rows or len(orders)!=len(rows):
        reasons.append("engram-rows must have one positive row count per engram-order")
    if len(set(orders))!=len(orders) or any(order not in (2,3) for order in orders):
        reasons.append("only order 2 and 3 hash functions exist in the real v2 ROM")
    if any(row<1 for row in rows):reasons.append("engram row counts must be positive")
    if c["engram_heads"]<1 or c["engram_dhead"]<1:
        reasons.append("engram heads and dhead must be positive")
    if c["engram_bits"] not in (4,8):
        reasons.append("only INT4 or INT8 row representations are supported analytically")
    if (c["engram_dhead"]*c["engram_bits"]+7)//8+2>SLOT_BYTES:
        reasons.append("Engram row does not fit a 128-byte per-sector slot")
    if c["engram_reads"] and c["engram_reads"]!=len(orders)*c["engram_heads"]:
        reasons.append("reads/token must match one per Engram order/head")
    return reasons
