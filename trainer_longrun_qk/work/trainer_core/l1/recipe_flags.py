"""Recipe screen flags. Every flag defaults OFF and adds no run-identity key when OFF.

Set the T64_* variables in the job spec env (or the shell for train.py tests).
When a flag is ON its resolved value is recorded in the run identity, so a
resume with a different setting fails the existing identity check.
"""
import math
import os


def _flag(name):
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return False
    if raw not in ("0", "1"):
        raise ValueError(f"{name} must be 0 or 1, got {raw!r}")
    return raw == "1"


def _number(name, default):
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number, got {raw!r}") from None
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {raw!r}")
    return value


DS = _number("T64_DS", 0.0)
if DS < 0:
    raise ValueError("T64_DS must be nonnegative")
WSD = _flag("T64_WSD")
GAIN_INIT = _flag("T64_GAIN_INIT")
GAIN_FACTOR = 0.7 if GAIN_INIT else 1.0
PASS_EMBED = _flag("T64_PASS_EMBED")
PASS_BIAS = _flag("T64_PASS_BIAS")  # zero-init pre-sigmoid router bias per (pass 2..P, letter, expert)
ROUTER_LR = _number("T64_ROUTER_LR", 1.0)
if ROUTER_LR <= 0:
    raise ValueError("T64_ROUTER_LR must be positive")
ROUTER_TEMP = _number("T64_ROUTER_TEMP", 1.0)
if ROUTER_TEMP <= 0:
    raise ValueError("T64_ROUTER_TEMP must be positive")
ENGRAM_LR = _number("T64_ENGRAM_LR", 1.0)
if ENGRAM_LR <= 0:
    raise ValueError("T64_ENGRAM_LR must be positive")
ROUTE_CLAMP = _number("T64_ROUTE_CLAMP", 0.1)  # bound on the balance offset; default keeps existing identities
if ROUTE_CLAMP <= 0:
    raise ValueError("T64_ROUTE_CLAMP must be positive")
ENGRAM_O4_BITS = int(_number("T64_ENGRAM_O4_BITS", 18))  # log2 rows per order-4 bank (b4-b7); 18 = today
if not 10 <= ENGRAM_O4_BITS <= 24:
    raise ValueError("T64_ENGRAM_O4_BITS must be in 10..24")
ENGRAM_O3_BITS = int(_number("T64_ENGRAM_O3_BITS", 20))  # log2 rows per order-3 bank (b1-b3); 20 = today
if not 10 <= ENGRAM_O3_BITS <= 24:
    raise ValueError("T64_ENGRAM_O3_BITS must be in 10..24")
ENGRAM_WIDTH = int(_number("T64_ENGRAM_WIDTH", 32))  # values per memory-table row read before pass 1; 32 = today
if ENGRAM_WIDTH not in (32, 64, 128):
    raise ValueError("T64_ENGRAM_WIDTH must be 32, 64 or 128")
ENGRAM_SITE2 = os.environ.get("T64_ENGRAM_SITE2", "")  # second memory read before pass 1: "" off, "reuse" rows, "own" rows
if ENGRAM_SITE2 not in ("", "reuse", "own"):
    raise ValueError(f"T64_ENGRAM_SITE2 must be empty, reuse or own, got {ENGRAM_SITE2!r}")
# Memory table in host RAM: same arithmetic, so not part of the recipe identity.
ENGRAM_HOST = _flag("T64_ENGRAM_HOST")
ENGRAM_HOST_ROWS = int(_number("T64_ENGRAM_HOST_ROWS", 1 << 18))  # most distinct rows one update may touch
# Learned product-key lookup after pass 1 (pkm.py). T64_PKM = sub-keys per half: entries = PKM squared (256 = 64k); 0 = off.
PKM = int(_number("T64_PKM", 0))
PKM_HEADS = int(_number("T64_PKM_HEADS", 4))
PKM_HALF = int(_number("T64_PKM_HALF", 256))  # numbers per half key
PKM_KNN = int(_number("T64_PKM_KNN", 32))  # entries read per head
PKM_BN = _flag("T64_PKM_BN") if os.environ.get("T64_PKM_BN") else True  # batch norm on the query
PKM_INT8 = _flag("T64_PKM_INT8") if os.environ.get("T64_PKM_INT8") else True  # int8 values
# values added one core after the query (before core visit 6): the console reads the card while visit 5 runs
PKM_LATE = _flag("T64_PKM_LATE") if os.environ.get("T64_PKM_LATE") else True
# train with the console's rounding: int8 keys, 4-bit query matrix (0 = float)
PKM_KEY_INT8 = _flag("T64_PKM_KEY_INT8") if os.environ.get("T64_PKM_KEY_INT8") else True
PKM_QUERY_BITS = int(_number("T64_PKM_QUERY_BITS", 4))
PKM_VALUE_MULT = _number("T64_PKM_VALUE_MULT", 0.625)  # x dense rate .0016 = Adam 1e-3 (Lample; Meta value_fixed_lr)
PKM_KEY_MULT = _number("T64_PKM_KEY_MULT", 0.15625)  # = Adam 2.5e-4 (Lample), for keys and query
PKM_READ = int(_number("T64_PKM_READ", 0))  # scoring only: read this many per head instead of PKM_KNN
if PKM and not (2 <= PKM <= 1024 and 1 <= PKM_KNN <= PKM * PKM and 0 <= PKM_READ <= PKM * PKM and (PKM_QUERY_BITS == 0 or 2 <= PKM_QUERY_BITS <= 8)):
    raise ValueError("T64_PKM must be in 2..1024 and the read counts must fit the table")
ENGRAM_CLIP = _flag("T64_ENGRAM_CLIP")
ENGRAM_NOWD = _flag("T64_ENGRAM_NOWD")


def identity_fields():
    """Keys added to the run identity for the flags that are ON (none when all OFF)."""
    fields = {}
    if DS > 0:
        fields["ds"] = DS
    if WSD:
        fields["wsd"] = True
    if GAIN_INIT:
        fields["gain_init"] = GAIN_FACTOR
    if PASS_EMBED:
        fields["pass_embed"] = True
    if PASS_BIAS:
        fields["pass_bias"] = True
    if ROUTER_LR != 1.0:
        fields["router_lr"] = ROUTER_LR
    if ROUTER_TEMP != 1.0:
        fields["router_temp"] = ROUTER_TEMP
    if ENGRAM_LR != 1.0:
        fields["engram_lr"] = ENGRAM_LR
    if ROUTE_CLAMP != 0.1:
        fields["route_clamp"] = ROUTE_CLAMP
    if ENGRAM_O4_BITS != 18:
        fields["engram_o4_bits"] = ENGRAM_O4_BITS
    if ENGRAM_O3_BITS != 20:
        fields["engram_o3_bits"] = ENGRAM_O3_BITS
    if ENGRAM_WIDTH != 32:
        fields["engram_width"] = ENGRAM_WIDTH
    if ENGRAM_SITE2:
        fields["engram_site2"] = ENGRAM_SITE2
    if PKM:
        fields["pkm"] = dict(sub_keys=PKM, heads=PKM_HEADS, half=PKM_HALF, knn=PKM_KNN, bn=PKM_BN, int8=PKM_INT8,
                             value_mult=PKM_VALUE_MULT, key_mult=PKM_KEY_MULT, late=PKM_LATE,
                             key_int8=PKM_KEY_INT8, query_bits=PKM_QUERY_BITS)
    if ENGRAM_CLIP:
        fields["engram_clip"] = True
    if ENGRAM_NOWD:
        fields["engram_nowd"] = True
    return fields
