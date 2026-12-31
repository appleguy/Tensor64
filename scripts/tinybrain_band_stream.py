"""Stream one verified packed gate band inside an HW-owned SC64 session.

The caller owns the reservation, SD release, scratch lease, device identity,
and final idle handback. This module does not open an operator session.
"""
import sys
import os
from time import monotonic

if "tinybrain_v8_stream" in sys.modules:
    stream = sys.modules["tinybrain_v8_stream"]
else:
    from scripts import tinybrain_v8_stream as stream


TARGET = "/T64/TB28GATE.BIN"
BAND = stream.Image(28672, "3fa4a83810c44d89cef73b3d54e7d0aaad56da1571ebe6facf8bee2fea76d01b", b"")
if os.environ.get("T64_BAND_UP") == "1":
    TARGET = "/T64/TB28UP.BIN"
    BAND = stream.Image(28672, "54e6b1f74c22166aac69bbf134442ee1a336d2fe401b1beec9593be5c90f41af", b"")
if os.environ.get("T64_FULL_PACKED") == "1":
    TARGET = "/T64/TB28PACK.BIN"
    BAND = stream.Image(245781504, "bd8fae0b29570d3965a3b109dc3b1d9486c29f6ce03eecea3555b8edb510b32b", b"")

# T64_Q4_ORDER picks a whole card file: name on the card, size, zhash and its source on mac.local.
Q4_FILES = {
    "1": ("/T64/TB28ORD.BIN", 211746816, "747241763b6597687c17c1fb50c2a0f8e282fb1e08673961b903eff6fcb147b4",
          "/Volumes/NVM/T64-build/t64-q4-read-order-20261230.bin"),
    "fold": ("/T64/TB28FLD.BIN", 223887360, "483c9c512c527110135700ac50a90667be81e5d6b8fdf0ad1ba9678312c827ab",
             "/Volumes/NVM/T64-build/t64-q4-fold-order-20261230.bin"),
    "top": ("/T64/TB28TOP.BIN", 20165120, "b9be1ed41b79c8ae2542c2c6b3348b94b49e0ead5bea9e07da4f8fd15e907d43",
            "/Volumes/NVM/T64-build/t64-q4-top-bits-20261230.bin"),
    "st": ("/T64/TB28ST.BIN", 23328256, "1d95720ad1c8ba96c73aaa52ac52b5f62274f68cf0f89ad9106829abd01bd9bd",
           "/Volumes/NVM/T64-build/t64-card-st-20261230.bin"),
    "p2": ("/T64/TB28P2.BIN", 22923776, "53296ec6307d8873e398e109c8b055a33ff874c7c9a4d70efd276baef02f3db7",
           "/Volumes/NVM/T64-build/t64-card-p2-20261231.bin"),
    "hd": ("/T64/HAIDASS.BIN", 105089024, "bb0e9521fe71b8c54d1ad9aed1972cba0985e4a6e1bc6e196c10ee115093dc7a",
           "/Volumes/NVM/T64-build/t64-card-hd-20261231.bin"),
    "p3": ("/T64/TB28P3.BIN", 21592576, "404622f7503995b0298f2fa866c78eeec71db366befdb282242cda96021a8d15",
           "/Volumes/NVM/T64-build/t64-card-p3-20261231.bin"),
    "q4t": ("/T64/TB28Q4T.BIN", 217939968, "2ed35af960650e412c1b418c623ff303f780a7d5cc7801777a60750a4948f1a4",
           "/Volumes/NVM/T64-build/TB28Q4T.BIN"),
    "p4": ("/T64/TB28P4.BIN", 22258176, "9319d126161461cd7f365f4008576e461d18d9905cadc92e93fc5e2aa2b1ed50",
           "/Volumes/NVM/T64-build/t64-card-p4-20261231.bin"),
    "hd2": ("/T64/HAIDASS2.BIN", 111139328, "fa0515b61fa4667c9c6ef0bfccbd81bc9abd48af9b54e1f1996abe950e217b98",
           "/Volumes/NVM/T64-build/t64-card-hd2-20261231.bin"),
    "hd3": ("/T64/HAIDASS3.BIN", 111139328, "e110ac4ae29ff30cd4a37038b4cd9dd4ab217db124b0e7031691a02816464d38",
           "/Volumes/NVM/T64-build/t64-card-hd3-20261231.bin"),
    "hd4": ("/T64/HAIDASS4.BIN", 111286784, "462056b4b557f8f8df95b34272ed445e200e56c6d43e65dae4811d5b3111fd27",
           "/Volumes/NVM/T64-build/t64-card-hd4-20261231.bin"),
    "p5": ("/T64/TB28P5.BIN", 22923776, "fc7ee5c9feab212d080628cf9d09454655f38af83991ebab63b4346fd46c021d",
           "/Volumes/NVM/T64-build/t64-card-p5-20261231.bin"),
    "pv": ("/T64/TB28PV.BIN", 22923776, "029f9bf0c1603416558daee32ba9572bcaeef4d780035cbb56bf97bb1157a170",
           "/Volumes/NVM/T64-build/t64-q4-preview-20261230.bin"),
}
Q4_ORDER = os.environ.get("T64_Q4_ORDER")
if Q4_ORDER:
    TARGET, _size, _hash, Q4_SOURCE = Q4_FILES[Q4_ORDER]
    BAND = stream.Image(_size, _hash, b"")


def receive(argv_prefix, *, source=None, ready=None, deadline=None):
    """Create a new file and check its exact size and full readback digest.

    Invoke only within the current exclusive operator session, after the SD
    lock is released and the scratch region is leased. Failures may leave a
    partial file; this function never deletes or retries it.
    """
    if len(argv_prefix) != 3 or argv_prefix[1] != "--port":
        raise ValueError("expected the pinned helper and operator port")
    receiver = stream.NewFile(lambda: list(argv_prefix), answer=b"y\n",
                              deadline=deadline or monotonic() + stream.TRANSFER_SECONDS,
                              target=TARGET)
    return receiver.receive(source if source is not None else sys.stdin.buffer,
                            image=BAND, ready=ready)


# Author: tensor64-hw, Codex GPT-6, session 01a2b8a5-0c9c-7ba2-bf14-55eac02f9eb0.
