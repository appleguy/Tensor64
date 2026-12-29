"""Offline USB link of q4_issue_run. Run host, build, ares, audit in order.

Set TB_QI_USB_BUILD to an unused Mac Pro build directory to reproduce.
The host test and every timed instruction in the C fixture use the common
source. Only the N64 entry, logging prefix and receipt checks differ.
"""
import os
import sys
from unittest.mock import patch

import q4_issue_run as qi

BUILD = os.environ.get("TB_QI_USB_BUILD",
                       "/Volumes/NVM/T64-build/tinybrain-q4-issue-usb2-20261229")
PAIRED = "54fb37a6c9fa483e5139db6bf638974c54c4e39c89e6843e5e0354e8a107eaca"


def usb_checks():
    body, main = qi.checks().split("int main(void)")
    body = qi.edit(body, '"QI,W,', '"TBQI,W,')
    body = qi.edit(body, '"QI,A,', '"TBQI,A,')
    return (body + "#ifdef TB_PK_N64_CHECK\n" +
            (qi.HERE/"check_q4_usb.inc").read_text() +
            "\n#else\nint main(void)" + main + "\n#endif\n")


def audit():
    # Retain the original audit of each IMEM upload, every RSP launch,
    # result DMA and timestamp. Additionally bind USB and the second image.
    program = (qi.HERE/"q4_issue_audit.py").read_text()
    program = qi.edit(program, '"QI,A,', '"TBQI,A,')
    program = qi.edit(program, '"QI,W,', '"TBQI,W,')
    # USB logging uses cart commands. There must still be no media activity.
    program = qi.edit(program, 'commands=0,reads=0,sectors=0,faults=0',
                      'reads=0,sectors=0,faults=0,list_jobs=0,sessions=0')
    program = qi.edit(program, '    assert log[-2]=="QI,END,cases=52,bad=0"', '''
    assert digest("obj/q4i.bin")==PAIRED
    for fn in ("debug_init_usblog","t64_crash_recovery_install","t64_status_idle",
               "sc64aux_poll","sc64aux_irq_count","sc64aux_last_message"):
        assert fn in syms,fn
    assert log[:3]==["TBQI,READY,aux=54425149","TBQI,START,aux=54425149",
        "TBQI,PLAN,build=tbqi29,usb=1,hz=46875000,cases=8,packets=16,bytes=28416"]
    assert len(log)==14 and log[-2]=="TBQI,END,cases=8,bad=0,drain=1,aux=1,resets=0"''')
    info = qi.issue.analyze()
    qi.base.mac(BUILD, "python3", "-B", "-", data=program +
                f"\nPAIRED={PAIRED!r}\n"
                f"print(json.dumps(audit({info!r},{qi.ELF!r},{qi.issue.CONTROL!r}),indent=2))\n")


def main(mode):
    if mode == "audit":
        return audit()
    code = usb_checks()
    with patch.object(qi.base, "BUILD", BUILD), patch.object(qi, "checks", return_value=code):
        qi.main(mode)


if __name__ == "__main__":
    main(sys.argv[1])
