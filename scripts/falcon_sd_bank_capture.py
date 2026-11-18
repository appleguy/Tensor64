"""Pure Falcon SD bank transcript parsing; no hardware access."""
import re


def verify_bank_capture(payload: bytes, *, lba: int, sectors: int, bank_sha: str) -> None:
    """Require one complete, ordered verifier transcript before the decoder upload."""
    # Ignore an incomplete final transport line; it cannot authenticate
    # the terminal marker. Debug transport may translate LF to CRLF.
    lines = [line.removesuffix(b'\r') for line in payload.split(b'\n')[:-1]]
    prefix = b'T64BENCH,FALCON_SD_'
    markers = (b'VERIFY_START,', b'EXTENT,', b'SHA256,', b'DONE,')
    expected = (
        rb'VERIFY_START,build=[^,\r\n]+,lba=' + str(lba).encode() +
        rb',bytes=' + str(sectors * 512).encode(),
        re.escape(f'EXTENT,index=0,lba={lba},sectors={sectors}'.encode()),
        re.escape(f'SHA256,{bank_sha}'.encode()),
        rb'DONE,sha_match=1,release=0,reopen=0',
    )
    selected = []
    for line in lines:
        if not line.startswith(prefix):
            continue
        row = line[len(prefix):]
        if row.startswith(b'VERIFY_ERROR,'):
            raise RuntimeError('raw Falcon bank verifier reported an error; decoder withheld')
        if row.startswith(markers):
            selected.append(row)
    if len(selected) != len(expected) or any(
        not re.fullmatch(pattern, row) for pattern, row in zip(expected, selected)
    ):
        raise RuntimeError('raw Falcon bank extent/SHA precheck failed; decoder withheld')
