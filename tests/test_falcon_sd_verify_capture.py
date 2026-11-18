import pytest

from benchmarks.n64.run_falcon_sd_physical import verify_bank_capture

SHA = 'f' * 64
PIN = dict(lba=9400000, sectors=32, bank_sha=SHA)
START = b'T64BENCH,FALCON_SD_VERIFY_START,build=fixture,lba=9400000,bytes=16384\n'
EXTENT = b'T64BENCH,FALCON_SD_EXTENT,index=0,lba=9400000,sectors=32\n'
DIGEST = f'T64BENCH,FALCON_SD_SHA256,{SHA}\n'.encode()
DONE = b'T64BENCH,FALCON_SD_DONE,sha_match=1,release=0,reopen=0\n'


def test_complete_ordered_verifier_capture():
    payload = START + b'T64BENCH,FALCON_SD_VERIFY_STAGE,stage=card_init\n' + EXTENT + DIGEST + DONE
    verify_bank_capture(payload, **PIN)
    verify_bank_capture(payload.replace(b'\n', b'\r\n'), **PIN)


@pytest.mark.parametrize('payload', [
    EXTENT + DIGEST + DONE,  # absent start
    START + DIGEST + EXTENT + DONE,
    START + EXTENT + DIGEST + DONE.rstrip(),
    START + EXTENT + DIGEST + DONE.replace(b'reopen=0', b'reopen=01'),
    START + EXTENT + DIGEST + b'echo ' + DONE,
    START + EXTENT + DIGEST.replace(b'\n', b'0\n') + DONE,
    START + EXTENT.replace(b'index=0', b'index=1') + DIGEST + DONE,
    START.replace(b'bytes=16384', b'bytes=15872') + EXTENT + DIGEST + DONE,
    START + EXTENT + DIGEST + b'T64BENCH,FALCON_SD_VERIFY_ERROR,stage=read\n' + DONE,
    START + EXTENT + DIGEST + DONE + DONE,
    START + START + EXTENT + DIGEST + DONE,
])
def test_incomplete_or_conflicting_verifier_capture_withholds_decoder(payload):
    with pytest.raises(RuntimeError, match='decoder withheld'):
        verify_bank_capture(payload, **PIN)


def test_failed_verifier_never_uploads_decoder(tmp_path, monkeypatch):
    import hashlib
    import json
    from contextlib import nullcontext
    from types import SimpleNamespace
    from unittest.mock import Mock

    from benchmarks.n64 import run_falcon_sd_physical as runner

    bank = tmp_path / 'bank.bin'
    bank.write_bytes(b'\0' * (32 * 512))
    artifact = dict(path=bank.name, bytes=bank.stat().st_size,
                    sha256=hashlib.sha256(bank.read_bytes()).hexdigest())
    (tmp_path / 'manifest.json').write_text(json.dumps(dict(
        bank=artifact, pack=artifact,
        engram_layout=dict(sector_extents=[[9400000, 32]], sectors_needed=32))))
    oracle = tmp_path / 'oracle.txt'
    oracle.write_text('0 1 01234567\n1 2 89abcdef\n')
    verifier = tmp_path / 'verify.z64'
    decoder = tmp_path / 'decoder.z64'
    monkeypatch.setattr(runner, 'require_rom_status', Mock())
    session = Mock()
    monkeypatch.setattr(runner, 'sc64_session', lambda *a, **k: nullcontext(session))
    monkeypatch.setattr(runner.live, 'discover_ports', lambda: (['fake-ftdi'], 'fake-serial'))
    calls = Mock(return_value=SimpleNamespace(returncode=0, stdout='', stderr=''))
    monkeypatch.setattr(runner.live, 'deployer_cmd', calls)
    monkeypatch.setattr(runner.live, 'debug_process_bytes', Mock())
    monkeypatch.setattr(runner.live, 'terminate_child', Mock())
    monkeypatch.setattr(runner.time, 'sleep', Mock())
    digest = f'T64BENCH,FALCON_SD_SHA256,{artifact["sha256"]}\n'.encode()
    monkeypatch.setattr(runner, 'capture', lambda *a: START + EXTENT + digest + DONE.rstrip())
    args = SimpleNamespace(timeout=1, build=tmp_path, rom=decoder, verify_rom=verifier,
                           expected=oracle, output=tmp_path, tokens=0)
    with pytest.raises(RuntimeError, match='decoder withheld'):
        runner.run(args)
    uploads = [call.args[1][-1] for call in calls.call_args_list if call.args[1][0] == 'upload']
    assert uploads == [str(verifier)]
    session.record_rom.assert_called_once_with(verifier)
    session.record_result.assert_not_called()
