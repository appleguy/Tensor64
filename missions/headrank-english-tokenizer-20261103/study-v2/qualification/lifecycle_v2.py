"""SCO-513 source attestation and conservative lease finalization; CPU only."""
from __future__ import annotations
import hashlib
from pathlib import Path


def attest_loaded_source(pins, actual_files):
    """Fail before admission unless every executing task module matches its pin."""
    result = {}
    for rel, actual_path in actual_files.items():
        expected = pins['files'].get(rel)
        observed = hashlib.sha256(Path(actual_path).read_bytes()).hexdigest()
        if expected is None or expected != observed:
            raise RuntimeError('Executing source differs from pin: ' + rel)
        result[rel] = {'executed_path': str(Path(actual_path).resolve()),
                       'sha256': observed, 'matches_source_pin': True}
    return result


def finalize_owned_lease(receipt, *, primary_failed, cleanup, release, write_receipt):
    """Always attempt a receipt; hold the lease if cleanup or primary work failed.

    On failure a traceback may retain tensors outside the runner's locals. Even
    zero allocator bytes does not authorize release until the worker has exited.
    The native parent must then run the separately pinned post-exit reaper.
    """
    receipt['lease_release_pending_post_exit'] = True
    try:
        clean = cleanup()
        receipt['cuda_cleanup'] = clean
    except BaseException as exc:
        receipt['cuda_cleanup_error'] = {'type': type(exc).__name__, 'message': str(exc)}
    else:
        if (not primary_failed and clean.get('synchronized') is True and
                clean.get('allocated_bytes') == 0):
            try:
                release_result = release()
                if release_result.get('canonical_lease_released') is not True:
                    raise RuntimeError('Canonical release did not verify')
                receipt.update(release_result)
                receipt['lease_release_pending_post_exit'] = False
            except BaseException as exc:
                receipt['lease_release_error'] = {'type': type(exc).__name__,
                                                   'message': str(exc)}
    finally:
        # This is reached even if synchronization, allocator inspection or CAS
        # throws. A failed disk write propagates; failed cleanup never attempts CAS.
        write_receipt(receipt)
    return not receipt['lease_release_pending_post_exit']
