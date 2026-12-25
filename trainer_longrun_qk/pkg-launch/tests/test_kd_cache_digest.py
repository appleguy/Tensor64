"""File identities remain compatible with the shared zhash implementation."""
from training.kd_cache import sha256_file


def test_digest_known_bytes(tmp_path):
    sample = tmp_path / 'cache-fixture'
    sample.write_bytes(b'teacher cache fixture\n')
    assert sha256_file(sample) == '942067b42177a051b9c5589974e5c5b2d1772404656643932f70d247107a8bac'
