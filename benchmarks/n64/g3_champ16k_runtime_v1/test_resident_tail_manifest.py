import hashlib
import struct


from resident_tail_manifest import describe_group, select_ffn_candidate, SHARED_BYTES, TAIL_BYTES


def group_blob():
    expert_size = 495360
    record = SHARED_BYTES + 10 * expert_size
    blob = bytearray(64 + 2 * record)
    blob[:16] = b'T64MOE01' + struct.pack('>II', 2, 10)
    for layer in range(2):
        off = 64 + layer * record
        struct.pack_into('>IIII', blob, 16 + 16 * layer, off, SHARED_BYTES, off + SHARED_BYTES, expert_size)
        for vector in range(4):
            start = off + SHARED_BYTES - TAIL_BYTES + vector * 2048
            blob[start:start + 2048] = bytes([layer * 4 + vector]) * 2048
    return blob


def test_tail_offsets_and_model_indices():
    blob = group_blob()
    result = describe_group(blob, 3)
    assert select_ffn_candidate([result], 181631) is None
    candidate = select_ffn_candidate([result], 290848)
    assert (candidate['layer'], candidate['name'], candidate['bytes']) == (6, 'gate', 181632)
    assert result['source_sha256'] == hashlib.sha256(blob).hexdigest()
    for local, layer in enumerate(result['layers']):
        assert layer['candidate_dma_bytes'] + layer['tail_bytes'] == SHARED_BYTES
        assert [v['model_index'] for v in layer['vectors']] == [6 + local, 6 + local, 12 + local, 14 + local]
        matrices = layer['matrices']
        assert [m['name'] for m in matrices] == ['q', 'k', 'v', 'o', 'gate', 'up', 'down']
        assert [m['bytes'] for m in matrices[4:]] == [181632] * 3
        assert matrices[-1]['offset'] + matrices[-1]['bytes'] == layer['tail_offset']
        for matrix in matrices:
            assert matrix['sha256'] == hashlib.sha256(blob[matrix['offset']:matrix['offset'] + matrix['bytes']]).hexdigest()
            assert matrix['scales_offset'] >= matrix['offset'] + matrix['codes_bytes']
        for vector in layer['vectors']:
            data = blob[vector['offset']:vector['offset'] + vector['bytes']]
            assert vector['sha256'] == hashlib.sha256(data).hexdigest()


def test_rejects_invalid_geometry_and_truncation():
    blob = group_blob()
    for bad in (blob[:-1], blob + b'\0', bytearray(blob)):
        if len(bad) == len(blob):
            struct.pack_into('>I', bad, 20, SHARED_BYTES - 64)
        try:
            describe_group(bad, 0)
        except ValueError:
            pass
        else:
            raise AssertionError('invalid record accepted')


if __name__ == '__main__':
    test_tail_offsets_and_model_indices()
    test_rejects_invalid_geometry_and_truncation()
    print('resident tail manifest: PASS')
