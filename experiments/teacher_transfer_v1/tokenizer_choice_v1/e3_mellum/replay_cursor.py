"""Deterministic consumed-update cursor for the E3 v2 paired stream.

Reconstruction replays the pinned source from its beginning; it trades restart
latency for avoiding a fragile serialization of Python generator internals.
This module is not yet wired into the trainer's checkpoint/resume path.
"""
import hashlib
import struct

from experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.one_ahead import OneAhead


class ReplayCursor:
    def __init__(self, factory, limit, prefetch=False):
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ValueError('positive update limit required')
        self.factory, self.limit, self.prefetch = factory, limit, prefetch
        self.generator = None
        self.count = self.bytes = self.documents = 0
        self.real_tokens = {'p16': 0, 'c16': 0}
        self.padded_positions = {'p16': 0, 'c16': 0}
        self.digest = hashlib.sha256()
        self.document_digest = hashlib.sha256()
        self._start()

    def _start(self):
        source = iter(self.factory())
        self.generator = OneAhead(source, self.limit - self.count) if self.prefetch and self.count < self.limit else source

    def __iter__(self):
        return self

    def __next__(self):
        if self.count >= self.limit:
            raise StopIteration
        item = next(self.generator)
        self._record(item)
        return item

    def _record(self, item):
        docs = item['document_sha256']
        if len(docs) != item['documents'] or item['bytes'] <= 0:
            raise ValueError('invalid update metadata')
        counts = [item['arms'][arm]['real_tokens'] for arm in ('p16', 'c16')]
        if any(type(c) is not int or c < 0 for c in counts):
            raise ValueError('invalid token totals')
        self.digest.update(struct.pack('>QQQQ', item['bytes'], len(docs), *counts))
        for doc in docs:
            raw = bytes.fromhex(doc)
            if len(raw) != 32:
                raise ValueError('invalid document digest')
            self.digest.update(raw)
            self.document_digest.update(raw)
        self.count += 1
        self.bytes += item['bytes']
        self.documents += len(docs)
        for arm, n in zip(('p16', 'c16'), counts):
            self.real_tokens[arm] += n
            self.padded_positions[arm] += item['arms'][arm]['padded_positions']

    def state(self):
        return {'version': 1, 'next_update': self.count, 'bytes': self.bytes,
                'documents': self.documents, 'real_tokens': dict(self.real_tokens),
                'padded_positions': dict(self.padded_positions),
                'stream_sha256': self.digest.hexdigest()}

    def restore(self, state):
        if not isinstance(state, dict) or state.get('version') != 1:
            raise ValueError('invalid cursor state')
        count = state.get('next_update')
        if type(count) is not int or not 0 <= count <= self.limit:
            raise ValueError('invalid update cursor')
        self.close()
        self.count = self.bytes = self.documents = 0
        self.real_tokens = {'p16': 0, 'c16': 0}
        self.padded_positions = {'p16': 0, 'c16': 0}
        self.digest = hashlib.sha256()
        self.document_digest = hashlib.sha256()
        source = iter(self.factory())
        try:
            for _ in range(count):
                self._record(next(source))
        except StopIteration as exc:
            raise ValueError('source ended during cursor reconstruction') from exc
        if self.state() != state:
            raise ValueError('reconstructed paired stream does not match checkpoint')
        self.generator = OneAhead(source, self.limit - self.count) if self.prefetch and self.count < self.limit else source

    @property
    def last_wait_s(self):
        return self.generator.last_wait_s

    @property
    def last_build_s(self):
        return self.generator.last_build_s

    def close(self):
        if isinstance(self.generator, OneAhead):
            self.generator.close()
