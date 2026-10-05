# Chakra protobuf schema snapshot

These protobuf sources and Python bindings come from
[`mlcommons/chakra`](https://github.com/mlcommons/chakra) commit
`9ff3e3e2f276b4c0554a83f8747bf00b2786fa85` (MIT license). The bindings were
generated with `protoc 36.2`; `et_def_pb2.py` uses a package-relative import for
`storage_pb2` so the upstream messages can be imported without changing
`sys.path`.

Regenerate the bindings from this directory with:

```sh
protoc --proto_path=. --python_out=. storage.proto et_def.proto
```

After regeneration, change the generated `import storage_pb2 as storage__pb2`
to `from . import storage_pb2 as storage__pb2` in `et_def_pb2.py`.
