# G3 allocation-event validation

This package validates successful `T64ALLOC` placement and free events against
the 8 MiB physical RDRAM address space and caller-supplied linked static
extents. It keeps repeated allocation instances distinct, including reuse of an
ID or address after free. The caller must supply actual ELF sections once;
symbols inside a section, including static KV inside `state`, are not extra
allocations. A `live=1` event must only be emitted after allocation succeeds.

An event reports requested bytes, not allocator reservation, alignment padding,
stack, gaps, or named execution phases. An event still live at the end of a
capture has unknown end of life. This package neither infers those facts nor
emits a deployment layout. Integration into a source-bound v2 emitter remains
unfinished; an empty event list does not prove that no allocations occurred.

From the repository root: `GO111MODULE=off go test ./scripts/g3layout_events`.
