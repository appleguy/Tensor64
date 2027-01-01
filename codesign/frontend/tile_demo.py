"""Tile-and-fuse with the MLIR Transform dialect: do our row tiles, and our dequantize-per-tile, fall out?"""
from iree.compiler import ir
from iree.compiler.dialects import transform
from iree.compiler.dialects.transform import interpreter

PAYLOAD = """
func.func @f(%w: tensor<384x512xi8>, %x: tensor<512x1xf32>, %s: tensor<384xf32>, %e: tensor<384x512xf32>, %o: tensor<384x1xf32>) -> tensor<384x1xf32> {
  // dequantize (elementwise, one scale a row), then the matrix product
  %d = linalg.generic {indexing_maps = [affine_map<(i,j) -> (i,j)>, affine_map<(i,j) -> (i)>, affine_map<(i,j) -> (i,j)>], iterator_types = ["parallel","parallel"]}
      ins(%w, %s : tensor<384x512xi8>, tensor<384xf32>) outs(%e : tensor<384x512xf32>) {
    ^bb0(%a: i8, %b: f32, %c: f32): %0 = arith.sitofp %a : i8 to f32  %1 = arith.mulf %0, %b : f32  linalg.yield %1 : f32 } -> tensor<384x512xf32>
  %y = linalg.matmul ins(%d, %x : tensor<384x512xf32>, tensor<512x1xf32>) outs(%o : tensor<384x1xf32>) -> tensor<384x1xf32>
  return %y : tensor<384x1xf32>
}
"""
SCRIPT = """
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %m = transform.structured.match ops{["linalg.matmul"]} in %root : (!transform.any_op) -> !transform.any_op
    %t, %loop = transform.structured.tile_using_for %m tile_sizes [64] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    %d = transform.structured.match ops{["linalg.generic"]} in %root : (!transform.any_op) -> !transform.any_op
    %f, %l2 = transform.structured.fuse_into_containing_op %d into %loop : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
    transform.yield
  }
}
"""
with ir.Context():
    payload, script = ir.Module.parse(PAYLOAD), ir.Module.parse(SCRIPT)
    interpreter.apply_named_sequence(payload.operation, script.body.operations[0], script, interpreter.TransformOptions())
    payload.operation.verify()
    text = str(payload)
    for line in text.splitlines():
        if any(k in line for k in ("scf.for", "tensor.extract_slice", "linalg.matmul", "linalg.generic", "tensor.insert_slice")):
            print(line.strip()[:170])
    print("matrix bytes per tile at 8 bits: 64 x 512 =", 64 * 512, "; tiles:", 384 // 64)
