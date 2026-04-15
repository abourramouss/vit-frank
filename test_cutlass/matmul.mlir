// Simple f32 GEMM: C = A @ B, all 512x512
func.func @matmul(%a: tensor<512x512xf32>, %b: tensor<512x512xf32>) -> tensor<512x512xf32> {
  %cst = arith.constant 0.0 : f32
  %init = tensor.empty() : tensor<512x512xf32>
  %zero = linalg.fill ins(%cst : f32) outs(%init : tensor<512x512xf32>) -> tensor<512x512xf32>
  %c = linalg.matmul
        ins(%a, %b : tensor<512x512xf32>, tensor<512x512xf32>)
        outs(%zero : tensor<512x512xf32>) -> tensor<512x512xf32>
  return %c : tensor<512x512xf32>
}
