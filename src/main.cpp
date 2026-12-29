#include <cassert>
#include <cmath>
#include <iostream>
#include <tensor.h>

bool approx_eq(float a, float b, float eps = 1e-4f) {
    return std::fabs(a - b) < eps;
}

int main() {
    // ---------------------------------------------------------
    // Case 1: Linear Layer Forward Pass (x @ W.t() + bias)
    // ---------------------------------------------------------
    Tensor x = Tensor::from_vector<float>({2, 3}, {
        1.0f, 2.0f, 3.0f,
        4.0f, 5.0f, 6.0f
    });
    // Weight matrix stored as {out_features=2, in_features=3}
    Tensor W = Tensor::from_vector<float>({2, 3}, {
        0.5f, 1.0f, -0.5f,
        1.0f, 0.0f,  2.0f
    });
    Tensor bias = Tensor::from_vector<float>({2}, {10.0f, -1.0f});

    // W.transpose(0, 1) is non-contiguous {3, 2}; bias {2} broadcasts to {2, 2}
    Tensor linear_out = Tensor::matmul(x, W.transpose(0, 1)) + bias;
    assert(approx_eq(linear_out.at<float>({0, 0}), 11.0f)); // (0.5 + 2 - 1.5) + 10
    assert(approx_eq(linear_out.at<float>({1, 1}), 15.0f)); // (4 + 0 + 12) - 1
    std::cout << "[PASS] Case 1: Linear Layer (Matmul + Transpose + Broadcast)\n";

    // ---------------------------------------------------------
    // Case 2: Quantized Int8 Weights -> Float32 Dequantization
    // ---------------------------------------------------------
    Tensor q_weights = Tensor::from_vector<int8_t>({2, 2}, {10, -20, 30, 40});
    Tensor scale     = Tensor::from_vector<float>({1}, {0.1f});

    Tensor fp_weights = q_weights.to(DType::Float32) * scale;
    assert(fp_weights.dtype() == DType::Float32);
    assert(approx_eq(fp_weights.at<float>({0, 1}), -2.0f));
    assert(approx_eq(fp_weights.at<float>({1, 1}),  4.0f));
    std::cout << "[PASS] Case 2: Int8 -> Float32 Dequantization\n";

    // ---------------------------------------------------------
    // Case 3: Chained Slice + Transpose + Lifetime Safety
    // ---------------------------------------------------------
    Tensor dangling_check({1}, DType::Float32);
    {
        Tensor big = Tensor::from_vector<float>({3, 3}, {
            1, 2, 3,
            4, 5, 6,
            7, 8, 9
        });
        // Slice rows 1..3 -> {{4,5,6}, {7,8,9}}, then transpose -> {{4,7}, {5,8}, {6,9}}
        dangling_check = big.slice(0, 1, 3).transpose(0, 1);
    } // `big` goes out of scope here, but `Storage` stays alive via shared_ptr!

    assert(dangling_check.shape() == (std::vector<size_t>{3, 2}));
    assert(approx_eq(dangling_check.at<float>({0, 1}), 7.0f));
    assert(approx_eq(dangling_check.at<float>({2, 0}), 6.0f));
    std::cout << "[PASS] Case 3: Chained Slice + Transpose + Shared Storage Lifetime\n";

    // ---------------------------------------------------------
    // Case 4: Row Normalization via sum(dim=1, keepdim=true)
    // ---------------------------------------------------------
    Tensor probs = Tensor::from_vector<float>({2, 3}, {
        2.0f, 2.0f, 4.0f,  // row sum = 8
        1.0f, 3.0f, 6.0f   // row sum = 10
    });
    Tensor norm = probs / probs.sum(1, /*keepdim=*/true);
    assert(approx_eq(norm.at<float>({0, 2}), 0.5f)); // 4 / 8
    assert(approx_eq(norm.at<float>({1, 1}), 0.3f)); // 3 / 10
    std::cout << "[PASS] Case 4: Axis Reduction + Keepdim Broadcasting\n";

    // ---------------------------------------------------------
    // Case 5: Batched 3D Matmul (Multi-Head Attention Pattern)
    // ---------------------------------------------------------
    Tensor Q = Tensor::full<float>({2, 3, 4}, 1.0f); // 2 heads, seq=3, head_dim=4
    Tensor K = Tensor::full<float>({2, 3, 4}, 2.0f);
    // {2, 3, 4} @ {2, 4, 3} -> {2, 3, 3}
    Tensor scores = Tensor::matmul(Q, K.transpose(1, 2));
    assert(scores.shape() == (std::vector<size_t>{2, 3, 3}));
    assert(approx_eq(scores.at<float>({1, 2, 2}), 8.0f)); // dot product of 4 ones and 4 twos
    std::cout << "[PASS] Case 5: Batched 3D Matmul\n";

    return 0;
}
