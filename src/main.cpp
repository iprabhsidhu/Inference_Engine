#include <iostream>
#include "tensor.h"

int main()
{
    auto a = Tensor::from_vector<float>({ 2, 3 }, { 1, 2, 3, 4, 5, 6 });
    auto b = Tensor::from_vector<float>({ 3, 2 }, { 1, 0, 0, 1, 1, 1 });

#ifdef USE_CUDA
    std::cout << "Running on CUDA:0\n";
    Tensor out = Tensor::matmul(a.cuda(), b.cuda()).sum(1).cpu();
#else
    std::cout << "Running on CPU\n";
    Tensor out = Tensor::matmul(a, b).sum(1);
#endif

    out.print();
    return 0;
}
