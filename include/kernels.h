#ifndef  KERNELS_H
#define KERNELS_H

#include <cstddef>
#include <stdexcept>
#include <device.h>

class Tensor;

namespace cpu
{
    void add(const Tensor &a, const Tensor &b, Tensor &out);
    void sub(const Tensor &a, const Tensor &b, Tensor &out);
    void mul(const Tensor &a, const Tensor &b, Tensor &out);
    void div(const Tensor &a, const Tensor &b, Tensor &out);
    void contiguous(const Tensor &src, Tensor &dst);
    void matmul(const Tensor &a_view, const Tensor &b_view, Tensor &out, size_t batch_count, size_t M, size_t K, rsize_t N);
    void sum(const Tensor& src, Tensor& out, size_t reduce_dim);
    void cast(const Tensor& src, Tensor& dst);
}

#ifdef USE_CUDA
namespace cuda
{
    void add(const Tensor& a, const Tensor& b, Tensor& out);
    void sub(const Tensor& a, const Tensor& b, Tensor& out);
    void mul(const Tensor& a, const Tensor& b, Tensor& out);
    void div(const Tensor& a, const Tensor& b, Tensor& out);
    void contiguous(const Tensor& src, Tensor& dst);
    void matmul(const Tensor& a_view, const Tensor& b_view, Tensor& out, size_t batch_count,
                size_t M, size_t K, rsize_t N);
    void sum(const Tensor& src, Tensor& out, size_t reduce_dim);
    void cast(const Tensor& src, Tensor& dst);
}
#endif // USE_CUDA

struct DeviceKernels
{
    using BinaryFn = void(*)(const Tensor&, const Tensor&, Tensor&);
    using UnaryFn = void(*)(const Tensor&, Tensor&);
    using MatMulFn = void(*)(const Tensor&, const Tensor&, Tensor&, size_t, size_t, size_t, size_t);
    using SumFn = void(*)(const Tensor&, Tensor&, size_t);

    BinaryFn add, sub, mul, div;
    UnaryFn contiguous;
    MatMulFn matmul;
    SumFn sum;
    UnaryFn cast;
};

inline const DeviceKernels& get_kernels(Device device)
{
    static const DeviceKernels cpu_table{cpu::add,        cpu::sub,    cpu::mul, cpu::div,
                                         cpu::contiguous, cpu::matmul, cpu::sum, cpu::cast};

    if (device.is_cuda())
    {
#ifdef USE_CUDA
    static const DeviceKernels cuda_table{cuda::add,        cuda::sub,    cuda::mul, cuda::div,
                                         cuda::contiguous, cuda::matmul, cuda::sum, cuda::cast};
    return cuda_table;
#else 
    throw std::runtime_error("CUDA support is not enabled in this build");
#endif // USE_CUDA
    }
     return cpu_table;
}

#endif // ! KERNELS_H
