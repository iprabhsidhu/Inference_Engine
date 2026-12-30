#ifndef MEMORY_H
#define MEMORY_H

#include "device.h"
#include <cstddef>

namespace cpu
{
    std::byte* allocate(size_t nbytes);
    void zero(std::byte* ptr, size_t nbytes);
    void deallocate(std::byte* ptr);
    void copy(std::byte* dst, const std::byte* src, size_t nbytes);
}

#ifdef USE_CUDA
namespace cuda
{
    std::byte* allocate(size_t nbytes, int device_index);
    void zero(std::byte* ptr, size_t nbytes, int device_index);
    void deallocate(std::byte* ptr, int device_index);
    void copy_h2d(std::byte* dst_gpu, const std::byte* src_cpu, size_t nbytes, int dst_index);
    void copy_d2h(std::byte* dst_cpu, const std::byte* src_gpu, size_t nbytes, int src_index);
    void copy_d2d(std::byte* dst_gpu, int dst_index, const std::byte* src_gpu, size_t nbytes,
                  int src_index);
}
#endif // USE_CUDA

struct Memory
{
    static std::byte* allocate(size_t nbytes, Device device);
    static void zero(std::byte* ptr, size_t nbytes, Device device);
    static void deallocate(std::byte* ptr, Device device);
    static void copy(std::byte* dst, Device dst_dev, const std::byte* src, Device src_dev,
                     size_t nbytes);
};

#endif // !MEMORY_H