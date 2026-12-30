#include "memory.h"
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>

namespace cpu
{
    std::byte* allocate(size_t nbytes)
    {
        if (nbytes == 0)
            return nullptr;

        void* ptr = std::malloc(nbytes);
        if (!ptr)
            throw std::bad_alloc();

        return static_cast<std::byte*>(ptr);
    }
    void zero(std::byte* ptr, size_t nbytes) 
    {
        if (ptr && nbytes > 0)
            std::memset(ptr, 0, nbytes);
    }
    
    void deallocate(std::byte* ptr)
    {
        if (ptr)
            std::free(ptr);
    }

    void copy(std::byte* dst, const std::byte* src, size_t nbytes)
    {
        if (nbytes > 0)
            std::memcpy(dst, src, nbytes);
    }
}

std::byte* Memory::allocate(size_t nbytes, Device device) 
{
    if (device.is_cpu())
        return cpu::allocate(nbytes);
    
#ifdef USE_CUDA
    return cuda::allocate(nbytes, device.index);
#else
    throw std::runtime_error("CUDA not enabled.");
#endif // USE_CUDA
}

void Memory::zero(std::byte* ptr, size_t nbytes, Device device)
{
    if (device.is_cpu())
    {
        cpu::zero(ptr, nbytes);
        return;
    }
#ifdef USE_CUDA
    return cuda::zero(ptr, nbytes, device.index);
#else
    throw std::runtime_error("CUDA not enabled.");
#endif // USE_CUDA
}

void Memory::deallocate(std::byte* ptr, Device device)
{
    if (device.is_cpu())
    {
        cpu::deallocate(ptr);
        return;
    }
#ifdef USE_CUDA
    return cuda::deallocate(ptr, device.index);
#else
    throw std::runtime_error("CUDA not enabled.");
#endif // USE_CUDA
}

void Memory::copy(std::byte* dst, Device dst_dev, const std::byte* src, Device src_dev, size_t nbytes)
{
    if (nbytes == 0)
        return;
    if (dst_dev.is_cpu() && src_dev.is_cpu())
    {
        cpu::copy(dst, src, nbytes);
        return;
    }

#ifdef USE_CUDA
    if (dst_dev.is_cuda() && src_dev.is_cpu())
        cuda::copy_h2d(dst, src, nbytes, dst_dev.index);
    else if (dst_dev.is_cpu() && src_dev.is_cuda())
        cuda::copy_d2h(dst, src, nbytes, src_dev.index);
    else
        cuda::copy_d2d(dst, dst_dev.index, src, nbytes, src_dev.index);
#else
    throw std::runtime_error("CUDA not enabled.");
#endif // USE_CUDA
}
