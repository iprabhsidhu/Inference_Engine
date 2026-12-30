#include <cstddef>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include "memory.h"

#define CUDA_CHECK(call) \
	do \
	{ \
		cudaError_t err = call;	\
		if (err != cudaSuccess) \
		{	\
			throw std::runtime_error(std::string("CUDA Error: ") + cudaGetErrorString(err)); \
		}	\
	} while (0); 

struct CudaDeviceGuard
{
	int prev = 0;
	bool switched = false;

	explicit CudaDeviceGuard(int target)
	{
		CUDA_CHECK(cudaGetDevice(&prev));
		if (prev != target)
		{
			CUDA_CHECK(cudaSetDevice(target));
			switched = true;
		}
	}

	~CudaDeviceGuard()
	{
		if(switched) cudaSetDevice(prev);
	}
};

namespace cuda
{
	std::byte* allocate(size_t nbytes, int device_index)
	{
		if (nbytes == 0) return nullptr;
		CudaDeviceGuard guard(device_index);
		void* ptr = nullptr;
		CUDA_CHECK(cudaMalloc(&ptr, nbytes));
		return static_cast<std::byte*>(ptr);
	}

	void zero(std::byte* ptr, size_t nbytes, int device_index)
	{
		if (!ptr || nbytes == 0) return;
		CudaDeviceGuard guard(device_index);
		CUDA_CHECK(cudaMemset(ptr, 0, nbytes));
	}

	void deallocate(std::byte* ptr, int device_index)
	{
		if (!ptr) return;
		CudaDeviceGuard guard(device_index);
		cudaFree(ptr);
	}

	void copy_h2d(std::byte* dst_gpu, const std::byte* src_cpu, size_t nbytes, int dst_index)
	{
		CudaDeviceGuard guard(dst_index);
		CUDA_CHECK(cudaMemcpy(dst_gpu, src_cpu, nbytes, cudaMemcpyHostToDevice));
	}

	void copy_d2h(std::byte* dst_cpu, const std::byte* src_gpu, size_t nbytes, int src_index)
	{
		CudaDeviceGuard guard(src_index);
		CUDA_CHECK(cudaMemcpy(dst_cpu, src_gpu, nbytes, cudaMemcpyDeviceToHost));
	}

	void copy_d2d(std::byte* dst_gpu, int dst_index, const std::byte* src_gpu, size_t nbytes, int src_index)
	{
		if (dst_index == src_index)
		{
			CudaDeviceGuard guard(dst_index);
			CUDA_CHECK(cudaMemcpy(dst_gpu, src_gpu, nbytes, cudaMemcpyDeviceToDevice));
		}
		else
		{
			CUDA_CHECK(cudaMemcpyPeer(dst_gpu, dst_index, src_gpu, src_index, nbytes));
		}
	}
}