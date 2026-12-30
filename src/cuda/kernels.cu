#include "kernels.h"
#include "tensor.h"
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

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
		if (prev != target) { CUDA_CHECK(cudaSetDevice(target)); switched = true; }
	}
	~CudaDeviceGuard() { if (switched) cudaSetDevice(prev); }
};

constexpr size_t MAX_DIMS = 8;

struct StrideMeta
{
	size_t shape[MAX_DIMS];
	size_t strides[MAX_DIMS];
	size_t ndim;
};

static StrideMeta make_meta(const std::vector<size_t>& shape, const std::vector<size_t>& strides)
{
	if(shape.size() > MAX_DIMS) throw std::runtime_error("Tensor rank exceeds MAX_DIMS (8)");
	
	StrideMeta m{};

	m.ndim = shape.size();
	for (size_t i = 0; i < m.ndim; ++i)
	{
		m.shape[i] = shape[i];
		m.strides[i] = strides[i];
	}
	return m;
}

namespace cuda
{
	struct AddOp
	{
		template <typename T> __device__ T operator()(T a, T b) const { return  a + b; }
	};
	struct SubOp
	{
		template <typename T> __device__ T operator()(T a, T b) const { return  a - b; }
	};
	struct MulOp
	{
		template <typename T> __device__ T operator()(T a, T b) const { return  a * b; }
	};
	struct DivOp
	{
		template <typename T> __device__ T operator()(T a, T b) const { return  a / b; }
	};

	template <typename scalar_t, typename Op>
	__global__ void binary_kernel(const scalar_t* __restrict__ a, const scalar_t* __restrict__ b, scalar_t* __restrict__ out, StrideMeta a_meta, StrideMeta b_meta, size_t total, Op op)
	{
		size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
		if (idx >= total) return;

		size_t rem = idx;
		size_t a_off = 0, b_off = 0;
		for (int d = static_cast<int>(a_meta.ndim) - 1; d >= 0; --d)
		{
			size_t coords = rem % a_meta.shape[d];
			rem /= a_meta.shape[d];
			a_off += coords * a_meta.strides[d];
			b_off += coords * b_meta.strides[d];
		}
		out[idx] = op(a[a_off], b[b_off]);
	}

	template <typename Op>
	static void launch_binary(const Tensor& a_view, const Tensor& b_view, Tensor& out, Op op)
	{
		size_t total = out.numel();
		if (total == 0) return;

		CudaDeviceGuard guard(out.device().index);

		StrideMeta a_meta = make_meta(a_view.shape(), a_view.strides());
		StrideMeta b_meta = make_meta(b_view.shape(), b_view.strides());

		int threads = 256;
		int blocks = static_cast<int>((total + threads - 1) / threads);

#ifdef __CUDACC__
		DISPATCH_DTYPE(out.dtype(), {
			binary_kernel<scalar_t, Op><<<blocks, threads>>>(a_view.data_ptr<scalar_t>(), b_view.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), a_meta, b_meta, total, op);
		});
#endif // __CUDACC__

		CUDA_CHECK(cudaGetLastError());
		CUDA_CHECK(cudaDeviceSynchronize());
	}

	void add(const Tensor& a, const Tensor& b, Tensor& out) { launch_binary(a, b, out, AddOp{}); }
	void sub(const Tensor& a, const Tensor& b, Tensor& out) { launch_binary(a, b, out, SubOp{}); }
	void mul(const Tensor& a, const Tensor& b, Tensor& out) { launch_binary(a, b, out, MulOp{}); }
	void div(const Tensor& a, const Tensor& b, Tensor& out) { launch_binary(a, b, out, DivOp{}); }

	template <typename scalar_t>
	__global__ void contiguous_kernel(const scalar_t* src, scalar_t* dst,
		StrideMeta meta, size_t total)
	{
		size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
		if (idx >= total) return;

		size_t rem = idx, off = 0;               
		for (int d = static_cast<int>(meta.ndim) - 1; d >= 0; --d)
		{
			off += (rem % meta.shape[d]) * meta.strides[d];
			rem /= meta.shape[d];
		}
		dst[idx] = src[off];
	}

	void contiguous(const Tensor& src, Tensor& dst) 
	{
		size_t total = dst.numel();
		if (total == 0) return;

		CudaDeviceGuard guard(src.device().index);
		StrideMeta meta = make_meta(src.shape(), src.strides());
		int threads = 256;
		int blocks = static_cast<int>((total + threads - 1) / threads);
#ifdef __CUDACC__
		DISPATCH_DTYPE(src.dtype(), {
			contiguous_kernel<scalar_t><<<blocks, threads>>>(src.data_ptr<scalar_t>(), dst.data_ptr<scalar_t>(), meta, total);
		});
#endif // __CUDACC__

		CUDA_CHECK(cudaGetLastError());
		CUDA_CHECK(cudaDeviceSynchronize());
	}

	template <typename scalar_t>
	__global__ void matmul_kernel(const scalar_t* __restrict__ a, const scalar_t* __restrict__ b, scalar_t* __restrict__ out, StrideMeta a_meta, StrideMeta b_meta, size_t batch_count, size_t M, size_t K, size_t N)
	{
		size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
		size_t total = batch_count * M * N;
		if (idx >= total) return;

		size_t j = idx % N;
		size_t i = (idx / N) % M;
		size_t batch = idx / (M * N);

		size_t rem = batch;
		size_t a_boff = 0, b_boff = 0;
		size_t batch_ndim = a_meta.ndim - 2;
		for (int d = static_cast<int>(batch_ndim) - 1; d >= 0; --d)
		{
			size_t coord = rem % a_meta.shape[d];
			rem /= a_meta.shape[d];
			a_boff += coord * a_meta.strides[d];
			b_boff += coord * b_meta.strides[d];
		}

		size_t a_sm = a_meta.strides[a_meta.ndim - 2];
		size_t a_sk = a_meta.strides[a_meta.ndim - 1];
		size_t b_sk = b_meta.strides[b_meta.ndim - 2];
		size_t b_sn = b_meta.strides[b_meta.ndim - 1];

		scalar_t acc = 0;
		for (size_t k = 0; k < K; ++k)
		{
			acc += a[a_boff + i * a_sm + k * a_sk] * b[b_boff + k * b_sk + j * b_sn];
		}
		out[idx] = acc;
	}

	void matmul(const Tensor& a_view, const Tensor& b_view, Tensor& out, size_t batch_count, size_t M, size_t K, size_t N)
	{
		size_t total = batch_count * M * N;
		if (total == 0) return;

		CudaDeviceGuard guard(out.device().index);
		StrideMeta a_meta = make_meta(a_view.shape(), a_view.strides());
		StrideMeta b_meta = make_meta(b_view.shape(), b_view.strides());
		int threads = 256;
		int blocks = static_cast<int>((total + threads - 1) / threads);

#ifdef __CUDACC__
		DISPATCH_DTYPE(out.dtype(), {
			matmul_kernel<scalar_t><<<blocks, threads>>>(a_view.data_ptr<scalar_t>(), b_view.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), a_meta, b_meta, batch_count, M, K, N);
		});
#endif // __CUDACC__

		CUDA_CHECK(cudaGetLastError());
		CUDA_CHECK(cudaDeviceSynchronize());
	}

	template <typename scalar_t>
	__global__ void sum_kernel(const scalar_t* __restrict__ src, scalar_t* __restrict__ dst, StrideMeta src_meta, StrideMeta out_meta, size_t reduce_dim, size_t outer_total)
	{
		size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
		if (idx >= outer_total) return;

		size_t rem = idx;
		size_t base_off = 0;
		for (int d = static_cast<int>(out_meta.ndim) - 1; d >= 0; --d)
		{
			size_t coord = rem % out_meta.shape[d];
			rem /= out_meta.shape[d];
			base_off += coord * src_meta.strides[d];
		}

		size_t reduce_len = src_meta.shape[reduce_dim];
		size_t reduce_stride = src_meta.strides[reduce_dim];

		scalar_t acc = 0;
		for (size_t r = 0; r < reduce_len; ++r)
		{
			acc += src[base_off + r * reduce_stride];
		}
		dst[idx] = acc;
	}

	void sum(const Tensor& src, Tensor& out, size_t reduce_dim)
	{
		size_t outer_total = out.numel();
		if (outer_total == 0) return;

		CudaDeviceGuard guard(src.device().index);
		StrideMeta src_meta = make_meta(src.shape(), src.strides());
		StrideMeta out_meta = make_meta(out.shape(), out.strides());
		int threads = 256;
		int blocks = static_cast<int>((outer_total + threads - 1) / threads);
		
#ifdef __CUDACC__
		DISPATCH_DTYPE(src.dtype(), {
			sum_kernel<scalar_t><<<blocks, threads>>>(src.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), src_meta, out_meta, reduce_dim, outer_total);
			});
#endif // __CUDACC__

		CUDA_CHECK(cudaGetLastError());
		CUDA_CHECK(cudaDeviceSynchronize());
	}

	template <typename src_t, typename dst_t>
	__global__ void cast_kernel(const src_t* __restrict__ src, dst_t* __restrict__ dst, size_t total)
	{
		size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
		if (idx < total) dst[idx] = static_cast<dst_t>(src[idx]);
	}

	void cast(const Tensor& src, Tensor& dst)
	{
		size_t total = dst.numel();
		if (total == 0) return;

		CudaDeviceGuard guard(src.device().index);
		int threads = 256;
		int blocks = static_cast<int>((total + threads - 1) / threads);

#ifdef __CUDACC__
		DISPATCH_DTYPE(src.dtype(), {
			using src_t = scalar_t;
			const src_t * s_ptr = src.data_ptr<src_t>();
			DISPATCH_DTYPE(dst.dtype(), {
				using dst_t = scalar_t;
				dst_t * d_ptr = dst.data_ptr<dst_t>();
				cast_kernel<src_t, dst_t><<<blocks, threads>>>(s_ptr, d_ptr, total);
			});
		});
#endif // __CUDACC__

		CUDA_CHECK(cudaGetLastError());
		CUDA_CHECK(cudaDeviceSynchronize());
	}
}