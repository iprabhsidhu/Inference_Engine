#include "kernels.h"
#include "tensor.h"
#include <stdexcept>
#include <vector>

namespace cpu
{
    template <typename Op>
    static void binary_impl(const Tensor& a_view, const Tensor& b_view, Tensor& out, Op op)
    {
        size_t total = out.numel();
        size_t ndim = out.shape().size();
        std::vector<size_t> coords(ndim, 0);

        DISPATCH_DTYPE(out.dtype(), {
            const scalar_t* a_ptr = a_view.data_ptr<scalar_t>();
            const scalar_t* b_ptr = b_view.data_ptr<scalar_t>();
            scalar_t* out_ptr = out.data_ptr<scalar_t>();

            for (size_t linear = 0; linear < total; ++linear)
            {
                size_t a_off = 0, b_off = 0;
                for (size_t d = 0; d < ndim; ++d)
                {
                    a_off += coords[d] * a_view.strides()[d];
                    b_off += coords[d] * b_view.strides()[d];
                }
                out_ptr[linear] = op(a_ptr[a_off], b_ptr[b_off]);

                for (int d = static_cast<int>(ndim) - 1; d >= 0; --d)
                {
                    if (++coords[d] < out.shape()[d])
                        break;
                    coords[d] = 0;
                }
            }
        });
    }
    void add(const Tensor& a, const Tensor& b, Tensor& out)
    {
        binary_impl(a, b, out, [](auto x, auto y) { return x + y; });
    }
    void sub(const Tensor& a, const Tensor& b, Tensor& out)
    {
        binary_impl(a, b, out, [](auto x, auto y) { return x - y; });
    }
    void mul(const Tensor& a, const Tensor& b, Tensor& out)
    {
        binary_impl(a, b, out, [](auto x, auto y) { return x * y; });
    }
    void div(const Tensor& a, const Tensor& b, Tensor& out)
    {
        binary_impl(a, b, out, [](auto x, auto y)
        {
            if (y == 0)
                throw std::runtime_error("Division by zero");
            return x / y;
        });
    }
    
    void contiguous(const Tensor& src, Tensor& dst)
    {
        size_t total = dst.numel();
        size_t ndim = src.shape().size();
        std::vector<size_t> coords(ndim, 0);

        DISPATCH_DTYPE(src.dtype(), {
            const scalar_t* s_ptr = src.data_ptr<scalar_t>();
            scalar_t* d_ptr = dst.data_ptr<scalar_t>();

            for (size_t linear = 0; linear < total; ++linear)
            {
                size_t src_off = 0;
                for (size_t d = 0; d < ndim; ++d)
                {
                    src_off += coords[d] * src.strides()[d];
                }
                d_ptr[linear] = s_ptr[src_off];
                
                for (int d = static_cast<int>(ndim) - 1; d >= 0; --d)
                {
                    if (++coords[d] < src.shape()[d]) break;
                    coords[d] = 0; 
                }
            }
        });
    }


    void matmul(const Tensor& a_view, const Tensor& b_view, Tensor& out, size_t batch_count, size_t M, size_t K, size_t N)
    {
        const auto& out_shape = out.shape();
        std::vector<size_t> batch_out(out_shape.begin(), out_shape.end() - 2);

        size_t a_sm = a_view.strides()[out_shape.size() - 2];
        size_t a_sk = a_view.strides()[out_shape.size() - 1];
        size_t b_sk = b_view.strides()[out_shape.size() - 2];
        size_t b_sn = b_view.strides()[out_shape.size() - 1];

        DISPATCH_DTYPE(out.dtype(), {
            const scalar_t* a_ptr = a_view.data_ptr<scalar_t>();
            const scalar_t* b_ptr = b_view.data_ptr<scalar_t>();
            scalar_t* out_ptr     = out.data_ptr<scalar_t>();

            std::vector<size_t> b_coords(batch_out.size(), 0);
            for (size_t batch = 0; batch < batch_count; ++batch) 
            {
                size_t a_boff = 0, b_boff = 0;
                for (size_t d = 0; d < batch_out.size(); ++d) 
                {
                    a_boff += b_coords[d] * a_view.strides()[d];
                    b_boff += b_coords[d] * b_view.strides()[d];
                }
                size_t out_boff = batch * M * N;

                for (size_t i = 0; i < M; ++i) 
                {
                    for (size_t k = 0; k < K; ++k) {
                        scalar_t a_ik = a_ptr[a_boff + i * a_sm + k * a_sk];
                        for (size_t j = 0; j < N; ++j) {
                            out_ptr[out_boff + i * N + j] +=
                                a_ik * b_ptr[b_boff + k * b_sk + j * b_sn];
                        }
                    }
                }
                for (int d = static_cast<int>(batch_out.size()) - 1; d >= 0; --d) 
                {
                    if (++b_coords[d] < batch_out[d]) break;
                    b_coords[d] = 0;
                }
            }
        });
    }

    void sum(const Tensor& src, Tensor& out, size_t reduce_dim)
    {
        size_t outer_elements = out.numel();
        size_t reduce_len = src.shape()[reduce_dim];
        size_t reduce_stride = src.strides()[reduce_dim];
        std::vector<size_t> coords(src.shape().size(), 0);

        DISPATCH_DTYPE(src.dtype(), {
            const scalar_t* s_ptr = src.data_ptr<scalar_t>();
            scalar_t* d_ptr       = out.data_ptr<scalar_t>();

            for (size_t linear = 0; linear < outer_elements; ++linear) {
                size_t base_off = 0;
                for (size_t d = 0; d < src.shape().size(); ++d) base_off += coords[d] * src.strides()[d];
                scalar_t acc = 0;
                for (size_t r = 0; r < reduce_len; ++r) acc += s_ptr[base_off + r * reduce_stride];
                d_ptr[linear] = acc;

                for (int d = static_cast<int>(src.shape().size()) - 1; d >= 0; --d) {
                    if (++coords[d] < out.shape()[d]) break;
                    coords[d] = 0;
                }
            }
        });
    }

    void cast(const Tensor& src, Tensor& dst)
    {
        size_t total = dst.numel();
        DISPATCH_DTYPE(src.dtype(), {
            using src_t = scalar_t;
            const src_t* s_ptr = src.data_ptr<src_t>();
            DISPATCH_DTYPE(dst.dtype(), {
                using dst_t = scalar_t;
                dst_t* d_ptr = dst.data_ptr<dst_t>();
                for (size_t i = 0; i < total; ++i) {
                    d_ptr[i] = static_cast<dst_t>(s_ptr[i]);
                }
            });
        });
    }
}