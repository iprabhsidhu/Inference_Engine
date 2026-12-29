#include <tensor.h>
#include <cstring>
#include <dtype.h>

std::vector<size_t> Tensor::compute_strides(const std::vector<size_t> &shape)
{
    std::vector<size_t> strides(shape.size());
    size_t stride = 1;
    for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i )
    {
        strides[i] = stride;
        stride *= shape[i];
    }
    return strides;
}

bool Tensor::is_contiguous() const
{
    size_t expected_stride = 1;
    for (int i = static_cast<int>(shape_.size()) - 1; i >= 0; --i)
    {
        if(shape_[i] != 1 && strides_[i] != expected_stride) return false;

        expected_stride *= shape_[i];
    }
    return true;
}

Tensor Tensor::contiguous() const
{
    if(is_contiguous() && storage_offset_ == 0) return *this;

    Tensor out(shape_, dtype_);
    size_t total = out.numel();
    size_t ndim = shape_.size();
    std::vector<size_t> coords(ndim, 0);

    DISPATCH_DTYPE(dtype_, {
        const scalar_t* src = data_ptr<scalar_t>();
        scalar_t* dst = out.data_ptr<scalar_t>();
        for (size_t linear = 0; linear < total; ++linear)
        {
            size_t src_offset = 0;
            for (size_t d = 0; d < ndim; ++d)
            {
                src_offset += coords[d] * strides_[d];
            }
            dst[linear] = src[src_offset];

            for (int d = static_cast<int>(ndim) - 1; d >= 0; --d)
            {
                if(++coords[d] < shape_[d]) break;
                coords[d] = 0;
            }
        }
    });

    return out;
}

Tensor Tensor::slice(size_t dim, size_t start, size_t end)
{
    if (dim >= shape_.size() || start >= end || end > shape_[dim]) throw std::invalid_argument("Invalid slice range");

    auto new_shape = shape_;
    new_shape[dim] = end - start;
    size_t new_offset = storage_offset_ + start * strides_[dim];

    // Returns the same storage pointer with new starting offset
    return Tensor(storage_, new_shape, strides_, dtype_, new_offset);
}

std::vector<size_t> Tensor::broadcast_shapes(const std::vector<size_t> &a, const std::vector<size_t> &b)
{
    size_t ndim = std::max(a.size(), b.size());
    std::vector<size_t> out(ndim);
    for (size_t i=0; i < ndim; ++i)
    {
        size_t dim_a = (i < ndim - a.size()) ? 1 : a[i - (ndim - a.size())];
        size_t dim_b = (i < ndim - b.size()) ? 1 : b[i - (ndim - b.size())];
        
        if (dim_a != dim_b && dim_a != 1 && dim_b != 1) throw std::invalid_argument("Incompatible shapes for broadcasting");

        out[i] = std::max(dim_a, dim_b);
    }
    return out;
}

Tensor Tensor::broadcast_to(const std::vector<size_t> &target_shape) const
{ 
    if(target_shape.size() < shape_.size()) throw std::invalid_argument("Cannot broadcast to fewer dimensions.");

    size_t pad = target_shape.size() - shape_.size();
    std::vector<size_t> new_strides(target_shape.size(), 0);

    for(size_t i=0; i < shape_.size(); ++i)
    {
        if (shape_[i] == target_shape[pad + i]) 
            new_strides[pad + i] = strides_[i];
        else if (shape_[i] == 1) 
            new_strides[pad + i] = 0;
        else 
            throw std::invalid_argument("Incompatible broadcast dimensions");
    }

    return Tensor(storage_, target_shape, new_strides, dtype_, storage_offset_);
}

Tensor Tensor::to(DType target_dtype)
{
    if (dtype_ == target_dtype) return *this;

    // Ensures flat linear layout
    Tensor src = contiguous();
    Tensor out(shape_, target_dtype);
    size_t total = numel();

    DISPATCH_DTYPE(src.dtype_, {
        using src_t = scalar_t;
        const src_t* src_ptr = src.data_ptr<src_t>();
        
        DISPATCH_DTYPE(target_dtype, {
            using dst_t = scalar_t;
            dst_t* dst_ptr = out.data_ptr<dst_t>();
            for(size_t i = 0; i < total; ++i)
            {
                dst_ptr[i] = static_cast<dst_t>(src_ptr[i]);
            }
        });
    });

    return out;
}

Tensor Tensor::transpose(size_t dim0, size_t dim1) const
{
    auto new_shape = shape_;
    auto new_strides = strides_;
    std::swap(new_shape[dim0], new_shape[dim1]);
    std::swap(new_strides[dim0], new_strides[dim1]);

    return Tensor(storage_, new_shape, new_strides, dtype_, storage_offset_);
}

Tensor Tensor::t() const
{
    if (shape_.size() < 2) throw std::invalid_argument("t() requires a tenosr with atleast 2 dimensions");

    return transpose(shape_.size() - 2, shape_.size() -1);
}

Tensor Tensor::permute(const std::vector<size_t> &dims) const
{
    if(dims.size() != shape_.size()) throw std::invalid_argument("permute dimenions must match tensor rank");

    std::vector<size_t> new_shape(dims.size());
    std::vector<size_t> new_strides(dims.size());
    std::vector<bool> seen(dims.size(), false);

    for(size_t i = 0; i < dims.size(); ++i)
    {
        if(dims[i] >= shape_.size() || seen[dims[i]]) throw std::invalid_argument("Invalid or duplicate axis in permute");

        seen[dims[i]] = true;
        new_shape[i] = shape_[dims[i]];
        new_strides[i] = strides_[dims[i]];
    }

    return Tensor(storage_, new_shape, new_strides, dtype_, storage_offset_);
}

Tensor Tensor::matmul(const Tensor &a, const Tensor &b)
{
    if (a.shape_.size() < 2 || b.shape_.size() < 2) throw std::invalid_argument("matmul requires tensor of at least 2D");

    if (a.dtype_ != b.dtype_) throw std::invalid_argument("matmul requires same dtypes");

    size_t ndim_a = a.shape_.size();
    size_t ndim_b = b.shape_.size();

    size_t M = a.shape_[ndim_a - 2];
    size_t K = a.shape_[ndim_a - 1];
    size_t K_b = b.shape_[ndim_b - 2];
    size_t N = b.shape_[ndim_b - 1];

    if ( K != K_b) throw std::invalid_argument("Inner dimensions must match for matrix multiplication");

    // Broadcast batch dimensions (all axes before the last two)
    std::vector<size_t> batch_a(a.shape_.begin(), a.shape_.end() - 2);
    std::vector<size_t> batch_b(b.shape_.begin(), b.shape_.end() - 2);
    std::vector<size_t> batch_out = broadcast_shapes(batch_a, batch_b);

    auto shape_a_bdcast = batch_out; shape_a_bdcast.insert(shape_a_bdcast.end(), {M, K});
    auto shape_b_bdcast = batch_out; shape_b_bdcast.insert(shape_b_bdcast.end(), {K, N});
    auto out_shape = batch_out; out_shape.insert(out_shape.end(), {M, N});

    Tensor a_view = a.broadcast_to(shape_a_bdcast);
    Tensor b_view = b.broadcast_to(shape_b_bdcast);
    Tensor out(out_shape, a.dtype_); ///< Zero-initialized by std::vector<std::byte>

    size_t batch_count = 1;
    for (size_t d: batch_out) batch_count *= d;
    
    size_t a_stride_m = a_view.strides_[out_shape.size() - 2];
    size_t a_stride_k = a_view.strides_[out_shape.size() - 1];
    size_t b_stride_k = b_view.strides_[out_shape.size() - 2];
    size_t b_stride_n = b_view.strides_[out_shape.size() - 1];

    DISPATCH_DTYPE(a.dtype_, {
        const scalar_t* a_ptr = a_view.data_ptr<scalar_t>();
        const scalar_t* b_ptr = b_view.data_ptr<scalar_t>();
        scalar_t* out_ptr = out.data_ptr<scalar_t>();

        std::vector<size_t> b_coords(batch_b.size(), 0);
        for (size_t batch = 0; batch < batch_count; ++batch)
        {
            size_t a_batch_off = 0, b_batch_off = 0;
            for (size_t d = 0; d < batch_out.size(); ++d)
            {
                a_batch_off += b_coords[d] * a_view.strides_[d];
                b_batch_off += b_coords[d] * b_view.strides_[d];
            }
            size_t out_batch_off = batch * M * N;

            for(size_t i=0; i < M; ++i)
            {
                for(size_t k = 0; k < K; ++k)
                {
                    scalar_t a_ik = a_ptr[a_batch_off + i * a_stride_m + k * a_stride_k];
                    for(size_t j = 0; j < N; ++j)
                    {
                        out_ptr[out_batch_off + i * N + j] += a_ik * b_ptr[b_batch_off + k * b_stride_k + j * b_stride_n];
                    }
                }
            }
            
            for (int d = static_cast<int>(batch_out.size()) - 1; d >= 0; --d)
            {
                if(++b_coords[d] < batch_out[d]) break;
                b_coords[d] = 0;
            }

        }
    });

    return out;
    
}

Tensor Tensor::sum(size_t dim, bool keepdim) const
{
    if (dim >= shape_.size()) throw std::invalid_argument("Reduction out of bounds");

    auto out_shape = shape_;
    out_shape[dim] = 1;
    Tensor out(out_shape, dtype_);

    size_t outer_elements = out.numel();
    size_t reduce_len = shape_[dim];
    size_t reduce_stride = strides_[dim];
    std::vector<size_t> coords(shape_.size(), 0);

    DISPATCH_DTYPE(dtype_, {
        const scalar_t* src = data_ptr<scalar_t>();
        scalar_t* dst = out.data_ptr<scalar_t>();

        for (size_t linear = 0; linear < outer_elements; ++linear)
        {
            size_t base_offset = 0;
            for (size_t d = 0; d < shape_.size(); ++d)
            {
                base_offset += coords[d] * strides_[d];
            }

            scalar_t acc = 0;
            for(size_t r = 0; r < reduce_len; ++r)
            {
                acc += src[base_offset + r * reduce_stride];
            }
            dst[linear] = acc;

            for (int d = static_cast<int>(shape_.size()) - 1; d >= 0; --d)
            {
                if(++coords[d] < out_shape[d]) break;
                coords[d] = 0;
            }
        }
    });

    if (!keepdim)
    {
        out.shape_.erase(out.shape_.begin() + dim);
        out.strides_.erase(out.strides_.begin() + dim);
    }

    return out;
}
