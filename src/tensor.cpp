#include <cstring>
#include <dtype.h>
#include <tensor.h>

std::vector<size_t> Tensor::compute_strides(const std::vector<size_t>& shape)
{
    std::vector<size_t> strides(shape.size());
    size_t stride = 1;
    for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i)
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
        if (shape_[i] != 1 && strides_[i] != expected_stride)
            return false;

        expected_stride *= shape_[i];
    }
    return true;
}

Tensor Tensor::contiguous() const
{
    if (is_contiguous() && storage_offset_ == 0)
        return *this;

    Tensor out(shape_, dtype_, device());

    get_kernels(device()).contiguous(*this, out);

    return out;
}

Tensor Tensor::slice(size_t dim, size_t start, size_t end) const
{
    if (dim >= shape_.size() || start >= end || end > shape_[dim])
        throw std::invalid_argument("Invalid slice range");

    auto new_shape = shape_;
    new_shape[dim] = end - start;
    size_t new_offset = storage_offset_ + start * strides_[dim];

    // Returns the same storage pointer with new starting offset
    return Tensor(storage_, new_shape, strides_, dtype_, new_offset);
}

std::vector<size_t> Tensor::broadcast_shapes(const std::vector<size_t>& a,
                                             const std::vector<size_t>& b)
{
    size_t ndim = std::max(a.size(), b.size());
    std::vector<size_t> out(ndim);
    for (size_t i = 0; i < ndim; ++i)
    {
        size_t dim_a = (i < ndim - a.size()) ? 1 : a[i - (ndim - a.size())];
        size_t dim_b = (i < ndim - b.size()) ? 1 : b[i - (ndim - b.size())];

        if (dim_a != dim_b && dim_a != 1 && dim_b != 1)
            throw std::invalid_argument("Incompatible shapes for broadcasting");

        out[i] = std::max(dim_a, dim_b);
    }
    return out;
}

Tensor Tensor::broadcast_to(const std::vector<size_t>& target_shape) const
{
    if (target_shape.size() < shape_.size())
        throw std::invalid_argument("Cannot broadcast to fewer dimensions.");

    size_t pad = target_shape.size() - shape_.size();
    std::vector<size_t> new_strides(target_shape.size(), 0);

    for (size_t i = 0; i < shape_.size(); ++i)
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

Tensor Tensor::to(Device target_device) const
{
    if (device() == target_device)
        return *this;

    if (!is_contiguous() || storage_offset_ != 0)
        return contiguous().to(target_device);

    Tensor out(shape_, dtype_, target_device);
    Memory::copy(out.storage_->data(), target_device, storage_->data(), device(), out.storage_->nbytes());

    return out;
}

Tensor Tensor::to(DType target_dtype) const
{
    if (dtype_ == target_dtype)
        return *this;

    Tensor src = contiguous();
    Tensor out(shape_, target_dtype, device());
    
    get_kernels(device()).cast(src, out);

    return out;
}

Tensor Tensor::transpose(size_t dim0, size_t dim1) const
{
    int rank = static_cast<int>(shape_.size());

    // Normalize negetive indices
    if (dim0 < 0) dim0 += rank;
    if (dim1 < 0) dim1 += rank;

    // Bound check
    if (dim0 < 0 || dim0 >= rank || dim1 < 0 || dim1 >= rank) 
        throw std::invalid_argument("Dimension out of range (expected to be in range of [" + std::to_string(-rank) + ", " + std::to_string(rank - 1) + "])");

    auto new_shape = shape_;
    auto new_strides = strides_;
    std::swap(new_shape[dim0], new_shape[dim1]);
    std::swap(new_strides[dim0], new_strides[dim1]);

    return Tensor(storage_, new_shape, new_strides, dtype_, storage_offset_);
}

Tensor Tensor::t() const
{
    if (shape_.size() < 2)
        throw std::invalid_argument("t() requires a tenosr with atleast 2 dimensions");

    return transpose(shape_.size() - 2, shape_.size() - 1);
}

Tensor Tensor::permute(const std::vector<size_t>& dims) const
{
    if (dims.size() != shape_.size())
        throw std::invalid_argument("permute dimenions must match tensor rank");

    std::vector<size_t> new_shape(dims.size());
    std::vector<size_t> new_strides(dims.size());
    std::vector<bool> seen(dims.size(), false);

    for (size_t i = 0; i < dims.size(); ++i)
    {
        if (dims[i] >= shape_.size() || seen[dims[i]])
            throw std::invalid_argument("Invalid or duplicate axis in permute");

        seen[dims[i]] = true;
        new_shape[i] = shape_[dims[i]];
        new_strides[i] = strides_[dims[i]];
    }

    return Tensor(storage_, new_shape, new_strides, dtype_, storage_offset_);
}

Tensor Tensor::matmul(const Tensor& a, const Tensor& b)
{
    if (a.shape_.size() < 2 || b.shape_.size() < 2)
        throw std::invalid_argument("matmul requires tensor of at least 2D");

    if (a.dtype_ != b.dtype_)
        throw std::invalid_argument("matmul requires same dtypes");

    if (a.device() != b.device())
        throw std::invalid_argument("matmul requires tensors on the same device");

    size_t ndim_a = a.shape_.size();
    size_t ndim_b = b.shape_.size();

    size_t M = a.shape_[ndim_a - 2];
    size_t K = a.shape_[ndim_a - 1];
    size_t K_b = b.shape_[ndim_b - 2];
    size_t N = b.shape_[ndim_b - 1];

    if (K != K_b)
        throw std::invalid_argument("Inner dimensions must match for matrix multiplication");

    // Broadcast batch dimensions (all axes before the last two)
    std::vector<size_t> batch_a(a.shape_.begin(), a.shape_.end() - 2);
    std::vector<size_t> batch_b(b.shape_.begin(), b.shape_.end() - 2);
    std::vector<size_t> batch_out = broadcast_shapes(batch_a, batch_b);

    auto shape_a_bdcast = batch_out;
    shape_a_bdcast.insert(shape_a_bdcast.end(), {M, K});
    auto shape_b_bdcast = batch_out;
    shape_b_bdcast.insert(shape_b_bdcast.end(), {K, N});
    auto out_shape = batch_out;
    out_shape.insert(out_shape.end(), {M, N});

    Tensor a_view = a.broadcast_to(shape_a_bdcast);
    Tensor b_view = b.broadcast_to(shape_b_bdcast);
    Tensor out(out_shape, a.dtype_, a.device()); ///< Zero-initialized by std::vector<std::byte>

    size_t batch_count = 1;
    for (size_t d : batch_out) 
    {
        batch_count *= d;
    }

    get_kernels(a.device()).matmul(a_view, b_view, out, batch_count, M, K, N);

    return out;
}

Tensor Tensor::sum(size_t dim, bool keepdim) const
{
    if (dim >= shape_.size())
        throw std::invalid_argument("Reduction out of bounds");

    auto out_shape = shape_;
    out_shape[dim] = 1;
    Tensor out(out_shape, dtype_, device());

    get_kernels(device()).sum(*this, out, dim);

    if (!keepdim)
    {
        out.shape_.erase(out.shape_.begin() + dim);
        out.strides_.erase(out.strides_.begin() + dim);
    }

    return out;
}

void Tensor::print(std::ostream& os)
{
    if (!device().is_cpu())
    {
        cpu().print(os);
        return;
    }
    DISPATCH_DTYPE(dtype_, {
            print_recursive<scalar_t>(os, 0, 0);
        });
    os << "\n";
}
