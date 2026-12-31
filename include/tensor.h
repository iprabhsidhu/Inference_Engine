/**
 * @file tensor.h
 * @brief Core N-dimensional tensor class and math utilities for tensor
 *
 * This class handles the metadata around Storage that stores raw data in linear flat format.
 * The shapes, strides and dtype metadata are stored and manipulated in this class and works as User
 * interface for the engine.
 *
 * @author Prabhdeep Singh
 */

#ifndef TENSOR_H
#define TENSOR_H

#include <cstring>
#include <memory>
#include <vector>
#include <optional>
#include <iostream>

#include <device.h>
#include <dtype.h>
#include <kernels.h>
#include <memory.h>
#include <storage.h>

/**
 * @class Tensor
 * @brief Non-templated N-dimensional array supporting zero-copy views.
 *
 * @note shapes and stries are stored in row-major order.
 * @warning Modifying a view mutates the underlaying shared storage.
 */
class Tensor
{
private:
    std::shared_ptr<Storage> storage_;
    std::vector<size_t> shape_;
    std::vector<size_t> strides_;
    DType dtype_;
    size_t storage_offset_ = 0;

    static std::vector<size_t> compute_strides(const std::vector<size_t>& shape);

    /**
     * @brief Recursively formats and prints tensor elements along nested dimensions.
     *
     * Traverses dimensions from @p dim to the innermost axis using @c strides_ and prints
     * elements enclosed in curly braces (e.g., `{{1, 2}, {3, 4}}`). Scalar (0-D) tensors
     * are printed directly without braces.
     *
     * @tparam T C++ element type used to dereference the underlying buffer.
     * @param[in,out] os Output stream to write formatted elements to.
     * @param[in] dim Current dimension index being traversed.
     * @param[in] offset Accumulated element offset from the start of the tensor view.
     * @note Uses unary `+` promotion (`+val`) so 8-bit integer types (such as `int8_t` or
     *       `uint8_t`) print as numeric values rather than ASCII characters.
     * @pre The tensor must reside on a CPU device before calling this helper.
     */
     template <typename T>
     void print_recursive(std::ostream& os, size_t dim, size_t offset)
     {
         if (shape_.empty())
         {
             os << +data_ptr<T>()[offset];
             return;
         }
         os << "{";
         for (size_t i = 0; i < shape_[dim]; ++i)
         {
            size_t next_offset = offset + i * strides_[dim];
            if (dim + 1 == shape_.size())
            {
                os << +data_ptr<T>()[next_offset];
            }
            else
            {
                print_recursive<T>(os, dim + 1, next_offset);
            }
            if (i + 1 < shape_[dim]) os << ", ";
         }
         os << "}";
     }

     template <typename T>
     void validate_data_ptr(std::optional<DeviceType> expected_device) const
     {
         if (!storage_)
            throw std::invalid_argument("Tensor has uninitialized storage buffer");

        if (expected_device.has_value() && storage_->device().type != *expected_device)
            throw std::runtime_error("Device mismatch, expected " + device_type_name(*expected_device) + " but tensor is on " + storage_->device().str());

        if constexpr(!std::is_same_v<T, void> && !std::is_same_v<T, std::byte>)
        {
            if (cpp_to_dtype<T>() != dtype_)
            {
                std::string("dtype mismatch, tensor has dtype " + std::string(dtype_name(dtype_)));
            }
        }
     }

     std::byte* offset_byte_ptr() {return storage_->data() + storage_offset_ * dtype_size(dtype_); }

     const std::byte* offset_byte_ptr() const { return storage_->data() + storage_offset_ * dtype_size(dtype_); }

public:
    /**
     * @brief Constructs a tensor with given shape and dtype.
     * @param[in] shape Dimension of the tensor.
     * @param[in] dtype Element data type (defaults to DType::Float32)
     * @param[in] device Target compute device. Defaults to CPU device 0.
     * @throws std::invalid_arguments If any dimension is zero
     */
    Tensor(std::vector<size_t> shape, DType dtype = DType::Float32, Device device = {DeviceType::CPU, 0}) : shape_(shape), dtype_(dtype)
    {
        strides_ = compute_strides(shape_);
        size_t total_elements = 1;
        for (size_t d : shape_)
            total_elements *= d;
        storage_ = std::make_shared<Storage>(total_elements * dtype_size(dtype_), device);
    }

    /**
    * @brief Constructs a tensor view sharing existing underlaying storage.
    * 
    * @param[in] storage Shared pointer to the underlaying byte storage.
    * @param[in] shape Dimensions of the tensor view.
    * @param[in] stride Element strides for each dimension.
    * @param[in] dtype Element data type.
    * @param[in] storage_offset Element offset from the start of storage. Defaults to 0.
    */
    Tensor(std::shared_ptr<Storage> storage, std::vector<size_t> shape, std::vector<size_t> stride,
           DType dtype, size_t storage_offset = 0)
        : storage_(storage), shape_(shape), strides_(stride), dtype_(dtype),
          storage_offset_(storage_offset)
    { 
        if(!storage_)
            throw std::invalid_argument("Tensor storage cannot be null");

        if (shape_.size() != strides_.size())
            throw std::invalid_argument("rank of shape and strides do not match. Expected rank " + std::to_string(shape_.size()) + ", got " + std::to_string(strides_.size()));

        bool is_empty = false;
        size_t max_offset = storage_offset_;
        for (size_t i = 0; i < shape_.size(); ++i)
        {
            if (shape_[i] == 0)
            {
                is_empty = true;
                break;
            }
            max_offset += (shape[i] - 1) * strides_[i];
        }

        size_t required_bytes = is_empty ? storage_offset_ * dtype_size(dtype_) : (max_offset + 1) * dtype_size(dtype_);
        if (required_bytes > storage_->nbytes())
        {
            throw std::out_of_range("Tensor view with required bytes" + std::to_string(required_bytes) + " exceeds underlaying storage, can only hold " + std::to_string(storage_->nbytes()) + ",");
        }
    }

    /**
     * @brief Factory Initializer from typed data: Tensor::from_vector<dtype>({shape},{data},
     * device)
     * @tparam T C++ data type of the elements (deduced from @p data ).
     * @param[in] shape Dimension of the resulting tensor.
     * @param[in] data Flat vector containing the value to copy the tensor.
     * @param[in] device Target device for the tensor. Defaults to CPU device 0.
     * @return A newly allocated Tensor populated with @p data .
     * @throws std::invalid_argument If @p data.size() does not match the total element count of @p shape
     */
    template <typename T>
    static Tensor from_vector(const std::vector<size_t> shape, const std::vector<T>& data, Device device = {DeviceType::CPU, 0})
    {
        DType dt = cpp_to_dtype<T>();
        Tensor t(shape, dt, device);

        if (data.size() != t.numel())
        {
            throw std::invalid_argument("Data length does not match tensor shape. Expected length " + std::to_string(t.numel()) + ", got " + std::to_string(data.size()));
        }

        if (!data.empty())
        {
            Memory::copy(t.storage_->data(), device,
                         reinterpret_cast<const std::byte*>(data.data()), {DeviceType::CPU, 0},
                         data.size() * sizeof(T));
        }

        return t;
    }

    /**
     * @brief Factory initializer that creates a tensor filled with a single scalar value.
     * 
     * @tparam T C++ data type of the fill value.
     * @param[in] shape Dimensions of the resulting tensor
     * @param[in] value Scalar value used to fill all elements.
     * @param[in] device Target device for the tensor. Defaults to CPU device 0.
     * @return returns a newly allocated tensor of shape @p shape filled with @p value
     */
    template <typename T>
    static Tensor full(std::vector<size_t> shape, T value, Device device = {DeviceType::CPU, 0})
    {
        Tensor t(shape, cpp_to_dtype<T>(), {DeviceType::CPU, 0});
        T* ptr = t.data_ptr<T>();
        for (size_t i = 0; i < t.numel(); ++i)
            ptr[i] = value;
        return device.is_cpu() ? t : t.to(device);
    }

    /**
     * @brief Checks whether tensor elements are laid out sequentially contiguously in row-major order.
     * @return True if the tensor is contiguous in memory, false otherwise.
     */
    bool is_contiguous() const;

    /**
     * @brief Packs a non-contiguous (e.g., transposed or sliced) tensor into a fresh contiguous storage.
     * @return A contiguous Tensor containing a copy of the elements.
     */
    Tensor contiguous() const;

    /**
     * @brief Accesses a single element by its N-dimensional coordinates for reading or writing. 
     * @tparam T Expected C++ type of the tensor element.
     * @param[in] indices N-dimensional coordinate vector (e.g., `{1, 2}`).
     * @throws std::runtime_error If tensor resides on a non-cpu device.
     * @throws std::invalid_argument If @p indices rank does not match rank or an index is out of bounds.
     */
    template <typename T> T& at(const std::vector<size_t>& indices)
    {
        if (cpp_to_dtype<T>() != dtype_)
            throw std::invalid_argument("dtype mismatch " + std::string(dtype_name(dtype_)));

        if (!device().is_cpu())
            throw std::runtime_error("Cannot dereference GPU tensor via at(); call .cpu() first");

        if (indices.size() != shape_.size())
            throw std::invalid_argument("Index rank mismatch");

        size_t offset = 0;
        for (size_t d = 0; d < indices.size(); ++d)
        {
            if (indices[d] >= shape_[d])
                throw std::invalid_argument("Index out of bound");

            offset += indices[d] * strides_[d];
        }

        return data_ptr<T>()[offset];
    }

    /**
     * @brief Creates a zero-copy slice along a single dimension (`tensor[start:end]`).
     *
     * @param[in] dim Axis along which to slice.
     * @param[in] start Starting index (inclusive).
     * @param[in] end Ending index (exclusive).
     * @return A new Tensor view sharing underlying storage over `[start, end)`.
     */
    Tensor slice(size_t dim, size_t start, size_t end) const;

    /**
     * @brief Computes the resulting broadcast shape for two input shapes using NumPy/PyTorch rules.
     *
     * @param[in] a Shape vector of the first tensor.
     * @param[in] b Shape vector of the second tensor.
     * @return Broadcasted output shape vector.
     * @throws std::invalid_argument If shapes are incompatible for broadcasting.
     */
    static std::vector<size_t> broadcast_shapes(const std::vector<size_t>& a,
                                                const std::vector<size_t>& b);

    /**
     * @brief Broadcasts the tensor to a target shape using zero-copy stride expansion.
     *
     * @param[in] target_shape Desired output shape.
     * @return A Tensor view with shape @p target_shape and zero-strides on broadcast axes.
     */
    Tensor broadcast_to(const std::vector<size_t>& target_shape) const;

    /**
     * @brief Casts the tensor elements to a different data type.
     *
     * @param[in] target_dtype Target DType to convert elements into.
     * @return A newly allocated Tensor with data type @p target_dtype.
     */
    Tensor to(DType target_dtype) const;

    /**
     * @brief Moves or copies the tensor data to a target compute device (CPU or CUDA).
     *
     * @param[in] target_device Destination Device.
     * @return A Tensor residing on @p target_device (returns a shallow copy if already on target).
     */
    Tensor to(Device target_device) const;

    /**
     * @brief Convenience helper that transfers the tensor to CPU device 0.
     * @return A Tensor residing on CPU.
     */
    Tensor cpu() const { return to({DeviceType::CPU, 0}); }

    /**
     * @brief Convenience helper that transfers the tensor to a CUDA device.
     * @param[in] index CUDA device ordinal. Defaults to 0.
     * @return A Tensor residing on the specified CUDA device.
     */
    Tensor cuda(int index = 0) const { return to({DeviceType::CUDA, index}); }

    /** @name Metadata & Raw Pointer Accessors
     *  @{
     */

    /** @brief Returns the total number of elements in the tensor. */
    size_t numel() const
    {
        size_t n = 1;
        for (size_t d : shape_)
            n *= d;
        return n;
    }

    /** @brief Returns a const reference to the tensor shape vector. */
    const std::vector<size_t>& shape() const { return shape_; }

    /** @brief Returns a const reference to the tensor element stride vector. */
    const std::vector<size_t>& strides() const { return strides_; }

    /** @brief Returns the element data type of the tensor. */
    DType dtype() const { return dtype_; }

    /** @brief Returns the compute device where the underlying storage resides. */
    Device device() const { return storage_->device(); }

    /**
     * @brief Returns a typed mutable pointer to the first element of this tensor view.
     * @tparam T Element type to cast the underlying byte pointer to.
     * @return Typed pointer offset by @c storage_offset_.
     */
    template <typename T> T* data_ptr()
    {
        if (cpp_to_dtype<T>() != dtype_)
            throw std::invalid_argument("dtype mismatch " + std::string(dtype_name(dtype_)));

        if (!storage_)
            throw std::invalid_argument("Storage buffer is null");

        return reinterpret_cast<T*>(storage_->data()) + storage_offset_;
    }

    /**
     * @brief Returns a typed read-only pointer to the first element of this tensor view.
     * @tparam T Element type to cast the underlying byte pointer to.
     * @return Const typed pointer offset by @c storage_offset_.
     */
    template <typename T> const T* data_ptr() const
    {
        if (cpp_to_dtype<T>() != dtype_)
            throw std::invalid_argument("dtype mismatch, tensor is" + std::string(dtype_name(dtype_)) + ", but requested is " + std::string(dtype_name(cpp_to_dtype<T>())));

        if (!storage_)
            throw std::invalid_argument("Storage buffer is null");

        return reinterpret_cast<T*>(storage_->data()) + storage_offset_;
    }

    /** @} */

    /**
     * @brief Transposes a tensor view by swapping two dimensions.
     *
     * Swaps the shape and stride entries at @p dim0 and @p dim1 without copying or
     * rearranging the underlying storage buffer.
     *
     * @param[in] dim0 Index of the first dimension to swap.
     * @param[in] dim1 Index of the second dimension to swap.
     * @return A new Tensor view sharing storage with swapped dimensions.
     * @note The resulting tensor is generally non-contiguous unless @p dim0 == @p dim1
     *       or one of the swapped dimensions has size 1.
     * @see t(), permute(), contiguous()
     */
    Tensor transpose(size_t dim0, size_t dim1) const;

    /**
     * @brief Transposes a 2D matrix tensor (shorthand for `transpose(0, 1)`).
     * @return A zero-copy transposed 2D Tensor view.
     */
    Tensor t() const;

    /**
     * @brief Permutes the dimensions of the tensor according to a given axis order.
     *
     * @param[in] dims Vector specifying the new ordering of dimensions.
     * @return A zero-copy Tensor view sharing the same underlying storage buffer.
     * @par Example
     * @code
     * // Convert NCHW layout to NHWC:
     * Tensor nhwc = nchw.permute({0, 2, 3, 1});
     * @endcode
     */
    Tensor permute(const std::vector<size_t>& dims) const;

    /**
     * @brief Executes an element-wise binary operation with broadcasting across two tensors.
     *
     * Broadcasts @p a and @p b to a common output shape, allocates an output tensor,
     * and dispatches @p kernel_fn on the active device's kernel table.
     *
     * @tparam KernelMember Pointer-to-member function type on DeviceKernels.
     * @param[in] a First input tensor.
     * @param[in] b Second input tensor.
     * @param[in] kernel_fn Member function pointer specifying the binary kernel to invoke.
     * @return A newly allocated Tensor containing the element-wise result.
     * @throws std::invalid_argument If @p a and @p b have mismatched dtypes or devices.
     */
    template <typename KernelMember> 
    static Tensor binary_op(const Tensor& a, const Tensor& b, KernelMember kernel_fn)
    {
        if (a.device() != b.device())
            throw std::invalid_argument("device mismatch");

        DType out_dtype = promote_dtype(a.dtype_, b.dtype_);

        Tensor a_cast = (a.dtype_ == out_dtype) ? a : a.to(out_dtype);
        Tensor b_cast = (b.dtype_ == out_dtype) ? b : b.to(out_dtype);

        auto out_shape = broadcast_shapes(a_cast.shape_, b_cast.shape_);
        Tensor a_view = a_cast.broadcast_to(out_shape);
        Tensor b_view = b_cast.broadcast_to(out_shape);

        Tensor out(out_shape, out_dtype, a.device());
        
        (get_kernels(a.device()).*kernel_fn)(a_view, b_view, out);

        return out;
    }

    /**
     * @brief Element-wise addition operator (`*this + other`).
     * @param[in] other Right-hand side tensor operand.
     * @return A new Tensor containing the element-wise sum.
     */
    Tensor operator+(const Tensor& other) const
    {
        return binary_op(*this, other, &DeviceKernels::add);
    }

    /**
     * @brief Element-wise subtraction operator (`*this - other`).
     * @param[in] other Right-hand side tensor operand.
     * @return A new Tensor containing the element-wise difference.
     */
    Tensor operator-(const Tensor& other) const
    {
        return binary_op(*this, other, &DeviceKernels::sub);
    }

    /**
     * @brief Element-wise multiplication operator (`*this * other`).
     * @param[in] other Right-hand side tensor operand.
     * @return A new Tensor containing the element-wise product.
     */
    Tensor operator*(const Tensor& other) const
    {
        return binary_op(*this, other, &DeviceKernels::mul);
    }

    /**
     * @brief Element-wise division operator (`*this / other`).
     * @param[in] other Right-hand side tensor operand.
     * @return A new Tensor containing the element-wise quotient.
     */
    Tensor operator/(const Tensor& other) const
    {
        return binary_op(*this, other, &DeviceKernels::div);
    }

    /**
     * @brief Tensor and scalar addition operator (`*this + other`).
     * @param[in] other Right-hand side scalar operand.
     * @return A new Tensor containing the element-wise sum.
     */
    template<typename T, typename = std::enable_if_t<std::is_arithmetic_v<T>>>
    Tensor operator+(const T other) const
    {
        return *this + Tensor::full<T>({}, other, this->storage_->device());
    }

    /**
     * @brief Tensor and scalar subtraction operator (`*this - other`).
     * @param[in] other Right-hand side scalar operand.
     * @return A new Tensor containing the element-wise difference.
     */
    template<typename T, typename = std::enable_if_t<std::is_arithmetic_v<T>>>
    Tensor operator-(const T other) const
    {
        return *this - Tensor::full<T>({}, other, this->storage_->device());
    }

    /**
     * @brief Tensor and scalar multiplication operator (`*this * other`).
     * @param[in] other Right-hand side scalar operand.
     * @return A new Tensor containing the element-wise product.
     */
    template<typename T, typename = std::enable_if_t<std::is_arithmetic_v<T>>>
    Tensor operator*(const T other) const
    {
        return *this * Tensor::full<T>({}, other, this->storage_->device());
    }

    /**
     * @brief Tensor and scalar division operator (`*this / other`).
     * @param[in] other Right-hand side scalar operand.
     * @return A new Tensor containing the element-wise quotient.
     */
    template<typename T, typename = std::enable_if_t<std::is_arithmetic_v<T>>>
    Tensor operator/(const T other) const
    {
        if (other == 0)
            throw std::invalid_argument("Division by zero");

        return *this / Tensor::full<T>({}, other, this->storage_->device());
    }

    /**
     * @brief Performs matrix multiplication (including batched matmul) on two tensors.
     *
     * @param[in] a Left-hand tensor operand.
     * @param[in] b Right-hand tensor operand.
     * @return A newly allocated Tensor containing the matrix product.
     */
    static Tensor matmul(const Tensor& a, const Tensor& b);

    /**
     * @brief Computes the sum of elements along a specified dimension.
     *
     * Reduces the tensor along @p dim by summing all elements along that axis.
     *
     * @param[in] dim Index of the dimension to reduce.
     * @param[in] keepdim If true, retains the reduced dimension with size 1 to preserve
     *                    rank for broadcasting; if false, removes the dimension from the
     *                    output shape. Defaults to true.
     * @return A newly allocated contiguous Tensor containing the reduced sums with the
     *         same dtype as the input tensor.
     * @note Unlike view operations such as transpose() or slice(), this method allocates
     *       new underlying storage for the result.
     */
    Tensor sum(size_t dim, bool keepdim = true) const;

    /**
    * @brief Prints a formatted string representation of the tensor to an output stream
    * 
    * Outputs a tensor metadata (such as shape, datat type, and device) along with its
    * formatted element values to @p os
    * 
    * @param[in,out] os Output stream to write to. Defaults to @c std::cout
    */
    void print(std::ostream& os = std::cout);
};

template <typename T>
std::ostream& operator<<(std::ostream& os, const std::vector<T>& vec)
{
    os << "[";
    for (size_t i = 0; i < vec.size(); ++i)
    {
        os << vec[i] << (i + 1 < vec.size() ? ", " : "");
    }
    return os << "]";
}

/**
     * @brief Tensor and scalar addition operator (`other + tensor`).
     * @param[in] other Right-hand side scalar operand.
     * @return A new Tensor containing the element-wise sum.
     */
template<typename T, typename = std::enable_if_t<std::is_arithmetic_v<T>>>
Tensor operator+(T other, const Tensor& tensor)
{
    return tensor + other;
}

/**
 * @brief Tensor and scalar subtraction operator (`other - tensor`).
 * @param[in] other Right-hand side scalar operand.
 * @return A new Tensor containing the element-wise difference.
 */
template<typename T, typename = std::enable_if_t<std::is_arithmetic_v<T>>>
Tensor operator-(T other, const Tensor& tensor)
{
    return Tensor::full({}, other, tensor.device()) - tensor;
}

/**
 * @brief Tensor and scalar multiplication operator (`other * tensor`).
 * @param[in] other Right-hand side scalar operand.
 * @return A new Tensor containing the element-wise product.
 */
template<typename T, typename = std::enable_if_t<std::is_arithmetic_v<T>>>
Tensor operator*(T other, const Tensor& tensor)
{
    return tensor * other;
}

/**
 * @brief Tensor and scalar division operator (`other / tensor`).
 * @param[in] other Right-hand side scalar operand.
 * @return A new Tensor containing the element-wise quotient.
 */
template<typename T, typename = std::enable_if_t<std::is_arithmetic_v<T>>>
Tensor operator/(T other, const Tensor& tensor)
{
    return Tensor::full({}, other, tensor.device()) / tensor;
}

#endif
