/**
 * @file tensor.h
 * @brief Core N-dimensional tensor class and math utilities for tensor
 * 
 * This class handles the metadata around Storage that stores raw data in linear flat format.
 * The shapes, strides and dtype metadata are stored and manipulated in this class and works as User interface for the engine.
 * 
 * @author Prabhdeep Singh
*/

#ifndef TENSOR_H
#define TENSOR_H

#include <memory>
#include <cstring>
#include <storage.h>
#include <dtype.h>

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

    public:
        /**
         * @brief Constructs a tensor with given shape and dtype.
         * @param shape Dimension of the tensor.
         * @param dtype Element data type (defaults to DType::Float32)
         * @throws std::invalid_arguments If any dimension is zero
         */
        Tensor(std::vector<size_t> shape, DType dtype = DType::Float32) : shape_(shape), dtype_(dtype)
        {
            strides_ = compute_strides(shape_);
            size_t total_elements = 1;
            for (size_t d: shape_) total_elements *= d;
            storage_ = std::make_shared<Storage>(total_elements * dtype_size(dtype_));
        }
        
        // View Constructor
        Tensor(std::shared_ptr<Storage> storage, std::vector<size_t> shape, std::vector<size_t> stride, DType dtype, size_t storage_offset = 0)
            : storage_(storage), shape_(shape), strides_(stride), dtype_(dtype), storage_offset_(storage_offset) {}

        /**
         * @brief Factory Initializer from typed data: Tensor::from_vector<dtype>({data})
         * @param T is the the typename, use it for type of the Tensor.
         * @param shape determins the shape of the tensor object
         * @param data the values you want to store.
        */
        template <typename T>
        static Tensor from_vector(const std::vector<size_t> shape, const std::vector<T>& data)
        {
            DType dt = cpp_to_dtype<T>();
            Tensor t(shape, dt);

            if (data.size() != t.numel())
            {
                throw std::invalid_argument("Data length does not match tensor shape.");
            }

            if (!data.empty())
            {
                std::memcpy(t.storage_->data(), data.data(), data.size() * sizeof(T));
            }
            
            return t;
        }

        /**
         * @brief Factory initializer filled with single scalar
         * @param[in] shape of the tensor
         * @param[in] value scalar `value` to fill tensor with
         * @return returns a tensor object of shape @p shape and elements @p value
        */
        template <typename T>
        static Tensor full(std::vector<size_t> shape, T value)
        {
            Tensor t(shape, cpp_to_dtype<T>());
            T* ptr = t.data_ptr<T>();
            for (size_t i = 0; i < t.numel(); ++i) ptr[i] = value;
            return t;
        }

       /**
        * @brief Checks if the elements are laid out sequentially
        */
        bool is_contiguous() const;
       
       /**
        * @brief Packs a transponsed/sliced tensor into fresh contiguous raw bytes
        */
        Tensor contiguous() const;

        /**
         * @brief Read/writes a single element at the N-D coordinates
         * @param indices takes a vector {1, 2} to access the element at that location 
         */
        template<typename T>
        T& at(const std::vector<size_t>& indices)
        {
            if (indices.size() != shape_.size())
            {
                throw std::invalid_argument("Index rank mismatch");
            }    
            size_t offset = 0;
            for (size_t d = 0; d < indices.size(); ++d)
            {
                if (indices[d] >= shape_[d]) throw std::invalid_argument("Index out of bound");

                offset += indices[d] * strides_[d];
            }

            return data_ptr<T>()[offset];
        }

        /**
         * @brief slice along one axis: equivalent to tensor[..., start:end, ...] in PyTorch
         */
        Tensor slice(size_t dim, size_t start, size_t end);

        /**
         * @brief Static function implements the broadcasting rules that can take two vectors
         * @param a is a vector of size_t that takes shape of tensor A
         * @param b is a vector of size_t that takes shape of tensor B
         */
        static std::vector<size_t> broadcast_shapes(const std::vector<size_t>& a, const std::vector<size_t>& b);

        /**
         * @brief Broadcast the smaller tensor to larger tensor shape
         * @param target_shape takes the shape of targetting tensor
         */
        Tensor broadcast_to(const std::vector<size_t>& target_shape) const;

        /**
         * @brief type conversion function that converts tensor of one dtype to another
         * @param target_dtype takes the target dtype you want to convert to 
         */
        Tensor to(DType target_dtype);

       /**
        * @brief Helper functions of Tensor class
       */
        size_t numel() const {
            size_t n = 1;
            for (size_t d: shape_) n*=d;
            return n;
        }

        const std::vector<size_t>& shape() const { return shape_; }
        
        DType dtype() const { return dtype_; }

        template<typename T>
        T* data_ptr() { return reinterpret_cast<T*>(storage_->data()) + storage_offset_; }

        template<typename T>
        const T* data_ptr() const { return reinterpret_cast<T*>(storage_->data()) + storage_offset_; }

        /**
         * @brief transposes the view of the tensor with two dimensions swapped
         * 
         * Swaps the shape and stride entries at @p dim0 and @p dim1 without copying or rearranging underlaying storage buffer.
         * 
         * @param[in] dim0 Index of the first dimension to swap.
         * @param[in] dim1 Index of the second dimension to swap.
         * @return a new Tensor view sharing storage with swapped dimensions.
         * 
         * @note The resulting tensor is generally non-contiguous unelss `dim0 == dim1` or one of the swapped has dimensions 1
         * @see t(), permute(), contiguous()
         */
        Tensor transpose(size_t dim0, size_t dim1) const;

        /**
         * @brief transpose of the 2D tensor
         */
        Tensor t() const;

        /**
         * @brief General N-D axis permutation
         * @param dims takes the vector for permutation
         * @return returns the new Tensor metadata pointing at same storage_ buffer
         * @example permute({0, 2, 3, 1}) will change NCHW -> NHWC
         */
        Tensor permute(const std::vector<size_t>& dims) const;


        /**
         * @brief Binary_op is a templated function does Core N-D elementwise binary kernel working over raw bytes via strides
         * @param a takes the first tensor 
         * @param b takes the second tensor
         * @param Op is the type of operation to be performed on both tensors together
         */
        template<typename Op>
        static Tensor binary_op(const Tensor& a, const Tensor& b, Op op)
        {
            if (a.dtype_ != b.dtype_) throw std::invalid_argument("dtype mismatch");

            auto out_shape = broadcast_shapes(a.shape_, b.shape_);
            Tensor a_view = a.broadcast_to(out_shape);
            Tensor b_view = b.broadcast_to(out_shape);

            
            // Allocate fresh contiguous tensor
            Tensor out(out_shape, a.dtype_);
            size_t total = out.numel();
            size_t ndim = out.shape_.size();
            std::vector<size_t> coords(ndim, 0);

            DISPATCH_DTYPE(a.dtype_, {
                const scalar_t* a_ptr = a_view.data_ptr<scalar_t>();
                const scalar_t* b_ptr = b_view.data_ptr<scalar_t>();
                scalar_t* out_ptr = out.data_ptr<scalar_t>();

                for (size_t linear = 0; linear < total; ++linear)
                {
                    // Compute strided element offsets for both input
                    size_t a_offset = 0;
                    size_t b_offset = 0;
                    for (size_t d = 0; d < ndim; ++d)
                    {
                        a_offset += coords[d] * a_view.strides_[d];
                        b_offset += coords[d] * b_view.strides_[d];
                    }

                    // Output is freshly allocated and contiguous
                    out_ptr[linear] = op(a_ptr[a_offset], b_ptr[b_offset]);

                    // Advance N-dimensional coordinate odometer from right to left
                    for (int d = static_cast<int>(ndim) - 1; d >= 0; --d )
                    {
                        if (++coords[d] < out.shape_[d]) break;
                        coords[d] = 0;
                    }
                }
            });

            return out;
        }

        /**
         * @brief overrides operator + for element wise addition
         * @param other takes other Tensor to add to
         */
        Tensor operator+(const Tensor& other) const { return binary_op(*this, other, [](auto x, auto y) { return x + y; }); }

         /**
         * @brief overrides operator - for element wise addition
         * @param other takes other Tensor to subtract from
         */
        Tensor operator-(const Tensor& other) const { return binary_op(*this, other, [](auto x, auto y) { return x - y; }); }

         /**
         * @brief overrides operator * for element wise addition
         * @param other takes other Tensor for multiplication
         */
        Tensor operator*(const Tensor& other) const { return binary_op(*this, other, [](auto x, auto y) { return x * y; }); }

         /**
         * @brief overrides operator / for element wise addition
         * @param other takes other Tensor for division
         */
        Tensor operator/(const Tensor& other) const 
        { 
            return binary_op(*this, other, [](auto x, auto y) 
            { 
                if (y == 0) throw std::runtime_error("Division by zero");
                return x / y; 
            }); 
        }

        /**
         * @brief Static Matrix Multiplication for N-Dimensional tensors
         * @param a reference to first tensor
         * @param b reference to second tensor
         */
        static Tensor matmul(const Tensor& a, const Tensor& b);

        /**
         * @brief Computes the sum of elements along a specified dimension.
         * 
         * Reduces the tensor along @p dim by summing up all the elements along that axis.
         * 
         * @param[in] dim Index of the dimension to reduce.
         * @param[in] keepdim if `true`, retains the reduced dimensions with size `1` (prevailing rank for broadcasting); 
         *                    if `false`, removes the dimension from the output shape. Defaults to `true`.
         * @return A newly allocated contiguous Tensor containing the reduced sums, with the same dtype as input tensor.
         * 
         * @note Unlike view operations such as transpose() or slice(), this method allocates new underlying storage for the result.
         */
        Tensor sum(size_t dim, bool keepdim = true) const;

};

#endif

