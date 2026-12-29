#ifndef DTYPE_H
#define DTYPE_H

#include <stdexcept>
#include <cstddef>

enum class DType
{
    Float32,
    Int32,
    Int8
};

inline std::size_t dtype_size(DType dtype)
{
    switch (dtype)
    {
    case DType::Float32:
        return 4;
    case DType::Int32:
        return 4;
    case DType::Int8:
        return 2;
    }

    throw std::invalid_argument("Unsupported dtype");
}

template <typename T> constexpr DType cpp_to_dtype();
template <> constexpr DType cpp_to_dtype<float>() { return DType::Float32; }
template <> constexpr DType cpp_to_dtype<int32_t>() { return DType::Int32; }
template <> constexpr DType cpp_to_dtype<int8_t>() { return DType::Int8; }

#define DISPATCH_DTYPE(dtype, ...)  \
    switch (dtype)                  \
    {                               \
    case DType::Float32: {           \
        using scalar_t = float;                            \
        __VA_ARGS__;    \
        break;  \
        } \
    case DType::Int32: { \
        using scalar_t = int32_t; \
        __VA_ARGS__; \
        break; \
        } \
    case DType::Int8: { \
        using scalar_t = int8_t; \
        __VA_ARGS__; \
        break; \
        } \
    default: { \
        throw std::runtime_error("Unsupported dtype"); \
        } \
    } \

#endif