#ifndef DTYPE_H
#define DTYPE_H

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#define FORALL_DTYPES(_)                                                                           \
    _(Float32, float)                                                                              \
    _(Int32, int32_t)                                                                              \
    _(Int8, int8_t)

enum class DType
{
#define DEFINE_ENUM(name, cpp_type) name,
    FORALL_DTYPES(DEFINE_ENUM)
#undef DEFINE_ENUM
};

inline std::size_t dtype_size(DType dtype)
{
    switch (dtype)
    {
#define DEFINE_SIZE(name, cpp_type)                                                                \
    case DType::name:                                                                              \
        return sizeof(cpp_type);
        FORALL_DTYPES(DEFINE_SIZE)
#undef DEFINE_SIZE
    }

    throw std::invalid_argument("Unsupported dtype");
}

inline constexpr DType promote_dtype(DType a, DType b)
{
    return (static_cast<int>(a) < static_cast<int>(b) ? a : b);
}

template <typename T>
inline constexpr DType promote_tensor_scalar(DType tensor_dt)
{
    if constexpr (std::is_floating_point_v<T>())
    {
        return DType::Float32;
    }
    else
    {
        return tensor_dt;
    }
}

inline constexpr std::string_view dtype_name(DType dtype)
{
    switch (dtype)
    {
    #define DEFINE_NAME(name, cpp_type) \
    case DType::name: \
        return #name;
        FORALL_DTYPES(DEFINE_NAME);
    #undef DEFINE_NAME
    }
    return "Unknown";
}

inline std::ostream& operator<<(std::ostream& os, DType dtype)
{
    return os << dtype_name(dtype);
}

template <typename T> constexpr DType cpp_to_dtype();
#define DEFINE_TRAIT(name, cpp_type)                                                               \
    template <> constexpr DType cpp_to_dtype<cpp_type>() { return DType::name; }
FORALL_DTYPES(DEFINE_TRAIT)
#undef DEFINE_TRAIT

#define DISPATCH_DTYPE(dtype, ...)                                                                 \
    switch (dtype)                                                                                 \
    {                                                                                              \
    case DType::Float32:                                                                           \
    {                                                                                              \
        using scalar_t = float;                                                                    \
        __VA_ARGS__;                                                                               \
        break;                                                                                     \
    }                                                                                              \
    case DType::Int32:                                                                             \
    {                                                                                              \
        using scalar_t = int32_t;                                                                  \
        __VA_ARGS__;                                                                               \
        break;                                                                                     \
    }                                                                                              \
    case DType::Int8:                                                                              \
    {                                                                                              \
        using scalar_t = int8_t;                                                                   \
        __VA_ARGS__;                                                                               \
        break;                                                                                     \
    }                                                                                              \
    default:                                                                                       \
        throw std::runtime_error("Unsupported dtype");                                             \
    }
#endif