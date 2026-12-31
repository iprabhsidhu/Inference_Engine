/**
 * @file device.h
 * @brief Defines the hardware device types and device abstraction utilities.
 *
 * Provide representations for compute targets (such as CPU and CUDA)
 * used to manage memory allocation and kernel execution across tensors.
 */

#ifndef DEVICE_H
#define DEVICE_H

#include <string>

/**
 * @enum DeviceType
 * @brief Supported hardware backend types for tensor storage and execution.
 */
enum class DeviceType
{
    CPU, ///< Host CPU memory and execution.
    CUDA ///< NVIDIA GPU device memory and CUDA execution.
};

/**
* @brief Small helper function that converts a @enum DeviceType value into a human-readable string
* 
*/
inline std::string device_type_name(DeviceType type)
{
    switch (type)
    {
    case DeviceType::CPU:
        return "cpu";
    case DeviceType::CUDA:
        return "cuda";
    }
    return "unknown";
}

/**
 * @struct Device
 * @brief Represents a specific compute device instance (type and device index)
 */
struct Device
{
    DeviceType type = DeviceType::CPU;
    int index = 0;

    bool is_cpu() const { return type == DeviceType::CPU; }
    bool is_cuda() const { return type == DeviceType::CUDA; }

    bool operator==(const Device& o) const { return type == o.type && index == o.index; }
    bool operator!=(const Device& o) const { return !(*this == o); }

    std::string str() const { return is_cpu() ? "cpu" : ("cuda:" + std::to_string(index)); }
};

#endif // !DEVICE_H
