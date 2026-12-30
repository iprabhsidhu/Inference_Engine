#ifndef STORAGE_H
#define STORAGE_H

#include "device.h"
#include "memory.h"
#include <cstddef>

class Storage
{
private:
    std::byte* data_ = nullptr;
    size_t nbytes_ = 0;
    Device device_;

public:
    Storage(size_t nbytes, Device device = {DeviceType::CPU, 0}) : nbytes_(nbytes), device_(device)
    {
        data_ = Memory::allocate(nbytes_, device_);
        Memory::zero(data_, nbytes_, device_);
    }

    ~Storage() { Memory::deallocate(data_, device_); }

    Storage(const Storage&) = delete;
    Storage& operator=(const Storage&) = delete;

    std::byte* data() { return data_; }
    const std::byte* data() const { return data_; }
    size_t nbytes() const { return nbytes_; }
    Device device() const { return device_; }
};

#endif
