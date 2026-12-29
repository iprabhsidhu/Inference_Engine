#ifndef STORAGE_H
#define STORAGE_H

#include <cstddef>
#include <vector>

class Storage
{
private:
    std::vector<std::byte> buffer_;

public:
    explicit Storage(size_t nbytes) : buffer_(nbytes) {}
    std::byte *data() noexcept { return buffer_.data(); }
    const std::byte *data() const { return buffer_.data(); }
    size_t nbytes() const { return buffer_.size(); }
};

#endif
