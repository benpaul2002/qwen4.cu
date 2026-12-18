#pragma once

#include <cstddef>
#include <cstdint>
#include <liburing.h>

struct ReadReq {
    uint64_t file_offset;
    size_t size;
    void* dst;
    size_t lead_offset;
};

struct NvmeReader {
    int fd = -1;
    struct io_uring ring{};
    bool ring_ok = false;

    bool open(const char* path, unsigned queue_depth = 64);
    void close();
    bool read_batch(ReadReq* reqs, int count);
};