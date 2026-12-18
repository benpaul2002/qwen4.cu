#include <fcntl.h>
#include <unistd.h>
#include <cstdio>
#include <iostream>
#include <cstring>
#include "nvme.hpp"

using namespace std;

bool NvmeReader::open(const char* path, unsigned queue_depth) {
    fd = ::open(path, O_RDONLY | O_DIRECT);
    if(fd<0) {
        cerr<<"Couldn't open path"<<endl;
        return false;
    }
    int ret = io_uring_queue_init(queue_depth, &ring, 0);
    if(ret<0) {
        ::close(fd);
        fd = -1;
        cerr<<"io_uring_queue_init failed: "<<strerror(-ret)<<endl;
        return false;
    }
    ring_ok = true;
    return true;
}

void NvmeReader::close() {
    if(ring_ok) {
        io_uring_queue_exit(&ring); 
        ring_ok = false;
    }
    if(fd>=0) {
        ::close(fd);
        fd = -1;
    }
}

bool NvmeReader::read_batch(ReadReq* reqs, int count) {
    if(count<=0) {
        return true;
    }
    for(int i=0; i<count; i++) {
        uint64_t aligned_off = reqs[i].file_offset & ~4095ULL;
        size_t lead = reqs[i].file_offset - aligned_off;
        reqs[i].lead_offset = lead;
        size_t aligned_size = (lead + reqs[i].size + 4095) & ~4095ULL;

        struct io_uring_sqe* sqe = io_uring_get_sqe(&ring);
        if(!sqe) {
            return false;
        }
        io_uring_prep_read(sqe, fd, reqs[i].dst, aligned_size, aligned_off);
        io_uring_sqe_set_data64(sqe, i);
    }
    int ret = io_uring_submit(&ring);
    if(ret<0) { 
        return false; 
    }

    bool ok = true;
    for(int i=0; i<count; i++) {
        struct io_uring_cqe* cqe = nullptr;
        if(io_uring_wait_cqe(&ring, &cqe) < 0) {
            return false;
        }
        uint64_t idx = io_uring_cqe_get_data64(cqe);
        if(cqe->res < 0) {
            cerr<<strerror(-cqe->res)<<endl;
            ok = false;
        }
        else if((size_t)cqe->res < reqs[idx].lead_offset + reqs[idx].size) {
            ok = false;
        }
        io_uring_cqe_seen(&ring, cqe);
    }
    return ok;
}
