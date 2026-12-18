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
