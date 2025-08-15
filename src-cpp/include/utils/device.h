#ifndef __DEVICE_H_
#define __DEVICE_H_
#include <bmlib_runtime.h>
#include <iostream>
#include <cassert>
#include "datagen.h"
#include "logs.h"
using namespace minilog;

#ifdef __cplusplus
extern "C" {
#endif

void free_handle(bm_handle_t bm_handle) { bm_dev_free(bm_handle); }

bm_handle_t get_handle(int device_id) {
  bm_handle_t bm_handle = nullptr;
  bm_dev_request(&bm_handle, device_id);
  return bm_handle;
}

sg_device_mem_t convert_to_sg_device_mem(uint64_t start_addr,
                                         unsigned long long size, int dmabuf_fd,
                                         unsigned int reserve,
                                         unsigned int rawflags) {
  sg_device_mem_t device_mem = {0};
  device_mem.u.device.device_addr = start_addr;
  device_mem.u.device.dmabuf_fd = dmabuf_fd;
  device_mem.u.device.reserved = reserve;
  device_mem.size = size;
  device_mem.flags.rawflags = rawflags;
  return device_mem;
}

bm_device_mem_t convert_to_device_mem(uint64_t start_addr, unsigned int size,
                                      int dmabuf_fd, unsigned int reserve,
                                      unsigned int rawflags) {
  bm_device_mem_t device_mem = {0};
  device_mem.u.device.device_addr = start_addr;
  device_mem.u.device.dmabuf_fd = dmabuf_fd;
  device_mem.u.device.reserved = reserve;
  device_mem.size = size;
  device_mem.flags.rawflags = rawflags;
  return device_mem;
}

#ifdef __cplusplus
}
#endif

#endif  // __DEVICE_H_