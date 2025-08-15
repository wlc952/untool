#ifndef __MEMORY_H__
#define __MEMORY_H__
// 暂时还没引入到externc里面
#include <stddef.h>
typedef unsigned long long u64;

namespace unpipe {

struct mem_block {
  void* ptr;
  size_t size;
  size_t offset;
};

struct mem_block* mem_malloc(size_t size);
void mem_free(struct mem_block* block);
}  // namespace unpipe

#endif