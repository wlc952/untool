#ifndef UNDATAGEN_H
#define UNDATAGEN_H
#include <assert.h>
#include <getopt.h>
#include <stdlib.h>
#include <sys/time.h>
#include <time.h>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <vector>
#include "logs.h"
#include "tpu_fp16.h"
#include "utils/logs.h"

#ifdef __UNTOOL_BMRTsophon_H__
#include "bmruntime.h"
#else
typedef enum bm_data_type_e {
  BM_FLOAT32 = 0,
  BM_FLOAT16 = 1,
  BM_INT8 = 2,
  BM_UINT8 = 3,
  BM_INT16 = 4,
  BM_UINT16 = 5,
  BM_INT32 = 6,
  BM_UINT32 = 7,
  BM_BFLOAT16 = 8,
  BM_INT4 = 9,
  BM_UINT4 = 10,
} bm_data_type_t;
#endif

#define NUM 10

typedef enum {
  SG_DTYPE_FP32 = 0,
  SG_DTYPE_FP16 = 1,
  SG_DTYPE_INT8 = 2,
  SG_DTYPE_UINT8 = 3,
  SG_DTYPE_INT16 = 4,
  SG_DTYPE_UINT16 = 5,
  SG_DTYPE_INT32 = 6,
  SG_DTYPE_UINT32 = 7,
  SG_DTYPE_BFP16 = 8,
  SG_DTYPE_INT4 = 9,
  SG_DTYPE_UINT4 = 10,
  SG_DTYPE_FP20 = 11,
  SG_DTYPE_UNKNOWN = -1,
} sg_data_type_t;

const std::string random_type_map[3] = {"zero", "one", "random"};

template <typename T>
void gen_data(T* data, int len, int random_type = 2) {
  if (random_type == 0 || random_type == 1) {
    for (int i = 0; i < len; i++) {
      data[i] = (T)random_type;
    }
    return;
  }
  if (typeid(T) == typeid(char) || typeid(T) == typeid(short) ||
      typeid(T) == typeid(int)) {
    for (int i = 0; i < len; i++) {
      data[i] = (T)((rand() % (UINT8_MAX + 1)) + INT8_MIN);
    }
  } else {
    for (int i = 0; i < len; i++) {
      data[i] = (T)((rand() % (UINT8_MAX + 1)));
    }
  }
}

template <>
void gen_data(float* data, int len, int random_type) {
  if (random_type == 0 || random_type == 1) {
    for (int i = 0; i < len; i++) {
      data[i] = (float)random_type;
    }
    return;
  }
  for (int i = 0; i < len; i++) {
    data[i] = ((float)rand() / (float)RAND_MAX) * 3.3;
    if (rand() % 2) data[i] = -data[i];
  }
}

void gen_data(void* data, int len, int dtype, int random_type = 2) {
  // int4 uint4 all error
  if (dtype == SG_DTYPE_INT4 || dtype == SG_DTYPE_UINT4) {
    logerror << "int4 uint4 not support" << errorendl;
    exit(0);
  }
  // fp20 all error
  if (dtype == SG_DTYPE_FP20) {
    logerror << "fp20 not support" << errorendl;
    exit(0);
  }
  if (dtype == SG_DTYPE_FP32)
    gen_data((float*)data, len, random_type = random_type);
  else if (dtype == SG_DTYPE_INT8)
    gen_data<char>((char*)data, len, random_type = random_type);
  else if (dtype == SG_DTYPE_UINT8)
    gen_data<unsigned char>((unsigned char*)data, len,
                            random_type = random_type);
  else if (dtype == SG_DTYPE_INT32)
    gen_data<int>((int*)data, len, random_type = random_type);
  else if (dtype == SG_DTYPE_UINT32)
    gen_data<u32>((u32*)data, len, random_type = random_type);
  else if (dtype == SG_DTYPE_UINT16)
    gen_data<u16>((u16*)data, len, random_type = random_type);
  else if (dtype == SG_DTYPE_INT16)
    gen_data<short>((short*)data, len, random_type = random_type);
  else {
    float* buffer = new float[len];
    gen_data(buffer, len, random_type = random_type);
    for (int i = 0; i < len; i++) {
      if (dtype == SG_DTYPE_FP16) {
        ((fp16*)data)[i] = fp32_to_fp16(((fp32*)buffer)[i]);
      } else {
        ((bf16*)data)[i] = fp32_to_bf16(((fp32*)buffer)[i]);
      }
    }
    delete[] buffer;
  }
}

void convert_to_fp32(void* from, float* dst, u32 len, int dtype) {
  if (dtype == SG_DTYPE_FP16) {
    for (u32 i = 0; i < len; i++) {
      dst[i] = fp16_to_fp32(((fp16*)from)[i]).fval;
    }
  } else if (dtype == SG_DTYPE_BFP16) {
    for (u32 i = 0; i < len; ++i) {
      dst[i] = bf16_to_fp32(((bf16*)from)[i]).fval;
    }
  } else if (dtype == SG_DTYPE_INT8) {
    for (u32 i = 0; i < len; ++i) {
      dst[i] = (float)((char*)from)[i];
    }
  } else if (dtype == SG_DTYPE_UINT8) {
    for (u32 i = 0; i < len; ++i) {
      dst[i] = (float)((unsigned char*)from)[i];
    }
  } else if (dtype == SG_DTYPE_INT16) {
    for (u32 i = 0; i < len; ++i) {
      dst[i] = (float)((short*)from)[i];
    }
  } else if (dtype == SG_DTYPE_UINT16) {
    for (u32 i = 0; i < len; ++i) {
      dst[i] = (float)((u16*)from)[i];
    }
  } else if (dtype == SG_DTYPE_INT32) {
    for (u32 i = 0; i < len; ++i) {
      dst[i] = (float)((int*)from)[i];
    }
  } else if (dtype == SG_DTYPE_UINT32) {
    for (u32 i = 0; i < len; ++i) {
      dst[i] = (float)((u32*)from)[i];
    }
  } else {
    for (u32 i = 0; i < len; ++i) {
      dst[i] = ((float*)from)[i];
    }
  }
}

void mm_to_int(void* from, int* dst, u64 len, int dtype) {
  if (dtype == SG_DTYPE_INT8) {
    for (u64 i = 0; i < len; i++) {
      dst[i] = ((signed char*)from)[i];
    }
  } else if (dtype == SG_DTYPE_UINT8) {
    for (u64 i = 0; i < len; i++) {
      dst[i] = ((unsigned char*)from)[i];
    }
  } else if (dtype == SG_DTYPE_INT16) {
    for (u64 i = 0; i < len; i++) {
      dst[i] = ((short*)from)[i];
    }
  } else if (dtype == SG_DTYPE_UINT16) {
    for (u64 i = 0; i < len; i++) {
      dst[i] = ((u16*)from)[i];
    }
  } else if (dtype == SG_DTYPE_UINT32) {
    for (u64 i = 0; i < len; i++) {
      dst[i] = ((u32*)from)[i];
    }
  } else {
    for (u64 i = 0; i < len; i++) {
      dst[i] = ((int*)from)[i];
    }
  }
}

size_t bmrt_data_type_size(bm_data_type_t dtype) {
  switch (dtype) {
    case BM_FLOAT32:
    case BM_INT32:
    case BM_UINT32:
      return 4;
    case BM_FLOAT16:
    case BM_BFLOAT16:
    case BM_INT16:
      return 2;
    case BM_INT8:
    case BM_UINT8:
      return 1;
    case BM_INT4:
    case BM_UINT4:
      return 1;  // need modify ?  to do
    default:
      assert(0);
  }
  return 0;
}

size_t get_data_size(int* shapes, int ndim, bm_data_type_t dtype) {
  size_t size = 1;
  for (int i = 0; i < ndim; i++) {
    size *= shapes[i];
  }
  return size * bmrt_data_type_size(dtype);
}

size_t get_data_size(int* shapes, int ndim, sg_data_type_t dtype) {
  size_t size = 1;
  for (int i = 0; i < ndim; i++) {
    size *= shapes[i];
  }
  return size * bmrt_data_type_size((bm_data_type_t)((int)dtype));
}

size_t get_data_size(int* shapes, int ndim, int dtype) {
  size_t size = 1;
  for (int i = 0; i < ndim; i++) {
    size *= shapes[i];
  }
  return size * bmrt_data_type_size((bm_data_type_t)(dtype));
}

size_t get_data_size(uint64_t* shapes, int ndim, int dtype) {
  size_t size = 1;
  for (int i = 0; i < ndim; i++) {
    size *= shapes[i];
  }
  return size * bmrt_data_type_size((bm_data_type_t)(dtype));
}

#ifdef __cplusplus
extern "C" {
#endif

float convert_to_fp32(void* from, int dtype) {
  if (dtype == SG_DTYPE_FP16) {
    return fp16_to_fp32(((fp16*)from)[0]).fval;
  } else if (dtype == SG_DTYPE_BFP16) {
    return bf16_to_fp32(((bf16*)from)[0]).fval;
  } else if (dtype == SG_DTYPE_INT8) {
    return (float)((char*)from)[0];
  } else if (dtype == SG_DTYPE_UINT8) {
    return (float)((unsigned char*)from)[0];
  } else if (dtype == SG_DTYPE_INT16) {
    return (float)((short*)from)[0];
  } else if (dtype == SG_DTYPE_UINT16) {
    return (float)((u16*)from)[0];
  } else if (dtype == SG_DTYPE_INT32) {
    return (float)((int*)from)[0];
  } else if (dtype == SG_DTYPE_UINT32) {
    return (float)((u32*)from)[0];
  } else {
    return ((float*)from)[0];
  }
}

void data_convert_to_fp32(void* src, void* target, int dtype, size_t size) {
  if (dtype == SG_DTYPE_FP32) {
    memcpy(target, src, size);
    return;
  }
  for (size_t i = 0; i < size; i++) {
    ((float*)target)[i] = convert_to_fp32(
        (void*)((char*)src + i * bmrt_data_type_size((bm_data_type_t)dtype)),
        dtype);
  }
}

void print_data_by_fp32(void* data, int size, int dtype, int start, int len){
    minilog::logdebug << "print data: ";
    for (int i = start; i < start+len; ++i) {
        minilog::logdebug << convert_to_fp32((void*)((char*)data + i * bmrt_data_type_size((bm_data_type_t)dtype)), dtype) << " ";
    }
    minilog::logdebug << minilog::debugendl;
}

#ifdef __cplusplus
}
#endif

#endif