#include <iostream>
#include <cstdlib>
#include <vector>
#include <cstring>
#include <assert.h>
#include <sys/time.h>
#include <math.h>
#include <stdlib.h>
#include <getopt.h>
#include <typeinfo>
#include <fstream>
#include <string>
#include <numeric>
#include "bmlib_runtime.h"
#include "tpu_api_protocol.h"
#include "common.h"
#include "common_util.h"
#include "tpu_defs.h"
#include "kernel_module_data.h"

#define RANDOM_TEST

#define  ONE_G_OFFSET (1*1024*1024*1024)
using namespace std;
#ifdef RANDOM_TEST
#include <time.h>
#endif

static inline const char* dtype_str(data_type_t data_type) {
    const char* dtype="";
    switch (data_type) {
    case DT_FP32:    dtype = "F32";  break;
    case DT_UINT32:  dtype = "U32";  break;
    case DT_INT32:   dtype = "I32";  break;
    case DT_FP16:    dtype = "F16";  break;
    case DT_BFP16:   dtype = "B16";  break;
    case DT_INT16:   dtype = "II6";  break;
    case DT_UINT16:  dtype = "U16";  break;
    case DT_INT8:    dtype = "I8";   break;
    case DT_UINT8:   dtype = "U8";   break;
    default:
      break;
    }
    return dtype;
}

static inline int dtype_size(data_type_t data_type) {
    switch (data_type) {
    case DT_FP32:    return 4;  break;
    case DT_UINT32:  return 4;  break;
    case DT_INT32:   return 4;  break;
    case DT_FP16:    return 2;  break;
    case DT_BFP16:   return 2;  break;
    case DT_INT16:   return 2;  break;
    case DT_UINT16:  return 2;  break;
    case DT_INT8:    return 1;   break;
    case DT_UINT8:   return 1;   break;
    default:
      break;
    }
    return 0;
}
static inline int dtype_signed(data_type_t data_type) {
    switch (data_type) {
    case DT_FP32:    return 1;  break;
    case DT_UINT32:  return 0;  break;
    case DT_INT32:   return 1;  break;
    case DT_FP16:    return 1;  break;
    case DT_BFP16:   return 1;  break;
    case DT_INT16:   return 1;  break;
    case DT_UINT16:  return 0;  break;
    case DT_INT8:    return 1;   break;
    case DT_UINT8:   return 0;   break;
    default:
      break;
    }
    return 0;
}

typedef struct {
  int L_row_num;
  int L_col_num;
  int R_col_num;
  int transpose;
  data_type_t L_dtype;
  data_type_t R_dtype;
  data_type_t Y_dtype;
} gemm_param_t;

template<typename T>
void gemm_gen_data(T* data, u32 len) {
  if (typeid(T) == typeid(char) || typeid(T) == typeid(short) || typeid(T) == typeid(int)){
      //数据量比较大时，需要分段生成数据
      if (len > ONE_G_OFFSET){
        u32 sec = ((u64)len + ONE_G_OFFSET - 1) / ONE_G_OFFSET;
        for (u32 i = 0; i < sec; i++) {
          u32 size = (i == (sec - 1)) ? (len - i * ONE_G_OFFSET) : ONE_G_OFFSET;
          T* buf= data + i * ONE_G_OFFSET;
          for (u32 j = 0; j < size; j++) {
            buf[j] = (T)((rand() % (UINT8_MAX + 1)) + INT8_MIN);
          }
        }
      } else {
        for (u32 i = 0; i < len; i++) {
          data[i] = (T)((rand() % (UINT8_MAX + 1)) + INT8_MIN);
      }
    }
  } else {
      for (u32 i = 0; i < len; i++) {
        data[i] = (T)((rand() % (UINT8_MAX + 1)));
    }
  }
}

template<>
void gemm_gen_data(float* data, u32 len) {
  for (u32 i = 0; i < len; i++) {
    data[i] = ((float)rand() / (float)RAND_MAX) * 3.3;
    if (rand() % 2) data[i] = -data[i];
  }
}

void gemm_gen_data(void* data, u32 len, data_type_t dtype) {
  if (dtype == DT_FP32) gemm_gen_data((float*)data, len);
  else if (dtype == DT_INT8 ) gemm_gen_data<char>((char*)data, len);
  else if (dtype == DT_UINT8 ) gemm_gen_data<unsigned char>((unsigned char*)data, len);
  else if (dtype == DT_INT32) gemm_gen_data<int>((int*)data, len);
  else if (dtype == DT_UINT32) gemm_gen_data<u32>((u32*)data, len);
  else if (dtype == DT_UINT16) gemm_gen_data<u16>((u16*)data, len);
  else if (dtype == DT_INT16 ) gemm_gen_data<short>((short*)data, len);
  else {
    float* buffer = new float[len];
    gemm_gen_data(buffer, len);
    for (u32 i = 0; i < len; i++) {
      if (dtype == DT_FP16) {
        ((fp16*)data)[i] = fp32_to_fp16(((fp32*)buffer)[i]);
      } else {
        ((bf16*)data)[i] = fp32_to_bf16(((fp32*)buffer)[i]);
      }
    }
    delete[] buffer;
  }
}

template<typename T, typename M, typename K>
void native_gemm_core(
    const gemm_param_t* param,
    T* L_ptr,
    M* R_ptr,
    K* Y_ptr)
{
  unsigned long long byte_size=sizeof(K) * param->L_row_num * param->R_col_num;
  memset(Y_ptr, 0, byte_size);
  for (unsigned long long kidx = 0; kidx < param->L_col_num; kidx++) {
    M* cur_R = &R_ptr[kidx * param->R_col_num];
    for (unsigned long long ridx = 0; ridx < param->L_row_num; ridx++) {
      K L_val = (K)L_ptr[ridx * param->L_col_num + kidx];
      for (unsigned long long cidx = 0; cidx < param->R_col_num; cidx++) {
        Y_ptr[ridx * param->R_col_num + cidx] += L_val * (K)cur_R[cidx];
      }
    }
  }
}

void convert_to_fp32(void* from, float* dst, u32 len, data_type_t dtype) {
    if (dtype == DT_FP16) {
        for (u32 i = 0; i < len; i++) {
            dst[i] = fp16_to_fp32(((fp16*)from)[i]).fval;
        }
    } else if (dtype == DT_BFP16) {
        for (u32 i = 0; i < len; ++i) {
            dst[i] = bf16_to_fp32(((bf16*)from)[i]).fval;
        }
    }
}

inline static void saturate_to(int* src_ptr, void* dst_ptr, int len, data_type_t dtype) {
  int satu_max = (dtype_size(dtype) == 1) ? (dtype_signed(dtype) ? 127 : 255) : (dtype_signed(dtype) ? 32767 : 65535);
  int satu_min = dtype_size(dtype) == 1 ? (dtype_signed(dtype) ? -128 : 0) : (dtype_signed(dtype) ? -32768 : 0);
  for (int i = 0; i < len; i++) {
    int temp = src_ptr[i] > satu_max ? satu_max : src_ptr[i];
    temp = temp < satu_min ? satu_min : temp;
    memcpy((u8*)dst_ptr + i * dtype_size(dtype), &temp, dtype_size(dtype));
  }
}

void mm_to_int(void* from, int* dst, u64 len, data_type_t dtype) {
  if (dtype == DT_INT8) {
    for (u64 i = 0; i < len; i++) {
      dst[i] = ((signed char*)from)[i];
    }
  } else if (dtype == DT_UINT8) {
    for (u64 i = 0; i < len; i++) {
      dst[i] = ((unsigned char*)from)[i];
    }
  } else if (dtype == DT_INT16) {
    for (u64 i = 0; i < len; i++) {
      dst[i] = ((short*)from)[i];
    }
  } else if (dtype == DT_UINT16) {
    for (u64 i = 0; i < len; i++) {
      dst[i] = ((u16*)from)[i];
    }
  } else if (dtype == DT_UINT32){
    for (u64 i = 0; i < len; i++) {
      dst[i] = ((u32*)from)[i];
    }
  } else {
    for (u64 i = 0; i < len; i++) {
      dst[i] = ((int*)from)[i];
    }
  }
}

void must_be_in(int out_dtype, const std::vector<int>& support_dtypes){
    for(auto d: support_dtypes){
        if(d == out_dtype) return;
    }
    cout<<"Only support out_dtype in { ";
    for(auto d: support_dtypes){
        cout<<dtype_str((data_type_t)d)<<"("<<d<<"), ";
    }
    cout << "}, but current out_dtype="<<dtype_str((data_type_t)out_dtype)<<"("<<out_dtype<<")"<<endl;
    exit(-1);
}

void check_dtype(int in_dtype, int out_dtype) {
    if (in_dtype == DT_FP32) {
        must_be_in(out_dtype, {DT_FP32});
        if(out_dtype != DT_FP32) {
            printf("Only support out_dtype=FP32(%d) when in_dtype=FP32(%d)", DT_FP32, DT_FP32);
            exit(-1);
        }
    } else if (in_dtype == DT_BFP16 || in_dtype == DT_FP16) {
        if(out_dtype != DT_FP32 && out_dtype != in_dtype) {
            printf("Only support out_dtype=FP32(%d) or out_dtype=in_dtype when in_dtype=%s(%d)",
                    DT_FP32, dtype_str((data_type_t)in_dtype), in_dtype);
            exit(-1);
        }
    } else if (in_dtype == DT_INT8) {
        must_be_in(out_dtype, {DT_FP32, DT_INT32, DT_INT16, DT_INT8});
    } else if(in_dtype == DT_UINT8) {
        must_be_in(out_dtype, {DT_FP32, DT_UINT32, DT_UINT16, DT_UINT8});
    } else if(in_dtype == DT_UINT16 || in_dtype == DT_UINT16) {
        must_be_in(out_dtype, {DT_INT32, DT_UINT32});
    } else {
        printf("Not support in_dype=%s(%d)\n", dtype_str((data_type_t)in_dtype), in_dtype);
        exit(-1);
    }
}

bool MallocWrap(bm_handle_t& bm_handle, bm_device_mem_t* dev_mem, unsigned long long* host_mem, u32 size) {
  bm_status_t status = bm_malloc_device_byte(bm_handle, dev_mem, size);
  assert(BM_SUCCESS == status);
#ifdef SOC_MODE
  status = bm_mem_mmap_device_mem(bm_handle, dev_mem, host_mem);
  assert(BM_SUCCESS == status);
#else
  *host_mem = (unsigned long long)malloc(size);
#endif
  return BM_SUCCESS == status;
}

void FreeWrap(bm_handle_t& bm_handle, bm_device_mem_t* dev_mem, void* host_mem) {
#ifdef SOC_MODE
  bm_status_t status = bm_mem_unmap_device_mem(bm_handle, host_mem,
                                               bm_mem_get_device_size(*dev_mem));
  assert(BM_SUCCESS == status);
#else
  free(host_mem);
#endif
  bm_free_device(bm_handle, *dev_mem);
}

inline void MemcpyS2D(bm_handle_t& bm_handle,
                      bm_device_mem_t* dev_mem,
                      void* host_mem,
                      u32 size,
                      unsigned int offset = 0) {
  if (size == 0) return;
#ifdef SOC_MODE
  bm_mem_flush_partial_device_mem(bm_handle, dev_mem, offset, size);
#else
  bm_memcpy_s2d_partial_offset(bm_handle, *dev_mem, (int8_t*)host_mem + offset, size, offset);
#endif
}

inline void MemcpyD2S(bm_handle_t& bm_handle,
                      bm_device_mem_t* dev_mem,
                      void* host_mem,
                      u64 size,
                      unsigned int offset = 0) {
  if (size == 0) return;
#ifdef SOC_MODE
  bm_mem_invalidate_partial_device_mem(bm_handle, dev_mem, offset, size);
#else
  bm_memcpy_d2s_partial_offset(bm_handle, (int8_t*)host_mem + offset, *dev_mem, size, offset);
#endif
}

bm_status_t test_gemm(int L_row, int L_col, int R_col, int in_dtype, int out_dtype, int compare) {
    bm_handle_t handle;
    bm_status_t ret = BM_SUCCESS;

    ret = bm_dev_request(&handle, 0);
    if (BM_SUCCESS != ret) {
        printf("request dev failed\n");
        return BM_ERR_FAILURE;
    }
    char *blob_L, *blob_R, *blob_Y, *blob_R_trans;
    gemm_param_t param;
    param.transpose = 0;
    param.L_row_num = L_row;
    param.L_col_num = L_col;
    param.R_col_num = R_col;
    param.L_dtype = (data_type_t)in_dtype;
    param.R_dtype = (data_type_t)in_dtype;
    param.Y_dtype = (data_type_t)out_dtype;

    printf("L_row=%d, ", param.L_row_num);
    printf("L_col=%d, ", param.L_col_num);
    printf("R_col=%d, ", param.R_col_num);
    printf("L=%s, ", dtype_str(param.L_dtype));
    printf("R=%s, ", dtype_str(param.R_dtype));
    printf("Y=%s, ", dtype_str(param.Y_dtype));

    bm_device_mem_t L_dev_mem;
    MallocWrap(handle, &L_dev_mem, (unsigned long long*)&blob_L, param.L_row_num * param.L_col_num * dtype_size(param.L_dtype));
    if(compare) gemm_gen_data(blob_L, param.L_row_num * param.L_col_num, param.L_dtype);
    MemcpyS2D(handle, &L_dev_mem, blob_L, param.L_row_num * param.L_col_num * dtype_size(param.L_dtype));

    bm_device_mem_t R_dev_mem;
    MallocWrap(handle, &R_dev_mem, (unsigned long long*)&blob_R,
        param.L_col_num * param.R_col_num * dtype_size(param.L_dtype));
    if(compare) gemm_gen_data(blob_R, param.L_col_num * param.R_col_num, param.R_dtype);
    MemcpyS2D(handle, &R_dev_mem, blob_R, param.L_col_num * param.R_col_num * dtype_size(param.L_dtype));

    bm_device_mem_t Y_dev_mem;
    MallocWrap(handle, &Y_dev_mem, (unsigned long long*)&blob_Y,
               param.L_row_num * param.R_col_num * dtype_size(param.Y_dtype));

    bm_profile_t start, end;
    memset(&start, 0, sizeof(start));
    memset(&end, 0, sizeof(end));

    tpu_kernel_api_gemm_t api;
    api.L_addr = bm_mem_get_device_addr(L_dev_mem);
    api.R_addr = bm_mem_get_device_addr(R_dev_mem);
    api.Y_addr = bm_mem_get_device_addr(Y_dev_mem);
    api.transpose = param.transpose;
    api.L_col_num = param.L_col_num;
    api.L_row_num = param.L_row_num;
    api.R_col_num = param.R_col_num;
    api.L_dtype = param.L_dtype;
    api.R_dtype = param.R_dtype;
    api.Y_dtype = param.Y_dtype;

    // dynamic_load
    tpu_kernel_module_t tpu_module;
    tpu_kernel_function_t func_id;
    const unsigned int *p = kernel_module_data;
    size_t length = sizeof(kernel_module_data);
    // Load device module
    tpu_module = tpu_kernel_load_module(handle, (const char *)p, length);
    func_id = tpu_kernel_get_function(handle, tpu_module, "tpu_kernel_api_gemm");

    for(int i = 0; i < 2; i++) {
      bm_get_profile(handle, &start);
      tpu_kernel_launch(handle, func_id, &api, sizeof(api));
      bm_get_profile(handle, &end);
      bm_thread_sync(handle);
    }


    size_t npu_time = end.tpu_process_time - start.tpu_process_time;
    MemcpyD2S(handle, &Y_dev_mem, blob_Y, param.L_row_num * param.R_col_num * dtype_size(param.Y_dtype));

    if(compare){
    int diff = 0;
    if (param.L_dtype == DT_FP32) {
        float* blob_Y_ref = new float[param.L_row_num * param.R_col_num * dtype_size(param.Y_dtype)];
        native_gemm_core<float, float, float>(&param, (float*)blob_L, (float*)blob_R, (float*)blob_Y_ref);

        diff = sg_array_cmp_float((float*)blob_Y_ref, (float*)blob_Y,
                                    param.L_row_num * param.R_col_num,
                                    "sgdnn fp32 ret", 1e-2);
        if (diff) ret = BM_ERR_DATA;
        delete[] blob_Y_ref;
    } else if (param.L_dtype == DT_FP16 || param.L_dtype == DT_BFP16) {
        float* L_fp32 = new float[param.L_row_num * param.L_col_num];
        float* R_fp32 = new float[param.L_col_num * param.R_col_num];
        convert_to_fp32(blob_L, L_fp32, param.L_row_num * param.L_col_num, param.L_dtype);
        convert_to_fp32(blob_R, R_fp32, param.L_col_num * param.R_col_num, param.R_dtype);
        float* Y_fp32_ref = new float[param.L_row_num * param.R_col_num];
        float* Y_fp32_got = nullptr;
        if (param.Y_dtype != DT_FP32) {
            Y_fp32_got = new float[param.L_row_num * param.R_col_num];
            convert_to_fp32(blob_Y, Y_fp32_got, param.L_row_num * param.R_col_num, param.Y_dtype);
        } else {
            Y_fp32_got = (float*)blob_Y;
        }
        native_gemm_core<float, float, float>(&param, L_fp32, R_fp32, Y_fp32_ref);

        diff = sg_array_cmp_float((float*)Y_fp32_ref, (float*)Y_fp32_got,
                                    param.L_row_num * param.R_col_num,
                                    "sgdnn f16 ret", 1e-2);
        if (diff) ret = BM_ERR_DATA;

        delete[] L_fp32;
        delete[] R_fp32;
        delete[] Y_fp32_ref;
        if (param.Y_dtype != DT_FP32) delete[] Y_fp32_got;
    } else if (param.L_dtype == DT_INT32 || param.L_dtype == DT_UINT32) {
        char* Y_mid = new char[param.L_row_num * param.R_col_num * sizeof(long long)];
        void* Y_ref = malloc(param.L_row_num * param.R_col_num * dtype_size(param.Y_dtype));
        if (dtype_signed(param.L_dtype)) {
            native_gemm_core<int, int, s64>(&param, (int *)blob_L, (int *)blob_R, (s64 *)Y_mid);
            for (u64 j = 0; j < (u64)param.L_row_num * (u64)param.R_col_num; j++){
                if (((s64*)Y_mid)[j] > INT32_MAX) ((int*)Y_ref)[j] = INT32_MAX;
                else if (((s64*)Y_mid)[j] < INT32_MIN) ((int*)Y_ref)[j] = INT32_MIN;
                else ((int*)Y_ref)[j] = ((s64*)Y_mid)[j];
            }
        } else {
            native_gemm_core<u32, u32, u64>(&param, (u32 *)blob_L, (u32 *)blob_R, (u64 *)Y_mid);
            for (u64 j = 0; j < (u64)param.L_row_num * (u64)param.R_col_num; j++){
                if (((u64*)Y_mid)[j] > UINT32_MAX) ((u32*)Y_ref)[j] = UINT32_MAX;
                else ((u32*)Y_ref)[j] = ((u64*)Y_mid)[j];
            }
        }

        diff = sg_array_cmp_int<int>((int*)Y_ref, (int*)blob_Y, param.L_row_num * param.R_col_num, dtype_signed(param.Y_dtype)? "int32 cmp":"uint32 cmp", 0);
        delete [] Y_mid;
        free(Y_ref);
        if (diff) ret = BM_ERR_DATA;
    } else  if (param.L_dtype == DT_INT16 || param.L_dtype == DT_UINT16) {
        void* Y_ref = malloc(param.L_row_num * param.R_col_num * dtype_size(param.Y_dtype));
        if (dtype_signed(param.L_dtype)) {
            native_gemm_core<short, short, int>(&param, (short *)blob_L, (short *)blob_R, (int *)Y_ref);
        } else {
            native_gemm_core<u16, u16, u32>(&param, (u16 *)blob_L, (u16 *)blob_R, (u32 *)Y_ref);
        }

        diff = sg_array_cmp_int<int>((int*)Y_ref, (int*)blob_Y, param.L_row_num * param.R_col_num, dtype_signed(param.Y_dtype)? "int32 cmp":"uint32 cmp", 0);
        free(Y_ref);
        if (diff) ret = BM_ERR_DATA;
    } else if ((param.L_dtype == DT_INT8 || param.L_dtype == DT_UINT8)
                && dtype_size(param.Y_dtype) == 4) {
        void* Y_ref = malloc(param.L_row_num * param.R_col_num * dtype_size(param.Y_dtype));
        if (param.Y_dtype == DT_INT32 || param.Y_dtype == DT_UINT32) {
          if (dtype_signed(param.L_dtype)) {
              native_gemm_core<s8, s8, s32>(&param, (s8 *)blob_L, (s8 *)blob_R, (s32 *)Y_ref);
          } else {
              native_gemm_core<u8, u8, u32>(&param, (u8 *)blob_L, (u8 *)blob_R, (u32 *)Y_ref);
          }

          diff = sg_array_cmp_int<int>((int*)Y_ref, (int*)blob_Y, param.L_row_num * param.R_col_num, dtype_signed(param.Y_dtype)? "int32 cmp":"uint32 cmp", 0);
        } else {
          //special case for hik
          if (dtype_signed(param.L_dtype))
              native_gemm_core<s8, s8, s32>(&param, (s8 *)blob_L, (s8 *)blob_R, (s32 *)Y_ref);
          else if (!dtype_signed(param.L_dtype) && param.Y_dtype == DT_FP32) {
              native_gemm_core<u8, u8, s32>(&param, (u8 *)blob_L, (u8 *)blob_R, (s32 *)Y_ref);
          }
          //convert to fp32 for cpu ref
          for (int i = 0; i < param.L_row_num * param.R_col_num; i++)
            *((float *)Y_ref + i) = (float)(*((int *)Y_ref + i));
          diff = sg_array_cmp_float((float*)Y_ref, (float*)blob_Y,
                                    param.L_row_num * param.R_col_num,
                                    "sgdnn fp32 cmp", 1e-2);
        }
        free(Y_ref);
        if (diff) ret = BM_ERR_DATA;

    } else {
        char* Y_ref = new char[param.L_row_num * param.R_col_num * dtype_size(param.Y_dtype)];
        int* L_int = new int[param.L_row_num * param.L_col_num];
        int* R_int = new int[param.L_col_num * param.R_col_num];
        int* Y_int = new int[param.L_row_num * param.R_col_num];
        mm_to_int(blob_L, L_int, param.L_row_num * param.L_col_num, param.L_dtype);
        mm_to_int(blob_R, R_int, param.L_col_num * param.R_col_num, param.R_dtype);
        native_gemm_core<int, int, int>(&param, L_int, R_int, Y_int);
        if (dtype_size(param.Y_dtype) == 1 || dtype_size(param.Y_dtype) == 2) {
            for (u64 i = 0; i < (u64)param.L_row_num * (u64)param.R_col_num; i++) {
                saturate_to(&Y_int[i], Y_ref + i * dtype_size(param.Y_dtype), 1, param.Y_dtype);
            }
        }

        if (dtype_size(param.Y_dtype) == 1) {
            diff = sg_array_cmp_int<char>(Y_ref, blob_Y, param.L_row_num * param.R_col_num, dtype_signed(param.Y_dtype)? "int8 cmp":"uint8 cmp", 0);
        } else if (dtype_size(param.Y_dtype) == 2){
            diff = sg_array_cmp_int<short>((short*)Y_ref, (short*)blob_Y, param.L_row_num * param.R_col_num, dtype_signed(param.Y_dtype)? "int16 cmp":"uint16 cmp", 0);
        }
        if (diff) ret = BM_ERR_DATA;
        delete[] L_int;
        delete[] R_int;
        delete[] Y_int;
        delete[] Y_ref;
    }
    }

    FreeWrap(handle, &L_dev_mem, blob_L);
    FreeWrap(handle, &R_dev_mem, blob_R);
    FreeWrap(handle, &Y_dev_mem, blob_Y);
      std::cout<<"time="<<npu_time<<"(us) --> ";
    if(!compare) {
      std::cout<<"no_cmp"<<endl;
    } else if (ret != 0) {
      std::cout<<"failed"<<endl;
      exit(-1);
    } else {
      std::cout<<"success"<<endl;
    }
    bm_dev_free(handle);
    return ret;
}

static void user_usage() {
  printf(
      "--L_ROW(-m) xxx   : Left matrix row, default 10\n"
      "--L_COL(-k) xxx   : Left matrix columns, default 10\n"
      "--R_COL(-n) xxx   : Right matrix columns, default 20\n"
      "--idtype(-i) xxx   : input data_type, %d:FP32, %d:FP16, %d:INT8, %d:UINT8, %d:INT16, %d:UINT16, %d:INT32, %d:UINT32, %d:BFP16 default: FP32\n"
      "--odtype(-o) xxx   : output data_type，default: FP32\n"
      "--seed(-s) xxx   : set test seed\n"
      "--compare(-c) xxx   : need compare result, default=1\n", DT_FP32, DT_FP16, DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_UINT32, DT_BFP16);
}

int main(int argc, char *argv[]) {

    int L_row = 10, L_col = 10, R_col = 20;
    int in_dtype = DT_FP32;
    int out_dtype = DT_FP32;
    struct timespec tp;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &tp);
    unsigned int seed = tp.tv_nsec;
    struct option long_options[] = {
      {"L_ROW",   required_argument,    nullptr,  'm'},
      {"L_COL",   required_argument,    nullptr,  'k'},
      {"R_COL",   required_argument,    nullptr,  'n'},
      {"idtype",   required_argument,   nullptr,  'i'},
      {"odtype",   required_argument,   nullptr,  'o'},
      {"seed",    required_argument,    nullptr,  's'},
      {"compare", required_argument,    nullptr,  'c'},
      {"help",    no_argument,          nullptr,  'h'}
    };
    int ch = 0, opt_idx = 0;
    int compare = 1;
    while ((ch = getopt_long(argc, argv, "m:k:n:t:i:o:s:c:h", long_options, &opt_idx)) != -1) {
      switch (ch) {
        case 'm':
          L_row = atoi(optarg);
          break;
        case 'k':
          L_col = atoi(optarg);
          break;
        case 'n':
          R_col = atoi(optarg);
          break;
        case 'i':
          in_dtype = atoi(optarg);
          break;
        case 'o':
          out_dtype = atoi(optarg);
          break;
        case 'c':
          compare = atoi(optarg);
          break;
        case 's':
          seed = atoi(optarg);
          break;
        case 'h':
          user_usage();
          return 0;
      }
    }

    check_dtype(in_dtype, out_dtype);
    srand(seed);

    if (BM_SUCCESS != test_gemm(L_row, L_col, R_col, in_dtype, out_dtype, compare)) {
        return -1;
    }
    return 0;
}
