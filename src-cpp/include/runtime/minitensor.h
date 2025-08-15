#ifndef __MINI_TENSOR_H__
#define __MINI_TENSOR_H__

#include "bmlib_runtime.h"
#include "device/tpu_defs.h"
#include "kernel/tpu_api_protocol.h"
#include "utils/datagen.h"
#include "utils/device.h"
#include "utils/logs.h"

/**
 * UnTensor: 一个用于管理张量数据的类，支持设备内存和主机内存的数据传输
 */
namespace minitensor {
using namespace minilog;

#define MAX_SHAPE_NUM 8
#define MAX_CHAR_NUM 128

#ifdef __cplusplus
extern "C" {
#endif

/**
 * UnTensor结构体定义
 * 用于管理张量数据，支持在主机和设备间传输数据
 */
struct UnTensor {
  // 基本信息
  char name[MAX_CHAR_NUM];   // 张量名称
  int dtype;                 // 数据类型
  size_t size;               // 数据大小(字节)
  size_t dims;               // 维度数
  uint64_t shape[MAX_SHAPE_NUM];  // 形状数组

  // 主机内存相关
  void *data;           // 主机端数据指针
  bool is_malloc_host;  // 是否在主机端分配了内存
  bool is_have_data;    // 是否有有效数据

  // 设备内存相关
  int device_id;          // 设备ID
  bm_handle_t bm_handle;  // 设备句柄
  bool is_in_device;      // 数据是否在设备中
  u64 addr;               // 设备内存地址
  u64 device_start;       // 设备内存起始地址
  u64 device_size;        // 设备内存大小
  u64 offset;             // 偏移量
  int dmabuf_fd;          // DMA缓冲区文件描述符
  uint32_t reserved;      // 保留字段
  uint32_t rawflags;      // 原始标志位

  // 其他字段
  bool user_malloc;       // 是否是用户自行申请的设备内存
};

typedef struct UnTensor *untensor;

// 辅助函数
static size_t get_dtype_size(int dtype) {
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
      return 1;
    default:
      assert(0);
  }
}

// 核心API函数声明

/**
 * 创建一个新的untensor实例
 * @return 新创建的untensor，如果失败则返回NULL
 * @note 请使用untensor_destroy释放内存
 */
untensor untensor_create();

/**
 * 初始化untensor
 * @param tensor 需要初始化的tensor
 */
void untensor_init(untensor tensor);
void untensor_set_device_mem(untensor tensor, bm_device_mem_t device_mem,
                             u64 tensor_offset);

/**
 * 释放主机内存
 * @param tensor 要释放的张量
 */
void untensor_destroy(untensor tensor);
void untensor_free_device(untensor tensor);

void untensor_s2d_bytes(untensor tensor, void *data, size_t size);
void untensor_d2d_bytes_offset(bm_handle_t bm_handle, untensor dst_tensor,
                               untensor src_tensor, size_t dst_offset_bytes,
                               size_t src_offset_bytes, size_t size);

/**
 * 设置张量数据
 * @param tensor 目标张量
 * @param data 数据指针
 * @param size 数据大小
 * @param copy 是否复制数据
 */
void untensor_set_data(untensor tensor, void *data, size_t size,
                       bool copy = true);

/**
 * 在主机和设备之间同步数据
 * @param tensor 要同步的张量
 * @param to_device true表示主机到设备，false表示设备到主机
 * @param force 是否强制同步
 */
void untensor_sync(untensor tensor, bool to_device = true, bool force = true);

/**
 * 显示张量数据
 * @param tensor 要显示的张量
 * @param start 起始位置
 * @param len 长度
 * @param location 显示哪里的数据（d or s)
 */
void untensor_show(untensor tensor, int start = 0, int len = -1,
                   char location = 'd');

/**
 * 将张量中的主机数据保存到文件
 * @param tensor 要保存的张量
 * @param filename 文件名
 * @return 成功返回true，失败返回false
 */
bool untensor_save_data(untensor tensor, const char *filename);

/**
 * 从文件加载数据到张量中
 * @param tensor 目标张量
 * @param filename 文件名
 * @return 成功返回true，失败返回false
 */
bool untensor_load_data(untensor tensor, const char *filename);

// *****************************实现部分**************************** //

untensor untensor_create() {
  untensor t = (untensor)malloc(sizeof(struct UnTensor));
  if (!t) {
    logerror << "Failed to allocate memory for UnTensor" << errorendl;
    return nullptr;
  }
  untensor_init(t);
  return t;
}

void untensor_init(untensor tensor) {
  if (!tensor) return;
  memset(tensor->name, 0, MAX_CHAR_NUM);
  tensor->dtype = 0;
  tensor->dims = 0;
  memset(tensor->shape, 0, sizeof(tensor->shape));
  tensor->size = 0;
  tensor->data = nullptr;
  tensor->is_malloc_host = false;
  tensor->is_have_data = false;
  tensor->device_id = -1;
  tensor->bm_handle = nullptr;
  tensor->is_in_device = false;
  tensor->addr = 0;
  tensor->device_start = 0;
  tensor->device_size = 0;
  tensor->offset = 0;
  tensor->dmabuf_fd = 0;
  tensor->reserved = 0;
  tensor->rawflags = 0;
  tensor->user_malloc = false;
}

untensor untensor_malloc_device(bm_handle_t bm_handle, size_t size) {
  auto tensor = untensor_create();
  bm_device_mem_t device_mem = {};
  bm_malloc_device_byte(bm_handle, &device_mem, size);
  untensor_set_device_mem(tensor, device_mem, 0);
  tensor->bm_handle = bm_handle;
  tensor->device_id = 0;
  tensor->size = tensor->device_size;
  tensor->dtype = BM_BFLOAT16;
  tensor->user_malloc = true;
  return tensor;
}

void untensor_set_device_mem(untensor tensor, bm_device_mem_t device_mem,
                             u64 tensor_offset) {
  if (!tensor) return;
  // tensor->is_in_device = true;
  tensor->device_start = device_mem.u.device.device_addr;
  tensor->device_size = device_mem.size;
  tensor->dmabuf_fd = device_mem.u.device.dmabuf_fd;
  tensor->reserved = device_mem.u.device.reserved;
  tensor->rawflags = device_mem.flags.rawflags;
  tensor->offset = tensor_offset;
  tensor->addr = tensor->device_start + tensor_offset;
}

void untensor_set_device_mem_by_addr(untensor tensor,
                                     bm_device_mem_t device_mem,
                                     u64 tensor_addr) {
  if (!tensor) return;
  // tensor->is_in_device = true;
  tensor->device_start = device_mem.u.device.device_addr;
  tensor->device_size = device_mem.size;
  tensor->dmabuf_fd = device_mem.u.device.dmabuf_fd;
  tensor->reserved = device_mem.u.device.reserved;
  tensor->rawflags = device_mem.flags.rawflags;
  tensor->addr = tensor_addr;
  tensor->offset = tensor_addr - tensor->device_start;
}

void untensor_destroy(untensor tensor) {
  if (!tensor) return;
  if (tensor->is_malloc_host && tensor->data) {
    free(tensor->data);
    tensor->data = nullptr;
  }
  free(tensor);
  tensor = nullptr;
}

void untensor_free_device(untensor tensor) {
  if (!tensor) return;
  if (tensor->user_malloc) {
    auto bm_handle = tensor->bm_handle;
    auto device_mem = convert_to_device_mem(
        tensor->device_start, tensor->device_size, tensor->dmabuf_fd,
        tensor->reserved, tensor->rawflags);
    bm_free_device(bm_handle, device_mem);
  }
  untensor_destroy(tensor);
}

void untensor_set_data(untensor tensor, void *data, size_t size, bool copy) {
  if (!tensor || !data) {
    logerror << "Invalid tensor or data pointer" << errorendl;
    return;
  }

  if (size != tensor->size) {
    logerror << "Size mismatch" << errorendl;
    return;
  }

  if (copy) {
    if (!tensor->is_malloc_host) {
      tensor->data = malloc(size);
      if (!tensor->data) {
        logerror << "Failed to allocate host memory" << errorendl;
        return;
      }
      tensor->is_malloc_host = true;
    }
    memcpy(tensor->data, data, size);
  } else {
    if (tensor->is_malloc_host) {
      free(tensor->data);
      tensor->is_malloc_host = false;
    }
    tensor->data = data;
  }
  tensor->is_have_data = true;
}

void untensor_sync(untensor tensor, bool to_device, bool force) {
  if (!tensor) {
    logerror << "Invalid tensor" << errorendl;
    return;
  }

  if (to_device) {
    if (tensor->is_in_device && !force) return;
    if (!tensor->is_have_data) {
      logerror << "No host data to sync to device" << errorendl;
      return;
    }
    auto device_mem = convert_to_device_mem(
        tensor->device_start, tensor->device_size, tensor->dmabuf_fd,
        tensor->reserved, tensor->rawflags);
    bm_memcpy_s2d_partial_offset(tensor->bm_handle, device_mem, tensor->data,
                                 tensor->size, tensor->offset);
    tensor->is_in_device = true;
  } else {
    if (tensor->is_have_data && !force) return;
    if (!tensor->is_in_device) {
      logerror << "No device data to sync to host" << errorendl;
      return;
    }

    if (!tensor->is_malloc_host) {
      tensor->data = malloc(tensor->size);
      if (!tensor->data) {
        logerror << "Failed to allocate host memory" << errorendl;
        return;
      }
      tensor->is_malloc_host = true;
    }

    auto device_mem = convert_to_device_mem(
        tensor->device_start, tensor->device_size, tensor->dmabuf_fd,
        tensor->reserved, tensor->rawflags);
    bm_memcpy_d2s_partial_offset(tensor->bm_handle, tensor->data, device_mem,
                                 tensor->size, tensor->offset);
    tensor->is_have_data = true;
  }
}

void untensor_show(untensor tensor, int start, int len, char location) {
  if (!tensor) {
    logerror << "Invalid tensor" << errorendl;
    return;
  }

  if (location == 'd' or location == 'D') {
    if (!tensor->is_in_device) {
      logerror << "No device data to show" << errorendl;
      return;
    }

    void *temp_data = malloc(tensor->size);
    if (!temp_data) {
      logerror << "Failed to allocate temporary buffer" << errorendl;
      return;
    }

    auto device_mem = convert_to_device_mem(
        tensor->device_start, tensor->device_size, tensor->dmabuf_fd,
        tensor->reserved, tensor->rawflags);
    bm_memcpy_d2s_partial_offset(tensor->bm_handle, temp_data, device_mem,
                                 tensor->size, tensor->offset);

    if (len < 0) len = tensor->size / get_dtype_size(tensor->dtype);
    // logdebug << "len: "<<len<< " size: "<<tensor->size<<" dtype_size:
    // "<<get_dtype_size(tensor->dtype)<<debugendl;
    print_data_by_fp32(temp_data, tensor->size, tensor->dtype, start, len);
    free(temp_data);
  } else if (location == 's' or location == 'S') {
    if (!tensor->is_have_data) {
      logerror << "No host data to show" << errorendl;
      return;
    }
    if (len < 0) len = tensor->size / get_dtype_size(tensor->dtype);
    // logdebug << "len: "<<len<< " size: "<<tensor->size<<" dtype:
    // "<<get_dtype_size(tensor->dtype)<<debugendl;
    print_data_by_fp32(tensor->data, tensor->size, tensor->dtype, start, len);
  } else {
    logerror << "Invalid location" << errorendl;
  }
}

bool untensor_save_data(untensor tensor, const char *filename) {
  if (!tensor || !filename) {
    logerror << "Invalid tensor or filename" << errorendl;
    return false;
  }

  // 确保主机端有数据
  if (!tensor->is_have_data) {
    if (tensor->is_in_device) {
      // 如果设备上有数据，先同步到主机
      untensor_sync(tensor, false, true);
    } else {
      logerror << "No data available to save" << errorendl;
      return false;
    }
  }

  FILE *fp = fopen(filename, "wb");
  if (!fp) {
    logerror << "Failed to open file for writing: " << filename << errorendl;
    return false;
  }

  // 首先写入元数据，检查每次写入的返回值
  if (fwrite(&tensor->dtype, sizeof(int), 1, fp) != 1) {
    logerror << "Failed to write tensor dtype" << errorendl;
    fclose(fp);
    return false;
  }

  if (fwrite(&tensor->dims, sizeof(size_t), 1, fp) != 1) {
    logerror << "Failed to write tensor dims" << errorendl;
    fclose(fp);
    return false;
  }

  if (fwrite(tensor->shape, sizeof(uint64_t), MAX_SHAPE_NUM, fp) != MAX_SHAPE_NUM) {
    logerror << "Failed to write tensor shape" << errorendl;
    fclose(fp);
    return false;
  }

  if (fwrite(&tensor->size, sizeof(size_t), 1, fp) != 1) {
    logerror << "Failed to write tensor size" << errorendl;
    fclose(fp);
    return false;
  }

  // 然后写入实际数据
  size_t data_written = fwrite(tensor->data, 1, tensor->size, fp);
  fclose(fp);

  if (data_written != tensor->size) {
    logerror << "Failed to write tensor data, wrote " << data_written << " of "
             << tensor->size << " bytes" << errorendl;
    return false;
  }

  loginfo << "Tensor data saved to " << filename << infoendl;
  return true;
}

bool untensor_load_data(untensor tensor, const char *filename) {
  if (!tensor || !filename) {
    logerror << "Invalid tensor or filename" << errorendl;
    return false;
  }

  FILE *fp = fopen(filename, "rb");
  if (!fp) {
    logerror << "Failed to open file for reading: " << filename << errorendl;
    return false;
  }

  // 读取并验证元数据
  int dtype;
  size_t dims;
  uint64_t shape[MAX_SHAPE_NUM];
  size_t size;

  // 逐个检查读取操作
  if (fread(&dtype, sizeof(int), 1, fp) != 1) {
    logerror << "Failed to read tensor dtype" << errorendl;
    fclose(fp);
    return false;
  }

  if (fread(&dims, sizeof(size_t), 1, fp) != 1) {
    logerror << "Failed to read tensor dims" << errorendl;
    fclose(fp);
    return false;
  }

  if (fread(shape, sizeof(uint64_t), MAX_SHAPE_NUM, fp) != MAX_SHAPE_NUM) {
    logerror << "Failed to read tensor shape" << errorendl;
    fclose(fp);
    return false;
  }

  if (fread(&size, sizeof(size_t), 1, fp) != 1) {
    logerror << "Failed to read tensor size" << errorendl;
    fclose(fp);
    return false;
  }

  // 验证文件中的数据与张量维度匹配
  if (tensor->dtype != dtype || tensor->dims != dims || tensor->size != size) {
    logerror << "File tensor metadata does not match target tensor"
             << errorendl;
    fclose(fp);
    return false;
  }

  for (size_t i = 0; i < dims; i++) {
    if (tensor->shape[i] != shape[i]) {
      logerror << "File tensor shape does not match target tensor" << errorendl;
      fclose(fp);
      return false;
    }
  }

  // 分配或验证主机内存
  if (!tensor->is_malloc_host) {
    tensor->data = malloc(tensor->size);
    if (!tensor->data) {
      logerror << "Failed to allocate host memory" << errorendl;
      fclose(fp);
      return false;
    }
    tensor->is_malloc_host = true;
  }

  // 读取数据
  size_t data_read = fread(tensor->data, 1, tensor->size, fp);
  fclose(fp);

  if (data_read != tensor->size) {
    logerror << "Failed to read tensor data, read " << data_read << " of "
             << tensor->size << " bytes" << errorendl;
    return false;
  }

  tensor->is_have_data = true;
  loginfo << "Tensor data loaded from " << filename << infoendl;
  return true;
}

void untensor_d2d_bytes_offset(bm_handle_t bm_handle, untensor dst_tensor,
                               untensor src_tensor, size_t dst_offset_bytes,
                               size_t src_offset_bytes, size_t size) {
  if (!dst_tensor || !src_tensor || !src_tensor->is_in_device) {
    logerror << "[d2d_bytes_offset] Invalid tensor" << errorendl;
    return;
  }
  size_t src_offset = src_tensor->offset + src_offset_bytes;
  size_t dst_offset = dst_tensor->offset + dst_offset_bytes;
  auto dst_mem = convert_to_device_mem(
      dst_tensor->device_start, dst_tensor->device_size, dst_tensor->dmabuf_fd,
      dst_tensor->reserved, dst_tensor->rawflags);
  auto src_mem = convert_to_device_mem(
      src_tensor->device_start, src_tensor->device_size, src_tensor->dmabuf_fd,
      src_tensor->reserved, src_tensor->rawflags);
  bm_memcpy_d2d_byte(bm_handle, dst_mem, dst_offset, src_mem, src_offset, size);
  dst_tensor->is_in_device = true;
}

void untensor_s2d_bytes(untensor tensor, void *data, size_t size) {
  if (!tensor) {
    logerror << "Invalid tensor" << errorendl;
    return;
  }
  untensor_set_data(tensor, data, size, false);
  untensor_sync(tensor, true, true);
}

#ifdef __cplusplus
}
#endif
}  // namespace minitensor
#endif