#include "llm/llmruntime.h"
#include "runtime/miniruntime.h"
#include <mutex>

using namespace minirun;
using namespace llmrun;

#ifdef __cplusplus
extern "C" {
#endif

#define MAX_TENSOR_NUM 64
#define MAX_STAGE_NUM 64
#define MAX_NET_NUM 256

struct C_DeviceMem {
  uint64_t addr;
  unsigned int size;
  unsigned int reserved;
  unsigned int rawflags;
  int dmabuf_fd;
};

struct C_TensorInfo {
  char name[MAX_CHAR_NUM];
  int data_type;
  uint64_t device_addr;
  uint64_t size;
  size_t dims;
  uint64_t shape[MAX_SHAPE_NUM];
};

struct C_StageInfo {
  size_t input_num;
  size_t output_num;
  C_TensorInfo input_tensor[MAX_TENSOR_NUM];
  C_TensorInfo output_tensor[MAX_TENSOR_NUM];
  uint64_t input_tensor_global_addr[MAX_TENSOR_NUM];
  uint64_t output_tensor_global_addr[MAX_TENSOR_NUM];
  bool io_alone;
  uint64_t io_addr;
  uint64_t io_size;
  uint64_t io_offset;
  uint64_t io_global_addr;
  uint64_t neuron_addr;
  uint64_t neuron_size;
  uint64_t neuron_offset;
  C_DeviceMem io_device;
};

struct C_NetInfo {
  char name[MAX_CHAR_NUM];
  size_t stage_num;
  C_StageInfo stages[MAX_STAGE_NUM];
  int addr_mode;
};

struct C_ModelInfo {
  int device_id;
  bm_handle_t bm_handle;
  size_t net_num;
  C_NetInfo nets[MAX_NET_NUM];
  C_DeviceMem neuron_device;
};

struct C_ModelInfo* convert_model_info(struct ModelInfo* model_info_p) {
  static struct C_ModelInfo model_info_c = {};
  model_info_c.device_id = model_info_p->device_id;
  model_info_c.bm_handle = model_info_p->bm_handle;
  model_info_c.net_num = model_info_p->net_num;

  auto convert_device_mem = [](const auto& src, C_DeviceMem& dst) {
    dst.addr = src.u.device.device_addr;
    dst.size = src.size;
    dst.dmabuf_fd = src.u.device.dmabuf_fd;
    dst.reserved = src.u.device.reserved;
    dst.rawflags = src.flags.rawflags;
  };

  convert_device_mem(model_info_p->neuron_device, model_info_c.neuron_device);

  // 转换网络信息
  for (size_t net_idx = 0; net_idx < model_info_p->net_num; net_idx++) {
    auto& net_info = model_info_p->nets[net_idx];
    auto& c_net_info = model_info_c.nets[net_idx];

    // 网络基本信息
    strcpy(c_net_info.name, net_info.name.c_str());
    c_net_info.stage_num = net_info.stage_num;
    c_net_info.addr_mode = net_info.addr_mode;

    // 转换stage信息
    for (size_t stage_idx = 0; stage_idx < net_info.stage_num; stage_idx++) {
      auto& stage = net_info.stages[stage_idx];
      auto& c_stage = c_net_info.stages[stage_idx];

      // 基本信息
      c_stage.input_num = stage.input_tensor.size();
      c_stage.output_num = stage.output_tensor.size();

      // 转换input tensor信息
      for (size_t i = 0; i < stage.input_tensor.size(); i++) {
        auto& tensor = stage.input_tensor[i];
        auto& c_tensor = c_stage.input_tensor[i];

        strcpy(c_tensor.name, tensor.name.c_str());
        c_tensor.data_type = tensor.data_type;
        c_tensor.device_addr = tensor.device_addr;
        c_tensor.size = tensor.size;
        c_tensor.dims = tensor.shape.size();
        for (size_t j = 0; j < c_tensor.dims; j++) {
          c_tensor.shape[j] = tensor.shape[j];
        }

        for (size_t j = 0; j < tensor.shape.size(); j++) {
          c_tensor.shape[j] = tensor.shape[j];
        }
      }

      // 转换output tensor信息
      for (size_t i = 0; i < stage.output_tensor.size(); i++) {
        auto& tensor = stage.output_tensor[i];
        auto& c_tensor = c_stage.output_tensor[i];

        strcpy(c_tensor.name, tensor.name.c_str());
        c_tensor.data_type = tensor.data_type;
        c_tensor.device_addr = tensor.device_addr;
        c_tensor.size = tensor.size;
        c_tensor.dims = tensor.shape.size();
        for (size_t j = 0; j < c_tensor.dims; j++) {
          c_tensor.shape[j] = tensor.shape[j];
        }

        for (size_t j = 0; j < tensor.shape.size(); j++) {
          c_tensor.shape[j] = tensor.shape[j];
        }
      }

      // 转换tensor地址
      for (size_t i = 0; i < stage.input_tensor_global_addr.size(); i++) {
        c_stage.input_tensor_global_addr[i] = stage.input_tensor_global_addr[i];
      }
      for (size_t i = 0; i < stage.output_tensor_global_addr.size(); i++) {
        c_stage.output_tensor_global_addr[i] = stage.output_tensor_global_addr[i];
      }

      // io ctx信息
      c_stage.io_alone = stage.io_alone;
      c_stage.io_addr = stage.io_addr;
      c_stage.io_size = stage.io_size;
      c_stage.io_offset = stage.io_offset;
      c_stage.io_global_addr = stage.io_global_addr;

      c_stage.neuron_addr = stage.neuron_addr;
      c_stage.neuron_size = stage.neuron_size;
      c_stage.neuron_offset = stage.neuron_offset;

      // 转换io_device
      if (stage.io_alone) {
        convert_device_mem(stage.io_device, c_stage.io_device);
      }
    }
  }
  return &model_info_c;
}

// struct ModelInfo* get_model_info_p(const char* filename, int device_id = 0) {
//   static struct ModelInfo model_info =
//       minibmrt::read_bmodel(filename, device_id);
//   return &model_info;
// }

struct ModelInfo* get_model_info_p(const char* filename, int device_id) {
  using Key = std::pair<std::string,int>;
  static std::mutex m;
  static std::map<Key, std::unique_ptr<ModelInfo>> cache;
  Key k{filename, device_id};
  std::lock_guard<std::mutex> lk(m);
  auto it = cache.find(k);
  if (it == cache.end()) {
    auto mi = std::make_unique<ModelInfo>(minibmrt::read_bmodel(filename, device_id));
    it = cache.emplace(k, std::move(mi)).first;
  }
  return it->second.get();
}

// struct ModelInfo* get_model_info_p(const char* filename, int device_id = 0) {
//   struct ModelInfo* model_info =
//       new ModelInfo(minibmrt::read_bmodel(filename, device_id));
//   return model_info;
// }

// void free_model_info_p(struct ModelInfo* model_info) {
//   if (model_info) delete model_info;
// }

int find_net_num(struct ModelInfo* model_info_p, const char* net_name) {
  std::string name(net_name);
  auto it = model_info_p->net_name_to_index.find(name);
  if (it != model_info_p->net_name_to_index.end()) {
    return it->second;
  } else {
    return -1;
  }
}

struct C_DeviceMem untool_malloc_device_byte(bm_handle_t bm_handle, size_t bytes) {
  bm_device_mem_t dev_mem;
  bm_status_t status = bm_malloc_device_byte(bm_handle, &dev_mem, bytes);
  assert(BM_SUCCESS == status);
  u64 addr = bm_mem_get_device_addr(dev_mem);
  struct C_DeviceMem c_dev_mem;
  c_dev_mem.addr = addr;
  c_dev_mem.size = bytes;
  c_dev_mem.dmabuf_fd = dev_mem.u.device.dmabuf_fd;
  c_dev_mem.reserved = dev_mem.u.device.reserved;
  c_dev_mem.rawflags = dev_mem.flags.rawflags;
  return c_dev_mem;
}

void untool_memcpy_s2d(bm_handle_t bm_handle, struct C_DeviceMem c_dev_mem, void* src) {
  bm_device_mem_t dst = convert_to_device_mem(c_dev_mem.addr, c_dev_mem.size,
                                        c_dev_mem.dmabuf_fd, c_dev_mem.reserved,
                                        c_dev_mem.rawflags);
  bm_status_t status = bm_memcpy_s2d(bm_handle, dst, src);
  assert(BM_SUCCESS == status);
}

void untool_memcpy_d2s(bm_handle_t bm_handle, void* dst, struct C_DeviceMem c_dev_mem) {
  bm_device_mem_t src = convert_to_device_mem(c_dev_mem.addr, c_dev_mem.size,
                                        c_dev_mem.dmabuf_fd, c_dev_mem.reserved,
                                        c_dev_mem.rawflags);
  bm_status_t status = bm_memcpy_d2s(bm_handle, dst, src);
  assert(BM_SUCCESS == status);
}

#ifdef __cplusplus
}
#endif
