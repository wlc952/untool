#ifndef __MINI_RUNTIME2_H__
#define __MINI_RUNTIME2_H__

#include <string>
#include <vector>

#include "runtime/minibmrt.h"
#include "runtime/minitensor.h"

namespace minirun {
using namespace minibmrt;
using namespace minitensor;

struct UnRuntime {
  bm_handle_t bm_handle;                 // 模型句柄
  int device_id;                         // 设备ID
  ModelInfo model_info;                  // 模型信息
  size_t cur_net_idx;                    // 当前网络索引
  size_t cur_stage_idx;                  // 当前阶段索引
  std::vector<untensor> input_tensors;   // 输入张量
  std::vector<untensor> output_tensors;  // 输出张量
};

void unruntime_set_io_tensors(int device_id, bm_handle_t bm_handle,
                              bm_device_mem_t &io_device, StageInfo &stage_info,
                              std::vector<untensor> &input_tensors,
                              std::vector<untensor> &output_tensors) {
  // 初始化输入tensor
  for (size_t i = 0; i < stage_info.input_tensor.size(); i++) {
    auto &tensor_info = stage_info.input_tensor[i];
    auto tensor = untensor_create();
    strncpy(tensor->name, tensor_info.name.c_str(), MAX_CHAR_NUM - 1);
    tensor->name[MAX_CHAR_NUM - 1] = '\0';
    tensor->dims = tensor_info.shape.size();
    for (size_t j = 0; j < tensor->dims && j < MAX_SHAPE_NUM; j++) {
      tensor->shape[j] = tensor_info.shape[j];
    }
    tensor->size = tensor_info.size;
    tensor->dtype = tensor_info.data_type;
    tensor->device_id = device_id;
    tensor->bm_handle = bm_handle;
    tensor->is_in_device = false;
    tensor->addr = stage_info.input_tensor_global_addr[i];
    tensor->device_start = io_device.u.device.device_addr;
    tensor->device_size = io_device.size;
    tensor->dmabuf_fd = io_device.u.device.dmabuf_fd;
    tensor->reserved = io_device.u.device.reserved;
    tensor->rawflags = io_device.flags.rawflags;
    tensor->offset = tensor->addr - tensor->device_start;
    input_tensors.emplace_back(tensor);
  }

  // 初始化输出tensor
  for (size_t i = 0; i < stage_info.output_tensor.size(); i++) {
    auto &tensor_info = stage_info.output_tensor[i];
    auto tensor = untensor_create();
    strncpy(tensor->name, tensor_info.name.c_str(), MAX_CHAR_NUM - 1);
    tensor->name[MAX_CHAR_NUM - 1] = '\0';
    tensor->dims = tensor_info.shape.size();
    for (size_t j = 0; j < tensor->dims && j < MAX_SHAPE_NUM; j++) {
      tensor->shape[j] = tensor_info.shape[j];
    }
    tensor->size = tensor_info.size;
    tensor->dtype = tensor_info.data_type;
    tensor->device_id = device_id;
    tensor->bm_handle = bm_handle;
    tensor->is_in_device = true;
    tensor->addr = stage_info.output_tensor_global_addr[i];
    tensor->device_start = io_device.u.device.device_addr;
    tensor->device_size = io_device.size;
    tensor->dmabuf_fd = io_device.u.device.dmabuf_fd;
    tensor->reserved = io_device.u.device.reserved;
    tensor->rawflags = io_device.flags.rawflags;
    tensor->offset = tensor->addr - tensor->device_start;
    output_tensors.emplace_back(tensor);
  }
}

void unruntime_free_tensor_vector(std::vector<untensor> &tensors) {
  if (tensors.empty()) return;
  for (size_t i = 0; i < tensors.size(); i++) {
    untensor_destroy(tensors[i]);
  }
  tensors.clear();
}

#ifdef __cplusplus
extern "C" {
#endif

typedef struct UnRuntime *unruntime;

unruntime unruntime_init(const char *bmodel_path, int device_id);
size_t unruntime_get_net_num(unruntime runtime, const char *net_name);
size_t unruntime_get_io_count(unruntime runtime, char io_type);
untensor unruntime_get_io_tensor(unruntime runtime, char io_type,
                                 size_t tensor_idx);
void unruntime_set_net_stage(unruntime runtime, size_t net_idx,
                             size_t stage_idx);
void unruntime_set_input_s2d(unruntime runtime, size_t tensor_idx, void *data,
                             size_t size);
void unruntime_set_input_d2d(unruntime runtime, size_t tensor_idx,
                             untensor src_tensor);
void unruntime_run(unruntime runtime, bool output_to_host);
void unruntime_free(unruntime runtime);

unruntime unruntime_init(const char *bmodel_path, int device_id) {
  unruntime runtime = new UnRuntime;

  runtime->model_info = read_bmodel(bmodel_path, device_id);
  runtime->bm_handle = runtime->model_info.bm_handle;
  runtime->device_id = device_id;

  move_to_device(&runtime->model_info);
  compile_io_addr(&runtime->model_info);
  fill_api_info(&runtime->model_info);

  unruntime_set_net_stage(runtime, 0, 0);
  return runtime;
}

void unruntime_set_net_stage(unruntime runtime, size_t net_idx,
                             size_t stage_idx) {
  if (!runtime) return;
  runtime->cur_net_idx = net_idx;
  runtime->cur_stage_idx = stage_idx;

  auto &stage_info = runtime->model_info.nets[net_idx].stages[stage_idx];
  bm_device_mem_t &io_device = stage_info.io_alone
                                   ? stage_info.io_device
                                   : runtime->model_info.neuron_device;
  unruntime_free_tensor_vector(runtime->input_tensors);
  unruntime_free_tensor_vector(runtime->output_tensors);
  unruntime_set_io_tensors(runtime->device_id, runtime->bm_handle, io_device,
                           stage_info, runtime->input_tensors,
                           runtime->output_tensors);
}

size_t unruntime_get_net_num(unruntime runtime, const char *net_name) {
  if (!runtime || !net_name) {
    logerror << "Invalid runtime or net_name" << errorendl;
    return 0;
  }
  std::string name(net_name);
  return runtime->model_info.net_name_to_index[name];
}

untensor unruntime_get_io_tensor(unruntime runtime, char io_type,
                                 size_t tensor_idx) {
  if (!runtime) return nullptr;
  if (io_type == 'i' or io_type == 'I') {
    return runtime->input_tensors[tensor_idx];
  } else if (io_type == 'o' or io_type == 'O') {
    return runtime->output_tensors[tensor_idx];
  } else {
    logerror << "Invalid io_type" << errorendl;
    return nullptr;
  }
}

size_t unruntime_get_io_count(unruntime runtime, char io_type) {
  if (!runtime) return 0;
  return io_type == 'i' or io_type == 'I' ? runtime->input_tensors.size()
                                          : runtime->output_tensors.size();
}

void unruntime_set_input_s2d(unruntime runtime, size_t tensor_idx, void *data,
                             size_t size) {
  auto tensor = runtime->input_tensors[tensor_idx];
  untensor_set_data(tensor, data, size, false);
  untensor_sync(tensor, true, true);
}

void unruntime_set_input_d2d(unruntime runtime, size_t tensor_idx,
                             untensor src_tensor) {
  auto dst_tensor = runtime->input_tensors[tensor_idx];
  untensor_d2d_bytes_offset(runtime->bm_handle, dst_tensor, src_tensor, 0, 0,
                            src_tensor->size);
  dst_tensor->is_in_device = true;
}

void unruntime_run(unruntime runtime, bool output_to_host = true) {
  if (!runtime) {
    logerror << "Invalid runtime" << errorendl;
    return;
  }

  // 确保所有输入数据都在设备上
  for (size_t i = 0; i < runtime->input_tensors.size(); i++) {
    untensor tensor = runtime->input_tensors[i];
    if (!tensor->is_in_device) {
      untensor_sync(tensor, true, true);
    }
  }

  // 运行模型
  run_model(&runtime->model_info, runtime->cur_net_idx, runtime->cur_stage_idx);

  // 将输出数据从设备同步回主机
  if (output_to_host) {
    for (size_t i = 0; i < runtime->output_tensors.size(); i++) {
      untensor tensor = runtime->output_tensors[i];
      untensor_sync(tensor, false, true);
    }
  }
}

void unruntime_free(unruntime runtime) {
  if (!runtime) return;
  // 释放所有tensor资源
  unruntime_free_tensor_vector(runtime->input_tensors);
  unruntime_free_tensor_vector(runtime->output_tensors);
  // 释放模型资源
  free_model(&runtime->model_info);

  delete runtime;
}

#ifdef __cplusplus
}
#endif
}  // namespace minirun
#endif