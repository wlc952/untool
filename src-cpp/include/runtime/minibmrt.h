#ifndef __MINI_BMRT_H__
#define __MINI_BMRT_H__

#include <unordered_map>

#include "bmodel.hpp"
#include "kernel/tpu_kernel_runtime.h"
#include "utils/device.h"
#include "utils/utils.h"

namespace minibmrt {
constexpr size_t DEFAULT_BLOCK_SIZE = 32 * 1024 * 1024;

inline uint64_t align(uint64_t x, uint64_t a) {
  return (x + (a - 1)) & ~(a - 1);
}

struct ApiInfo {
  int32_t api_id;
  std::vector<std::vector<uint8_t>> api_data;
  std::vector<uint32_t> input_addr_offset;
  std::vector<uint32_t> output_addr_offset;
};

struct BinaryInfo {
  uint64_t start;
  uint64_t size;
};

struct CmdGroup {
  uint32_t bdc_num;
  uint32_t gdma_num;
  uint32_t bdc_byte;
  uint32_t gdma_byte;
  BinaryInfo bdc_cmd;
  BinaryInfo gdma_cmd;
};

struct TensorInfo {
  std::string name;
  uint32_t data_type;
  int32_t gmem_stmode;
  uint64_t device_addr;
  uint64_t size;
  std::vector<uint64_t> shape;
  uint32_t mem_type;
  float scale;
  uint32_t cpu_addr;
  uint32_t pad_h;
  int32_t zero_point;
  int32_t hidden;
  int32_t index;
};

struct SubNetInfo {
  ApiInfo api_info;
  int32_t subnet_mode;
  int32_t is_dynamic;
  int32_t subnet_id;
  std::vector<int32_t> next_subnet_ids;
  std::vector<CmdGroup> cmd_group;
  std::vector<TensorInfo> input_tensor;
  std::vector<TensorInfo> output_tensor;
  std::vector<uint64_t> input_tensor_global_addr;
  std::vector<uint64_t> output_tensor_global_addr;
  uint32_t ir_offset;
  uint32_t ir_len;
  uint64_t ir_global_addr;
  uint64_t bdc_offset;
  uint64_t gdma_offset;
};

struct StageInfo {
  ApiInfo api_info;
  std::vector<CmdGroup> cmd_group;
  std::vector<TensorInfo> input_tensor;
  std::vector<TensorInfo> output_tensor;
  std::vector<uint64_t> input_tensor_global_addr;
  std::vector<uint64_t> output_tensor_global_addr;
  // coeff
  BinaryInfo coeff;
  uint64_t coeff_addr;
  uint64_t coeff_size;
  uint64_t coeff_offset;
  // io
  bool io_alone;
  uint64_t io_addr;
  uint64_t io_size;
  uint64_t io_offset;
  uint64_t io_global_addr;
  // ctx
  uint64_t neuron_addr;
  uint64_t neuron_size;
  uint64_t neuron_offset;
  std::vector<uint64_t> ctx_borders;

  bm_device_mem_t io_device;
  sg_device_mem_t coeff_device;
  bm_device_mem_t bdc_cmd_device;
  bm_device_mem_t gdma_cmd_device;
  bm_device_mem_t ir_device;
  BinaryInfo binary_ir;
  size_t subnet_num;
  std::vector<SubNetInfo> subnets;
  int32_t is_dynamic;
};

struct NetInfo {
  std::string name;
  std::vector<StageInfo> stages;
  size_t stage_num;
  int addr_mode;
  std::unordered_map<uint64_t, uint64_t> coeff_start_and_size_map;
  std::unordered_map<int, ApiInfo> stage_api_info_map;
};

struct ModelInfo {
  bmodel::ModelCtx *model_ctx;
  int device_id;
  bm_handle_t bm_handle;
  std::string chip_name;
  BinaryInfo kernel_module;
  uint32_t kernel_func_id;
  uint32_t kernel_func_id_dynamic;
  std::vector<NetInfo> nets;
  size_t net_num;
  TPUKernelRuntime tpu_kernel_runtime;
  uint64_t neuron_size;
  uint64_t neuron_addr;
  bm_device_mem_t neuron_device;
  uint64_t neuron_global_addr;
  std::unordered_map<std::string, size_t> net_name_to_index;
  std::unordered_map<uint64_t, uint64_t> coeff_start_and_size_map;
  std::unordered_map<uint64_t, sg_device_mem_t> coeff_start_and_device_map;
};

static TensorInfo process_tensor(const bmodel::Tensor *tensor);
static CmdGroup process_cmd_group(const bmodel::CmdGroup *cmd_group);
static SubNetInfo process_subnet(const bmodel::SubNet *subnet);
static void set_subnet_cmd_offset(struct StageInfo *stage_info_p);

struct ModelInfo read_bmodel(const char *filename, int device_id = 0);
void set_coeff_map(struct NetInfo *net_info_p);
void combine_coeff_map(struct ModelInfo *model_info_p);
void load_kernel_module(struct ModelInfo *model_info_p);
void malloc_coeff_neuron_on_device_and_set_offset(struct ModelInfo *model_info_p);
void bdc_gdma_to_device(struct ModelInfo *model_info_p);
void ir_to_device(struct ModelInfo *model_info_p);
void coeff_to_device(struct ModelInfo *model_info_p, bool is_huge);
void move_huge_coeff_to_device_serial(struct ModelInfo *model_info_p,
                                      const bmodel::Binary *huge_binary,
                                      sg_device_mem_t device_mem,
                                      size_t default_single_size);
inline uint32_t get_bdc_cmd_len(uint32_t *cmd_buf, u64 start_offset,
                                bool last_cmd);
inline uint32_t get_gdma_cmd_len(u64 start_offset, bool last_cmd);
void convert_gdma_cmd(struct NetInfo *net_info_p, uint32_t *cmd, bool is_last,
                      size_t stage_idx);

                      template <typename InfoType>
void bm1684x_fill_static_api_info(u32 kernel_func_id, InfoType &type_info,
                                  u64 bdc_device_addr, u64 gdma_device_addr) {
  auto &api_info = type_info.api_info;
  u32 input_num = type_info.input_tensor.size();
  u32 output_num = type_info.output_tensor.size();
  u32 cmd_num = type_info.cmd_group.size();

  auto stage_input_tensor = type_info.input_tensor;
  auto stage_output_tensor = type_info.output_tensor;
  u32 api_buffer_size =
      sizeof(int) + (input_num * (sizeof(u64) * 2 + sizeof(u32))) +   // input
      sizeof(int) + (output_num * (sizeof(u64) * 2 + sizeof(u32))) +  // output
      sizeof(u64) * 2 + sizeof(int) +
      (sizeof(int) * 2 + sizeof(u32) * 2) * cmd_num;

  // user + compiled
  api_info.api_id = kernel_func_id;
  api_info.api_data.resize(1);
  api_info.api_data[0].assign(api_buffer_size, 0);
  api_info.input_addr_offset.assign(input_num, 0);
  api_info.output_addr_offset.assign(output_num, 0);
  void *p_api = api_info.api_data[0].data();
  // input global offset process
  *(int *)p_api = input_num;
  p_api = (int *)p_api + 1;

  auto input_tensor_global_addr = type_info.input_tensor_global_addr;
  for (size_t i = 0; i < input_num; ++i) {
    api_info.input_addr_offset.at(i) =
        (uint8_t *)p_api - (uint8_t *)(api_info.api_data.data());
    *(u64 *)p_api = input_tensor_global_addr[i];
    p_api = (u64 *)p_api + 1;
    *(u64 *)p_api = input_tensor_global_addr[i];
    p_api = (u64 *)p_api + 1;
    *(u32 *)p_api = stage_input_tensor[i].size;
    p_api = (u32 *)p_api + 1;
  }

  auto output_tensor_global_addr = type_info.output_tensor_global_addr;
  *(int *)p_api = output_num;
  p_api = (int *)p_api + 1;
  for (size_t i = 0; i < output_num; ++i) {
    api_info.output_addr_offset.at(i) =
        (uint8_t *)p_api - (uint8_t *)(api_info.api_data.data());
    *(u64 *)p_api = output_tensor_global_addr[i];
    p_api = (u64 *)p_api + 1;
    *(u64 *)p_api = output_tensor_global_addr[i];
    p_api = (u64 *)p_api + 1;
    *(u32 *)p_api = stage_output_tensor[i].size;
    p_api = (u32 *)p_api + 1;
  }

  // cmd offset and num
  *(u64 *)p_api = bdc_device_addr;
  p_api = (u64 *)p_api + 1;
  *(u64 *)p_api = gdma_device_addr;
  p_api = (u64 *)p_api + 1;
  size_t cmd_group_size = type_info.cmd_group.size();
  *(int *)p_api = cmd_group_size;
  p_api = (int *)p_api + 1;
  for (size_t i = 0; i < cmd_group_size; i++) {
    *(int *)p_api = type_info.cmd_group[i].bdc_num;
    p_api = (int *)p_api + 1;
    *(int *)p_api = type_info.cmd_group[i].gdma_num;
    p_api = (int *)p_api + 1;
    *(u32 *)p_api = type_info.cmd_group[i].bdc_cmd.size;
    p_api = (u32 *)p_api + 1;
    *(u32 *)p_api = type_info.cmd_group[i].gdma_cmd.size;
    p_api = (u32 *)p_api + 1;
  }
}

void bm1684x_fill_dynamic_api_info(u32 kernel_func_id_dynamic,
                                   StageInfo &stage_info,
                                   SubNetInfo &subnet_info) {
  auto &api_info = subnet_info.api_info;
  u64 compiled_ir_global_addr = subnet_info.ir_global_addr;
  u32 compiled_ir_length = (subnet_info.ir_len + 3) / 4;
  u32 input_num = subnet_info.input_tensor.size();
  u32 output_num = subnet_info.output_tensor.size();
  auto input_addrs = subnet_info.input_tensor_global_addr;
  auto output_addrs = subnet_info.output_tensor_global_addr;

  std::vector<int> input_elem_nums;
  std::vector<int> input_dtype_and_dims;
  std::vector<std::vector<int>> input_shapes;
  input_elem_nums.resize(input_num);
  input_dtype_and_dims.resize(input_num);
  input_shapes.reserve(input_num);
  for (u32 i = 0; i < input_num; ++i) {
    const auto &tensor_shape = subnet_info.input_tensor[i].shape;
    int elem_count = 1;
    for (int dim : tensor_shape) {
      elem_count *= dim;
    }
    input_elem_nums[i] = elem_count;
    input_dtype_and_dims[i] = tensor_shape.size();
    input_dtype_and_dims[i] |= (subnet_info.input_tensor[i].data_type << 16);
    input_shapes.emplace_back(tensor_shape.begin(), tensor_shape.end());
  }

  const u32 BM_MAX_DIMS_NUM = 8;
  const u32 MAX_API_MSG_SIZE = 1016 * sizeof(u32);
  bool get_output_shape = false;
  u64 output_shape_global_addr = 0;
  size_t ctx_num = stage_info.ctx_borders.size();

  u32 api_buffer_size =
      sizeof(u64) + sizeof(u32) +  // compiled_ir addr, length
                                   // input num
      sizeof(u32) +
      //           input_addr    dtype_dims        dim_shape elem_num
      input_num * (sizeof(u64) + sizeof(int) + sizeof(int) * BM_MAX_DIMS_NUM +
                   sizeof(int)) +
      // output num
      sizeof(u32) +
      //           output_addr
      output_num * sizeof(u64) +
      // get_output_shape, global_shape_mem_addr, apd_ctx_start, (ctx_num,
      // apd_ctx_mem_borders, apd_ctx_mem_offset),
      sizeof(u32) + sizeof(u64) + sizeof(u64) +
      (sizeof(u32) + sizeof(u64) * ctx_num * 2) +
      // apd_coeff_mem_offset, apd_io_start, apd_io_mem_offset
      sizeof(u64) + sizeof(u64) + sizeof(u64);

  if (api_buffer_size > MAX_API_MSG_SIZE) {
    // decrease the api buffer size
    for (u32 i = 0; i < input_num; ++i) {
      u32 cur_dim = (u32)(input_dtype_and_dims[i] & 0xFFFF);
      api_buffer_size -= (BM_MAX_DIMS_NUM - cur_dim) * sizeof(int);
    }
  }

  api_info.api_id = kernel_func_id_dynamic;
  api_info.api_data.resize(1);
  api_info.api_data[0].assign(api_buffer_size, 0);
  void *p_api = api_info.api_data[0].data();

  // compiled ir information
  *(u64 *)p_api = compiled_ir_global_addr;
  p_api = (u64 *)p_api + 1;
  *(u32 *)p_api = compiled_ir_length;
  p_api = (u32 *)p_api + 1;

  // input information
  *(u32 *)p_api = input_num;
  p_api = (u32 *)p_api + 1;

  for (u32 i = 0; i < input_num; ++i) {
    *(u64 *)p_api = input_addrs[i];
    p_api = (u64 *)p_api + 1;

    *(u32 *)p_api = input_dtype_and_dims[i];
    p_api = (u32 *)p_api + 1;
    u32 cur_dim = (u32)(input_dtype_and_dims[i] & 0xFFFF);
    for (u32 j = 0; j < cur_dim; j++) {
      *(u32 *)p_api = (u32)input_shapes[i][j];
      p_api = (u32 *)p_api + 1;
    }
    *(u32 *)p_api = input_elem_nums[i];
    p_api = (u32 *)p_api + 1;
  }
  // output information
  *(u32 *)p_api = output_num;
  p_api = (u32 *)p_api + 1;

  for (u32 i = 0; i < output_num; ++i) {
    *(u64 *)p_api = output_addrs[i];
    p_api = (u64 *)p_api + 1;
  }
  // output shape info related
  *(u32 *)p_api = (u32)get_output_shape;
  p_api = (u32 *)p_api + 1;
  *(u64 *)p_api = output_shape_global_addr;
  p_api = (u64 *)p_api + 1;

  // The memory address in cmd gdma need to be offset when append context,here
  // is the offset value.
  *(u64 *)p_api = stage_info.neuron_addr;  // apd_ctx_start
  p_api = (u64 *)p_api + 1;

  *(u32 *)p_api = ctx_num;
  p_api = (u32 *)p_api + 1;

  for (size_t i = 0; i < ctx_num; ++i) {
    *(u64 *)p_api = stage_info.ctx_borders[i];  // apd_ctx_mem_borders
    p_api = (u64 *)p_api + 1;
  }
  for (size_t i = 0; i < ctx_num; ++i) {
    *(u64 *)p_api = stage_info.neuron_offset;  // apd_ctx_mem_offset
    p_api = (u64 *)p_api + 1;
  }

  *(u64 *)p_api = stage_info.coeff_offset;  // apd_coeff_mem_offset;
  p_api = (u64 *)p_api + 1;

  *(u64 *)p_api = stage_info.io_addr;  // apd_io_start
  p_api = (u64 *)p_api + 1;

  *(u64 *)p_api = stage_info.neuron_offset;  // apd_io_mem_offset
  p_api = (u64 *)p_api + 1;
}

#ifdef __cplusplus
extern "C" {
#endif

void run_model(struct ModelInfo *model_info_p, size_t net_idx,
               size_t stage_idx);
void free_model(struct ModelInfo *model_info_p);
void move_to_device(struct ModelInfo *model_info_p);
void compile_io_addr(struct ModelInfo *model_info_p);
void fill_api_info(struct ModelInfo *model_info_p);

void fill_api_info(struct ModelInfo *model_info_p) {
  auto &func_id = model_info_p->kernel_func_id;
  auto &dynamic_func_id = model_info_p->kernel_func_id_dynamic;
  auto net_num = model_info_p->net_num;
  for (size_t net_idx = 0; net_idx < net_num; net_idx++) {
    auto &net_info = model_info_p->nets[net_idx];
    for (size_t stage_idx = 0; stage_idx < net_info.stage_num; stage_idx++) {
      auto &stage_info = net_info.stages[stage_idx];
      auto subnet_num = stage_info.subnet_num;
      if (subnet_num > 1 or stage_info.is_dynamic) {
        for (size_t subnet_idx = 0; subnet_idx < subnet_num; subnet_idx++) {
          auto &subnet_info = stage_info.subnets[subnet_idx];
          if (subnet_info.is_dynamic) {
            bm1684x_fill_dynamic_api_info(dynamic_func_id, stage_info,
                                          subnet_info);
          } else {
            auto bdc_device_addr =
                stage_info.bdc_cmd_device.u.device.device_addr + subnet_info.bdc_offset;
            auto gdma_device_addr =
                stage_info.gdma_cmd_device.u.device.device_addr + subnet_info.gdma_offset;
            bm1684x_fill_static_api_info(func_id, subnet_info, bdc_device_addr,
                                         gdma_device_addr);
          }
        }
      } else {
        auto bdc_device_addr = stage_info.bdc_cmd_device.u.device.device_addr;
        auto gdma_device_addr = stage_info.gdma_cmd_device.u.device.device_addr;
        bm1684x_fill_static_api_info(func_id, stage_info, bdc_device_addr,
                                     gdma_device_addr);
      }
    }
  }
}

void compile_io_addr(ModelInfo *model_info_p) {
  // 定义生成地址向量的lambda，避免重复代码
  auto generate_addrs = [](const auto &tensors, uint64_t offset) {
    std::vector<uint64_t> addrs;
    addrs.reserve(tensors.size());
    for (const auto &tensor : tensors) {
      addrs.emplace_back(tensor.device_addr + offset);
    }
    return addrs;
  };
  // 遍历所有net
  const size_t net_num = model_info_p->net_num;
  for (size_t net_idx = 0; net_idx < net_num; ++net_idx) {
    auto &net = model_info_p->nets[net_idx];  // 使用引用避免拷贝
    // 遍历net_stage
    const size_t stage_num = net.stage_num;
    for (size_t stage_idx = 0; stage_idx < stage_num; ++stage_idx) {
      auto &stage = net.stages[stage_idx];  // 引用当前阶段
      const auto offset = stage.io_offset;  // 复用偏移量
      // 处理stage的输入输出地址
      stage.input_tensor_global_addr =
          generate_addrs(stage.input_tensor, offset);
      stage.output_tensor_global_addr =
          generate_addrs(stage.output_tensor, offset);
      // 处理subnet（当存在多个subnet时）
      const size_t subnet_num = stage.subnet_num;
      if (subnet_num > 1 or stage.is_dynamic) {
        for (size_t subnet_idx = 0; subnet_idx < subnet_num; ++subnet_idx) {
          auto &subnet = stage.subnets[subnet_idx];  // 引用当前子网
          subnet.input_tensor_global_addr =
              generate_addrs(subnet.input_tensor, offset);
          subnet.output_tensor_global_addr =
              generate_addrs(subnet.output_tensor, offset);
        }
      }
    }
  }
}

void move_to_device(struct ModelInfo *model_info_p) {
  load_kernel_module(model_info_p);
  malloc_coeff_neuron_on_device_and_set_offset(model_info_p);
  bdc_gdma_to_device(model_info_p);
  COMMAND_RUNTIME({ coeff_to_device(model_info_p, true); });
  ir_to_device(model_info_p);
}

void run_model(struct ModelInfo *model_info_p, size_t net_idx,
               size_t stage_idx) {
  assert(net_idx < model_info_p->net_num);
  assert(stage_idx < model_info_p->nets[net_idx].stage_num);
  auto &stage_info = model_info_p->nets[net_idx].stages[stage_idx];

  if (stage_info.subnet_num > 1  or stage_info.is_dynamic) {
    int32_t next_id = 0;
    while (next_id != -1) {
      auto &subnet_info = stage_info.subnets[next_id];
      auto &api_info = subnet_info.api_info;
      model_info_p->tpu_kernel_runtime->launch(api_info.api_id,
                                               api_info.api_data[0].data(),
                                               api_info.api_data[0].size());
      next_id = subnet_info.next_subnet_ids[0];
    }
  } else {
    auto &api_info = stage_info.api_info;
    model_info_p->tpu_kernel_runtime->launch(api_info.api_id,
                                             api_info.api_data[0].data(),
                                             api_info.api_data[0].size());
  }
}

void free_model(struct ModelInfo *model_info_p) {
  if (!model_info_p) return;
  auto coeff_start_and_device_map =
      model_info_p->coeff_start_and_device_map;
  for (auto &coeff_start_and_device_item : coeff_start_and_device_map) {
    sg_free_device(model_info_p->bm_handle,
                    coeff_start_and_device_item.second);
  }
  for (size_t net_idx = 0; net_idx < model_info_p->net_num; net_idx++) {
    auto stage_num = model_info_p->nets[net_idx].stage_num;
    for (size_t stage_idx = 0; stage_idx < stage_num; stage_idx++) {
      auto stage = model_info_p->nets[net_idx].stages[stage_idx];
      if (! stage.is_dynamic) {
        bm_free_device(model_info_p->bm_handle, stage.bdc_cmd_device);
        bm_free_device(model_info_p->bm_handle, stage.gdma_cmd_device);
      }
      if (stage.binary_ir.size > 0)
        bm_free_device(model_info_p->bm_handle, stage.ir_device);
      if (stage.io_alone)
        bm_free_device(model_info_p->bm_handle, stage.io_device);
    }
  }
  bm_free_device(model_info_p->bm_handle, model_info_p->neuron_device);
  if (model_info_p->tpu_kernel_runtime) delete model_info_p->tpu_kernel_runtime;
  if (model_info_p->model_ctx) delete model_info_p->model_ctx;
  free_handle(model_info_p->bm_handle);
}

#ifdef __cplusplus
}
#endif

struct ModelInfo read_bmodel(const char *filename, int device_id) {
  std::string str(filename);
  auto modelctx = new bmodel::ModelCtx(str);
  struct ModelInfo model_info = {};
  model_info.model_ctx = modelctx;
  model_info.device_id = device_id;
  model_info.bm_handle = get_handle(device_id);
  model_info.chip_name = modelctx->model()->chip()->str();
  model_info.neuron_size = modelctx->model()->neuron_size();
  // get kernel_module
  auto kernel_module = modelctx->model()->kernel_module();
  auto kernel_module_binary = kernel_module->binary();
  model_info.kernel_module.start = kernel_module_binary->start();
  model_info.kernel_module.size = kernel_module_binary->size();

  // get nets
  model_info.net_num = modelctx->model()->net()->size();
  model_info.nets.resize(model_info.net_num);
  for (size_t net_idx = 0; net_idx < model_info.net_num; net_idx++) {
    auto net = modelctx->model()->net()->Get(net_idx);
    NetInfo &net_info = model_info.nets[net_idx];
    net_info.name = net->name()->str();
    net_info.stage_num = net->parameter()->size();
    net_info.addr_mode = net->addr_mode();
    model_info.net_name_to_index[net_info.name] = net_idx;
    bool io_alone = net_info.addr_mode == 1;
    // get stages
    net_info.stages.resize(net_info.stage_num);
    for (size_t stage_idx = 0; stage_idx < net_info.stage_num; stage_idx++) {
      StageInfo &net_stage_info = net_info.stages[stage_idx];
      auto stage = net->parameter()->Get(stage_idx);
      net_stage_info.is_dynamic = stage->is_dynamic();
      // coeff
      if (! net_stage_info.is_dynamic) {
        auto coeff_mem = stage->coeff_mem();
        auto binary_data = coeff_mem->binary_coeff();
        uint64_t coeff_size = binary_data->size();
        uint64_t coeff_start = binary_data->start();
        uint64_t coeff_address = coeff_mem->address();
        net_stage_info.coeff.start = coeff_start;
        net_stage_info.coeff.size = coeff_size;
        net_stage_info.coeff_size = coeff_size;
        net_stage_info.coeff_addr = coeff_address;
      }
      // ctx
      auto ctx_sizes = stage->ctx_sizes();
      auto ctx_addr = stage->ctx_addr();
      net_stage_info.neuron_addr = ctx_addr;
      net_stage_info.ctx_borders.resize(ctx_sizes->size());
      net_stage_info.ctx_borders[0] = ctx_sizes->Get(0);
      uint64_t sum_ctx_size = ctx_sizes->Get(0);
      for (size_t j = 1; j < ctx_sizes->size(); j++) {
        sum_ctx_size += ctx_sizes->Get(j);
        net_stage_info.ctx_borders[j] =
            net_stage_info.ctx_borders[j - 1] + ctx_sizes->Get(j);
      }
      net_stage_info.neuron_size = sum_ctx_size;
      // io
      auto io_size = stage->io_size();
      auto io_addr = stage->io_addr();
      net_stage_info.io_size = io_size;
      net_stage_info.io_addr = io_addr;
      net_stage_info.io_alone = io_alone;

      // bdc and gdma
      auto cmd_group = stage->cmd_group();
      if (cmd_group) {
        for (uint32_t i = 0; i < cmd_group->size(); i++) {
          auto cmd_group_item = cmd_group->Get(i);
          net_stage_info.cmd_group.emplace_back(
              process_cmd_group(cmd_group_item));
        }
      }
      // input tensor
      for (size_t i = 0; i < stage->input_tensor()->size(); i++) {
        auto input_tensor_item = stage->input_tensor()->Get(i);
        net_stage_info.input_tensor.emplace_back(
            process_tensor(input_tensor_item));
      }
      // output tensor
      for (size_t i = 0; i < stage->output_tensor()->size(); i++) {
        auto output_tensor_item = stage->output_tensor()->Get(i);
        net_stage_info.output_tensor.emplace_back(
            process_tensor(output_tensor_item));
      }
      // binary ir
      auto binary_ir = stage->binary_ir();
      net_stage_info.binary_ir.start = binary_ir->start();
      net_stage_info.binary_ir.size = binary_ir->size();
      // subnets
      auto subnet_num = stage->sub_net()->size();
      net_stage_info.subnet_num = subnet_num;
      for (size_t i = 0; i < subnet_num; i++) {
        auto subnet = stage->sub_net()->Get(i);
        net_stage_info.subnets.emplace_back(process_subnet(subnet));
      }
      set_subnet_cmd_offset(&net_stage_info);
    }
    set_coeff_map(&net_info);
  }
  combine_coeff_map(&model_info);
  return model_info;
}

// 辅助函数：填充Tensor信息
static TensorInfo process_tensor(const bmodel::Tensor *tensor) {
  TensorInfo tensor_info = {};
  tensor_info.name = tensor->name()->str();
  tensor_info.data_type = tensor->data_type();
  tensor_info.gmem_stmode = tensor->gmem_stmode();
  tensor_info.device_addr = tensor->device_addr();
  tensor_info.size = tensor->size();

  auto shape = tensor->shape()->Get(0);
  for (size_t j = 0; j < shape->dim()->size(); j++) {
    tensor_info.shape.emplace_back(shape->dim()->Get(j));
  }

  tensor_info.mem_type = tensor->mem_type();
  tensor_info.scale = tensor->scale();
  tensor_info.cpu_addr = tensor->cpu_addr();
  tensor_info.pad_h = tensor->pad_h();
  tensor_info.zero_point = tensor->zero_point();

  return tensor_info;
}

// 辅助函数：填充CmdGroup信息
static CmdGroup process_cmd_group(const bmodel::CmdGroup *cmd_group) {
  CmdGroup single_cmd_group = {};
  single_cmd_group.bdc_num = cmd_group->bdc_num();
  single_cmd_group.gdma_num = cmd_group->gdma_num();
  single_cmd_group.bdc_byte = cmd_group->bdc_cmd_byte();
  single_cmd_group.gdma_byte = cmd_group->gdma_cmd_byte();

  single_cmd_group.bdc_cmd.start = cmd_group->binary_bdc()->start();
  single_cmd_group.bdc_cmd.size = cmd_group->binary_bdc()->size();
  single_cmd_group.gdma_cmd.start = cmd_group->binary_gdma()->start();
  single_cmd_group.gdma_cmd.size = cmd_group->binary_gdma()->size();
  return single_cmd_group;
}

// 辅助函数：处理subnet信息
static SubNetInfo process_subnet(const bmodel::SubNet *subnet) {
  SubNetInfo subnet_info = {};
  subnet_info.subnet_mode = subnet->subnet_mode();
  subnet_info.is_dynamic = subnet->is_dynamic();
  subnet_info.ir_offset = subnet->ir_offset();
  subnet_info.ir_len = subnet->ir_len();
  subnet_info.subnet_id = subnet->id();
  for (size_t i = 0; i < subnet->next_subnet_ids()->size(); i++) {
    subnet_info.next_subnet_ids.emplace_back(subnet->next_subnet_ids()->Get(i));
  }
  // cmd group
  if (subnet->cmd_group()) {
    for (uint32_t i = 0; i < subnet->cmd_group()->size(); i++) {
      auto cmd_group_item = subnet->cmd_group()->Get(i);
      subnet_info.cmd_group.emplace_back(process_cmd_group(cmd_group_item));
    }
  }
  // input tensor
  for (size_t i = 0; i < subnet->input_tensor()->size(); i++) {
    auto input_tensor_item = subnet->input_tensor()->Get(i);
    subnet_info.input_tensor.emplace_back(process_tensor(input_tensor_item));
  }
  // output tensor
  for (size_t i = 0; i < subnet->output_tensor()->size(); i++) {
    auto output_tensor_item = subnet->output_tensor()->Get(i);
    subnet_info.output_tensor.emplace_back(process_tensor(output_tensor_item));
  }
  return subnet_info;
}

static void set_subnet_cmd_offset(struct StageInfo *stage_info_p) {
  if (stage_info_p->subnet_num < 2)
    return;
  uint64_t bdc_offset = 0;
  uint64_t gdma_offset = 0;
  for (size_t subnet_idx = 0; subnet_idx < stage_info_p->subnet_num; subnet_idx++) {
    auto &subnet_info = stage_info_p->subnets[subnet_idx];
    if (subnet_info.is_dynamic) {
      continue;
    } else {
      // static subnet, use bdc and gdma cmd offset
      subnet_info.bdc_offset = bdc_offset;
      subnet_info.gdma_offset = gdma_offset;
      for (size_t j = 0; j < subnet_info.cmd_group.size();
           j++) {
        bdc_offset += subnet_info.cmd_group[j].bdc_byte;
        gdma_offset += subnet_info.cmd_group[j].gdma_byte;
      }
    }
  }
}

// 搬运
void load_kernel_module(struct ModelInfo *model_info_p) {
  // load kernel module
  auto bm_handle = model_info_p->bm_handle;
  uint8_t *kernel_module_data = new uint8_t[model_info_p->kernel_module.size];
  bmodel::Binary kernel_module_binary(model_info_p->kernel_module.start,
                                      model_info_p->kernel_module.size);
  model_info_p->model_ctx->read_binary(&kernel_module_binary,
                                       kernel_module_data);
  // auto tpukernel =
  // TPUKernelRuntimeSingleton::get_instance_from_binary(bm_handle,
  // (char*)kernel_module_data, model_info_p->kernel_module.size);
  auto tpukernel = new TPUKernelRuntimeSingleton(
      bm_handle, (char *)kernel_module_data, model_info_p->kernel_module.size);
  model_info_p->kernel_func_id = tpukernel->_multi_fullnet_func_id;
  model_info_p->kernel_func_id_dynamic = tpukernel->_dynamic_fullnet_func_id;
  model_info_p->tpu_kernel_runtime = tpukernel;
  delete[] kernel_module_data;
  return;
}

void malloc_coeff_neuron_on_device_and_set_offset(
    struct ModelInfo *model_info_p) {
  // malloc neuron
  auto neuron_size = model_info_p->neuron_size;
  bm_device_mem_t neuron_device_mem = {};
  bm_malloc_device_byte(model_info_p->bm_handle, &neuron_device_mem,
                        neuron_size);
  auto neuron_global_addr = neuron_device_mem.u.device.device_addr;
  model_info_p->neuron_device = neuron_device_mem;
  model_info_p->neuron_global_addr = neuron_global_addr;

  // malloc coeff
  std::unordered_map<uint64_t, sg_device_mem_t> coeff_start_and_device_map;
  for (auto &coeff_start_and_size_item : model_info_p->coeff_start_and_size_map) {
    sg_device_mem_t coeff_device_mem = {};
    sg_malloc_device_byte(model_info_p->bm_handle, &coeff_device_mem,
                          coeff_start_and_size_item.second);
    coeff_start_and_device_map[coeff_start_and_size_item.first] =
        coeff_device_mem;
  }
  model_info_p->coeff_start_and_device_map = coeff_start_and_device_map;

  // set offset
  auto net_num = model_info_p->net_num;
  for (size_t net_idx = 0; net_idx < net_num; net_idx++) {
    auto &net_info = model_info_p->nets[net_idx];
    auto stage_num = net_info.stage_num;
    for (size_t stage_idx = 0; stage_idx < stage_num; stage_idx++) {
      auto &stage_info = net_info.stages[stage_idx];
      auto coeff_start = stage_info.coeff.start;
      auto coeff_global_addr =
          coeff_start_and_device_map[coeff_start].u.device.device_addr;
      stage_info.coeff_device = coeff_start_and_device_map[coeff_start];
      stage_info.coeff_offset = coeff_global_addr - stage_info.coeff_addr;

      auto neuron_offset = neuron_global_addr - stage_info.neuron_addr;
      stage_info.neuron_offset = neuron_offset;

      if (net_info.addr_mode == 1) {  // io_alone
        auto io_size = stage_info.io_size;
        auto io_addr = stage_info.io_addr;
        bm_device_mem_t io_device_mem = {};
        bm_malloc_device_byte(model_info_p->bm_handle, &io_device_mem, io_size);
        auto io_global_addr = io_device_mem.u.device.device_addr;
        stage_info.io_device = io_device_mem;
        stage_info.io_offset = io_global_addr - io_addr;
        stage_info.io_global_addr = io_global_addr;
      } else {
        stage_info.io_offset = neuron_offset;
      }
    }
  }
}

void coeff_to_device(struct ModelInfo *model_info_p, bool is_huge = false) {
  auto coeff_start_and_size_map = model_info_p->coeff_start_and_size_map;
  auto coeff_start_and_device_map = model_info_p->coeff_start_and_device_map;
  for (auto &coeff_start_and_size_item : coeff_start_and_size_map) {
    auto coeff_size = coeff_start_and_size_item.second;
    auto device_mem =
        coeff_start_and_device_map[coeff_start_and_size_item.first];
    bmodel::Binary coeff_binary(coeff_start_and_size_item.first, coeff_size);
    if (is_huge) {
      move_huge_coeff_to_device_serial(model_info_p, &coeff_binary,
                                        device_mem, 0);
    } else {
      uint8_t *coeff_data = new uint8_t[coeff_size];
      model_info_p->model_ctx->read_binary(&coeff_binary, coeff_data);
      sg_memcpy_s2d_partial(model_info_p->bm_handle, device_mem,
                            (void *)coeff_data, coeff_size);
      delete[] coeff_data;
    }
  }
}

void move_huge_coeff_to_device_serial(struct ModelInfo *model_info_p,
                                      const bmodel::Binary *huge_binary,
                                      sg_device_mem_t device_mem,
                                      size_t default_single_size) {
  auto total_size = huge_binary->size();
  auto start_addr = huge_binary->start();
  default_single_size =
      default_single_size == 0 ? DEFAULT_BLOCK_SIZE : default_single_size;
  size_t block_num = total_size / default_single_size;
  size_t last_block_size = total_size % default_single_size;
  size_t block_size = default_single_size;
  uint8_t *coeff_data = new uint8_t[default_single_size];
  for (size_t block_idx = 0; block_idx < block_num; block_idx++) {
    auto block_start = start_addr + block_idx * block_size;
    auto block_size = default_single_size;
    bmodel::Binary block_binary(block_start, block_size);
    model_info_p->model_ctx->read_binary(&block_binary, coeff_data);
    sg_memcpy_s2d_partial(model_info_p->bm_handle, device_mem,
                          (void *)coeff_data, block_size);
    device_mem.u.device.device_addr += block_size;
    device_mem.size -= block_size;
  }
  if (last_block_size != 0) {
    auto block_start = start_addr + block_num * block_size;
    auto block_size = last_block_size;
    bmodel::Binary block_binary(block_start, block_size);
    model_info_p->model_ctx->read_binary(&block_binary, coeff_data);
    sg_memcpy_s2d_partial(model_info_p->bm_handle, device_mem,
                          (void *)coeff_data, block_size);
  }
  delete[] coeff_data;
}

void bdc_gdma_to_device(struct ModelInfo *model_info_p) {
  // coeff and neuron move to device
  // consider that coeff and neuron has already been moved to device
  auto model_ctx = model_info_p->model_ctx;
  auto net_num = model_info_p->net_num;

  for (size_t net_idx = 0; net_idx < net_num; net_idx++) {
    auto net_info = model_info_p->nets[net_idx];
    auto stage_num = net_info.stage_num;
    for (size_t stage_idx = 0; stage_idx < stage_num; stage_idx++) {
      // stage bdc and gdma move to device
      auto stage_info = net_info.stages[stage_idx];
      if (stage_info.is_dynamic) continue;
      auto group_size = stage_info.cmd_group.size();
      u64 bdc_total_cmd_byte = 0;
      u64 gdma_total_cmd_byte = 0;
      auto bdc_total_id = 0;
      auto gdma_total_id = 0;
      auto cmd_group_item = stage_info.cmd_group[0];
      for (size_t idx = 0; idx < group_size; idx++) {
        cmd_group_item = stage_info.cmd_group[idx];
        bdc_total_cmd_byte += cmd_group_item.bdc_byte;
        bdc_total_id += cmd_group_item.bdc_num;
        gdma_total_cmd_byte += cmd_group_item.gdma_byte;
        gdma_total_id += cmd_group_item.gdma_num;
      }
      u32 cmd_word_num;
      if (bdc_total_cmd_byte > 0) {
        cmd_word_num = bdc_total_cmd_byte / sizeof(u32);
      } else {
        assert(0);
      }
      // enable bd
      u32 *cmd_buf = new u32[cmd_word_num];

      u32 *cmd_buf_head = new u32[2];
      u32 *cmd_buf_pointer = cmd_buf;
      for (size_t group_idx = 0; group_idx < group_size; group_idx++) {
        u64 bdc_offset = 0;
        auto cur_group = stage_info.cmd_group[group_idx];
        bmodel::Binary binary_cmd(cur_group.bdc_cmd.start,
                                  cur_group.bdc_cmd.size);
        auto cmd_buf_bdc_cached = new u8[cur_group.bdc_cmd.size];
        model_ctx->read_binary(&binary_cmd, bdc_offset, cmd_buf_bdc_cached,
                               cur_group.bdc_cmd.size);
        // since bdc convert is not implemented yet, so we close this code, be
        // attention
        auto temp_offset = bdc_offset;
        for (u32 cmd_idx = 0; cmd_idx < cur_group.bdc_num; cmd_idx++) {
          bool is_last = cmd_idx == stage_info.cmd_group[group_idx].bdc_num - 1;
          memcpy(cmd_buf_head, cmd_buf_bdc_cached + bdc_offset - temp_offset,
                 sizeof(u32) * 2);
          uint32_t read_size =
              get_bdc_cmd_len(cmd_buf_head, bdc_offset, is_last);
          memcpy(cmd_buf_pointer, cmd_buf_bdc_cached + bdc_offset - temp_offset,
                 read_size);
          // convert_bdc_cmd(model_info_p, cmd_buf_pointer, is_last);
          cmd_buf_pointer += read_size / sizeof(uint32_t);
          bdc_offset += read_size;
        }

        delete[] cmd_buf_bdc_cached;
      }
      delete[] cmd_buf_head;

      // bdc to device
      bm_device_mem_t bdc_device_mem = {};
      bm_malloc_device_byte(model_info_p->bm_handle, &bdc_device_mem,
                            bdc_total_cmd_byte);
      bm_memcpy_s2d_partial(model_info_p->bm_handle, bdc_device_mem,
                            (void *)cmd_buf, bdc_total_cmd_byte);
      stage_info.bdc_cmd_device = bdc_device_mem;

      u32 gdma_cmd_word_num;
      if (gdma_total_cmd_byte > 0) {
        gdma_cmd_word_num = gdma_total_cmd_byte / sizeof(u32);
      } else {
        assert(0);
      }
      u32 *cmd_buf_gdma = new u32[gdma_cmd_word_num];
      u32 *cmd_buf_gdma_pointer = cmd_buf_gdma;

      for (size_t group_idx = 0; group_idx < group_size; group_idx++) {
        u64 gdma_offset = 0;
        auto cur_group = stage_info.cmd_group[group_idx];
        bmodel::Binary binary_cmd(cur_group.gdma_cmd.start,
                                  cur_group.gdma_cmd.size);
        for (u32 cmd_idx = 0; cmd_idx < cur_group.gdma_num; cmd_idx++) {
          bool is_last =
              cmd_idx == stage_info.cmd_group[group_idx].gdma_num - 1;
          uint32_t read_size = get_gdma_cmd_len(gdma_offset, is_last);
          model_ctx->read_binary(&binary_cmd, gdma_offset,
                                 (u8 *)cmd_buf_gdma_pointer, read_size);
          // convert cmd
          convert_gdma_cmd(&net_info, cmd_buf_gdma_pointer, is_last, stage_idx);
          cmd_buf_gdma_pointer += read_size / sizeof(u32);
          gdma_offset += read_size;
        }
      }
      // gdma to device
      bm_device_mem_t gdma_device_mem = {};
      bm_malloc_device_byte(model_info_p->bm_handle, &gdma_device_mem,
                            gdma_total_cmd_byte);
      bm_memcpy_s2d_partial(model_info_p->bm_handle, gdma_device_mem,
                            (void *)cmd_buf_gdma, gdma_total_cmd_byte);
      // write_file("bmrt_gdma_cmd.bin", (uint8_t*)cmd_buf_gdma,
      // gdma_total_cmd_byte);
      delete[] cmd_buf_gdma;
      delete[] cmd_buf;

      stage_info.gdma_cmd_device = gdma_device_mem;
      model_info_p->nets[net_idx].stages[stage_idx] = stage_info;
    }
  }
}

void ir_to_device(struct ModelInfo *model_info_p) {
  for (size_t net_idx = 0; net_idx < model_info_p->net_num; net_idx++) {
    auto &net_info = model_info_p->nets[net_idx];
    for (size_t stage_idx = 0; stage_idx < net_info.stage_num; stage_idx++) {
      auto &stage_info = net_info.stages[stage_idx];
      auto ir_size = stage_info.binary_ir.size;
      auto ir_start = stage_info.binary_ir.start;
      if (ir_size > 0) {
        u32 ir_word_num = ir_size / sizeof(u32);
        u32 *ir_buff = new u32[ir_word_num];

        bmodel::Binary binary_ir(ir_start, ir_size);
        model_info_p->model_ctx->read_binary(&binary_ir, 0, (u8 *)ir_buff,
                                             ir_size);

        bm_device_mem_t ir_device_mem = {};
        bm_malloc_device_byte(model_info_p->bm_handle, &ir_device_mem, ir_size);
        bm_memcpy_s2d_partial(model_info_p->bm_handle, ir_device_mem,
                              (void *)ir_buff, ir_size);
        stage_info.ir_device = ir_device_mem;
        auto ir_device_addr = ir_device_mem.u.device.device_addr;
        auto subnet_num = stage_info.subnet_num;
        for (size_t i = 0; i < subnet_num; i++) {
          auto &subnet = stage_info.subnets[i];
          subnet.ir_global_addr = ir_device_addr + subnet.ir_offset;
        }
        delete[] ir_buff;
      }
    }
  }
}

inline uint32_t get_bdc_cmd_len(uint32_t *cmd_buf, u64 start_offset,
                                bool last_cmd) {
  uint32_t len = 0;
  {
    uint32_t tsk_type = (cmd_buf[1] >> 9) & 0xf;
    int eu_type = (cmd_buf[1] >> 13) & 0x1f;
    bool is_short = cmd_buf[0] & 0x1;
    if (tsk_type == 15 || tsk_type == 12) {
      len = 16;
    } else if (!is_short) {
      len = 128;
    } else if (tsk_type == 0 || tsk_type == 1) {
      len = 64;
    } else if (tsk_type == 6 || tsk_type == 13 || tsk_type == 14) {
      len = 48;
    } else if (tsk_type == 4 || tsk_type == 5 || tsk_type == 9 ||
               tsk_type == 10) {
      len = 32;
    } else if (tsk_type == 2) {
      len = (eu_type > 3) ? 32 : 48;
    } else if (tsk_type == 3) {
      len = (eu_type == 24 || eu_type == 25) ? 16 : 64;
    } else {
      assert(0);
    }
    if (last_cmd) {
      return static_cast<uint32_t>(align(start_offset + len, 128) -
                                   start_offset);
    }
  }
  return len;
}

inline uint32_t get_gdma_cmd_len(u64 start_offset, bool last_cmd) {
  uint32_t len = 96;
  if (last_cmd) {
    len = static_cast<uint32_t>(align(start_offset + 16, 128) - start_offset);
  }
  return len;
}

void convert_gdma_cmd(struct NetInfo *net_info_p, uint32_t *cmd, bool is_last,
                      size_t stage_idx) {
  if (is_last) return;
  auto &stage_info = net_info_p->stages[stage_idx];

  u64 src_addr = ((u64)(cmd[17] & 0xff) << 32) | ((u64)cmd[16]);
  u64 dst_addr = ((u64)(cmd[19] & 0xff) << 32) | ((u64)cmd[18]);
  u64 index_addr = ((u64)(cmd[21] & 0xff) << 32) | ((u64)cmd[20]);
  u32 cmd_type = cmd[1] & 0xf;
  u32 const_fill = cmd[1] & 0x80;

  u64 fix_addr;
  bool io_alone = net_info_p->addr_mode == 1;
  // offsets
  u64 coeff_offset = stage_info.coeff_offset;
  u64 io_offset = stage_info.io_offset;
  u64 neuron_offset = stage_info.neuron_offset;
  //  virtual addr
  u64 coeff_addr = stage_info.coeff_addr;
  u64 io_addr = stage_info.io_addr;
  u64 neuron_addr = stage_info.neuron_addr;
  // max addr
  u64 coeff_max = coeff_addr + stage_info.coeff_size;
  u64 io_max = io_addr + stage_info.io_size;
  u64 neuron_max = neuron_addr + stage_info.neuron_size;
  u64 coeff_global_max = coeff_max + coeff_offset;
  u64 io_global_max = io_max + io_offset;
  u64 neuron_global_max = neuron_max + neuron_offset;

  bool src_in_global =
      (src_addr >= coeff_addr) && !(cmd_type == 0 && const_fill);
  bool dst_in_global = dst_addr >= coeff_addr;

  if (src_in_global) {
    if (src_addr < coeff_max) {
      fix_addr = src_addr + coeff_offset;
      assert(fix_addr < coeff_global_max);
    } else {
      if (io_alone && src_addr < io_max) {
        fix_addr = src_addr + io_offset;
        assert(fix_addr < io_global_max);
      } else {
        fix_addr = src_addr + neuron_offset;
        assert(fix_addr < neuron_global_max);
      }
    }
    cmd[16] = fix_addr & 0xffffffff;
    cmd[17] = ((u32)((fix_addr >> 32) & 0xff)) | (cmd[17] & 0xffffff00);
  }
  if (dst_in_global) {
    if (dst_addr < coeff_max) {
      fix_addr = dst_addr + coeff_offset;
      assert(fix_addr < coeff_global_max);
    } else {
      if (io_alone && dst_addr < io_max) {
        fix_addr = dst_addr + io_offset;
        assert(fix_addr < io_global_max);
      } else {
        fix_addr = dst_addr + neuron_offset;
        assert(fix_addr < neuron_global_max);
      }
    }
    cmd[18] = fix_addr & 0xffffffff;
    cmd[19] = ((u32)((fix_addr >> 32) & 0xff)) | (cmd[19] & 0xffffff00);
  }
  // cmd type: 0:DMA_tensor, 1:DMA_matrix, 2:DMA_masked_select, 3:DMA_general
  // 4:DMA_cw_trans, 5:DMA_nonzero, 6:DMA_sys, 7:DMA_gather, 8:DMA_scatter
  // fix index_tensor or mask_tensor addr
  if (cmd_type == 2 || cmd_type == 7 || cmd_type == 8) {
    if (index_addr >= coeff_addr) {
      if (index_addr < coeff_max) {
        fix_addr = index_addr + coeff_offset;
        assert(fix_addr < coeff_global_max);
      } else {
        if (io_alone && index_addr < io_max) {
          fix_addr = index_addr + io_offset;
          assert(fix_addr < io_global_max);
        } else {
          fix_addr = index_addr + neuron_offset;
          assert(fix_addr < neuron_global_max);
        }
      }
      cmd[20] = fix_addr & 0xffffffff;
      cmd[21] = ((u32)((fix_addr >> 32) & 0xff)) | (cmd[21] & 0xffffff00);
    }
  }
}

void set_coeff_map(struct NetInfo *net_info_p) {
  std::unordered_map<uint64_t, uint64_t> coeff_start_and_size_map;
  for (size_t stage_idx = 0; stage_idx < net_info_p->stage_num; stage_idx++) {
    auto stage_info = net_info_p->stages[stage_idx];
    if (stage_info.is_dynamic) continue;
    auto coeff_size = stage_info.coeff.size;
    auto coeff_start = stage_info.coeff.start;
    coeff_start_and_size_map[coeff_start] = coeff_size;
  }
  net_info_p->coeff_start_and_size_map = coeff_start_and_size_map;
}

void combine_coeff_map(struct ModelInfo *model_info_p) {
  std::unordered_map<uint64_t, uint64_t> final_map;
  for (size_t net_idx = 0; net_idx < model_info_p->net_num; net_idx++) {
    auto &net_info = model_info_p->nets[net_idx];
    for (const auto &coeff_start_and_size_item :
         net_info.coeff_start_and_size_map) {
      auto coeff_start = coeff_start_and_size_item.first;
      auto coeff_size = coeff_start_and_size_item.second;
      if (final_map.find(coeff_start) == final_map.end()) {
        final_map[coeff_start] = coeff_size;
      } else {
        final_map[coeff_start] = std::max(final_map[coeff_start], coeff_size);
      }
    }
  }
  model_info_p->coeff_start_and_size_map = final_map;
}

}  // namespace minibmrt

#endif  // __MINI_BMRT_H__