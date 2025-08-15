#ifndef __LLM_RUNTIME_H__
#define __LLM_RUNTIME_H__

#include <string>
#include <vector>

#include "runtime/minibmrt.h"
#include "runtime/minitensor.h"
static const uint16_t ATTENTION_MASK_BF16 = 0xC61C;  // -9984 by bfloat16
static const uint16_t ATTENTION_MASK_F16 = 0xF0E2;

namespace llmrun {
using namespace minibmrt;
using namespace minitensor;

struct LLMBase {
  bm_handle_t bm_handle;          // 模型句柄
  uint16_t mask;                  // MASK（0xC61C for bf16, 0xF0E2 for f16）
  ModelInfo model_info;           // 模型信息
  size_t seq_len;                 // bmodel最大token长度
  size_t token_len;               // 当前token长度
  size_t num_layers;              // block数量
  size_t embedding_idx;           // embedding索引
  size_t embedding_cache_idx;     // embedding_cache索引
  size_t lm_head_idx;             // lm_head索引
  size_t greedy_idx;              // greedy索引
  std::vector<size_t> block_ids;  // bmodel中block_i的索引
  std::vector<size_t> block_cache_ids;  // bmodel中block_cache_i的索引
  std::vector<std::vector<untensor>> input_tensors;   // 输入张量
  std::vector<std::vector<untensor>> output_tensors;  // 输出张量
};

void set_io_tensors(int device_id, bm_handle_t bm_handle,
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
    tensor->is_in_device = true;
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

#ifdef __cplusplus
extern "C" {
#endif

typedef struct LLMBase *llmbase;

llmbase llm_init(const char *model_path, int device_id = 0);
int llm_forward_first(llmbase llm, int *tokens, size_t token_len);
int llm_forward_next(llmbase llm);
size_t llm_get_seq_len(llmbase llm);
size_t llm_get_token_len(llmbase llm);
void llm_free(llmbase llm);

// 获取序列最大长度
size_t llm_get_seq_len(llmbase llm) { return llm ? llm->seq_len : 0; }

// 获取当前token长度
size_t llm_get_token_len(llmbase llm) { return llm ? llm->token_len : 0; }

// 初始化LLM模型
llmbase llm_init(const char *model_path, int device_id) {
  llmbase llm = new LLMBase();

  llm->model_info = read_bmodel(model_path, device_id);
  move_to_device(&llm->model_info);
  compile_io_addr(&llm->model_info);
  fill_api_info(&llm->model_info);

  llm->bm_handle = llm->model_info.bm_handle;
  auto net_num = llm->model_info.net_num;
  llm->num_layers = 0;
  llm->input_tensors.resize(net_num);
  llm->output_tensors.resize(net_num);
  for (size_t i = 0; i < net_num; i++) {
    auto &stage_info = llm->model_info.nets[i].stages[0];
    bm_device_mem_t &io_device = stage_info.io_alone
                                     ? stage_info.io_device
                                     : llm->model_info.neuron_device;
    set_io_tensors(device_id, llm->bm_handle, io_device, stage_info,
                   llm->input_tensors[i], llm->output_tensors[i]);
    if (llm->model_info.nets[i].name.find("block_cache") != std::string::npos) {
      llm->num_layers++;
    }
  }

  // 初始化模型参数
  llm->embedding_idx = llm->model_info.net_name_to_index["embedding"];
  llm->embedding_cache_idx =
      llm->model_info.net_name_to_index["embedding_cache"];
  llm->lm_head_idx = llm->model_info.net_name_to_index["lm_head"];
  llm->greedy_idx = llm->model_info.net_name_to_index["greedy_head"];
  llm->seq_len = llm->model_info.nets[llm->embedding_idx]
                     .stages[0]
                     .input_tensor[0]
                     .shape[1];

  // 初始化block索引
  for (size_t i = 0; i < llm->num_layers; i++) {
    llm->block_ids.emplace_back(
        llm->model_info.net_name_to_index["block_" + std::to_string(i)]);
    llm->block_cache_ids.emplace_back(
        llm->model_info.net_name_to_index["block_cache_" + std::to_string(i)]);
  }

  auto dtype = llm->model_info.nets[llm->embedding_idx]
                   .stages[0]
                   .output_tensor[0]
                   .data_type;
  llm->mask = dtype == BM_BFLOAT16 ? ATTENTION_MASK_BF16 : ATTENTION_MASK_F16;
  return llm;
}

// 第一次推理
int llm_forward_first(llmbase llm, int *tokens, size_t token_len) {
  if (!llm) return 0;
  std::vector<int> input_ids(llm->seq_len, 0);
  std::vector<int> position_id(llm->seq_len, 0);
  std::vector<uint16_t> attention_mask(llm->seq_len * llm->seq_len, llm->mask);
  std::copy(tokens, tokens + token_len, input_ids.data());
  llm->token_len = token_len;

  // 设置position_id
  for (size_t i = 0; i < token_len; i++) {
    position_id[i] = i;
  }

  // 设置attention_mask
  for (size_t i = 0; i < token_len; i++) {
    for (size_t j = 0; j < llm->seq_len; j++) {
      if (j <= i) {
        attention_mask[i * llm->seq_len + j] = 0;
      }
    }
  }

  // embedding阶段
  auto &in_tensor = llm->input_tensors[llm->embedding_idx][0];
  auto out_tensor = llm->output_tensors[llm->embedding_idx][0];
  untensor_s2d_bytes(in_tensor, input_ids.data(),
                     input_ids.size() * sizeof(int));
  run_model(&llm->model_info, llm->embedding_idx, 0);

  // 运行block网络
  for (size_t idx = 0; idx < llm->num_layers; idx++) {
    auto net_idx = llm->block_ids[idx];
    untensor_d2d_bytes_offset(llm->bm_handle, llm->input_tensors[net_idx][0],
                              out_tensor, 0, 0, out_tensor->size);
    if (idx == 0) {
      untensor_s2d_bytes(llm->input_tensors[net_idx][1], position_id.data(),
                         position_id.size() * sizeof(int));
      untensor_s2d_bytes(llm->input_tensors[net_idx][2], attention_mask.data(),
                         attention_mask.size() * sizeof(uint16_t));
    }
    run_model(&llm->model_info, net_idx, 0);

    out_tensor = llm->output_tensors[net_idx][0];

    auto cache_idx = llm->block_cache_ids[idx];
    untensor_d2d_bytes_offset(llm->bm_handle, llm->input_tensors[cache_idx][3],
                              llm->output_tensors[net_idx][1], 0, 0,
                              llm->output_tensors[net_idx][1]->size);
    untensor_d2d_bytes_offset(llm->bm_handle, llm->input_tensors[cache_idx][4],
                              llm->output_tensors[net_idx][2], 0, 0,
                              llm->output_tensors[net_idx][2]->size);
  }

  // lm_head阶段
  size_t bytes = out_tensor->size / llm->seq_len;
  size_t src_offset = (token_len - 1) * bytes;

  auto &lm_in_tensor = llm->input_tensors[llm->lm_head_idx][0];
  auto &lm_out_tensor = llm->output_tensors[llm->lm_head_idx][0];

  untensor_d2d_bytes_offset(llm->bm_handle, lm_in_tensor, out_tensor, 0,
                            src_offset, bytes);
  run_model(&llm->model_info, llm->lm_head_idx, 0);

  // greedy_head
  if (llm->greedy_idx != 0) {
    auto &greedy_in_tensor = llm->input_tensors[llm->greedy_idx][0];
    auto &greedy_out_tensor = llm->output_tensors[llm->greedy_idx][0];
    untensor_d2d_bytes_offset(llm->bm_handle, greedy_in_tensor, lm_out_tensor,
                              0, 0, lm_out_tensor->size);
    run_model(&llm->model_info, llm->greedy_idx, 0);
    untensor_sync(greedy_out_tensor, false, true);
    int *greedy_token = (int *)greedy_out_tensor->data;
    llm->token_len++;
    return *greedy_token;
  }

  untensor_sync(lm_out_tensor, false, true);
  int *token = (int *)lm_out_tensor->data;
  llm->token_len++;
  return *token;
}

// 后续推理
int llm_forward_next(llmbase llm) {
  if (!llm) return 0;

  int32_t position_id = llm->token_len - 1;
  std::vector<uint16_t> attention_mask(llm->seq_len + 1, 0);
  for (size_t i = llm->token_len - 1; i < llm->seq_len; i++) {
    attention_mask[i] = llm->mask;
  }

  // embedding_cache阶段
  untensor token_tensor;
  if (llm->greedy_idx != 0) {
    token_tensor = llm->output_tensors[llm->greedy_idx][0];
  } else {
    token_tensor = llm->output_tensors[llm->lm_head_idx][0];
  }
  auto &in_tensor = llm->input_tensors[llm->embedding_cache_idx][0];
  auto out_tensor = llm->output_tensors[llm->embedding_cache_idx][0];

  untensor_d2d_bytes_offset(llm->bm_handle, in_tensor, token_tensor, 0, 0,
                            token_tensor->size);

  // 运行embedding_cache网络
  run_model(&llm->model_info, llm->embedding_cache_idx, 0);

  // blocks_cache阶段
  size_t bytes = llm->output_tensors[llm->block_cache_ids[0]][1]->size;
  size_t dst_offset = (llm->token_len - 1) * bytes;

  for (size_t idx = 0; idx < llm->num_layers; idx++) {
    auto net_idx = llm->block_cache_ids[idx];

    // 复制hidden_states
    untensor_d2d_bytes_offset(llm->bm_handle, llm->input_tensors[net_idx][0],
                              out_tensor, 0, 0, out_tensor->size);

    // 第一个block需设置position_id和attention_mask
    if (idx == 0) {
      untensor_s2d_bytes(llm->input_tensors[net_idx][1], &position_id,
                         sizeof(int32_t));
      untensor_s2d_bytes(llm->input_tensors[net_idx][2], attention_mask.data(),
                         attention_mask.size() * sizeof(uint16_t));
    } else {
      // 对于非第一个block，复用第一个block的position_id和attention_mask
      untensor_d2d_bytes_offset(
          llm->bm_handle, llm->input_tensors[net_idx][1],
          llm->input_tensors[llm->block_cache_ids[0]][1], 0, 0,
          llm->input_tensors[llm->block_cache_ids[0]][1]->size);
      untensor_d2d_bytes_offset(
          llm->bm_handle, llm->input_tensors[net_idx][2],
          llm->input_tensors[llm->block_cache_ids[0]][2], 0, 0,
          llm->input_tensors[llm->block_cache_ids[0]][2]->size);
    }

    // 运行block_cache网络
    run_model(&llm->model_info, net_idx, 0);

    // 保存输出
    out_tensor = llm->output_tensors[net_idx][0];

    // 复制past_k和past_v到指定位置
    untensor_d2d_bytes_offset(llm->bm_handle, llm->input_tensors[net_idx][3],
                              llm->output_tensors[net_idx][1], dst_offset, 0,
                              bytes);
    untensor_d2d_bytes_offset(llm->bm_handle, llm->input_tensors[net_idx][4],
                              llm->output_tensors[net_idx][2], dst_offset, 0,
                              bytes);
  }

  // lm_head阶段
  auto &lm_out_tensor = llm->output_tensors[llm->lm_head_idx][0];
  untensor_d2d_bytes_offset(llm->bm_handle,
                            llm->input_tensors[llm->lm_head_idx][0], out_tensor,
                            0, 0, out_tensor->size);

  // 运行lm_head网络
  run_model(&llm->model_info, llm->lm_head_idx, 0);

  // greedy
  if (llm->greedy_idx != 0) {
    auto &greedy_in_tensor = llm->input_tensors[llm->greedy_idx][0];
    auto &greedy_out_tensor = llm->output_tensors[llm->greedy_idx][0];
    untensor_d2d_bytes_offset(llm->bm_handle, greedy_in_tensor, lm_out_tensor,
                              0, 0, lm_out_tensor->size);
    run_model(&llm->model_info, llm->greedy_idx, 0);
    untensor_sync(greedy_out_tensor, false, true);
    int *greedy_token = (int *)greedy_out_tensor->data;
    llm->token_len++;
    return *greedy_token;
  }
  untensor_sync(lm_out_tensor, false, true);
  int *token = (int *)lm_out_tensor->data;

  llm->token_len++;
  return *token;
}

// 释放资源
void llm_free(llmbase llm) {
  if (!llm) return;

  // 释放所有tensor资源
  for (size_t i = 0; i < llm->input_tensors.size(); i++) {
    for (size_t j = 0; j < llm->input_tensors[i].size(); j++) {
      untensor_destroy(llm->input_tensors[i][j]);
    }
  }

  for (size_t i = 0; i < llm->output_tensors.size(); i++) {
    for (size_t j = 0; j < llm->output_tensors[i].size(); j++) {
      untensor_destroy(llm->output_tensors[i][j]);
    }
  }

  // 释放模型资源
  free_model(&llm->model_info);

  // 释放结构体内存
  delete llm;
}

#ifdef __cplusplus
}
#endif
}  // namespace llmrun
#endif
