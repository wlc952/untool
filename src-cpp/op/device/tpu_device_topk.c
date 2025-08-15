#include "tpu_kernel.h"
#include "tpu_api_protocol.h"

static void tpu_kernel_topk(
    system_addr_t input_data_addr,
    system_addr_t input_index_addr,
    system_addr_t output_data_addr,
    system_addr_t output_index_addr,
    bool input_index_valid,
    int k,
    int descending,
    int batchs,
    bool is_batch_same,
    int *batch_num,
    int batch_stride,
    data_type_t dtype)
{
  UNUSED(is_batch_same);
  int core_index = 0;
  int core_nums = 1;
  system_addr_t src_value_addr = input_data_addr;
  system_addr_t src_index_addr = input_index_addr;
  system_addr_t dst_value_addr = output_data_addr;
  system_addr_t dst_index_addr = output_index_addr;

  for (int i = 0; i < batchs; i++)
  {
    if ((i % core_nums) == core_index)
    {
      src_value_addr = input_data_addr + i * batch_stride * sizeof(int);
      src_index_addr = input_index_addr + i * batch_stride * sizeof(int);
      dst_value_addr = output_data_addr + i * k * sizeof(int);
      dst_index_addr = output_index_addr + i * k * sizeof(int);
      if (batch_num[i] > 0)
      {
        if (input_index_valid)
        {
          tpu_hau_sort_specific_index(
              dst_value_addr,
              dst_index_addr,
              src_value_addr,
              src_index_addr,
              batch_num[i],
              k,
              descending,
              dtype);
        }
        else
        {
          tpu_hau_sort_natural_index(
              dst_value_addr,
              dst_index_addr,
              src_value_addr,
              batch_num[i],
              k,
              descending,
              dtype);
        }
      }
    }
  }
}

void tpu_kernel_api_topk(const void *args)
{
  tpu_kernel_api_topk_t *api = (tpu_kernel_api_topk_t *)args;
  tpu_initialize();
  tpu_kernel_topk(
      api->input_data_addr,
      api->input_index_addr,
      api->output_data_addr,
      api->output_index_addr,
      api->input_index_valid == 1 ? true : false,
      api->k,
      api->descending,
      api->batchs,
      api->is_batch_same == 1 ? true : false,
      api->batch_num,
      api->batch_stride,
      api->dtype);
  tpu_hau_poll();
}

TPUKERNEL_FUNC_REGISTER(tpu_kernel_api_topk);
