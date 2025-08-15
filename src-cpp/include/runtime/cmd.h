#ifndef __CMD_H__
#define __CMD_H__
#include "utils/datagen.h"
#include "utils/device.h"
#include "utils/logs.h"
using namespace minilog;
struct DMA_cw_transpose_reg {
  uint64_t intr_en : 1;
  uint64_t stride_enable : 1;
  uint64_t nchw_copy : 1;
  uint64_t cmd_short : 1;
  uint64_t decompress_enable : 1;
  uint64_t cmd_id_en : 4;
  uint64_t cmd_id : 20;
  uint64_t Reserved_1 : 3;
  uint64_t cmd_type : 4;
  uint64_t cmd_special_function : 3;
  uint64_t fill_constant_en : 1;
  uint64_t src_data_format : 3;
  uint64_t Reserved_2 : 21;
  uint64_t cmd_id_dep : 20;
  uint64_t Reserved_3 : 12;
  uint64_t constant_value : 32;
  uint64_t src_nstride : 32;
  uint64_t src_cstride : 32;
  uint64_t src_hstride : 32;
  uint64_t src_wstride : 32;
  uint64_t dst_nstride : 32;
  uint64_t dst_cstride : 32;
  uint64_t dst_hstride : 32;
  uint64_t dst_wstride : 32;
  uint64_t src_nsize : 16;
  uint64_t src_csize : 16;
  uint64_t src_hsize : 16;
  uint64_t src_wsize : 16;
  uint64_t dst_nsize : 16;
  uint64_t dst_csize : 16;
  uint64_t dst_hsize : 16;
  uint64_t dst_wsize : 16;
  uint64_t src_start_addr_l32 : 32;
  uint64_t src_start_addr_h8 : 8;
  uint64_t Reserved_4 : 24;
  uint64_t dst_start_addr_l32 : 32;
  uint64_t dst_start_addr_h8 : 8;
  uint64_t Reserved_5 : 24;
  uint64_t Reserved_6 : 32;
  uint64_t Reserved_7 : 32;
  uint64_t localmem_mask_l32 : 32;
  uint64_t localmem_mask_h32 : 32;
};

struct DMA_gather_reg {
  uint64_t intr_en : 1;
  uint64_t stride_enable : 1;
  uint64_t nchw_copy : 1;
  uint64_t cmd_short : 1;
  uint64_t decompress_enable : 1;
  uint64_t cmd_id_en : 4;
  uint64_t cmd_id : 20;
  uint64_t reserved_1 : 3;  // 使用不同的名称
  uint64_t cmd_type : 4;
  uint64_t cmd_special_function : 3;
  uint64_t fill_constant_en : 1;
  uint64_t src_data_format : 3;
  uint64_t reserved_2 : 21;  // 使用不同的名称
  uint64_t cmd_id_dep : 20;
  uint64_t reserved_3 : 12;  // 使用不同的名称
  uint64_t constant_value : 32;
  uint64_t src_cstride : 32;
  uint64_t src_hstride : 32;
  uint64_t dst_cstride : 32;
  uint64_t dst_hstride : 32;
  uint64_t index_cstride : 32;
  uint64_t index_hstride : 32;
  uint64_t reserved_4 : 16;  // 使用不同的名称
  uint64_t src_csize : 16;
  uint64_t src_hsize : 32;
  uint64_t src_wsize : 16;
  uint64_t dst_csize : 16;
  uint64_t dst_hsize : 32;
  uint64_t dst_wsize : 16;
  uint64_t index_csize : 16;
  uint64_t index_hsize : 32;
  uint64_t src_start_addr_l32 : 32;
  uint64_t src_start_addr_h8 : 8;
  uint64_t reserved_5 : 24;  // 使用不同的名称
  uint64_t dst_start_addr_l32 : 32;
  uint64_t dst_start_addr_h8 : 8;
  uint64_t reserved_6 : 24;  // 使用不同的名称
  uint64_t index_start_addr_l32 : 32;
  uint64_t index_start_addr_h8 : 8;
  uint64_t reserve : 24;  // 使用不同的名称
  uint64_t localmem_mask_l32 : 32;
  uint64_t localmem_mask_h32 : 32;
};

struct DMA_general_reg {
  uint64_t intr_en : 1;
  uint64_t stride_enable : 1;
  uint64_t nchw_copy : 1;
  uint64_t cmd_short : 1;
  uint64_t decompress_enable : 1;
  uint64_t cmd_id_en : 4;
  uint64_t cmd_id : 20;
  uint64_t reserved1 : 3;  // 改名为 reserved1
  uint64_t cmd_type : 4;
  uint64_t cmd_special_function : 3;
  uint64_t fill_constant_en : 1;
  uint64_t src_data_format : 3;
  uint64_t reserved2 : 21;  // 改名为 reserved2
  uint64_t cmd_id_dep : 20;
  uint64_t reserved3 : 12;
  uint64_t constant_value : 32;
  uint64_t src_nstride : 32;
  uint64_t src_cstride_move_length : 32;
  uint64_t src_hstride : 32;
  uint64_t src_wstride : 32;
  uint64_t dst_nstride : 32;
  uint64_t dst_cstride : 32;
  uint64_t dst_hstride : 32;
  uint64_t dst_wstride : 32;
  uint64_t src_nsize : 16;
  uint64_t src_csize : 16;
  uint64_t src_hsize : 16;
  uint64_t src_wsize : 16;
  uint64_t dst_nsize : 16;
  uint64_t dst_csize : 16;
  uint64_t dst_hsize : 16;
  uint64_t dst_wsize : 16;
  uint64_t src_start_addr_l32 : 32;
  uint64_t src_start_addr_h8 : 8;
  uint64_t reserved4 : 24;
  uint64_t dst_start_addr_l32 : 32;
  uint64_t dst_start_addr_h8 : 8;
  uint64_t reserved5 : 24;
  uint64_t reserved6 : 32;
  uint64_t reserved7 : 32;
  uint64_t localmem_mask_l32 : 32;
  uint64_t localmem_mask_h32 : 32;
};

struct DMA_masked_select_reg {
  uint64_t intr_en : 1;
  uint64_t stride_enable : 1;
  uint64_t nchw_copy : 1;
  uint64_t cmd_short : 1;
  uint64_t decompress_enable : 1;
  uint64_t cmd_id_en : 4;
  uint64_t cmd_id : 20;
  uint64_t reserved_1 : 3;
  uint64_t cmd_type : 4;
  uint64_t cmd_special_function : 3;
  uint64_t fill_constant_en : 1;
  uint64_t src_data_format : 3;
  uint64_t mask_data_format : 3;
  uint64_t reserved_2 : 18;
  uint64_t cmd_id_dep : 20;
  uint64_t reserved_3 : 12;
  uint64_t constant_value : 32;
  uint64_t src_nstride : 32;
  uint64_t src_cstride : 32;
  uint64_t src_hstride : 32;
  uint64_t src_wstride : 32;
  uint64_t dst_nstride : 32;
  uint64_t dst_cstride : 32;
  uint64_t dst_hstride : 32;
  uint64_t dst_wstride : 32;
  uint64_t src_nsize : 16;
  uint64_t src_csize : 16;
  uint64_t src_hsize : 16;
  uint64_t src_wsize : 16;
  uint64_t dst_nsize : 16;
  uint64_t dst_csize : 16;
  uint64_t dst_hsize : 16;
  uint64_t dst_wsize : 16;
  uint64_t src_start_addr_l32 : 32;
  uint64_t src_start_addr_h8 : 8;
  uint64_t reserved_4 : 24;
  uint64_t dst_start_addr_l32 : 32;
  uint64_t dst_start_addr_h8 : 8;
  uint64_t reserved_5 : 24;
  uint64_t mask_start_addr_l32 : 32;
  uint64_t mask_start_addr_h8 : 32;
  uint64_t localmem_mask_l32 : 32;
  uint64_t localmem_mask_h32 : 32;
};

struct DMA_matrix_reg {
  uint64_t intr_en : 1;
  uint64_t stride_enable : 1;
  uint64_t nchw_copy : 1;
  uint64_t cmd_short : 1;
  uint64_t decompress_enable : 1;
  uint64_t cmd_id_en : 4;
  uint64_t cmd_id : 20;
  uint64_t reserved_1 : 3;
  uint64_t cmd_type : 4;
  uint64_t cmd_special_function : 3;
  uint64_t fill_constant_en : 1;
  uint64_t src_data_format : 3;
  uint64_t reserved_2 : 21;
  uint64_t cmd_id_dep : 20;
  uint64_t reserved_3 : 12;
  uint64_t constant_value : 32;
  uint64_t src_nstride : 32;
  uint64_t src_cstride : 32;
  uint64_t src_hstride : 32;
  uint64_t src_wstride : 32;
  uint64_t dst_nstride : 32;
  uint64_t dst_cstride : 32;
  uint64_t dst_hstride : 32;
  uint64_t dst_wstride : 32;
  uint64_t src_nsize : 16;
  uint64_t src_csize : 16;
  uint64_t src_hsize : 16;
  uint64_t src_wsize : 16;
  uint64_t dst_nsize : 16;
  uint64_t dst_csize : 16;
  uint64_t dst_hsize : 16;
  uint64_t dst_wsize : 16;
  uint64_t src_start_addr_h32 : 32;
  uint64_t src_start_addr_l8 : 8;
  uint64_t reserved_4 : 24;
  uint64_t dst_start_addr_h32 : 32;
  uint64_t dst_start_addr_l8 : 8;
  uint64_t reserved_5 : 24;
  uint64_t reserved_6 : 32;
  uint64_t reserved_7 : 32;
  uint64_t localmem_mask_l32 : 32;
  uint64_t localmem_mask_h32 : 32;
};

struct DMA_scatter_reg {
  uint64_t intr_en : 1;
  uint64_t stride_enable : 1;
  uint64_t nchw_copy : 1;
  uint64_t cmd_short : 1;
  uint64_t decompress_enable : 1;
  uint64_t cmd_id_en : 4;
  uint64_t cmd_id : 20;
  uint64_t reserved_1 : 3;
  uint64_t cmd_type : 4;
  uint64_t cmd_special_function : 3;
  uint64_t fill_constant_en : 1;
  uint64_t src_data_format : 3;
  uint64_t cmd_id_dep : 20;
  uint64_t reserved_2 : 12;
  uint64_t constant_value : 32;
  uint64_t src_cstride : 32;
  uint64_t src_hstride : 32;
  uint64_t dst_cstride : 32;
  uint64_t dst_hstride : 32;
  uint64_t index_cstride : 32;
  uint64_t index_hstride : 32;
  uint64_t reserved_3 : 16;
  uint64_t src_csize : 16;
  uint64_t src_hsize : 32;
  uint64_t src_wsize : 16;
  uint64_t dst_csize : 16;
  uint64_t dst_hsize : 32;
  uint64_t dst_wsize : 16;
  uint64_t index_csize : 16;
  uint64_t index_hsize : 32;
  uint64_t src_start_addr_l32 : 32;
  uint64_t src_start_addr_h8 : 8;
  uint64_t reserved_4 : 24;
  uint64_t dst_start_addr_l32 : 32;
  uint64_t dst_start_addr_h8 : 8;
  uint64_t reserved_5 : 24;
  uint64_t index_start_addr_l32 : 32;
  uint64_t index_start_addr_h8 : 8;
  uint64_t reserve : 24;
  uint64_t localmem_mask_l32 : 32;
  uint64_t localmem_mask_h32 : 32;
};

struct DMA_tensor_0x000__reg {
  uint64_t intr_en : 1;
  uint64_t stride_enable : 1;
  uint64_t nchw_copy : 1;
  uint64_t cmd_short : 1;
  uint64_t decompress_enable : 1;
  uint64_t cmd_id_en : 4;
  uint64_t cmd_id : 20;
  uint64_t Reserved_1 : 3;  // Give it a unique name
  uint64_t cmd_type : 4;
  uint64_t cmd_special_function : 3;
  uint64_t fill_constant_en : 1;
  uint64_t src_data_format : 3;
  uint64_t Reserved_2 : 21;  // Give it a unique name
  uint64_t cmd_id_dep : 20;
  uint64_t Reserved_3 : 12;  // Give it a unique name
  uint64_t constant_value : 32;
  uint64_t src_nstride : 32;
  uint64_t src_cstride : 32;
  uint64_t src_hstride : 32;
  uint64_t src_wstride : 32;
  uint64_t dst_nstride : 32;
  uint64_t dst_cstride : 32;
  uint64_t dst_hstride : 32;
  uint64_t dst_wstride : 32;
  uint64_t src_nsize : 16;
  uint64_t src_csize : 16;
  uint64_t src_hsize : 16;
  uint64_t src_wsize : 16;
  uint64_t dst_nsize : 16;
  uint64_t dst_csize : 16;
  uint64_t dst_hsize : 16;
  uint64_t dst_wsize : 16;
  uint64_t src_start_addr_l32 : 32;
  uint64_t src_start_addr_h8 : 8;
  uint64_t Reserved_4 : 24;  // Give it a unique name
  uint64_t dst_start_addr_l32 : 32;
  uint64_t dst_start_addr_h8 : 8;
  uint64_t Reserved_5 : 24;  // Give it a unique name
  uint64_t Reserved_6 : 32;  // Give it a unique name
  uint64_t Reserved_7 : 32;  // Give it a unique name
  uint64_t localmem_mask_l32 : 32;
  uint64_t localmem_mask_h32 : 32;
};

struct TiuHead {
  uint64_t cmd_short : 1;
  uint64_t cmd_id : 20;
  uint64_t cmd_id_dep : 20;
  uint64_t tsk_typ : 4;
  uint64_t tsk_eu_typ : 5;
};

struct DmaHead {
  uint64_t intr_en : 1;
  uint64_t stride_enable : 1;
  uint64_t nchw_copy : 1;
  uint64_t cmd_short : 1;
  uint64_t decompress_enable : 1;
  uint64_t cmd_id_en : 4;
  uint64_t cmd_id : 20;
  uint64_t reserved : 3;
  uint64_t cmd_type : 4;
  uint64_t cmd_sp_func : 3;
};

enum DmaMap {
  DMA_tensor = 0,
  DMA_matrix = 1,
  DMA_masked_select = 2,
  DMA_general = 3,
  DMA_cw_transpose = 4,
  DMA_nonzero = 5,
  sDMA_sys = 6,
  DMA_gather = 7,
  DMA_scatter = 8
};

void gdma_parse(void* buffer, size_t& size, size_t& dsr_size);
void tiu_parse(void* buffer);

bm_data_type_t convert_cmd_dtype_into_bm_data_type(uint64_t cmd_dtype) {
  switch (cmd_dtype) {
    case 0:
      return BM_INT8;
    case 1:
      return BM_FLOAT16;
    case 2:
      return BM_FLOAT32;
    case 3:
      return BM_INT16;
    case 4:
      return BM_INT32;
    case 5:
      return BM_BFLOAT16;
    case 6:
      return BM_INT4;
    case 7:
      return BM_UINT8;
    default:
      // error
      assert(0);
  }
}

void gdma_parse(void* buffer, size_t& size, size_t& dsr_size) {
  DmaHead* dma_head = (DmaHead*)buffer;
  auto dma_id = (DmaMap)dma_head->cmd_type;
  if (dma_id == DMA_tensor) {
    DMA_tensor_0x000__reg* dma_tensor = (DMA_tensor_0x000__reg*)buffer;
    // debug << "DMA_tensor src_data_format " << dma_tensor->src_data_format;
    size = dma_tensor->src_nsize * dma_tensor->src_csize *
           dma_tensor->src_hsize * dma_tensor->src_wsize;
    size *= bmrt_data_type_size(
        convert_cmd_dtype_into_bm_data_type(dma_tensor->src_data_format));
    dsr_size = dma_tensor->dst_nsize * dma_tensor->dst_csize *
               dma_tensor->dst_hsize * dma_tensor->dst_wsize;
    dsr_size *= bmrt_data_type_size(
        convert_cmd_dtype_into_bm_data_type(dma_tensor->src_data_format));
  } else if (dma_id == DMA_matrix) {
    auto dma_matrix = (DMA_matrix_reg*)buffer;
    size = 1;
    dsr_size = 1;
    if (dma_matrix->src_nsize != 0) {
      size *= dma_matrix->src_nsize;
    }
    if (dma_matrix->src_csize != 0) {
      size *= dma_matrix->src_csize;
    }
    if (dma_matrix->src_hsize != 0) {
      size *= dma_matrix->src_hsize;
    }
    if (dma_matrix->src_wsize != 0) {
      size *= dma_matrix->src_wsize;
    }
    size *= bmrt_data_type_size(
        convert_cmd_dtype_into_bm_data_type(dma_matrix->src_data_format));
    // debug << "nchw " << dma_matrix->src_nsize << " " << dma_matrix->src_csize
    // << " " << dma_matrix->src_hsize << " " << dma_matrix->src_wsize << " " <<
    // "src size " << size << " ";
    if (dma_matrix->dst_nsize != 0) {
      dsr_size *= dma_matrix->dst_nsize;
    }
    if (dma_matrix->dst_csize != 0) {
      dsr_size *= dma_matrix->dst_csize;
    }
    if (dma_matrix->dst_hsize != 0) {
      dsr_size *= dma_matrix->dst_hsize;
    }
    if (dma_matrix->dst_wsize != 0) {
      dsr_size *= dma_matrix->dst_wsize;
    }
    dsr_size *= bmrt_data_type_size(
        convert_cmd_dtype_into_bm_data_type(dma_matrix->src_data_format));
    // debug << "nchw " << dma_matrix->dst_nsize << " " << dma_matrix->dst_csize
    // << " " << dma_matrix->dst_hsize << " " << dma_matrix->dst_wsize << " " <<
    // "dst size " << dsr_size << debugendl;
  } else {
    assert(0);
  }
}

#endif  // __CMD_H__