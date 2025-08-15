#include "tpu_kernel.h"
#include "tpu_api_protocol.h"
#define L_ROW_ 0
#define L_COL_ 1
#define R_COL_ 2
#define I_BATCH_ 3

#define L_DATA 0
#define R_DATA 1
#define BIAS_DATA 2
#define Y_DATA 3

#define NO_USE 0

typedef struct {
  int shape[I_BATCH_ + 1];
  int idx[I_BATCH_ + 1];
  bool hold_in_lmem[2];
} fc_slice_info_t;

static inline system_addr_t fc_get_slice_global_addr(
  system_addr_t global_addr,
  int batch_pos,
  int row_pos,
  int col_pos,
  int row_num,
  int col_num,
  int row_slice_num,
  int col_slice_num,
  data_type_t dtype)
{
  u64 offset = (((u64)batch_pos * (u64)row_num * (u64)col_num) +
                ((u64)row_pos * (u64)row_slice_num * (u64)col_num) +
                ((u64)col_pos * (u64)col_slice_num));
  return (global_addr + offset * tpu_data_type_size(dtype));
}

static bool fc_data_split_(
  int L_row_num,
  int L_col_num,
  int R_col_num,
  int L_w,
  int R_w,
  int have_bias,
  int start_npu,
  int* slice_num, // {L_row_slice, L_col_slice, R_col_slice}
  data_type_t LR_ext_dtype,
  data_type_t Y_ext_dtype,
  bool Y_has_buffer, // if true, final output need 1 bank
  data_type_t Y_dtype)
{
  /* 16 banks: 2 bank for input and bias, 2 bank for weight,
     and 2 banks for output.*/
  int max_cnt = 65535;
  int bank_num = tpu_bank_num();
  int bank_size = tpu_local_mem_size_per_npu() / bank_num;
  int npu_num = tpu_npu_num();
  int L_avail_size = 2 * bank_size;
  int R_avail_size = 2 * bank_size;
  int Y_avail_size = 2 * bank_size;

  // split R col
  int R_c = DIV_UP(R_col_num, R_w);
  dim4 R_stride = {0}, R_shape = {L_col_num, R_c, 1, R_w};
  tpu_aligned_stride(&R_stride, start_npu, &R_shape, LR_ext_dtype);
  int R_c_secs = DIV_UP(R_shape.n * R_stride.n * tpu_data_type_size(LR_ext_dtype), R_avail_size);
  int R_c_slice = DIV_UP(R_c, R_c_secs);
  R_c_slice = MIN(R_c_slice, max_cnt);
  // align to npu_num
  R_c_slice = ALIGN(R_c_slice, npu_num);

  // split L row
  int L_c = DIV_UP(L_col_num, L_w);
  dim4 L_stride = {0}, L_shape = {L_row_num, L_c, 1, L_w};
  tpu_aligned_stride(&L_stride, start_npu, &L_shape, LR_ext_dtype);
  int L_row_secs = DIV_UP(L_shape.n * L_stride.n * tpu_data_type_size(LR_ext_dtype),
                          L_avail_size);
  int L_row_slice = DIV_UP(L_row_num, L_row_secs);
  L_row_slice = MIN(L_row_slice, max_cnt);

  // split L col
  int bias_size = 0;
  if (have_bias) {
    dim4 bias_shape = {1, R_c_slice, 1, R_w}, bias_stride = {0};
    tpu_aligned_stride(&bias_stride, start_npu, &bias_shape, LR_ext_dtype);
    bias_size = bias_stride.n * bias_shape.n * tpu_data_type_size(LR_ext_dtype);
    bias_size = ALIGN(bias_size, 64);
  }
  int L_c_secs = 1, L_c_slice = 1;
  if (L_col_num > max_cnt) L_c_secs = (L_col_num - 1) / max_cnt;
  L_c_slice = DIV_UP(L_c, L_c_secs);

  while (1) {
    dim4 Y_stride = {0}, Y_ext_stride = {0}, Y_shape = {L_row_slice, R_c_slice, 1, R_w};
    tpu_aligned_stride(&Y_ext_stride, start_npu, &Y_shape, Y_ext_dtype);
    if (Y_has_buffer) {
      tpu_aligned_stride(&Y_stride, start_npu, &Y_shape, Y_dtype);
    }
    if (Y_shape.n * Y_ext_stride.n * tpu_data_type_size(Y_ext_dtype) > Y_avail_size ||
        (Y_has_buffer && Y_shape.n * Y_stride.n * tpu_data_type_size(Y_dtype) > bank_size)) {
      if (L_row_secs < L_row_num) {
        L_row_secs++;
        L_row_slice = DIV_UP(L_row_num, L_row_secs);
      } else if (R_c_secs < R_c) {
        R_c_secs++;
        R_c_slice = DIV_UP(R_c, R_c_secs);
      } else return false;
      continue;
    }

    L_shape.n = L_row_slice, L_shape.c = L_c_slice, L_shape.h = 1, L_shape.w = L_w;
    tpu_aligned_stride(&L_stride, start_npu, &L_shape, LR_ext_dtype);
    if (L_shape.n * L_stride.n * tpu_data_type_size(LR_ext_dtype) > (L_avail_size - bias_size)) {
      if (L_row_secs < L_row_num) {
        L_row_secs++;
        L_row_slice = DIV_UP(L_row_num, L_row_secs);
      } else if (L_c_secs < L_c) {
        L_c_secs++;
        L_c_slice = DIV_UP(L_c, L_c_secs);
      } else return false;
      continue;
    }

    R_shape.n = MIN(L_c_slice * L_w, L_col_num), R_shape.c = R_c_slice, R_shape.h = 1, R_shape.w = R_w;
    tpu_aligned_stride(&R_stride, start_npu, &R_shape, LR_ext_dtype);
    if (R_shape.n * R_stride.n * tpu_data_type_size(LR_ext_dtype) > (R_avail_size)) {
      if (R_c_slice > npu_num) {
        R_c_slice -= npu_num;
        R_c_secs = DIV_UP(R_c, R_c_slice);
      } else if (L_c_secs < L_c) {
        L_c_secs++;
        L_c_slice = DIV_UP(L_c, L_c_secs);
      } else TPUKERNEL_ASSERT(0);
      continue;
    }
    break;
  }

  slice_num[L_ROW_] = MIN(L_row_slice, L_row_num);
  slice_num[L_COL_] = MIN(L_c_slice * L_w, L_col_num);
  slice_num[R_COL_] = MIN(R_c_slice * R_w, R_col_num);
}

// fp32/fp16/bf16/int32/uint32/int16/uint16
void tpu_general_matmul_(
  system_addr_t L_global_addr,
  system_addr_t R_global_addr,
  system_addr_t bias_global_addr,
  system_addr_t Y_global_addr,
  int input_batch,
  int L_row_num,
  int L_col_num,
  int R_col_num,
  int R_transpose,
  int have_bias,
  data_type_t L_dtype,
  data_type_t R_dtype,
  data_type_t Y_dtype,
  int if_relu,
  float relu_upper_limit)
{
  /* memory layout
   * 2 bank for L buffer(fp32) 2 bank for R buffer(fp32)
   * 2 bank for L, 2 bank for R and bias
   * if Y need buffer, 1 bank for Y, 2 bank for Y_buffer
   * else 2 bank for Y
   */
  data_type_t bias_dtype = L_dtype;
  data_type_t LR_ext_dtype = L_dtype, Y_ext_dtype = Y_dtype, Y_orig_dtype = Y_dtype;
  bool Y_has_buffer = false;
  if (L_dtype == DT_FP16 || L_dtype == DT_BFP16) {
    TPUKERNEL_ASSERT(R_dtype == L_dtype);
    TPUKERNEL_ASSERT(Y_dtype == DT_FP32 || Y_dtype == L_dtype);
    LR_ext_dtype = DT_FP32;
    Y_ext_dtype = DT_FP32;
    if (Y_dtype != DT_FP32) Y_has_buffer = true;
  }
  if (tpu_is_data_type_int(L_dtype)) {
    // support add result if L_dtype is int8/uint8, int16/uint16, int32/uint32
    TPUKERNEL_ASSERT(tpu_is_data_type_int(R_dtype) && !have_bias);
    TPUKERNEL_ASSERT(tpu_data_type_size(R_dtype) == tpu_data_type_size(L_dtype));
    //for hik special case
    if (Y_dtype == DT_FP32)
      Y_dtype = DT_INT32;
    TPUKERNEL_ASSERT(Y_dtype == DT_INT32 || Y_dtype == DT_UINT32);
    if (tpu_is_data_type_signed(L_dtype) || tpu_is_data_type_signed(R_dtype))
      Y_ext_dtype = DT_INT32;
    else
      Y_ext_dtype = DT_UINT32;
  }
  if (L_dtype == DT_FP32) {
    TPUKERNEL_ASSERT(R_dtype == DT_FP32 && Y_dtype == DT_FP32);
  }

  // bf16/fp16 use fp32 to malloc local memory
  int L_w = tpu_eu_num(L_dtype) * 2;
  int R_w = tpu_eu_num(R_dtype) * 2;
  int slice_num[3] = {0};

  // adjust L_w and R_w for better performance
  int cur_L_w = L_w, cur_R_w = R_w;
  int L_dsize = tpu_data_type_size(L_dtype);
  int R_dsize = tpu_data_type_size(R_dtype);
  while (true) {
    bool ret = fc_data_split_(L_row_num, L_col_num, R_col_num, cur_L_w, cur_R_w,
                             have_bias, 0, slice_num, LR_ext_dtype, Y_ext_dtype,
                             Y_has_buffer, Y_dtype);
    if (ret) {
      L_w = cur_L_w;
      R_w = cur_R_w;
    } else {
      break;
    }

    float mm_cycle = slice_num[L_ROW_] *
                     DIV_UP(DIV_UP(slice_num[R_COL_], cur_R_w), NPU_NUM) *
                     DIV_UP(cur_R_w, tpu_eu_num(R_dtype)) * slice_num[L_COL_];
    float BW = 58 * MIN(cur_L_w * L_dsize, 256) / 256.;
    float L_gdma_cycle = slice_num[L_ROW_] * slice_num[L_COL_] * L_dsize / BW;
    BW = 58. * MIN(cur_R_w * R_dsize, 256) / 256.;
    float R_gdma_cycle = slice_num[L_COL_] * slice_num[R_COL_] * R_dsize / BW;

    if (R_gdma_cycle > mm_cycle && cur_R_w * R_dsize < 256)
      cur_R_w += tpu_eu_num(R_dtype);
    else if (L_gdma_cycle > mm_cycle && cur_L_w * L_dsize < 256)
      cur_L_w += tpu_eu_num(L_dtype);
    else
      break;
  }
  //secs calc
  int slice_secs[3] = {DIV_UP(L_row_num, slice_num[L_ROW_]),
                       DIV_UP(L_col_num, slice_num[L_COL_]),
                       DIV_UP(R_col_num, slice_num[R_COL_])};

  dim4 shape = {slice_num[0], DIV_UP(slice_num[1], L_w), 1, L_w};
  dim4 stride = {0};
  tpu_aligned_stride(&stride, 0, &shape, LR_ext_dtype);
  int L_size = stride.n * shape.n * tpu_data_type_size(LR_ext_dtype);

  shape.n = slice_num[1], shape.c = DIV_UP(slice_num[2], R_w), shape.h = 1, shape.w = R_w;
  tpu_aligned_stride(&stride, 0, &shape, LR_ext_dtype);
  int R_size = stride.n * shape.n * tpu_data_type_size(LR_ext_dtype);
  int bias_size = have_bias ? stride.n * tpu_data_type_size(LR_ext_dtype) : 0;

  shape.n = slice_num[0], shape.c = DIV_UP(slice_num[2], R_w), shape.h = 1, shape.w = R_w;
  tpu_aligned_stride(&stride, 0, &shape, Y_ext_dtype);
  int Y_size = stride.n * shape.n * tpu_data_type_size(Y_ext_dtype);

  // assign local addr
  int bank_num = tpu_bank_num();
  TPUKERNEL_ASSERT(bank_num == 16);
  int bank_size = tpu_local_mem_size_per_npu() / bank_num;
  local_addr_t L_l_addr[2] = {0, 2 * bank_size};
  local_addr_t R_l_addr[2] = {4 * bank_size, 6 * bank_size};
  local_addr_t Y_l_addr[2] = {8 * bank_size, 10 * bank_size};
  local_addr_t l_buffer[3] = {12 * bank_size, 14 * bank_size,  -1}; // {L, R, Y}
  local_addr_t bias_l_addr[2] = {0};
  if (have_bias) {
    bias_l_addr[0] = ALIGN(L_l_addr[0] + L_size, 64);
    bias_l_addr[1] = ALIGN(L_l_addr[1] + L_size, 64);
  }
  if (Y_has_buffer) {
    Y_l_addr[1] = 9 * bank_size;
    l_buffer[2] = 10 * bank_size;
  }

  TPUKERNEL_ASSERT(((int)bias_l_addr[0] + bias_size) <= 2 * bank_size);
  TPUKERNEL_ASSERT(R_size <= 2 * bank_size);
  TPUKERNEL_ASSERT(Y_size <= 2 * bank_size);

  unsigned long long slice_global_offset[Y_DATA + 1] = {0};
  bool begin_cal = false, end_cal = false, all_done = false;
  int in_pingpong_idx = 0, out_pingpong_idx = 0;
  int L_pingpong_idx = 0, R_pingpong_idx = 0;
  fc_slice_info_t cal_info = {0}, load_info = {0}, store_info = {0};
  for (load_info.idx[I_BATCH_] = 0; (load_info.idx[I_BATCH_] < input_batch || !all_done); load_info.idx[I_BATCH_]++) {
    load_info.shape[L_ROW_] = 1;

    for (load_info.idx[L_ROW_] = 0; (load_info.idx[L_ROW_] < slice_secs[L_ROW_] && !all_done); load_info.idx[L_ROW_]++) {
      load_info.shape[L_ROW_] = MIN(slice_num[L_ROW_], L_row_num - load_info.idx[L_ROW_] * slice_num[L_ROW_]);

      for (load_info.idx[R_COL_] = 0; (load_info.idx[R_COL_] < slice_secs[R_COL_] && !all_done); load_info.idx[R_COL_]++) {
        load_info.shape[R_COL_] = MIN(slice_num[R_COL_], R_col_num - load_info.idx[R_COL_] * slice_num[R_COL_]);

        for (load_info.idx[L_COL_] = 0; (load_info.idx[L_COL_] < slice_secs[L_COL_] && !all_done); load_info.idx[L_COL_]++) {
          load_info.shape[L_COL_] = MIN(slice_num[L_COL_], L_col_num - load_info.idx[L_COL_] * slice_num[L_COL_]);
          //parallel pipeline: store、load、calc
          tpu_parallel_start();
          // store output
          if (end_cal) {
            slice_global_offset[Y_DATA] = fc_get_slice_global_addr(
                                            Y_global_addr,
                                            store_info.idx[I_BATCH_],
                                            store_info.idx[L_ROW_],
                                            store_info.idx[R_COL_],
                                            L_row_num,
                                            R_col_num,
                                            slice_num[L_ROW_],
                                            slice_num[R_COL_],
                                            Y_dtype);
            //for hik special case, convert int32 to fp32
            /*if (Y_dtype != Y_orig_dtype && Y_dtype == DT_INT32) {
                shape.n = store_info.shape[L_ROW_], shape.c = DIV_UP(store_info.shape[R_COL_], R_w);
                shape.h = 1, shape.w = MIN(R_w, store_info.shape[R_COL_]);
                dim4 src_stride = {0}, dst_stride = {0};
                tpu_aligned_stride(&src_stride, 0, &shape, Y_dtype);
                tpu_aligned_stride(&dst_stride, 0, &shape, Y_orig_dtype);
                tpu_bdc_cast(Y_l_addr[1 - out_pingpong_idx],
                             Y_l_addr[1 - out_pingpong_idx],
                             &shape,
                             &dst_stride,
                             &src_stride,
                             DT_FP32,
                             Y_dtype,
                             NO_USE);
            }*/
            tpu_gdma_matrix_L2S(slice_global_offset[Y_DATA],
                                Y_l_addr[1 - out_pingpong_idx],
                                store_info.shape[L_ROW_],
                                store_info.shape[R_COL_],
                                MIN(R_w, store_info.shape[R_COL_]),
                                R_col_num,
                                (Y_orig_dtype == Y_dtype) ? Y_dtype : Y_orig_dtype);
            end_cal = false;
          }

          if (load_info.idx[I_BATCH_] < input_batch) {
            // load L
            if (slice_secs[L_COL_] != 1 || load_info.idx[R_COL_] == 0) {
              slice_global_offset[L_DATA] = fc_get_slice_global_addr(
                                              L_global_addr,
                                              load_info.idx[I_BATCH_],
                                              load_info.idx[L_ROW_],
                                              load_info.idx[L_COL_],
                                              L_row_num,
                                              L_col_num,
                                              slice_num[L_ROW_],
                                              slice_num[L_COL_],
                                              L_dtype);
              tpu_gdma_matrix_S2L(L_l_addr[L_pingpong_idx],
                                  slice_global_offset[L_DATA],
                                  load_info.shape[L_ROW_],
                                  load_info.shape[L_COL_],
                                  MIN(L_w, load_info.shape[L_COL_]),
                                  L_col_num,
                                  L_dtype);
              load_info.hold_in_lmem[L_DATA] = false;
            } else load_info.hold_in_lmem[L_DATA] = true;

            // load R
            if (slice_secs[L_COL_] != 1 || slice_secs[R_COL_] != 1 || load_info.idx[L_ROW_] == 0) {
              slice_global_offset[R_DATA] = fc_get_slice_global_addr(
                    R_global_addr,
                    load_info.idx[I_BATCH_],
                    R_transpose ? load_info.idx[R_COL_] : load_info.idx[L_COL_],
                    R_transpose ? load_info.idx[L_COL_] : load_info.idx[R_COL_],
                    R_transpose ? R_col_num : L_col_num,
                    R_transpose ? L_col_num : R_col_num,
                    R_transpose ? slice_num[R_COL_] : slice_num[L_COL_],
                    R_transpose ? slice_num[L_COL_] : slice_num[R_COL_],
                    R_dtype);
              if (R_transpose) {
                tpu_gdma_matrix_trans_S2L(R_l_addr[R_pingpong_idx],
                                          slice_global_offset[R_DATA],
                                          load_info.shape[R_COL_],
                                          load_info.shape[L_COL_],
                                          MIN(R_w, load_info.shape[R_COL_]),
                                          L_col_num,
                                          R_dtype);
              } else {
                tpu_gdma_matrix_S2L(R_l_addr[R_pingpong_idx],
                                    slice_global_offset[R_DATA],
                                    load_info.shape[L_COL_],
                                    load_info.shape[R_COL_],
                                    MIN(R_w, load_info.shape[R_COL_]),
                                    R_col_num,
                                    R_dtype);
              }
              load_info.hold_in_lmem[R_DATA] = false;
            } else load_info.hold_in_lmem[R_DATA] = true;

            // load bias
            bool gdma_bias = (load_info.idx[L_COL_] == slice_secs[L_COL_] - 1) && have_bias;
            if (gdma_bias) {
              slice_global_offset[BIAS_DATA] = fc_get_slice_global_addr(
                                                  bias_global_addr,
                                                  0, 0, load_info.idx[R_COL_],
                                                  1, R_col_num, 1,
                                                  slice_num[R_COL_], bias_dtype);

              tpu_gdma_matrix_S2L(bias_l_addr[in_pingpong_idx],
                                  slice_global_offset[BIAS_DATA],
                                  1,
                                  load_info.shape[R_COL_],
                                  MIN(R_w, load_info.shape[R_COL_]),
                                  R_col_num,
                                  bias_dtype);
            }
          }

          // calculate matrix multiply
          bool cal_bias = begin_cal && (load_info.idx[L_COL_] == 0) && have_bias;
          if (begin_cal) {
            local_addr_t cur_Laddr = L_l_addr[1 - L_pingpong_idx];
            local_addr_t cur_Raddr = R_l_addr[1 - R_pingpong_idx];
            local_addr_t cur_bias_addr = bias_l_addr[1 - in_pingpong_idx];
            // convert L R from FP16/BFP16 to FP32
            if (L_dtype == DT_FP16 || L_dtype == DT_BFP16) {
              cur_Laddr = l_buffer[0]; cur_Raddr = l_buffer[1];
              cur_bias_addr = ALIGN(cur_Laddr + L_size, 64);

              dim4 src_stride = {0}, dst_stride = {0};
              if (!cal_info.hold_in_lmem[L_DATA]) {
                shape.n = cal_info.shape[L_ROW_], shape.c = DIV_UP(cal_info.shape[L_COL_], L_w);
                shape.h = 1, shape.w = MIN(L_w, cal_info.shape[L_COL_]);
                tpu_aligned_stride(&src_stride, 0, &shape, L_dtype);
                tpu_aligned_stride(&dst_stride, 0, &shape, DT_FP32);
                tpu_bdc_cast(cur_Laddr,
                             L_l_addr[1 - L_pingpong_idx],
                             &shape,
                             &dst_stride,
                             &src_stride,
                             DT_FP32,
                             L_dtype,
                             NO_USE);
              }
              if (!cal_info.hold_in_lmem[R_DATA]) {
                shape.n = cal_info.shape[L_COL_], shape.c = DIV_UP(cal_info.shape[R_COL_], R_w);
                shape.h = 1, shape.w = MIN(R_w, cal_info.shape[R_COL_]);
                tpu_aligned_stride(&src_stride, 0, &shape, R_dtype);
                tpu_aligned_stride(&dst_stride, 0, &shape, DT_FP32);
                tpu_bdc_cast(cur_Raddr,
                             R_l_addr[1 - R_pingpong_idx],
                             &shape,
                             &dst_stride,
                             &src_stride,
                             DT_FP32,
                             R_dtype,
                             NO_USE);
              }
              if (cal_bias) {
                shape.n = 1; shape.c = DIV_UP(cal_info.shape[R_COL_], R_w);
                shape.h = 1; shape.w = MIN(R_w, cal_info.shape[R_COL_]);
                tpu_aligned_stride(&src_stride, 0, &shape, bias_dtype);
                tpu_aligned_stride(&dst_stride, 0, &shape, DT_FP32);
                tpu_bdc_cast(cur_bias_addr,
                            bias_l_addr[1 - in_pingpong_idx],
                            &shape,
                            &dst_stride,
                            &src_stride,
                            DT_FP32,
                            bias_dtype,
                            NO_USE);
              }
            }

            // matrix mul
            local_addr_t cur_Yaddr = Y_l_addr[out_pingpong_idx];
            if (tpu_is_data_type_fp(Y_dtype)) {
              if (Y_dtype == DT_FP16 || Y_dtype == DT_BFP16) cur_Yaddr = l_buffer[2];
              tpu_bdc_fp32_mm(cur_Yaddr,
                              cur_Laddr,
                              cur_Raddr,
                              cur_bias_addr,
                              cal_info.shape[L_ROW_],
                              cal_info.shape[L_COL_],
                              cal_info.shape[R_COL_],
                              MIN(L_w, cal_info.shape[L_COL_]),
                              MIN(R_w, cal_info.shape[R_COL_]),
                              cal_bias,
                              cal_info.idx[L_COL_] > 0);
            } else {
              if (cal_info.idx[L_COL_] > 0 ) {
                //for add result, switch to other out buf
                cur_Yaddr = Y_l_addr[1- out_pingpong_idx];
              }

              tpu_bdc_int_mm(cur_Yaddr,
                             L_l_addr[1 - L_pingpong_idx],
                             R_l_addr[1 - R_pingpong_idx],
                             cal_info.shape[L_ROW_],
                             cal_info.shape[L_COL_],
                             cal_info.shape[R_COL_],
                             MIN(L_w, cal_info.shape[L_COL_]),
                             MIN(R_w, cal_info.shape[R_COL_]),
                             L_dtype,
                             R_dtype,
                             0,
                             0);
                if (cal_info.idx[L_COL_] > 0){
                  //add result
                  shape.n = slice_num[0], shape.c = DIV_UP(slice_num[2], R_w), shape.h = 1, shape.w = R_w;
                  tpu_bdc_int_add(
                                  Y_l_addr[out_pingpong_idx],
                                  Y_l_addr[out_pingpong_idx],
                                  cur_Yaddr,
                                  &shape,
                                  0x00,
                                  0x00,
                                  0x00,
                                  Y_dtype,
                                  Y_dtype,
                                  Y_dtype,
                                  0,
                                  0,
                                  true);
                }
            }

            if (load_info.idx[L_COL_] == 0) {
              if (if_relu) {
                shape.n = cal_info.shape[L_ROW_], shape.c = DIV_UP(cal_info.shape[R_COL_], R_w);
                shape.h = 1, shape.w = MIN(R_w, cal_info.shape[R_COL_]);
                tpu_aligned_stride(&stride, 0, &shape, Y_ext_dtype);
                tpu_bdc_relu(cur_Yaddr,
                             cur_Yaddr,
                             &shape,
                             &stride,
                             &stride,
                             Y_ext_dtype);
                if (relu_upper_limit > 0.f) {
                  scalar_t src_upper_limit = {.f32 = relu_upper_limit};
                  tpu_bdc_min_C(cur_Yaddr,
                                cur_Yaddr,
                                tpu_cast(src_upper_limit, Y_ext_dtype, DT_FP32, RM_HALF_AWAY_FROM_ZERO),
                                &shape,
                                &stride,
                                &stride,
                                Y_ext_dtype);
                }
              }

              // convert FP32 to FP16 or BFP16
              if (Y_dtype == DT_FP16 || Y_dtype == DT_BFP16) {
                shape.n = cal_info.shape[L_ROW_], shape.c = DIV_UP(cal_info.shape[R_COL_], R_w);
                shape.h = 1, shape.w = MIN(R_w, cal_info.shape[R_COL_]);
                dim4 src_stride = {0}, dst_stride = {0};
                tpu_aligned_stride(&src_stride, 0, &shape, DT_FP32);
                tpu_aligned_stride(&dst_stride, 0, &shape, Y_dtype);
                tpu_bdc_cast(Y_l_addr[out_pingpong_idx],
                             cur_Yaddr,
                             &shape,
                             &dst_stride,
                             &src_stride,
                             Y_dtype,
                             DT_FP32,
                             NO_USE);
              }

              //for hik special case, convert int32 to fp32
              if (Y_dtype != Y_orig_dtype && Y_dtype == DT_INT32) {
                shape.n = cal_info.shape[L_ROW_], shape.c = DIV_UP(cal_info.shape[R_COL_], R_w);
                shape.h = 1, shape.w = MIN(R_w, cal_info.shape[R_COL_]);
                dim4 src_stride = {0}, dst_stride = {0};
                tpu_aligned_stride(&src_stride, 0, &shape, Y_dtype);
                tpu_aligned_stride(&dst_stride, 0, &shape, Y_orig_dtype);
                tpu_bdc_cast(Y_l_addr[out_pingpong_idx],
                             Y_l_addr[out_pingpong_idx],
                             &shape,
                             &dst_stride,
                             &src_stride,
                             DT_FP32,
                             Y_dtype,
                             NO_USE);
              }
            }
          }

          tpu_parallel_end();

          if (!load_info.hold_in_lmem[L_DATA])
            L_pingpong_idx = 1 - L_pingpong_idx;
          if (!load_info.hold_in_lmem[R_DATA])
            R_pingpong_idx = 1 - R_pingpong_idx;
          in_pingpong_idx = 1 - in_pingpong_idx;

          if (begin_cal && load_info.idx[L_COL_] == 0) {
            out_pingpong_idx = 1 - out_pingpong_idx;
            store_info = cal_info;
            end_cal = true;
          }
          cal_info = load_info;
          begin_cal = true;
          if (load_info.idx[I_BATCH_] == input_batch) {
            begin_cal = false;
            end_cal = true;
            if (load_info.idx[L_COL_] >= 1 || load_info.idx[R_COL_] >= 1 || load_info.idx[L_ROW_] >= 1)
              all_done = true;
          }
          if(load_info.idx[I_BATCH_] > input_batch) {
            begin_cal = false;
            all_done = true;
          }
        }
      }
    }
  }
}

#define R_W_ 0
#define L_W_ 1

inline static void pipeline_move(int *array, int num) {
  for (int i = num - 1; i > 0; i--) {
    array[i] = array[i - 1];
  }
}

static int fc_fix8b_out_neuron_slice(
    int output_neuron_num,
    int out_W_param)
{

  int max_output_neuron_num = out_W_param * tpu_npu_num();
  int out_neuron_slice = max_output_neuron_num > output_neuron_num ?
                            output_neuron_num : max_output_neuron_num;
  return out_neuron_slice;
}

static bool fc_fix8b_data_split(
  int L_row_num,
  int L_col_num,
  int R_col_num,
  int have_bias,
  int in_bank_num,
  int weight_bank_num,
  int out_bank_num,
  data_type_t bias_dtype,
  data_type_t res_dtype,
  int* W_param, // {R_w, L_w}
  int* slice_val // {R_col, L_col, L_row}
  )
{
  int bank_size = tpu_local_mem_size_per_npu() / tpu_bank_num();
  int npu_num = tpu_npu_num();
  int batch_slice = L_row_num;
  int input_neuron_slice = L_col_num;
  int output_neuron_slice = R_col_num;
  int weight_lmem_space = weight_bank_num * bank_size;

  // split R_col first
  output_neuron_slice = fc_fix8b_out_neuron_slice(output_neuron_slice, W_param[R_W_]);
  int output_c = DIV_UP(output_neuron_slice, W_param[R_W_]);
  int output_c_per_npu = DIV_UP(output_c, npu_num);
  int weight_lmem_size = L_col_num * output_c_per_npu * ALIGN(W_param[R_W_], tpu_eu_num(DT_INT8));
  if (weight_lmem_size > weight_lmem_space) {
    input_neuron_slice = weight_lmem_space / (output_c_per_npu * ALIGN(W_param[R_W_], tpu_eu_num(DT_INT8)));
    input_neuron_slice = (input_neuron_slice / W_param[L_W_]) * W_param[L_W_];
  }
  if (input_neuron_slice * output_c_per_npu * ALIGN(W_param[R_W_], tpu_eu_num(DT_INT8)) > weight_lmem_space)
    return false;

  // split L_row
  int res_dsize = tpu_data_type_size(res_dtype);
  int output_lmem_size = output_c_per_npu * ALIGN(W_param[R_W_], tpu_eu_num(res_dtype)) *
                          L_row_num * res_dsize;
  if (output_lmem_size > out_bank_num * bank_size) {
    batch_slice = out_bank_num * bank_size / (output_c_per_npu * ALIGN(W_param[R_W_], tpu_eu_num(res_dtype)) * res_dsize);
  }

  int bias_lmem_space = 0;
  if (have_bias) {
    bias_lmem_space = output_c_per_npu * W_param[R_W_] * tpu_data_type_size(bias_dtype);
  }

  int input_neuron_space = in_bank_num * bank_size - ALIGN(bias_lmem_space, 64);
  int input_c = DIV_UP(input_neuron_slice, W_param[L_W_]);
  int input_c_per_npu = DIV_UP(input_c, npu_num);
  int input_neuron_lmem_size = batch_slice * input_c_per_npu * ALIGN(W_param[L_W_], tpu_eu_num(DT_INT8));
  if (input_neuron_lmem_size > input_neuron_space) {
    batch_slice = input_neuron_space / (input_c_per_npu * ALIGN(W_param[L_W_], tpu_eu_num(DT_INT8)));
  }

  if (!(batch_slice * output_c_per_npu *
      ALIGN(W_param[R_W_], tpu_eu_num(res_dtype)) * res_dsize <= out_bank_num * bank_size) ||
      !((batch_slice * input_c_per_npu *
      ALIGN(W_param[L_W_], tpu_eu_num(DT_INT8))) <= input_neuron_space) ||
      !(output_neuron_slice > 0 && input_neuron_slice > 0 && batch_slice > 0))
  {
    return false;
  }
  slice_val[0] = output_neuron_slice;
  slice_val[1] = input_neuron_slice;
  slice_val[2] = batch_slice;
  return true;
}

void tpu_common_fc_quant_sym_(
  system_addr_t L_global_addr,
  system_addr_t R_global_addr,
  system_addr_t bias_global_addr,
  system_addr_t Y_global_addr,
  int batch_size,
  int input_neuron_num,
  int output_neuron_num,
  int R_transpose,
  int have_bias,
  int L_sign,
  int R_sign,
  int bias_sign,
  int rshift_bit,
  int res_16b,
  int if_relu,
  int in_bank_num,
  int weight_bank_num,
  int out_bank_num,
  int slice_val[3],
  int W_param[2])
{
  int out_sign = L_sign || R_sign || (have_bias && bias_sign);
  if (if_relu) out_sign = 0;
  data_type_t out_dtype = 0;
  if (res_16b) {
    out_dtype = out_sign ? DT_INT16 : DT_UINT16;
  } else {
    out_dtype = out_sign ? DT_INT8 : DT_UINT8;
  }

  int npu_num = tpu_npu_num();
  int bank_size = tpu_local_mem_size_per_npu() / tpu_bank_num();

  int out_neuron_split = (slice_val[0] != output_neuron_num) ? 1 : 0;
  int batch_split = (slice_val[2] != batch_size) ? 1 : 0;
  int in_neuron_split = (slice_val[1] != input_neuron_num) ? 1 : 0;

  // assign local memory, 2 bank for L and bias, 4 bank for R, 2 banks for Y
  local_addr_t in_neuron_local_offset[2] = {0};
  local_addr_t weight_local_offset[2] = {0};
  local_addr_t out_neuron_local_offset[2] = {0};
  local_addr_t bias_local_offset[2] = {0, in_bank_num * bank_size};
  global_addr_t cur_bias_g_addr = bias_global_addr;
  int bias_c = DIV_UP(slice_val[0], W_param[R_W_]);
  int bias_c_per_npu = DIV_UP(bias_c, npu_num);
  int bias_lmem_size = 0;
  if (have_bias) {
    bias_lmem_size += bias_c_per_npu * W_param[R_W_] * sizeof(short);
  }
  in_neuron_local_offset[0] = ALIGN(bias_lmem_size, 64);
  in_neuron_local_offset[1] = ALIGN(bias_lmem_size, 64) + bias_local_offset[1];
  weight_local_offset[0] = bias_local_offset[1] + in_bank_num * bank_size;
  weight_local_offset[1] = weight_local_offset[0] + weight_bank_num * bank_size;
  out_neuron_local_offset[0] = weight_local_offset[1] + weight_bank_num * bank_size;
  out_neuron_local_offset[1] = out_neuron_local_offset[0] + out_bank_num * bank_size;

  // compute, from loop inner to loop outer: slice_val[1] -> slice_val[2] -> slice_val[0]
  bool update_bias = true;
  int out_neuron_idx[3] = {0}, out_neuron_slice[3] = {0};
  int batch_idx[3] = {0}, batch_slice[3] = {0};
  int in_neuron_idx[3] = {0}, in_neuron_slice[3] = {0};
  int stage_idx = 0, draining_idx = 0;

  int in_neuron_load = 0, weight_load = 0, bias_load = 0;
  int in_neuron_use = 0, weight_use = 0, bias_use = 0;
  int out_neuron_gen = 0;

  while (out_neuron_idx[2] < output_neuron_num) {
    // get data slice
    if (draining_idx < 1) {
      out_neuron_slice[0] = MIN(output_neuron_num - out_neuron_idx[0], slice_val[0]);
      in_neuron_slice[0] = MIN(input_neuron_num - in_neuron_idx[0], slice_val[1]);
      batch_slice[0] = MIN(batch_size - batch_idx[0], slice_val[2]);
    }

    tpu_parallel_start();

    // store result
    if (stage_idx > 1 && (in_neuron_idx[2] + in_neuron_slice[2] >= input_neuron_num)) {
      TPUKERNEL_ASSERT(out_neuron_gen > 0);
      int res_type_size = res_16b ? sizeof(short) : sizeof(char);
      tpu_gdma_matrix_L2S(
          Y_global_addr + batch_idx[2] * output_neuron_num * res_type_size +
              out_neuron_idx[2] * res_type_size,
          out_neuron_local_offset[(out_neuron_gen - 1) % 2],
          batch_slice[2],
          out_neuron_slice[2],
          MIN(W_param[0], out_neuron_slice[2]),
          output_neuron_num,
          res_16b ? DT_INT16 : DT_INT8);
    }

    // load input neuron
    if (draining_idx < 1 && (in_neuron_split == 1 || batch_split == 1 || in_neuron_load == 0)) {
      tpu_gdma_matrix_S2L(
          in_neuron_local_offset[in_neuron_load % 2],
          L_global_addr + batch_idx[0] * input_neuron_num * sizeof(char) +
              in_neuron_idx[0] * sizeof(char),
          batch_slice[0],
          in_neuron_slice[0],
          MIN(W_param[L_W_], in_neuron_slice[0]),
          input_neuron_num,
          DT_INT8);
      in_neuron_load++;
    }

    // load weight
    if (draining_idx < 1 && (stage_idx == 0 || in_neuron_split || (out_neuron_split == 1 && batch_idx[0] == 0))) {
      system_addr_t cur_weight_global_addr = R_global_addr;
      if (R_transpose) {
        cur_weight_global_addr += (out_neuron_idx[0] * input_neuron_num * sizeof(char) +
                                  in_neuron_idx[0] * sizeof(char));
        tpu_gdma_matrix_trans_S2L(
            weight_local_offset[weight_load % 2],
            cur_weight_global_addr,
            out_neuron_slice[0],
            in_neuron_slice[0],
            MIN(W_param[R_W_], out_neuron_slice[0]),
            input_neuron_num,
            DT_INT8);
      } else {
        cur_weight_global_addr += (out_neuron_idx[0] * sizeof(char) +
                                  in_neuron_idx[0] * output_neuron_num * sizeof(char));
        tpu_gdma_matrix_S2L(
            weight_local_offset[weight_load % 2],
            cur_weight_global_addr,
            in_neuron_slice[0],
            out_neuron_slice[0],
            MIN(W_param[R_W_], out_neuron_slice[0]),
            output_neuron_num,
            DT_INT8);
      }
      weight_load++;
    }

    // load bias
    if (have_bias && update_bias && draining_idx < 1) {
      int cur_bias_col_num = out_neuron_slice[0];
      tpu_gdma_matrix_S2L(
          bias_local_offset[bias_load % 2],
          cur_bias_g_addr,
          1,
          cur_bias_col_num,
          MIN(W_param[R_W_], out_neuron_slice[0]),
          out_neuron_slice[0],
          DT_INT16);
      cur_bias_g_addr += slice_val[0] * sizeof(short);
      bias_load++;
    }

    // compute
    if (stage_idx > 0 && draining_idx < 2) {
      TPUKERNEL_ASSERT(in_neuron_load > 0 && weight_load > 0);
      int gen_out_flag = (in_neuron_idx[1] + in_neuron_slice[1] >= input_neuron_num) ? 1 : 0;
      int R_tensor_W = MIN(W_param[R_W_], out_neuron_slice[1]);
      int L_tensor_W = MIN(W_param[L_W_], in_neuron_slice[1]);

      if (in_neuron_split == 0) {
        TPUKERNEL_ASSERT(in_neuron_slice[1] == input_neuron_num);
        // no result add
        tpu_bdc_int8_mm(
            out_neuron_local_offset[out_neuron_gen % 2],
            in_neuron_local_offset[in_neuron_use % 2],
            weight_local_offset[weight_use % 2],
            bias_local_offset[bias_use % 2],
            batch_slice[1],
            in_neuron_slice[1],
            out_neuron_slice[1],
            L_tensor_W,
            R_tensor_W,
            out_dtype,
            L_sign ? DT_INT8 : DT_UINT8,
            R_sign ? DT_INT8 : DT_UINT8,
            bias_sign ? DT_INT16 : DT_UINT16,
            0,
            rshift_bit,
            have_bias,
            0,
            if_relu);
      } else {
        // with result add
        tpu_bdc_int_pcs_mm(
          out_neuron_local_offset[(out_neuron_gen + (in_neuron_idx[1] == 0 ? 0 : 1)) & 0x1],
          in_neuron_local_offset[in_neuron_use & 0x1],
          weight_local_offset[weight_use & 0x1],
          0,
          batch_slice[1],
          in_neuron_slice[1],
          out_neuron_slice[1],
          L_tensor_W,
          R_tensor_W,
          L_sign ? DT_INT8 : DT_UINT8,
          R_sign ? DT_INT8 : DT_UINT8,
          RM_HALF_UP);

        dim4 shape = {0}, stride = {0}, dst_stride = {0};
        shape.n = batch_slice[1]; shape.c = DIV_UP(out_neuron_slice[1], R_tensor_W); shape.h = 1; shape.w = R_tensor_W;
        tpu_aligned_stride(&stride, 0, &shape, DT_INT32);
        if (in_neuron_idx[1] > 0) {
          // add current res with pre_result
          tpu_bdc_int_add(
              out_neuron_local_offset[(out_neuron_gen + (gen_out_flag ? 1 : 0)) & 0x1],
              out_neuron_local_offset[out_neuron_gen & 0x1],
              out_neuron_local_offset[(out_neuron_gen + 1) & 0x1],
              &shape,
              &stride,
              &stride,
              &stride,
              (L_sign || R_sign) ? DT_INT32 : DT_UINT32,
              (L_sign || R_sign) ? DT_INT32 : DT_UINT32,
              (L_sign || R_sign) ? DT_INT32 : DT_UINT32,
              0, 0, true);
        }
        if (gen_out_flag) {
          // add bias and right shift
          data_type_t cur_out_dtype = (L_sign || R_sign) ? DT_INT32 : DT_UINT32;
          if (have_bias) {
            // if no relu ,output is final output, else int32
            cur_out_dtype = (L_sign || R_sign || bias_sign) ? DT_INT32 : DT_UINT32;
            dst_stride.n = stride.n; dst_stride.c = stride.c; dst_stride.h = stride.h; dst_stride.w = stride.w;
            if (!if_relu) {
              cur_out_dtype = out_dtype;
              tpu_aligned_stride(&dst_stride, 0, &shape, out_dtype);
            }
            dim4 bias_stride = {0};
            bias_stride.w = 1; bias_stride.h = shape.w; bias_stride.c = ALIGN(shape.w, tpu_eu_num(DT_INT16));
            tpu_bdc_int_add(
                out_neuron_local_offset[out_neuron_gen & 0x1],
                out_neuron_local_offset[(out_neuron_gen + (gen_out_flag ? 1 : 0)) & 0x1],
                bias_local_offset[bias_use & 0x1],
                &shape,
                &dst_stride,
                &stride,
                &bias_stride,
                cur_out_dtype,
                (L_sign || R_sign) ? DT_INT32 : DT_UINT32,
                bias_sign ? DT_INT16 : DT_UINT16,
                -rshift_bit, // negative: right shift
                RM_HALF_UP, true);
          } else {
            dst_stride.n = stride.n; dst_stride.c = stride.c; dst_stride.h = stride.h; dst_stride.w = stride.w;
            if (!if_relu) {
              tpu_aligned_stride(&dst_stride, 0, &shape, out_dtype);
            }
            scalar_t scalar = {.s32 = 0};
            tpu_bdc_int_add_C(
                out_neuron_local_offset[out_neuron_gen & 0x1],
                out_neuron_local_offset[(out_neuron_gen + (gen_out_flag ? 1 : 0)) & 0x1],
                scalar,
                &shape,
                &dst_stride,
                &stride,
                if_relu ? cur_out_dtype : out_dtype,
                cur_out_dtype,
                cur_out_dtype,
                -rshift_bit,
                RM_HALF_UP,
                true);
          }
          if (if_relu) {
            tpu_bdc_relu(
                out_neuron_local_offset[(out_neuron_gen + 1) & 0x1],
                out_neuron_local_offset[out_neuron_gen & 0x1],
                &shape,
                &stride,
                &stride,
                cur_out_dtype);
            cur_out_dtype = DT_UINT32;

            // saturate, if_relu == 0, saturate will be realized when add bias or right_rhift
            tpu_aligned_stride(&dst_stride, 0, &shape, out_dtype);
            scalar_t scalar = {.s32 = 0};
            tpu_bdc_int_add_C(
                out_neuron_local_offset[out_neuron_gen & 0x1],
                out_neuron_local_offset[(out_neuron_gen + 1) & 0x1],
                scalar,
                &shape,
                &dst_stride,
                &stride,
                out_dtype,
                cur_out_dtype,
                cur_out_dtype,
                0, 0, true);
          }
        } // gen out
      } // result add

      if (in_neuron_use + 1 < in_neuron_load) in_neuron_use++;
      if (weight_use + 1 < weight_load) weight_use++;
      if (bias_use + 1 < bias_load) bias_use++;
      if (gen_out_flag) out_neuron_gen++;
    }

    tpu_parallel_end();
    pipeline_move(out_neuron_idx, 3);
    pipeline_move(out_neuron_slice, 3);
    pipeline_move(in_neuron_idx, 3);
    pipeline_move(in_neuron_slice, 3);
    pipeline_move(batch_idx, 3);
    pipeline_move(batch_slice, 3);
    update_bias = false;
    if (draining_idx < 1) {
      in_neuron_idx[0] += in_neuron_slice[0];
      if (in_neuron_idx[0] >= input_neuron_num) {
        in_neuron_idx[0] = 0;
        batch_idx[0] += batch_slice[0];
        if (batch_idx[0] >= batch_size) {
          batch_idx[0] = 0;
          out_neuron_idx[0] += out_neuron_slice[0];
          update_bias = true;
          if (out_neuron_idx[0] >= output_neuron_num) {
            draining_idx++;
          }
        }
      }
    } else {
      draining_idx++;
    }
    stage_idx++;
  }
}

// int8 matmul int8 and rshift ==> int8/int16
void tpu_fc_quant_sym(
  system_addr_t L_global_addr,
  system_addr_t R_global_addr,
  system_addr_t bias_global_addr,
  system_addr_t Y_global_addr,
  int L_row_num,
  int L_col_num,
  int R_col_num,
  int R_transpose,
  int have_bias,
  int L_sign,
  int R_sign,
  int bias_sign,
  int rshift_bit,
  int res_16b,
  int if_relu)
{
  data_type_t res_dtype = res_16b ? DT_INT16 : DT_INT8;
  int eu_num = tpu_eu_num(DT_INT8);
  int W_param[2] = {eu_num * 2, eu_num * 2}; // {R_w, L_w}
  int slice_val[4] = {0}; // {R_col, L_col, L_row, buf_L_col_slice}
  int in_bank_num = 2, weight_bank_num = 4, out_bank_num = 2;
  fc_fix8b_data_split(L_row_num, L_col_num, R_col_num, have_bias,
                      in_bank_num, weight_bank_num, out_bank_num,
                      DT_INT16, res_dtype, W_param, slice_val);

  /* local memory is smaller than 1684,
   * if L_col_num is not splited, just use 8bit MatMul 8bit -> 8bit/16bit,
   * else use 8bit MatMul 8bit -> 32bit, and do right_shift at last
   */
  if (slice_val[1] == L_col_num) {
    // use normal WRQ/WRQ_RELU
    tpu_common_fc_quant_sym_(
        L_global_addr,
        R_global_addr,
        bias_global_addr,
        Y_global_addr,
        L_row_num,
        L_col_num,
        R_col_num,
        R_transpose,
        have_bias,
        L_sign,
        R_sign,
        bias_sign,
        rshift_bit,
        res_16b,
        if_relu,
        in_bank_num,
        weight_bank_num,
        out_bank_num,
        slice_val,
        W_param);
  } else {
    // use MM_NORMAL int8 matmul int8 ==> int32, and then rshift and saturate
    in_bank_num = 2; weight_bank_num = 2, out_bank_num = 4;
    res_dtype = DT_INT32;
    // adjust L_w and R_w for better performance
    int cur_w_param[2] = {W_param[0], W_param[1]};
    while (true) {
      bool ret = fc_fix8b_data_split(
          L_row_num, L_col_num, R_col_num, have_bias,
          in_bank_num, weight_bank_num, out_bank_num,
          DT_INT16, res_dtype, cur_w_param, slice_val);
      if (ret) {
        W_param[L_W_] = cur_w_param[L_W_];
        W_param[R_W_] = cur_w_param[R_W_];
      } else {
        break;
      }

      // adjust L_w and R_w to get better performance
      float mm_cycle = slice_val[2]
        * DIV_UP(DIV_UP(slice_val[0], cur_w_param[R_W_]), NPU_NUM)
        * DIV_UP(cur_w_param[R_W_], tpu_eu_num(DT_INT8)) * slice_val[1];

      float BW = 58 * MIN(cur_w_param[L_W_], 256) / 256.;
      float L_gdma_cycle = slice_val[2] * slice_val[1] / BW;
      BW = 58. * MIN(cur_w_param[R_W_], 256) / 256.;
      float R_gdma_cycle = slice_val[1] * slice_val[0] / BW;

      if (R_gdma_cycle > mm_cycle && cur_w_param[R_W_] < 256)
        cur_w_param[R_W_] += eu_num;
      else if (L_gdma_cycle > mm_cycle && cur_w_param[L_W_] < 256)
        cur_w_param[L_W_] += eu_num;
      else
        break;
    }

    tpu_common_fc_quant_sym_(
        L_global_addr,
        R_global_addr,
        bias_global_addr,
        Y_global_addr,
        L_row_num,
        L_col_num,
        R_col_num,
        R_transpose,
        have_bias,
        L_sign,
        R_sign,
        bias_sign,
        rshift_bit,
        res_16b,
        if_relu,
        in_bank_num,
        weight_bank_num,
        out_bank_num,
        slice_val,
        W_param);
  }
}
#undef L_W_
#undef R_W_

static void tpu_kernel_gemm(
    u64    L_addr,
    u64    R_addr,
    u64    Y_addr,
    int L_row_num,
    int L_col_num,
    int R_col_num,
    int transpose,
    data_type_t L_dtype,
    data_type_t R_dtype,
    data_type_t Y_dtype
  ) {
    if ((L_dtype == DT_INT8 || L_dtype == DT_UINT8)
     && (Y_dtype == DT_INT8 || Y_dtype == DT_UINT8
         || Y_dtype == DT_INT16 || Y_dtype == DT_UINT16)){
        tpu_fc_quant_sym(
            L_addr,
            R_addr,
            0,
            Y_addr,
            L_row_num,
            L_col_num,
            R_col_num,
            transpose,
            0,
            tpu_is_data_type_signed(L_dtype),
            tpu_is_data_type_signed(R_dtype),
            0,
            0,
            (Y_dtype == DT_INT16 || Y_dtype == DT_UINT16),
            0);
  } else {
        tpu_general_matmul_(
            L_addr,
            R_addr,
            0,
            Y_addr,
            1,
            L_row_num,
            L_col_num,
            R_col_num,
            transpose,
            0,
            L_dtype,
            R_dtype,
            Y_dtype,
            0,
            0.0f);
  }
}

static void tpu_kernel_gemm_multicore(
    u64    L_addr,
    u64    R_addr,
    u64    Y_addr,
    int L_row_num,
    int L_col_num,
    int R_col_num,
    int transpose,
    data_type_t L_dtype,
    data_type_t R_dtype,
    data_type_t Y_dtype
 ) {
  //choose L_row as multi-core split dim, easy to mem copy
  int L_row_slice = DIV_UP(L_row_num, tpu_core_num());
  int L_row_idx = tpu_core_index() * L_row_slice;
  if (L_row_num < tpu_core_num() && L_row_idx > 0) {
    return;
  }
  TPUKERNEL_ASSERT(L_row_slice > 0);
  TPUKERNEL_ASSERT(L_row_idx >= 0 && L_row_idx < L_row_num);

  int real_L_row_slice = sg_min(L_row_slice, L_row_num - L_row_idx);
  if (real_L_row_slice > 0) {
    u64 L_offset = L_row_idx * L_col_num * tpu_data_type_size(L_dtype);
    u64 Y_offset = L_row_idx * R_col_num * tpu_data_type_size(Y_dtype);
    tpu_kernel_gemm(L_addr + L_offset,
                    R_addr,
                    Y_addr + Y_offset,
                    real_L_row_slice, L_col_num, R_col_num,
                    transpose,
                    L_dtype, R_dtype, Y_dtype);
  }
  tpu_sync_all();
}

void tpu_kernel_api_gemm(const void* args) {
  tpu_kernel_api_gemm_t* api = (tpu_kernel_api_gemm_t*)args;
  tpu_initialize();
  TPUKERNEL_LOG("L_addr=0x%llx, R_addr=0x%llx, Y_addr=0x%llx, L_row_num=%d, L_col_num=%d, R_col_num=%d, transpose=%d, L_dtype=%d, R_dtype=%d, Y_dtype=%d\n",
    api->L_addr,
    api->R_addr,
    api->Y_addr,
    api->L_row_num,
    api->L_col_num,
    api->R_col_num,
    api->transpose,
    api->L_dtype,
    api->R_dtype,
    api->Y_dtype);

  tpu_kernel_gemm(
    api->L_addr,
    api->R_addr,
    api->Y_addr,
    api->L_row_num,
    api->L_col_num,
    api->R_col_num,
    api->transpose,
    api->L_dtype,
    api->R_dtype,
    api->Y_dtype);
  tpu_poll();
}

TPUKERNEL_FUNC_REGISTER(tpu_kernel_api_gemm);
