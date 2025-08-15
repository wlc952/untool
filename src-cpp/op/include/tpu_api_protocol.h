#ifndef __TPU_API_PROTOCOL_H__
#define __TPU_API_PROTOCOL_H__

#ifdef __cplusplus
extern "C" {
#endif

// type define's
typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned char u8;
typedef unsigned short u16;

#define sg_min(x, y) (((x)) < ((y)) ? (x) : (y))
#define sg_max(x, y) (((x)) > ((y)) ? (x) : (y))
#define UNUSED(x) (void)(x)
#define NO_USE 0

#define MAX_ATTR_NUM 16
#define MAX_ID_ATTR_NUM 512
#define MAX_MULTI_CROP_NUM 10
#define MAX_SHAPE_DIMS 8

#define TPU_KERNEL_MAX_IMAGE_DIM 3
#define TPU_KERNEL_MAX_IMAGE_CHANNELS 3
#define MAX_bm_image_CHANNEL 4
#define MAX_PROPOSAL_LAYER_OUTPUT_ROI_NUM 1000

typedef struct {
  u64 data_global_addr;                            // [in]: addr of input data
  float score_threshold;                           // [in]: score_threshold
  int threshold_type;                              // [in]: NOT_USED, GREATER_THAN, GREATER_EQUAL, LESS_THAN or LESS_EQUAL
  u64 attr_global_addr[MAX_ATTR_NUM];              // [in]: addr of input_data's attribution like gender and cap
  unsigned char attr_select[MAX_ATTR_NUM];         // [in]: value of input_data's attribution
  int attr_num;                                    // [in]: number of attribution, maximum 16
  u64 id_attr_global_addr;                         // [in]: addr of db_id
  unsigned short id_attr_select[MAX_ID_ATTR_NUM];  // [in]: value of user selected db_id
  int id_attr_select_num;                          // [in]: number of user selected db_id
  int id_attr_is_equal;                            // [in]: input db_id equal or not equal with id_attr_select
  int data_length;                                 // [in]: number of input_data
  u64 ext_data_global_addr[MAX_ATTR_NUM];          // [in]: extern data addr to be selected
  int ext_data_num;                                // [in]: extern data number to be selected, maximum 16
  u64 filtered_data_global_addr;                   // [out]: selected data addr
  u64 ext_filtered_data_global_addr[MAX_ATTR_NUM]; // [out]: extern selected data addr
  u64 filtered_id_attr_global_addr;                // [out]: selected db_id addr, set it if save_filtered_id is true
  int save_filtered_id;                            // [in]: if save filtered db_id
  u64 filtered_num_global_addr;                    // [out]: selected data number addr
} __attribute__((packed)) tpu_kernel_api_attr_filter_t;

typedef struct {
  u64 data_global_addr;
  u64 index_global_addr;
  u64 db_id_global_addr;
  u64 group_data_global_addr;
  u64 group_index_global_addr;
  u64 group_count_global_addr;
  int length;
  int db_sel_num;
  unsigned short db_sel[MAX_ID_ATTR_NUM];
  int batch_stride;
} __attribute__((packed)) tpu_kernel_api_db_seperate_t;

typedef struct {
  u64   input_data_addr;
  u64   input_index_addr;
  u64   output_data_addr;
  u64   output_index_addr;
  int   input_index_valid;
  int   k;
  int   descending;
  int   batchs;
  int   is_batch_same;
  int   batch_num[MAX_ID_ATTR_NUM];
  int   batch_stride;
  int   dtype; // 0->FP32, 1->INT32, 2->UINT32
} __attribute__((packed)) tpu_kernel_api_topk_t;

typedef struct {
    u64 L_addr;
    u64 R_addr;
    u64 Y_addr;
    int L_row_num;
    int L_col_num;
    int R_col_num;
    int transpose;
    int L_dtype; //0->fp32, 1->fp16, 2->int8, 3->uint8, 4->int16, 5->uint16, 6->int32, 7->uint32, 8->bfp16
    int R_dtype;
    int Y_dtype; 
    int   core_id;
    int   core_num;
    int   msg_id;
} __attribute__((packed)) tpu_kernel_api_gemm_t;

typedef struct {
    u64 output_addr;
} __attribute__((packed)) tpu_kernel_api_test_t;

#ifdef __cplusplus
}
#endif

#endif
