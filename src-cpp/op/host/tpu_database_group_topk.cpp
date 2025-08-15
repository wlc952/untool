#include "bmlib_runtime.h"
#include "tpu_defs.h"
#include "tpu_api_protocol.h"

#include <iostream>
#include <cstdlib>
#include <vector>
#include <thread>
#include <mutex>
#include <cstring>
#include <assert.h>
#include <sys/time.h>
#include "kernel_module_data.h"

using std::vector;

//#define SOC_MODE

typedef struct ThreadParam {
  int start;
  int end;
} ThreadParam;

typedef struct Argument {
  bm_device_mem_t* dev_mem;
  void*            host_mem;
  int              elt_num;
} Argument;

typedef struct GroupTopkParam {
  // Context
  bm_handle_t bm_handle;
  // Inputs
  bm_device_mem_t* people_index;
  bm_device_mem_t* score;
  bm_device_mem_t* db_id;
  bm_device_mem_t* cap_attr;
  bm_device_mem_t* gender_attr;
  int  people_num;
  unsigned char cap_sel;
  unsigned char gender_sel;
  unsigned short* user_db_sel;
  int  db_num;
  int  db_sel_num;
  int  k;
  // Outputs
  bm_device_mem_t* topk_value;
  bm_device_mem_t* topk_index;
  // Internal arguments
  // It is better to be pre-allocated
  Argument filtered_score;
  Argument filtered_id_attr;
  Argument filtered_index;
  Argument group_score_buffer;
  Argument group_index_buffer;
  Argument topk_index_buffer;
  Argument filtered_num;
  Argument group_count;
  //bm_device_mem_t* int8_mask;
  int      batch_stride;
  tpu_kernel_function_t filter_func, sep_func, topk_func;
} GroupTopkParam;

bool MallocWrap(bm_handle_t& bm_handle, bm_device_mem_t* dev_mem, unsigned long long* host_mem, size_t size) {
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
                      size_t size,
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
                      size_t size,
                      unsigned int offset = 0) {
  if (size == 0) return;
#ifdef SOC_MODE
  bm_mem_invalidate_partial_device_mem(bm_handle, dev_mem, offset, size);
#else
  bm_memcpy_d2s_partial_offset(bm_handle, (int8_t*)host_mem + offset, *dev_mem, size, offset);
#endif
}

void MaskSelectScoreID(GroupTopkParam* param, int* id_seq) {
  bool use_id_equal = true;
  int filter_db_sel_num = param->db_sel_num;
  unsigned short* filter_user_db_sel = param->user_db_sel;
  if (filter_db_sel_num > (param->db_num / 2)) {
    use_id_equal = false;
    filter_db_sel_num = param->db_num - param->db_sel_num;
    filter_user_db_sel = new unsigned short [filter_db_sel_num];
    int tmp_count = 0;
    for (int idx = 0; idx < param->db_num; ++idx) {
      if (id_seq[idx] == -1) {
        filter_user_db_sel[tmp_count++] = (unsigned short)idx;
      }
    }
  }

  bm_device_mem_t attr_mems[2] = {*(param->cap_attr), *(param->gender_attr)};
  unsigned char attr_selects[2] = {param->cap_sel, param->gender_sel};

  tpu_kernel_api_attr_filter_t api;
  memset((void*)&api, 0, sizeof(tpu_kernel_api_attr_filter_t));
  api.data_global_addr = bm_mem_get_device_addr(*(param->score));
  api.attr_num = 2;
  for (int i = 0; i < api.attr_num; i++) {
    api.attr_global_addr[i] = bm_mem_get_device_addr(attr_mems[i]);
    api.attr_select[i] = attr_selects[i];
  }
  api.id_attr_global_addr = bm_mem_get_device_addr(*(param->db_id));
  memcpy(api.id_attr_select, filter_user_db_sel, sizeof(unsigned short) * filter_db_sel_num);
  api.id_attr_select_num = filter_db_sel_num;
  api.id_attr_is_equal = use_id_equal;
  api.data_length = param->people_num;
  api.filtered_data_global_addr = bm_mem_get_device_addr(*(param->filtered_score.dev_mem));
  api.filtered_num_global_addr = bm_mem_get_device_addr(*(param->filtered_num.dev_mem));
  api.filtered_id_attr_global_addr = bm_mem_get_device_addr(*(param->filtered_id_attr.dev_mem));
  api.save_filtered_id = 1;
  api.ext_data_num = 1;
  api.ext_data_global_addr[0] = bm_mem_get_device_addr(*(param->people_index));
  api.ext_filtered_data_global_addr[0] = bm_mem_get_device_addr(*(param->filtered_index.dev_mem));

  tpu_kernel_launch(param->bm_handle, param->filter_func, &api, sizeof(api));
  bm_thread_sync(param->bm_handle);


  MemcpyD2S(param->bm_handle, param->filtered_num.dev_mem,
            param->filtered_num.host_mem,
            sizeof(int));
  param->filtered_score.elt_num = *((int*)param->filtered_num.host_mem);
  param->filtered_id_attr.elt_num = param->filtered_score.elt_num;
  if (!use_id_equal) {
    delete [] filter_user_db_sel;
  }
}

void DataBaseSeperate(GroupTopkParam* param, int score_sel_num) {
  tpu_kernel_api_db_seperate_t api;
  memset((void*)&api, 0, sizeof(tpu_kernel_api_db_seperate_t));
  api.data_global_addr = bm_mem_get_device_addr(*(param->filtered_score.dev_mem));
  api.index_global_addr = bm_mem_get_device_addr(*(param->filtered_index.dev_mem));
  api.db_id_global_addr = bm_mem_get_device_addr(*(param->filtered_id_attr.dev_mem));
  api.group_data_global_addr = bm_mem_get_device_addr(*(param->group_score_buffer.dev_mem));
  api.group_index_global_addr = bm_mem_get_device_addr(*(param->group_index_buffer.dev_mem));
  api.group_count_global_addr = bm_mem_get_device_addr(*(param->group_count.dev_mem));
  api.length = score_sel_num;
  api.db_sel_num = param->db_sel_num;
  for (int i = 0; i < param->db_sel_num; i++) {
    api.db_sel[i] = param->user_db_sel[i];
  }
  api.batch_stride = param->batch_stride;

  tpu_kernel_launch(param->bm_handle, param->sep_func, &api, sizeof(api));
  bm_thread_sync(param->bm_handle);


}

/*
 * This API is the main body of group topk.
 */
void DatabaseTopkCalculate(GroupTopkParam* param) {
  int* id_seq = new int [param->db_num];
  memset(id_seq, -1, param->db_num * sizeof(int));
  for (int idx = 0; idx < param->db_sel_num; idx++) {
    id_seq[param->user_db_sel[idx]] = idx;
  }

  int* count = new int [param->db_sel_num];
  memset(count, 0, param->db_sel_num * sizeof(int));

  // I. Mask select score and database id
  MaskSelectScoreID(param, id_seq);

  // Data from dev_mem to host mem
  int score_sel_num = param->filtered_score.elt_num;

  if (score_sel_num > 0) {
    // II. Get score and id of each group
    DataBaseSeperate(param, score_sel_num);

    MemcpyD2S(param->bm_handle, param->group_count.dev_mem,
              param->group_count.host_mem,
              param->db_sel_num * sizeof(int));
    memcpy(count, param->group_count.host_mem, sizeof(int) * param->db_sel_num);

    // III. do batch topk
    tpu_kernel_api_topk_t api;
    memset((void*)&api, 0, sizeof(tpu_kernel_api_topk_t));
    api.input_data_addr = bm_mem_get_device_addr(*(param->group_score_buffer.dev_mem));
    api.input_index_addr = bm_mem_get_device_addr(*(param->group_index_buffer.dev_mem));
    api.output_data_addr = bm_mem_get_device_addr(*(param->topk_value));
    api.output_index_addr = bm_mem_get_device_addr(*(param->topk_index));
    api.input_index_valid = 1;
    api.k = param->k;
    api.descending = 1;
    api.batchs = param->db_sel_num;
    api.is_batch_same = false;
    memcpy(api.batch_num, count, sizeof(int) * param->db_sel_num);
    api.batch_stride = param->batch_stride;
    api.dtype = DT_FP32;

    tpu_kernel_launch(param->bm_handle, param->topk_func, &api, sizeof(api));
    bm_thread_sync(param->bm_handle);


  }

  delete [] count;
  delete [] id_seq;
}

int main (int argc, char** argv) {
  // Create handle
  bm_handle_t bm_handle;
  bm_status_t status = bm_dev_request(&bm_handle, 0);
  if (BM_SUCCESS != status) assert(BM_SUCCESS == status);

  /*
   * Declare inputs
   */
  int total_people_num = 1000000;
  int db_num = 64;
  int db_sel_num = 64;
  int k = 10;

  if (argc > 1) {
    total_people_num = atoi(argv[1]);
  }
  if (argc > 2) {
    db_num = atoi(argv[2]);
  }
  if (argc > 3) {
    db_sel_num = atoi(argv[3]);
  }
  if (argc > 4) {
    k = atoi(argv[4]);
  }

  std::cout << "Group TopK total_people_num=" << total_people_num;
  std::cout << ", db_num=" << db_num;
  std::cout << ", db_sel_num=" << db_sel_num;
  std::cout << ", k=" << k;

  // Database select
  unsigned short* user_db_sel = new unsigned short [db_sel_num];
  for (int i = 0; i < db_sel_num; i++) {
    user_db_sel[i] = (unsigned short)i;
  }

  // Cap attr and gender select
  unsigned char cap_attr_sel = 1;

  // Gender attr select
  unsigned char gender_attr_sel = 0;

  // People index
  int* p_people_index = NULL;
  bm_device_mem_t dev_peopel_index;
  MallocWrap(bm_handle, &dev_peopel_index, (unsigned long long*)&p_people_index, total_people_num * sizeof(int));
  for (int i = 0; i < total_people_num; ++i) {
    p_people_index[i] = i;
  }
  MemcpyS2D(bm_handle, &dev_peopel_index, p_people_index, total_people_num * sizeof(int));

  // Score
  float* p_score = NULL;
  bm_device_mem_t dev_score;
  MallocWrap(bm_handle, &dev_score, (unsigned long long*)&p_score, total_people_num * sizeof(float));
  for (int i = 0; i < total_people_num; ++i) {
    p_score[i] = 0.0001 * i;
  }
  MemcpyS2D(bm_handle, &dev_score, p_score, total_people_num * sizeof(float));

  // Cap attribute
  unsigned char* p_cap_attr = NULL;
  bm_device_mem_t dev_cap_attr;
  MallocWrap(bm_handle, &dev_cap_attr, (unsigned long long*)&p_cap_attr, total_people_num * sizeof(unsigned char));
  for (int idx = 0; idx < total_people_num / 2; idx++) {
    p_cap_attr[2 * idx] = (unsigned char)(idx % 2);
    p_cap_attr[2 * idx + 1] = (unsigned char)(idx % 2);
  }
  MemcpyS2D(bm_handle, &dev_cap_attr, p_cap_attr, total_people_num * sizeof(unsigned char));

  // Gender attribute
  unsigned char* p_gender_attr = NULL;
  bm_device_mem_t dev_gender_attr;
  MallocWrap(bm_handle, &dev_gender_attr, (unsigned long long*)&p_gender_attr, total_people_num * sizeof(unsigned char));
  for (int idx = 0; idx < total_people_num; idx++) {
    if (idx < total_people_num / 2) {
      p_gender_attr[idx] = (unsigned char)((idx + 1) % 2);
    } else {
      p_gender_attr[idx] = (unsigned char)(idx % 2);
    }
  }
  MemcpyS2D(bm_handle, &dev_gender_attr, p_gender_attr, total_people_num * sizeof(unsigned char));

  // Database ID
  unsigned short* p_db_id_attr = NULL;
  bm_device_mem_t dev_db_id_attr;
  MallocWrap(bm_handle, &dev_db_id_attr, (unsigned long long*)&p_db_id_attr, total_people_num * sizeof(unsigned short));
  for (int idx = 0; idx < total_people_num; idx++) {
    p_db_id_attr[idx] = (unsigned short)(rand() % db_num);
  }
  MemcpyS2D(bm_handle, &dev_db_id_attr, p_db_id_attr, total_people_num * sizeof(unsigned short));

  /*
   * Declare Outputs
   */
  float* p_top_value = NULL;
  bm_device_mem_t dev_topk_value;
  MallocWrap(bm_handle, &dev_topk_value, (unsigned long long*)&p_top_value, total_people_num * sizeof(float));
  for (int idx = 0; idx < total_people_num; idx++) {
    p_top_value[idx] = 0.0f;
  }
  MemcpyS2D(bm_handle, &dev_topk_value, p_top_value, total_people_num * sizeof(float));

  int* p_top_index = NULL;
  bm_device_mem_t dev_topk_index;
  MallocWrap(bm_handle, &dev_topk_index, (unsigned long long*)&p_top_index, total_people_num * sizeof(int));
  for (int idx = 0; idx < total_people_num; idx++) {
    p_top_index[idx] = 0;
  }
  MemcpyS2D(bm_handle, &dev_topk_index, p_top_index, total_people_num * sizeof(int));

  /*
   * Pre allocate intermediate buffer
   */
  float* p_filtered_score = NULL;
  bm_device_mem_t dev_filtered_score;
  MallocWrap(bm_handle, &dev_filtered_score, (unsigned long long*)&p_filtered_score, total_people_num * sizeof(float));
  for (int idx = 0; idx < total_people_num; idx++) {
    p_filtered_score[idx] = 0.0f;
  }
  MemcpyS2D(bm_handle, &dev_filtered_score, p_filtered_score, total_people_num * sizeof(float));

  int* p_filtered_id = NULL;
  bm_device_mem_t dev_filtered_id;
  MallocWrap(bm_handle, &dev_filtered_id, (unsigned long long*)&p_filtered_id, total_people_num * sizeof(int));
  for (int idx = 0; idx < total_people_num; idx++) {
    p_filtered_id[idx] = 0;
  }
  MemcpyS2D(bm_handle, &dev_filtered_id, p_filtered_id, total_people_num * sizeof(int));

  int* p_filtered_index = NULL;
  bm_device_mem_t dev_filtered_index;
  MallocWrap(bm_handle, &dev_filtered_index, (unsigned long long*)&p_filtered_index, total_people_num * sizeof(int));
  for (int idx = 0; idx < total_people_num; idx++) {
    p_filtered_index[idx] = 0;
  }
  MemcpyS2D(bm_handle, &dev_filtered_index, p_filtered_index, total_people_num * sizeof(int));

  float* p_group_score_buffer = NULL;
  bm_device_mem_t dev_group_score_buffer;
  MallocWrap(bm_handle, &dev_group_score_buffer, (unsigned long long*)&p_group_score_buffer, total_people_num * 16 * sizeof(float));
  for (int idx = 0; idx < total_people_num * 16; idx++) {
    p_group_score_buffer[idx] = 0;
  }
  MemcpyS2D(bm_handle, &dev_group_score_buffer, p_group_score_buffer, total_people_num * 16 * sizeof(float));

  int* p_group_index_buffer = NULL;
  bm_device_mem_t dev_group_index_buffer;
  MallocWrap(bm_handle, &dev_group_index_buffer, (unsigned long long*)&p_group_index_buffer, total_people_num * 16 * sizeof(int));
  for (int idx = 0; idx < total_people_num * 16; idx++) {
    p_group_index_buffer[idx] = 0;
  }
  MemcpyS2D(bm_handle, &dev_group_index_buffer, p_group_index_buffer, total_people_num * 16 * sizeof(int));

  int* p_group_count = NULL;
  bm_device_mem_t dev_group_count;
  MallocWrap(bm_handle, &dev_group_count, (unsigned long long*)&p_group_count, db_sel_num * sizeof(int));

  int* p_topk_index_buffer = NULL;
  bm_device_mem_t dev_topk_index_buffer;
  MallocWrap(bm_handle, &dev_topk_index_buffer, (unsigned long long*)&p_topk_index_buffer, db_sel_num * k * sizeof(int));

  int* p_filtered_num = NULL;
  bm_device_mem_t dev_filtered_num;
  MallocWrap(bm_handle, &dev_filtered_num, (unsigned long long*)&p_filtered_num, sizeof(int));

  //bm_device_mem_t dev_int8_mask;
  //bm_malloc_device_byte(bm_handle, &dev_int8_mask, total_people_num * sizeof(unsigned char));

  tpu_kernel_module_t tpu_module;
  const unsigned int *p = kernel_module_data;
  size_t length = sizeof(kernel_module_data);
  tpu_module = tpu_kernel_load_module(bm_handle, (const char *)p, length);


  // Group TopK test
  GroupTopkParam group_topk_param;
  // Context
  group_topk_param.bm_handle = bm_handle;
  // Inputs
  group_topk_param.people_index = &dev_peopel_index;
  group_topk_param.score = &dev_score;
  group_topk_param.db_id = &dev_db_id_attr;
  group_topk_param.cap_attr = &dev_cap_attr;
  group_topk_param.gender_attr = &dev_gender_attr;
  group_topk_param.people_num = total_people_num;
  group_topk_param.cap_sel = cap_attr_sel;
  group_topk_param.gender_sel = gender_attr_sel;
  group_topk_param.user_db_sel = user_db_sel;
  group_topk_param.db_num = db_num;
  group_topk_param.db_sel_num = db_sel_num;
  group_topk_param.k = k;
  // Outputs
  group_topk_param.topk_value = &dev_topk_value;
  group_topk_param.topk_index = &dev_topk_index;
  // Internal
  group_topk_param.filtered_score.dev_mem = &dev_filtered_score;
  group_topk_param.filtered_score.host_mem = (void*)p_filtered_score;
  group_topk_param.filtered_id_attr.dev_mem = &dev_filtered_id;
  group_topk_param.filtered_id_attr.host_mem = (void*)p_filtered_id;
  group_topk_param.filtered_index.dev_mem = &dev_filtered_index;
  group_topk_param.filtered_index.host_mem = (void*)p_filtered_index;
  group_topk_param.group_score_buffer.dev_mem = &dev_group_score_buffer;
  group_topk_param.group_score_buffer.host_mem = (void*)p_group_score_buffer;
  group_topk_param.group_index_buffer.dev_mem = &dev_group_index_buffer;
  group_topk_param.group_index_buffer.host_mem = (void*)p_group_index_buffer;
  group_topk_param.group_count.dev_mem = &dev_group_count;
  group_topk_param.group_count.host_mem = (void*)p_group_count;
  group_topk_param.topk_index_buffer.dev_mem = &dev_topk_index_buffer;
  group_topk_param.topk_index_buffer.host_mem = (void*)p_topk_index_buffer;
  group_topk_param.batch_stride = ((total_people_num + db_num - 1) / db_num)*16;
  group_topk_param.filtered_num.dev_mem = &dev_filtered_num;
  group_topk_param.filtered_num.host_mem = (void*)p_filtered_num;

  group_topk_param.filter_func = tpu_kernel_get_function(bm_handle, tpu_module, "tpu_kernel_api_attr_filter");
  group_topk_param.sep_func = tpu_kernel_get_function(bm_handle, tpu_module, "tpu_kernel_api_db_seperate");
  group_topk_param.topk_func = tpu_kernel_get_function(bm_handle, tpu_module, "tpu_kernel_api_topk");


  //group_topk_param.int8_mask = &dev_int8_mask;

  // Test API DatabaseTopkCalculate
  double cal_time=0;
  int cal_num=2;
  struct timeval t1, t2;
  for (int idx = 0; idx < cal_num; idx++) {
    gettimeofday(&t1, NULL);
    DatabaseTopkCalculate(&group_topk_param);
    gettimeofday(&t2, NULL);
  }
  cal_time = ((t2.tv_sec - t1.tv_sec) * 1e6 + (t2.tv_usec - t1.tv_usec))/1000;
  std::cout << "time=" << cal_time << "(ms)"<<std::endl;

  // Print result
  MemcpyD2S(bm_handle, &dev_topk_value, p_top_value, db_sel_num * k * sizeof(float));
  MemcpyD2S(bm_handle, &dev_topk_index, p_top_index, db_sel_num * k * sizeof(int));
  for (int i = 0; i < db_sel_num; i++) {
    std::cout << "  --> Group "<< (int)user_db_sel[i] <<" Topk value: [ ";
    for (int j = 0; j < k; ++j) {
      std::cout << p_top_value[i*k+j] << " ";
    }
    std::cout << "]" << std::endl;
    std::cout << "  --> Group "<< (int)user_db_sel[i] <<" Topk index: [ ";
    for (int j = 0; j < k; ++j) {
      std::cout << p_top_index[i*k+j] << " ";
    }
    std::cout << "]" << std::endl;
  }

  // Free the memory
  delete [] user_db_sel;
  FreeWrap(bm_handle, &dev_peopel_index, p_people_index);
  FreeWrap(bm_handle, &dev_score, p_score);
  FreeWrap(bm_handle, &dev_cap_attr, p_cap_attr);
  FreeWrap(bm_handle, &dev_gender_attr, p_gender_attr);
  FreeWrap(bm_handle, &dev_db_id_attr, p_db_id_attr);
  FreeWrap(bm_handle, &dev_topk_value, p_top_value);
  FreeWrap(bm_handle, &dev_topk_index, p_top_index);
  FreeWrap(bm_handle, &dev_filtered_score, p_filtered_score);
  FreeWrap(bm_handle, &dev_filtered_id, p_filtered_id);
  FreeWrap(bm_handle, &dev_filtered_index, p_filtered_index);
  FreeWrap(bm_handle, &dev_group_score_buffer, p_group_score_buffer);
  FreeWrap(bm_handle, &dev_group_index_buffer, p_group_index_buffer);
  FreeWrap(bm_handle, &dev_group_count, p_group_count);
  FreeWrap(bm_handle, &dev_topk_index_buffer, p_topk_index_buffer);
  FreeWrap(bm_handle, &dev_filtered_num, p_filtered_num);
  //bm_free_device(bm_handle, dev_int8_mask);
  bm_dev_free(bm_handle);

  return 0;
}
