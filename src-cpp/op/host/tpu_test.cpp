#include <memory>
#include <stdio.h>
#include <string.h>
#include <iostream>
#include <sys/time.h>
#include "tpu_api_protocol.h"
#include "bmlib_runtime.h"
#include "kernel_module_data.h"
#include "tpu_defs.h"
#include "assert.h"

using namespace std;

int main(int argc, char* args[]) {
    const size_t result_cnt = 4;
    const size_t bytes = result_cnt * sizeof(uint16_t);

    bm_status_t status = BM_SUCCESS;
    bm_handle_t bm_handle;
    status = bm_dev_request(&bm_handle, 0);
    assert(BM_SUCCESS == status);

    bm_device_mem_t dev_mem;
    status = bm_malloc_device_byte(bm_handle, &dev_mem, bytes);
    assert(BM_SUCCESS == status);

    u64 addr = bm_mem_get_device_addr(dev_mem);

    // dynamic_load
    tpu_kernel_module_t tpu_module;
    tpu_kernel_function_t func_id;
    const unsigned int *p = kernel_module_data;
    size_t length = kernel_module_data_length;
    // Load device module
    tpu_module = tpu_kernel_load_module(bm_handle, (const char *)p, length);
    func_id = tpu_kernel_get_function(bm_handle, tpu_module, "tpu_kernel_api_test");

    tpu_kernel_api_test_t api;
    api.output_addr = addr;

    status = tpu_kernel_launch(bm_handle, func_id, &api, sizeof(api));
    bm_thread_sync(bm_handle);
    assert(BM_SUCCESS == status);

    uint16_t* host_mem = new uint16_t[result_cnt];
    memset(host_mem, 0, bytes);

    status = bm_memcpy_d2s_partial_offset(bm_handle, host_mem, dev_mem, bytes, 0);
    assert(BM_SUCCESS == status);

    for (size_t i = 0; i < result_cnt; i++) {
        printf("host_mem[%zu] = %u\n", i, host_mem[i]);
    }

    delete [] host_mem;

    // 释放资源
    bm_dev_free(bm_handle);
    return 0;
}
