#include "kernel/module/kernel_module_data.h"
#include "bmlib_runtime.h"
#include <cassert>

#ifdef __cplusplus
extern "C" {
#endif

tpu_kernel_module_t untool_kernel_load(bm_handle_t bm_handle ) {
    tpu_kernel_module_t tpu_module;
    const unsigned int *p = kernel_module_data;
    size_t length = kernel_module_data_length;
    tpu_module = tpu_kernel_load_module(bm_handle, (const char *)p, length);
    return tpu_module;
}

int untool_kernel_get_id(bm_handle_t bm_handle, tpu_kernel_module_t tpu_module, const char * funcname) {
    int func_id = tpu_kernel_get_function(bm_handle, tpu_module, funcname);
    return func_id;
}

void untool_kernel_launch(bm_handle_t bm_handle, int function, void *args, size_t size) {
    bm_status_t status;
    status = tpu_kernel_launch(bm_handle, function, args, size);
    bm_thread_sync(bm_handle);
    assert(BM_SUCCESS == status);
}

#ifdef __cplusplus
}
#endif