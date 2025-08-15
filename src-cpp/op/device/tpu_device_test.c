#include "tpu_kernel.h"
#include "tpu_api_protocol.h"

void tpu_kernel_api_test(const void *args) {
    tpu_kernel_api_test_t *param = (tpu_kernel_api_test_t *)args;
    tpu_initialize();

    global_addr_t output_addr = param->output_addr;
    
    void* ptr = tpu_global_mem_addr(output_addr);
    uint16_t * out = (uint16_t *) ptr;

    int npu_num = tpu_npu_num();
    int bank_num = tpu_bank_num();
    int en_num = tpu_eu_num(DT_UINT16);
    int dsize = tpu_data_type_size(DT_UINT16);
    printf("npu_num: %d, bank_num: %d, en_num: %d, dsize: %d\n", npu_num, bank_num, en_num, dsize);

    out[0] = (uint16_t)npu_num;
    out[1] = (uint16_t)bank_num;
    out[2] = (uint16_t)en_num;
    out[3] = (uint16_t)dsize;

    tpu_poll();
}


TPUKERNEL_FUNC_REGISTER(tpu_kernel_api_test);
