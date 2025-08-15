from untool import *

import ctypes
import numpy as np

bm_handle = get_handle(0)
tpu_module = untool_kernel_load(bm_handle)
func_id = untool_kernel_get_id(bm_handle, tpu_module, "tpu_kernel_api_test")
print(func_id)

bytes_ = 4*2

# 定义与 C 端对应的参数结构：tpu_kernel_api_test_t
class TpuKernelApiTest(ctypes.Structure):
    _fields_ = [
        ("output_addr", ctypes.c_uint64),
    ]


# # 方式1: 基于tensor的方式
# tensor = untensor_malloc_device(bm_handle, bytes_)
# addr = tensor.contents.addr
# api = TpuKernelApiTest(addr)
# # 启动内核 (传递结构体指针)
# untool_kernel_launch(bm_handle, func_id, ctypes.byref(api), ctypes.sizeof(api))
# tensor.contents.is_have_data = True
# tensor.contents.is_in_device = True
# untensor_sync(tensor, False, True)
# shape = (4,)
# buf_type = ctypes.c_uint16 * 4
# buf = ctypes.cast(tensor.contents.data, ctypes.POINTER(buf_type)).contents
# np_data = np.frombuffer(buf, dtype=np.uint16).reshape(shape)
# print(np_data)
# untensor_free_device(tensor)

# 方式2
device_mem = untool_malloc_device_byte(bm_handle, bytes_)
api = TpuKernelApiTest(device_mem.addr)

untool_kernel_launch(bm_handle, func_id, ctypes.byref(api), ctypes.sizeof(api))

# 从设备拷贝结果到主机并解析 (uint16 * result_cnt)
host_buf = (ctypes.c_uint16 * 4)()  # 按字节申请主机缓冲
untool_memcpy_d2s(bm_handle, ctypes.cast(host_buf, ctypes.c_void_p), device_mem)

# 转为 numpy (uint16)
np_data2 = np.frombuffer(host_buf, dtype=np.uint16, count=4)

print(np_data2)


# 资源释放
free_handle(bm_handle)