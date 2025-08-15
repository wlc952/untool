#ifndef TPU_KERNEL_RUNTIME_H
#define TPU_KERNEL_RUNTIME_H
#include <cstdlib>
#include <iostream>
#include "bmlib_runtime.h"
#include "tpu_api_protocol.h"
#include "device/tpu_defs.h"
#include "utils/logs.h"


using namespace minilog;
#define DEFAULT_TPU_KERNEL_MODULE_FILE "tpu_kernel_module.bm";

class TPUKernelRuntimeSingleton {

public:
  static TPUKernelRuntimeSingleton* get_instance(bm_handle_t _bm_handle_, const char* filename = "./tpu_kernel_module.bm") {
    static TPUKernelRuntimeSingleton instance_(_bm_handle_, filename); // 在这里创建实例
    return &instance_;
  }
  static TPUKernelRuntimeSingleton* get_instance_new(bm_handle_t _bm_handle_, const char* filename = "./tpu_kernel_module.bm") {
    static TPUKernelRuntimeSingleton* runtime_instance = new TPUKernelRuntimeSingleton(_bm_handle_, filename);
    return runtime_instance;
  }
  static TPUKernelRuntimeSingleton* get_instance_from_binary(bm_handle_t _bm_handle_, const char* binary, size_t size) {
    static TPUKernelRuntimeSingleton* runtime_instance = new TPUKernelRuntimeSingleton(_bm_handle_, binary, size);
    return runtime_instance;
  }

  tpu_kernel_function_t get_function(const char* func_name){
    logdebug << "get function: " << func_name << debugendl;
    tpu_kernel_function_t fun_id = tpu_kernel_get_function(bm_handle, tpu_module, func_name);
    // check if fun_id is valid
    return fun_id;
  }

  void load_module_file(const char* filename){
    tpu_module = tpu_kernel_load_module_file(bm_handle, filename);
  }

  void unload_module(){
    tpu_kernel_unload_module(bm_handle, tpu_module);
  }

  void launch(tpu_kernel_function_t func, void* param, size_t param_size){
    bm_thread_sync(bm_handle);
    bm_status_t status_ = tpu_kernel_launch(bm_handle, func, param, param_size);
    if(status_ != BM_SUCCESS){
      logerror << "funcid   " << func <<"   tpu_kernel_launch failed" << errorendl;
      exit(-1);
    }
    bm_thread_sync(bm_handle);
  }

public:
  tpu_kernel_module_t tpu_module=nullptr;
  bm_handle_t bm_handle = nullptr;
  tpu_kernel_function_t _multi_fullnet_func_id   = -1;
  tpu_kernel_function_t _dynamic_fullnet_func_id = -1;
  tpu_kernel_function_t _enable_profile_func_id  = -1;
  tpu_kernel_function_t _get_profile_func_id     = -1;

public:
  TPUKernelRuntimeSingleton(bm_handle_t _bm_handle_, const char* filename) {
    bm_handle = _bm_handle_;
    tpu_kernel_module_t tpu_module_t = tpu_kernel_load_module_file(_bm_handle_, filename);
    tpu_module = tpu_module_t;
    preload_funcs();
  }

  TPUKernelRuntimeSingleton(bm_handle_t _bm_handle_, const char* binary, size_t size) {
    bm_handle = _bm_handle_;
    tpu_kernel_module_t tpu_module_t = tpu_kernel_load_module(_bm_handle_, (char*)binary, size);
    tpu_module = tpu_module_t;
    preload_funcs();
    loginfo << "tpu_kernel_module loaded from binary" << infoendl;
  }
    
  void preload_funcs(){
    _multi_fullnet_func_id   = tpu_kernel_get_function(bm_handle, tpu_module, "sg_api_multi_fullnet");
    _dynamic_fullnet_func_id = tpu_kernel_get_function(bm_handle, tpu_module, "sg_api_dynamic_fullnet");
    _enable_profile_func_id  = tpu_kernel_get_function(bm_handle, tpu_module, "sg_api_set_profile");
    _get_profile_func_id     = tpu_kernel_get_function(bm_handle, tpu_module, "sg_api_get_profile_data");
    logdebug << "preload funcs: " << _multi_fullnet_func_id << " " << _dynamic_fullnet_func_id << " " << _enable_profile_func_id << " " << _get_profile_func_id << debugendl;
  }

public:
  ~TPUKernelRuntimeSingleton() {
    logdebug << "TPUKernelRuntimeSingleton destructor" << debugendl;
    tpu_kernel_unload_module(bm_handle, tpu_module);
    bm_handle = nullptr;
    tpu_module = nullptr;
  }
};

typedef TPUKernelRuntimeSingleton* TPUKernelRuntime;

#endif // TPU_KERNEL_RUNTIME_H