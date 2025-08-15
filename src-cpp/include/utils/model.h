#ifndef __MODEL_EDIT__
#define __MODEL_EDIT__
#include <stdio.h>

#include <fstream>
#ifdef __linux__
#include <unistd.h>
#else
#include <io.h>
#endif
#include <iostream>
#include <set>
#include <string>
#include <vector>

#include "bmodel.hpp"
#include "datagen.h"

/**
 * TODO list:
 * 1. write a bmodel with new coeff
 */

using namespace bmodel;
using namespace flatbuffers;

#ifdef __cplusplus
extern "C" {
#endif

ModelCtx* read_bmodel_ctx(const char* filename);
void free_bmodel_ctx(ModelCtx* model_ctx);
void read_binary_by_address(ModelCtx* model_ctx, uint64_t address, size_t size,
                            void* data);
uint64_t read_coeff_binary_address(ModelCtx* model_ctx);
void* get_all_coeff(ModelCtx* model_ctx, size_t stage_id);
void read_binary_by_address_with_mem(void* data, uint64_t address, size_t size,
                                     void* data2);
void write_binary_by_address_with_mem(void* dest_data, uint64_t address,
                                      size_t size, void* src_data);
void read_and_write_by_address_with_mem(void* data, uint64_t address,
                                        size_t size, void* data2, void* data3);

ModelCtx* read_bmodel_ctx(const char* filename) {
  std::string str(filename);
  auto modelctx = new ModelCtx(str);
  return modelctx;
}

void free_bmodel_ctx(ModelCtx* model_ctx) { delete model_ctx; }

void read_binary_by_address(ModelCtx* model_ctx, uint64_t address, size_t size,
                            void* data) {
  // std::cout << "read_binary_by_address: " << address << " " << size <<
  // std::endl;
  Binary binary(address, size);
  model_ctx->read_binary(&binary, (uint8_t*)data);
}

uint64_t read_coeff_binary_address(ModelCtx* model_ctx) {
  auto net = model_ctx->model()->net()->Get(0);
  auto coeff_mem = net->parameter()->Get(0)->coeff_mem();
  auto binary_data = coeff_mem->binary_coeff();
  uint64_t start = binary_data->start();
  return start;
}

void* get_all_coeff(ModelCtx* model_ctx, size_t stage_id) {
  auto net = model_ctx->model()->net()->Get(0);
  auto coeff_mem = net->parameter()->Get(stage_id)->coeff_mem();
  auto binary_data = coeff_mem->binary_coeff();
  uint64_t start = binary_data->start();
  size_t size = binary_data->size();
  void* data = malloc(size);
  read_binary_by_address(model_ctx, start, size, data);
  return data;
}

void read_binary_by_address_with_mem(void* data, uint64_t address, size_t size,
                                     void* data2) {
  void* temp = (void*)((uint8_t*)data + address);
  memcpy(data2, temp, size);
}

void write_binary_by_address_with_mem(void* dest_data, uint64_t address,
                                      size_t size, void* src_data) {
  void* temp = (void*)((uint8_t*)dest_data + address);
  memcpy(temp, src_data, size);
}

void write_binary_into_mem(void* dest_data, uint64_t address, size_t size,
                           void* src_data) {
  void* temp = (void*)((uint8_t*)dest_data + address);
  memcpy(temp, src_data, size);
}

void read_and_write_by_address_with_mem(void* data, uint64_t address,
                                        size_t size, void* data2, void* data3) {
  //
}

#ifdef __cplusplus
}
#endif

#endif  // __MODEL_EDIT__