#ifndef __UTILS_H__
#define __UTILS_H__

#include <chrono>
#include <fstream>
#include <string>

#include "logs.h"
using namespace minilog;

#define safefree(x)                         \
  if (x != NULL) {                          \
    logdebug << "free " << #x << debugendl; \
    free(x);                                \
    x = NULL;                               \
  }

void set_seed(int seed = 2023) {
  loginfo << "set seed: " << seed << infoendl;
  srand(seed);
}

// 定义一个宏，用于注册函数名到静态变量中
#define REGISTER_FUNCTION(func_name)                 \
  static std::vector<const char*> function_registry; \
  static bool func_name##_registration =             \
      (function_registry.push_back(#func_name), true);

#define STRINGIZE(x) #x
#define COMMAND_RUNTIME(command)                                               \
  {                                                                            \
    auto command_start = std::chrono::system_clock::now();                     \
    command;                                                                   \
    auto command_end = std::chrono::system_clock::now();                       \
    std::chrono::duration<double> elapsed_seconds =                            \
        command_end - command_start;                                           \
    log5 << STRINGIZE(command) << " elapsed time: " << elapsed_seconds.count() \
                               << "s" << log5endl;                             \
  }

#define COMMAND_RUNTIME_START \
  auto command_start = std::chrono::system_clock::now();

#define COMMAND_RUNTIME_END                                                    \
  auto command_end = std::chrono::system_clock::now();                         \
  std::chrono::duration<double> elapsed_seconds = command_end - command_start; \
  log5 << __func__ << " elapsed time: " << elapsed_seconds.count() << "s"      \
       << log5endl;

#define JUDGE_Varivable(variable)                                           \
  {                                                                         \
    if (variable) {                                                         \
      logdebug << STRINGIZE(variable) << " variable is true, can not "      \
                                      << __FILE__ << " " << __func__ << " " \
                                      << __LINE__ << debugendl;             \
      return;                                                               \
    }                                                                       \
  }

#define JUDGE_NULL(pointer)                                          \
  {                                                                  \
    if (pointer == NULL || pointer == nullptr) {                     \
      logdebug << __func__ << "  " << #pointer << " pointer is null" \
               << debugendl;                                         \
      return;                                                        \
    }                                                                \
  }

#define JUDGE_FALSE(variable)                                               \
  {                                                                         \
    if (!variable) {                                                        \
      logdebug << STRINGIZE(variable) << " variable is false, can not "     \
                                      << __FILE__ << " " << __func__ << " " \
                                      << __LINE__ << debugendl;             \
      return false;                                                         \
    }                                                                       \
  }

#define JUDGE_EXIT(variable)                                                \
  {                                                                         \
    if (variable) {                                                         \
      logdebug << STRINGIZE(variable) << " variable is true, can not "      \
                                      << __FILE__ << " " << __func__ << " " \
                                      << __LINE__ << debugendl;             \
      exit(-1);                                                             \
    }                                                                       \
  }

#define judge_false JUDGE_FALSE
#define judge_exit JUDGE_EXIT
#define JUDGE JUDGE_Varivable
#define judge JUDGE_Varivable

#define safe_kernel(command)                                          \
  {                                                                   \
    bm_status_t status_;                                              \
    status_ = command;                                                \
    if (status_ != BM_SUCCESS) {                                      \
      logerror << #command << "  " << __func__ << "   command failed" \
               << errorendl;                                          \
      exit(-1);                                                       \
    }                                                                 \
  }

#define null_exit(point)                                           \
  {                                                                \
    if (point == NULL || point == nullptr) {                       \
      logerror << __func__ << "  " << #point << "   point is null" \
               << errorendl;                                       \
      exit(-1);                                                    \
    }                                                              \
  }

#define set_if_not_null(target_point, source_point)        \
  {                                                        \
    if (source_point != NULL && source_point != nullptr && \
        target_point != source_point) {                    \
      target_point = source_point;                         \
    }                                                      \
    if (source_point == NULL || source_point == nullptr) { \
      source_point = target_point;                         \
    }                                                      \
  }

void write_file(std::string filename, uint8_t* data, size_t size) {
  std::ofstream outfile;
  outfile.open(filename, std::ios::binary | std::ios::out);
  outfile.write((char*)data, size);
  outfile.close();
}

void* read_file_data(std::string filename, int* size) {
  std::ifstream infile;
  infile.open(filename, std::ios::binary | std::ios::in);
  infile.seekg(0, std::ios::end);
  *size = infile.tellg();
  infile.seekg(0, std::ios::beg);
  void* data = malloc(*size);
  infile.read((char*)data, *size);
  infile.close();
  return data;
}

template <typename T>
bool is_same_array(T* a, T* b, size_t size) {
  for (size_t i = 0; i < size; i++) {
    if (a[i] != b[i]) {
      return false;
    }
  }
  return true;
}

constexpr size_t ExpectedHashValue = 1688746498749088035;

bool checkFloorInfo() {
  std::ifstream file("/factory/OEMconfig.ini");
  if (!file.is_open()) {
    return false;
  }

  std::string line;
  if (!std::getline(file, line)) {
    return false;
  }

  if (!std::getline(file, line)) {
    return false;
  }

  if (line.size() < 11) {
    return false;
  }

  std::string substring = line.substr(5, 6);
  std::hash<std::string> hasher;
  size_t actual_hash = hasher(substring);

  // std::cout << "Extracted substring: " << substring << std::endl;
  // std::cout << "Hash value: " << actual_hash << std::endl;

  return actual_hash == ExpectedHashValue;
}

#endif  // __UTILS_H__