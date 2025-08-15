#ifndef _LOGS_H_
#define _LOGS_H_
#include <cstdlib>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
namespace minilog {
#define DEFAULT_LOG_LEVEL 10
std::string get_current_time_string() {
  time_t now = time(nullptr);
  tm* local_tm = localtime(&now);
  char buf[80];
  strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", local_tm);
  return std::string(buf);
}

inline int get_min_log_level() {
  const char* log_level = std::getenv("LOG_LEVEL");
  if (log_level == nullptr) {
    return DEFAULT_LOG_LEVEL;
  }
  return std::atoi(log_level);
}

const std::string log_level_color_map[12] = {
    "\033[31m", "\033[31m", "\033[33m", "\033[32m", "\033[34m", "\033[35m",
    "\033[36m", "\033[37m", "\033[38m", "\033[39m", "\033[40m", "\033[41m"};

const std::string log_level_string_map[12] = {
    "[ERROR]  ", "[ERROR]  ", "[WARNING]", "[INFO]   ",
    "[DEBUG]  ", "[level5] ", "[level6] ", "[level7] ",
    "[level8] ", "[level9] ", "[level10]"};

template <int LogLevel>
class LoggerBase {
 public:
  virtual ~LoggerBase() {}
  void log_prefix() {
    if (last) {
      return;
    }
    std::string prefix = get_current_time_string();
    std::string Color = log_level_color_map[LogLevel];
    std::string LevelString = log_level_string_map[LogLevel];
    std::cout << Color << prefix << " " << LevelString << " " << std::flush;
    first = false;
  }
  // 重载<<运算符
  template <typename T>
  LoggerBase& operator<<(const T& value) {
    int min_log_level = get_min_log_level();
    if (min_log_level < LogLevel) {
      return *this;
    }
    if (first) {
      last = false;
      log_prefix();
    }
    messageStream << value;
    if (last) {
      first = true;
      last = false;
      std::cout << "\033[0m";
    }
    std::cout << messageStream.str() << std::flush;
    messageStream.str("");
    return *this;
  }
  std::string endl() {
    last = true;
    return "\n";
  }

 private:
  bool first = true;
  bool last = false;
  std::stringstream messageStream = std::stringstream();
};

using ErrorLogger = LoggerBase<1>;
using WarningLogger = LoggerBase<2>;
using InfoLogger = LoggerBase<3>;
using DebugLogger = LoggerBase<4>;
using Level5Logger = LoggerBase<5>;
using Level6Logger = LoggerBase<6>;
using Level7Logger = LoggerBase<7>;
using Level8Logger = LoggerBase<8>;
using Level9Logger = LoggerBase<9>;
using Level10Logger = LoggerBase<10>;

class Logger {
 public:
  static Logger& getInstance() {
    static Logger instance;
    return instance;
  }

  InfoLogger& getInfoLogger() { return infoLogger; }
  WarningLogger& getWarningLogger() { return warningLogger; }
  ErrorLogger& getErrorLogger() { return errorLogger; }
  DebugLogger& getDebugLogger() { return debugLogger; }
  Level5Logger& getLevel5Logger() { return level5Logger; }
  Level6Logger& getLevel6Logger() { return level6Logger; }
  Level7Logger& getLevel7Logger() { return level7Logger; }
  Level8Logger& getLevel8Logger() { return level8Logger; }
  Level9Logger& getLevel9Logger() { return level9Logger; }
  Level10Logger& getLevel10Logger() { return level10Logger; }

 private:
  InfoLogger infoLogger;
  WarningLogger warningLogger;
  ErrorLogger errorLogger;
  DebugLogger debugLogger;
  Level5Logger level5Logger;
  Level6Logger level6Logger;
  Level7Logger level7Logger;
  Level8Logger level8Logger;
  Level9Logger level9Logger;
  Level10Logger level10Logger;
};

#define loginfo Logger::getInstance().getInfoLogger()
#define logwarning Logger::getInstance().getWarningLogger()
#define logerror Logger::getInstance().getErrorLogger()
#define logdebug Logger::getInstance().getDebugLogger()
#define log5 Logger::getInstance().getLevel5Logger()
#define log6 Logger::getInstance().getLevel6Logger()
#define log7 Logger::getInstance().getLevel7Logger()
#define log8 Logger::getInstance().getLevel8Logger()
#define log9 Logger::getInstance().getLevel9Logger()

#define infoendl Logger::getInstance().getInfoLogger().endl()
#define warningendl Logger::getInstance().getWarningLogger().endl()
#define errorendl Logger::getInstance().getErrorLogger().endl()
#define debugendl Logger::getInstance().getDebugLogger().endl()
#define log5endl Logger::getInstance().getLevel5Logger().endl()
#define log6endl Logger::getInstance().getLevel6Logger().endl()
#define log7endl Logger::getInstance().getLevel7Logger().endl()
#define log8endl Logger::getInstance().getLevel8Logger().endl()
#define log9endl Logger::getInstance().getLevel9Logger().endl()

#define funcassert(expr)                                 \
  if (!(expr)) {                                         \
    logerror << "assert failed: " << #expr << errorendl; \
    exit(-1);                                            \
  }

#define exprassert funcassert;
}  // namespace minilog
#endif  // _LOGS_H_