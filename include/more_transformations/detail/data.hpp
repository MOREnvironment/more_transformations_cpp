// Internal: where the data files are and a cache that reads each file once. Not part of the API.
//
// A data file is found, in this order, at: the explicit path a function is given; the directory named by the
// environment variable MORE_TRANSFORMATIONS_DATA; the directory the build passes as the compile definition
// MORE_TRANSFORMATIONS_DATA_DIR (the `data` directory of the source tree for a build tree, `share/more_transformations_cpp/data`
// of the install prefix for an installed package: more_transformations_cppConfig.cmake sets it on the imported target).
#pragma once

#include <cstdlib>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

namespace more_transformations::detail {

/// The path of the data file `name` in the data directory (environment variable, then compile definition).
/// std::runtime_error if neither names a directory.
inline std::filesystem::path data_file(const char* name) {
  if (const char* env = std::getenv("MORE_TRANSFORMATIONS_DATA"); env != nullptr && *env != '\0') {
    return std::filesystem::path(env) / name;
  }
#ifdef MORE_TRANSFORMATIONS_DATA_DIR
  return std::filesystem::path(MORE_TRANSFORMATIONS_DATA_DIR) / name;
#else
  throw std::runtime_error(std::string("more_transformations: the data directory is not known, so ") + name +
                           " cannot be found; set MORE_TRANSFORMATIONS_DATA or pass the file");
#endif
}

/// The object `load(file)` returns, kept for the life of the program: each file is read once, whatever the number of
/// calls and threads. If `load` throws, nothing is kept and the next call tries again.
template <class T, class Load>
const T& cached_file(const std::filesystem::path& file, Load load) {
  static std::mutex mutex;
  static std::map<std::string, std::unique_ptr<const T>> files;
  const std::lock_guard<std::mutex> lock(mutex);
  const std::string key = file.lexically_normal().string();
  auto it = files.find(key);
  if (it == files.end()) it = files.emplace(key, std::make_unique<const T>(load(file))).first;
  return *it->second;
}

}  // namespace more_transformations::detail
