#pragma once

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace colite::mvs {

inline std::size_t CheckedMapPixelCount(std::size_t width, std::size_t height) {
  if (height != 0 && width > std::numeric_limits<std::size_t>::max() / height) {
    throw std::length_error("Dense map dimensions overflow.");
  }
  return width * height;
}

inline std::uintmax_t RemainingMapBytes(std::ifstream& file) {
  const auto start = file.tellg();
  file.seekg(0, std::ios::end);
  const auto end = file.tellg();
  if (start < std::streampos(0) || end < start || !file.seekg(start)) {
    throw std::runtime_error("Cannot determine the remaining dense data size.");
  }
  return static_cast<std::uintmax_t>(end - start);
}

inline bool ReadMapHeaderLineEnding(std::ifstream& file) {
  for (char c; file.get(c);) {
    if (c == '\n') return true;
    if (c != '\r' && c != ' ' && c != '\t') return false;
  }
  return false;
}

}  // namespace colite::mvs
