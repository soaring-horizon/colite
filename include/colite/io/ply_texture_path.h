#pragma once

#include <algorithm>
#include <filesystem>
#include <stdexcept>
#include <string>

namespace colite {

inline constexpr char kPlyTextureComment[] = "comment TextureFile ";

// PLY texture names are UTF-8 paths relative to the mesh directory.
inline std::filesystem::path ResolvePlyTexturePath(
    const std::filesystem::path& ply, std::string name) {
  std::replace(name.begin(), name.end(), '\\', '/');
  if (name.empty() || name.front() == '/' || name.find(':') != std::string::npos ||
      std::any_of(name.begin(), name.end(),
                  [](unsigned char ch) { return ch < 32 || ch == 127; })) {
    throw std::runtime_error("Invalid PLY texture path");
  }
  const auto relative = std::filesystem::u8path(name);
  if (relative.has_root_path() ||
      std::any_of(relative.begin(), relative.end(),
                  [](const auto& part) { return part == ".."; })) {
    throw std::runtime_error("Invalid PLY texture path");
  }
  const auto directory = std::filesystem::canonical(
      std::filesystem::absolute(ply).parent_path());
  const auto texture = std::filesystem::canonical(directory / relative);
  const auto within = texture.lexically_relative(directory);
  if (within.empty() || *within.begin() == ".." ||
      !std::filesystem::is_regular_file(texture)) {
    throw std::runtime_error("PLY texture must be a file inside the model directory");
  }
  return texture;
}

}  // namespace colite
