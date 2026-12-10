#include "colite/mvs/image_workspace.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "colite/io/image_reader.h"

namespace colite::mvs {

std::size_t MvsImage::Width() const {
  if (!gray.empty()) {
    return static_cast<std::size_t>(gray.cols);
  }
  return color.empty() ? 0U : static_cast<std::size_t>(color.cols);
}

std::size_t MvsImage::Height() const {
  if (!gray.empty()) {
    return static_cast<std::size_t>(gray.rows);
  }
  return color.empty() ? 0U : static_cast<std::size_t>(color.rows);
}

bool MvsImage::Empty() const {
  return gray.empty() && color.empty();
}

MvsImageWorkspace::MvsImageWorkspace(Reconstruction reconstruction,
                                     MvsImageWorkspaceOptions options)
    : reconstruction_(std::move(reconstruction)), options_(std::move(options)) {}

const MvsImage& MvsImageWorkspace::GetImage(ImageId image_id) {
  const auto cached = cache_.find(image_id);
  if (cached != cache_.end()) {
    Touch(image_id);
    return cached->second.image;
  }

  MvsImage image = LoadImage(image_id);
  lru_.push_front(image_id);
  auto [it, inserted] =
      cache_.emplace(image_id, CacheEntry{std::move(image), lru_.begin()});
  (void)inserted;
  EnforceCacheLimit();
  return it->second.image;
}

bool MvsImageWorkspace::IsCached(ImageId image_id) const {
  return cache_.find(image_id) != cache_.end();
}

MvsImage MvsImageWorkspace::ReadImage(ImageId image_id) const {
  return LoadImage(image_id);
}

std::size_t MvsImageWorkspace::NumCachedImages() const {
  return cache_.size();
}

void MvsImageWorkspace::ClearCache() {
  cache_.clear();
  lru_.clear();
}

cv::Size MvsImageWorkspace::WorkingImageSize(ImageId image_id) const {
  if (!reconstruction_.ExistsImage(image_id) ||
      !reconstruction_.IsImageRegistered(image_id)) {
    throw std::invalid_argument("MVS image must exist and be registered.");
  }
  const Image& image = reconstruction_.GetImage(image_id);
  const Camera& camera = reconstruction_.GetCamera(image.camera_id);
  if (camera.width == 0 || camera.height == 0) {
    throw std::invalid_argument("MVS camera dimensions must be positive.");
  }
  double scale = std::ldexp(
      1.0, -static_cast<int>(std::min<std::size_t>(options_.resolution_level, 30)));
  if (options_.max_image_size > 0) {
    scale = std::min(scale, static_cast<double>(options_.max_image_size) /
                               std::max(camera.width, camera.height));
  }
  const double width = std::round(camera.width * scale);
  const double height = std::round(camera.height * scale);
  if (width > std::numeric_limits<int>::max() ||
      height > std::numeric_limits<int>::max()) {
    throw std::invalid_argument("MVS working bitmap exceeds the supported dimensions.");
  }
  return {std::max(1, static_cast<int>(width)), std::max(1, static_cast<int>(height))};
}

MvsImage MvsImageWorkspace::LoadImage(ImageId image_id) const {
  const cv::Size dimensions = WorkingImageSize(image_id);
  const Image& image = reconstruction_.GetImage(image_id);
  const std::filesystem::path image_path = ResolveImagePath(image);

  if (!options_.load_gray && !options_.load_color) {
    throw std::invalid_argument(
        "MVS workspace must load grayscale or color pixels.");
  }
  cv::Mat gray_u8;
  cv::Mat color_bgr;
  if (options_.load_gray) {
    gray_u8 = ReadImageFile(image_path, cv::IMREAD_GRAYSCALE);
  }
  if (options_.load_color) {
    color_bgr = ReadImageFile(image_path, cv::IMREAD_COLOR);
  }
  if ((options_.load_gray && gray_u8.empty()) ||
      (options_.load_color && color_bgr.empty())) {
    throw std::runtime_error("Failed to read MVS image: " +
                             image_path.u8string());
  }

  cv::Mat resized_u8 = gray_u8;
  cv::Mat resized_color_bgr = color_bgr;
  // COLMAP workspaces may contain resized bitmaps while sparse cameras keep
  // their original dimensions.
  if (dimensions != (options_.load_gray ? gray_u8 : color_bgr).size()) {
    if (options_.load_gray) {
      cv::resize(gray_u8, resized_u8, dimensions, 0.0, 0.0, cv::INTER_AREA);
    }
    if (options_.load_color) {
      cv::resize(color_bgr, resized_color_bgr, dimensions, 0.0, 0.0, cv::INTER_AREA);
    }
  }

  MvsImage result;
  result.image_id = image_id;
  result.name = image.name;
  result.scale = static_cast<double>(dimensions.width) /
                 reconstruction_.GetCamera(image.camera_id).width;
  if (options_.load_gray) {
    resized_u8.convertTo(result.gray, CV_32FC1, 1.0 / 255.0);
  }
  if (options_.load_color) {
    cv::cvtColor(resized_color_bgr, result.color, cv::COLOR_BGR2RGB);
  }
  return result;
}

std::filesystem::path MvsImageWorkspace::ResolveImagePath(
    const Image& image) const {
  if (!image.file_path.empty()) {
    return std::filesystem::u8path(image.file_path);
  }
  if (options_.image_path.empty()) {
    throw std::invalid_argument("MVS image_path is empty.");
  }
  return options_.image_path / std::filesystem::u8path(image.name);
}

void MvsImageWorkspace::Touch(ImageId image_id) {
  const auto it = cache_.find(image_id);
  if (it == cache_.end()) {
    return;
  }
  lru_.erase(it->second.lru_it);
  lru_.push_front(image_id);
  it->second.lru_it = lru_.begin();
}

void MvsImageWorkspace::EnforceCacheLimit() {
  if (options_.max_cache_entries == 0) {
    return;
  }
  while (cache_.size() > options_.max_cache_entries && !lru_.empty()) {
    const ImageId evict_image_id = lru_.back();
    lru_.pop_back();
    cache_.erase(evict_image_id);
  }
}

}  // namespace colite::mvs
