#pragma once

#include <filesystem>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

namespace colite {

// Use native filesystem paths even with OpenCV builds that only accept
// narrow filenames.
cv::Mat ReadImageFile(const std::filesystem::path& path, int flags);
bool WriteImageFile(const std::filesystem::path& path, const cv::Mat& image);

cv::Mat ApplyExifOrientation(const cv::Mat& image, int orientation);
// JPEG dimensions are obtained from the header; other formats use a decoded
// grayscale fallback. The size is expressed in the oriented image coordinates.
cv::Size ReadImageSizeWithExifOrientation(
    const std::filesystem::path& image_path);
cv::Mat ReadImageWithExifOrientation(
    const std::filesystem::path& image_path,
    int flags = cv::IMREAD_COLOR);

}  // namespace colite
