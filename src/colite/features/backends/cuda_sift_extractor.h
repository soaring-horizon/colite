#pragma once

#include <opencv2/core.hpp>

#include "colite/features/sift_extractor.h"

namespace colite {

// 使用项目内移植的 CudaSift 后端提取 SIFT 特征。
FeatureSet ExtractCudaSiftFeatures(const cv::Mat& image,
                                   const SiftExtractionOptions& options);

}  // namespace colite
