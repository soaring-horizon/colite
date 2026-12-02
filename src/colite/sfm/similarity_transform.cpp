#include "colite/sfm/similarity_transform.h"

#include <cmath>
#include <algorithm>
#include <array>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>

#include <Eigen/Geometry>

namespace colite {

Eigen::Vector3d SimilarityTransform3::TransformPoint(
    const Eigen::Vector3d& point) const {
  return scale * rotation * point + translation;
}

Pose3 SimilarityTransform3::TransformPose(const Pose3& pose) const {
  Pose3 transformed;
  const Eigen::Matrix3d target_rotation =
      pose.q_cw.toRotationMatrix() * rotation.transpose();
  transformed.q_cw = Eigen::Quaterniond(target_rotation).normalized();
  transformed.t_cw =
      scale * pose.t_cw - target_rotation * translation;
  return transformed;
}

SimilarityTransform3 EstimateSimilarityTransform(
    const std::vector<Eigen::Vector3d>& source_points,
    const std::vector<Eigen::Vector3d>& target_points,
    const bool estimate_scale) {
  SimilarityTransform3 transform;
  if (source_points.size() != target_points.size() ||
      source_points.size() < 3) {
    return transform;
  }
  Eigen::MatrixXd source(3, source_points.size());
  Eigen::MatrixXd target(3, target_points.size());
  for (std::size_t idx = 0; idx < source_points.size(); ++idx) {
    if (!source_points[idx].allFinite() || !target_points[idx].allFinite()) {
      return transform;
    }
    source.col(idx) = source_points[idx];
    target.col(idx) = target_points[idx];
  }
  const Eigen::Matrix4d matrix = Eigen::umeyama(source, target, estimate_scale);
  if (!matrix.allFinite()) return transform;

  const Eigen::Matrix3d scaled_rotation = matrix.block<3, 3>(0, 0);
  const double scale = estimate_scale
                           ? (scaled_rotation.col(0).norm() +
                              scaled_rotation.col(1).norm() +
                              scaled_rotation.col(2).norm()) /
                                 3.0
                           : 1.0;
  if (!std::isfinite(scale) || scale <= 1e-12) return transform;
  Eigen::Matrix3d rotation = scaled_rotation / scale;
  const Eigen::JacobiSVD<Eigen::Matrix3d> svd(
      rotation, Eigen::ComputeFullU | Eigen::ComputeFullV);
  rotation = svd.matrixU() * svd.matrixV().transpose();
  if (!rotation.allFinite() || rotation.determinant() <= 0.0) return transform;

  transform.scale = scale;
  transform.rotation = rotation;
  transform.translation = matrix.block<3, 1>(0, 3);
  transform.valid = transform.translation.allFinite();
  return transform;
}

void TransformReconstruction(const SimilarityTransform3& transform,
                             Reconstruction* reconstruction) {
  if (reconstruction == nullptr) {
    throw std::invalid_argument("Reconstruction is null");
  }
  if (!transform.valid) {
    throw std::invalid_argument("Similarity transform is invalid");
  }
  for (const auto& [point_id, point] : reconstruction->Points3D()) {
    reconstruction->GetPoint3D(point_id).xyz =
        transform.TransformPoint(point.xyz);
  }
  for (const ImageId image_id : reconstruction->RegisteredImageIds()) {
    Image& image = reconstruction->GetImage(image_id);
    if (image.cam_from_world.has_value()) {
      image.cam_from_world = transform.TransformPose(*image.cam_from_world);
    }
  }
}

SimilarityTransform3 NormalizeReconstruction(
    Reconstruction* reconstruction, const bool fixed_scale,
    const double extent, const double min_percentile,
    const double max_percentile) {
  if (reconstruction == nullptr || !std::isfinite(extent) || extent <= 0 ||
      !std::isfinite(min_percentile) || !std::isfinite(max_percentile) ||
      min_percentile < 0 || max_percentile > 1 || min_percentile > max_percentile)
    throw std::invalid_argument("Invalid reconstruction normalization options");
  SimilarityTransform3 transform;
  transform.valid = true;
  const auto& registered = reconstruction->RegisteredImageIds();
  if (registered.size() < 2) return transform;
  std::array<std::vector<double>, 3> coordinates;
  for (const auto id : registered) {
    const auto center = reconstruction->GetImage(id).cam_from_world->CameraCenter();
    if (!center.allFinite()) throw std::invalid_argument("Non-finite camera center");
    for (int axis = 0; axis < 3; ++axis) coordinates[axis].push_back(center[axis]);
  }
  const auto last = registered.size() - 1;
  const auto begin = static_cast<std::size_t>(std::floor(min_percentile * last));
  const auto end = static_cast<std::size_t>(std::ceil(max_percentile * last));
  Eigen::Vector3d span, center;
  for (int axis = 0; axis < 3; ++axis) {
    auto& values = coordinates[axis];
    std::sort(values.begin(), values.end());
    span[axis] = values[end] - values[begin];
    center[axis] = 0;
    for (std::size_t idx = begin; idx <= end; ++idx)
      center[axis] += values[idx] / static_cast<double>(end - begin + 1);
  }
  const double old_extent = span.norm();
  if (!std::isfinite(old_extent))
    throw std::invalid_argument("Non-finite camera extent");
  if (!fixed_scale && old_extent >= std::numeric_limits<double>::epsilon())
    transform.scale = extent / old_extent;
  transform.translation = -transform.scale * center;
  if (!(transform.scale > 0) || !std::isfinite(transform.scale) || !transform.translation.allFinite())
    throw std::invalid_argument("Non-finite reconstruction normalization");
  TransformReconstruction(transform, reconstruction);
  return transform;
}

PositionPriorAlignmentSummary AlignReconstructionToPositionPriors(
    const double max_error,
    Reconstruction* reconstruction) {
  PositionPriorAlignmentSummary summary;
  if (reconstruction == nullptr) return summary;
  std::vector<Eigen::Vector3d> source;
  std::vector<Eigen::Vector3d> target;
  for (const ImageId image_id : reconstruction->RegisteredImageIds()) {
    const Image& image = reconstruction->GetImage(image_id);
    if (!image.cam_from_world.has_value() ||
        !image.prior_position.has_value()) {
      continue;
    }
    const auto center = image.cam_from_world->CameraCenter();
    if (!center.allFinite() || !image.prior_position->allFinite()) continue;
    source.push_back(center);
    target.push_back(*image.prior_position);
  }
  summary.num_priors = source.size();
  if (source.size() < 3) return summary;
  SimilarityTransform3 transform = EstimateSimilarityTransform(source, target, true);
  const double threshold = std::isfinite(max_error) && max_error > 0.0
                               ? max_error
                               : std::numeric_limits<double>::infinity();
  const auto collect_inliers = [&](const SimilarityTransform3& candidate) {
    std::vector<std::size_t> indices;
    if (!candidate.valid) return indices;
    for (std::size_t idx = 0; idx < source.size(); ++idx) {
      const double error = (candidate.TransformPoint(source[idx]) - target[idx]).norm();
      if (std::isfinite(error) && error <= threshold) {
        indices.push_back(idx);
      }
    }
    return indices;
  };
  std::vector<std::size_t> best_inliers = collect_inliers(transform);
  const bool needs_sampling = source.size() > 3 && best_inliers.size() < source.size();
  if (needs_sampling) {
    std::mt19937 rng(0x243f6a88);
    const auto last = source.size() - 1;
    const std::size_t hypotheses = std::min<std::size_t>(64, source.size()) * 8;
    for (std::size_t hypothesis = 0;
         hypothesis < hypotheses && best_inliers.size() < source.size(); ++hypothesis) {
      // Draw distinct indices without bias from a low-bit modulo operation.
      const auto first = std::uniform_int_distribution<std::size_t>(0, last)(rng);
      auto second = std::uniform_int_distribution<std::size_t>(0, last - 1)(rng);
      if (second >= first) ++second;
      auto third = std::uniform_int_distribution<std::size_t>(0, last - 2)(rng);
      if (third >= std::min(first, second)) ++third;
      if (third >= std::max(first, second)) ++third;
      const std::vector<Eigen::Vector3d> sample_source{
          source[first], source[second], source[third]};
      const std::vector<Eigen::Vector3d> sample_target{
          target[first], target[second], target[third]};
      const SimilarityTransform3 candidate =
          EstimateSimilarityTransform(sample_source, sample_target, true);
      const std::vector<std::size_t> inliers = collect_inliers(candidate);
      if (inliers.size() > best_inliers.size()) {
        transform = candidate;
        best_inliers = inliers;
      }
    }
  }
  if (best_inliers.size() < 3) return summary;
  if (needs_sampling) {
    std::vector<Eigen::Vector3d> inlier_source, inlier_target;
    inlier_source.reserve(best_inliers.size());
    inlier_target.reserve(best_inliers.size());
    for (const auto idx : best_inliers) {
      inlier_source.push_back(source[idx]);
      inlier_target.push_back(target[idx]);
    }
    const auto refined = EstimateSimilarityTransform(inlier_source, inlier_target, true);
    auto refined_inliers = collect_inliers(refined);
    if (refined_inliers.size() >= best_inliers.size()) {
      transform = refined;
      best_inliers = std::move(refined_inliers);
    }
  }

  TransformReconstruction(transform, reconstruction);
  double total_error = 0.0;
  for (const auto idx : best_inliers) {
    total_error += (transform.TransformPoint(source[idx]) - target[idx]).norm();
  }
  summary.success = true;
  summary.num_inliers = best_inliers.size();
  summary.scale = transform.scale;
  summary.mean_error = total_error / best_inliers.size();
  return summary;
}

}  // namespace colite
