#include "colite/sfm/rotation_averager.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <stdexcept>
#include <unordered_map>

#include <Eigen/Eigenvalues>

namespace colite {
namespace {

double QuaternionAngleDeg(const Eigen::Quaterniond& quaternion) {
  const double w = std::clamp(std::abs(quaternion.normalized().w()), 0.0, 1.0);
  return 2.0 * std::acos(w) * 180.0 / 3.14159265358979323846;
}

Eigen::Quaterniond WeightedQuaternionMean(
    const std::vector<std::pair<Eigen::Quaterniond, double>>& samples) {
  const double max_weight = std::max_element(
      samples.begin(), samples.end(), [](const auto& lhs, const auto& rhs) {
        return lhs.second < rhs.second;
      })->second;
  Eigen::Matrix4d accumulator = Eigen::Matrix4d::Zero();
  for (const auto& [sample, weight] : samples) {
    const Eigen::Quaterniond q = sample.normalized();
    const Eigen::Vector4d v(q.w(), q.x(), q.y(), q.z());
    accumulator.noalias() += (weight / max_weight) * v * v.transpose();
  }
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix4d> solver(accumulator);
  const Eigen::Vector4d v = solver.eigenvectors().col(3);
  return Eigen::Quaterniond(v[0], v[1], v[2], v[3]).normalized();
}

}  // namespace

RotationAveragingSummary EstimateGlobalRotations(
    const std::vector<RelativePoseConstraint>& constraints,
    const ImageId anchor_image_id,
    const RotationAveragingOptions& options,
    std::map<ImageId, Eigen::Quaterniond>* rotations) {
  if (rotations == nullptr) {
    throw std::invalid_argument("rotations must not be null");
  }
  rotations->clear();
  RotationAveragingSummary summary;
  if (constraints.empty() || options.max_num_iterations == 0) {
    return summary;
  }
  if (!std::isfinite(options.max_relative_rotation_error_deg) ||
      options.max_relative_rotation_error_deg <= 0.0 ||
      !std::isfinite(options.convergence_threshold_deg) ||
      options.convergence_threshold_deg < 0.0) {
    throw std::invalid_argument("Invalid rotation averaging thresholds");
  }

  const double threshold = options.max_relative_rotation_error_deg;
  constexpr double kDegreesPerHalfRadian = 360.0 / 3.14159265358979323846;
  const double inlier_half_cosine = std::cos(std::min(180.0, threshold) /
                                            kDegreesPerHalfRadian);
  std::vector<std::pair<Eigen::Quaterniond, double>> candidates;
  std::unordered_map<ImageId, std::vector<std::size_t>> adjacency;
  std::vector<bool> active(constraints.size(), false);
  std::vector<Eigen::Quaterniond> relatives(constraints.size(), Eigen::Quaterniond::Identity());
  for (std::size_t edge_idx = 0; edge_idx < constraints.size(); ++edge_idx) {
    const auto& edge = constraints[edge_idx];
    if (edge.image_id1 == edge.image_id2 ||
        !edge.cam2_from_cam1.q_cw.coeffs().allFinite() ||
        !std::isfinite(edge.weight) || edge.weight <= 0.0) {
      continue;
    }
    const double norm = edge.cam2_from_cam1.q_cw.coeffs().stableNorm();
    if (!std::isfinite(norm) || norm <= 1e-12) continue;
    relatives[edge_idx].coeffs() = edge.cam2_from_cam1.q_cw.coeffs() / norm;
    active[edge_idx] = true;
    adjacency[constraints[edge_idx].image_id1].push_back(edge_idx);
    adjacency[constraints[edge_idx].image_id2].push_back(edge_idx);
  }
  if (adjacency.count(anchor_image_id) == 0) {
    return summary;
  }
  // Refit after rejection. Use low-residual paths to distinguish batches of
  // clear outliers from edges whose removal could disconnect the solution.
  for (std::size_t pass = 0; pass <= options.max_num_iterations; ++pass) {
    rotations->clear();
    rotations->emplace(anchor_image_id, Eigen::Quaterniond::Identity());
    std::queue<ImageId> queue;
    queue.push(anchor_image_id);
    while (!queue.empty()) {
      const ImageId current = queue.front();
      queue.pop();
      for (const std::size_t edge_idx : adjacency.at(current)) {
        if (!active[edge_idx]) continue;
        const RelativePoseConstraint& edge = constraints[edge_idx];
        const bool forward = edge.image_id1 == current;
        const ImageId next = forward ? edge.image_id2 : edge.image_id1;
        if (rotations->count(next) > 0) {
          continue;
        }
        const Eigen::Quaterniond& relative = relatives[edge_idx];
        rotations->emplace(
            next, (forward ? relative * rotations->at(current)
                           : relative.conjugate() * rotations->at(current))
                      .normalized());
        queue.push(next);
      }
    }
    summary.num_connected_images = rotations->size();

    for (std::size_t edge_idx = 0; edge_idx < constraints.size(); ++edge_idx) {
      active[edge_idx] = active[edge_idx] &&
                         rotations->count(constraints[edge_idx].image_id1) > 0 &&
                         rotations->count(constraints[edge_idx].image_id2) > 0;
    }
    for (std::size_t iteration = 0; iteration < options.max_num_iterations;
         ++iteration) {
      double max_update = 0.0;
      // Updating in image order damps alternating updates across near-
      // bipartite view graphs while leaving the anchor fixed.
      for (auto& [image_id, rotation] : *rotations) {
        if (image_id == anchor_image_id) {
          continue;
        }
        candidates.clear();
        candidates.reserve(adjacency.at(image_id).size());
        for (const std::size_t edge_idx : adjacency.at(image_id)) {
          if (!active[edge_idx]) {
            continue;
          }
          const RelativePoseConstraint& edge = constraints[edge_idx];
          const Eigen::Quaterniond& relative = relatives[edge_idx];
          const Eigen::Quaterniond candidate =
              edge.image_id2 == image_id
                  ? relative * rotations->at(edge.image_id1)
                  : relative.conjugate() * rotations->at(edge.image_id2);
          const double half_cosine = std::min(1.0, std::abs(candidate.dot(rotation)));
          const double ratio =
              half_cosine < inlier_half_cosine
                  ? threshold / (std::acos(half_cosine) * kDegreesPerHalfRadian)
                  : 1.0;
          const double weight = std::max(
              std::numeric_limits<double>::denorm_min(), edge.weight * ratio * ratio);
          candidates.emplace_back(candidate, weight);
        }
        if (!candidates.empty()) {
          const Eigen::Quaterniond updated = WeightedQuaternionMean(candidates);
          max_update = std::max(max_update,
                                QuaternionAngleDeg(updated * rotation.conjugate()));
          rotation = updated;
        }
      }
      ++summary.num_iterations;
      summary.max_update_deg = max_update;
      if (max_update <= options.convergence_threshold_deg) {
        break;
      }
    }

    std::vector<double> residuals;
    std::vector<double> residual_by_edge(constraints.size(),
                                         std::numeric_limits<double>::infinity());
    double worst_residual = threshold;
    std::size_t worst_edge_idx = constraints.size();
    summary.used_constraint_indices.clear();
    for (std::size_t edge_idx = 0; edge_idx < constraints.size(); ++edge_idx) {
      if (!active[edge_idx]) {
        continue;
      }
      const RelativePoseConstraint& edge = constraints[edge_idx];
      const Eigen::Quaterniond predicted =
          rotations->at(edge.image_id2) *
          rotations->at(edge.image_id1).conjugate();
      const double residual = QuaternionAngleDeg(
          predicted * relatives[edge_idx].conjugate());
      residual_by_edge[edge_idx] = residual;
      if (residual > worst_residual) {
        worst_residual = residual;
        worst_edge_idx = edge_idx;
      }
      residuals.push_back(residual);
      summary.used_constraint_indices.push_back(edge_idx);
    }
    if (worst_edge_idx != constraints.size()) {
      std::unordered_map<ImageId, ImageId> reliable_components;
      reliable_components.reserve(rotations->size());
      for (const auto& [image_id, rotation] : *rotations) {
        if (!reliable_components.emplace(image_id, image_id).second) continue;
        queue.push(image_id);
        while (!queue.empty()) {
          const ImageId current = queue.front();
          queue.pop();
          for (const std::size_t idx : adjacency.at(current)) {
            if (residual_by_edge[idx] > threshold) continue;
            const auto& edge = constraints[idx];
            const ImageId next = edge.image_id1 == current ? edge.image_id2 : edge.image_id1;
            if (reliable_components.emplace(next, image_id).second) queue.push(next);
          }
        }
      }
      bool removed_batch = false;
      for (const std::size_t idx : summary.used_constraint_indices) {
        const auto& edge = constraints[idx];
        if (residual_by_edge[idx] > 2.0 * threshold &&
            reliable_components.at(edge.image_id1) == reliable_components.at(edge.image_id2)) {
          active[idx] = false;
          removed_batch = true;
        }
      }
      if (!removed_batch) active[worst_edge_idx] = false;
      continue;
    }
    if (!residuals.empty()) {
      const std::size_t middle = residuals.size() / 2;
      std::nth_element(residuals.begin(), residuals.begin() + middle,
                       residuals.end());
      summary.median_residual_deg = residuals[middle];
    }
    summary.num_used_constraints = summary.used_constraint_indices.size();
    summary.num_rejected_constraints =
        constraints.size() - summary.num_used_constraints;
    summary.success = rotations->size() >= 2 && summary.num_used_constraints > 0;
    return summary;
  }
  // Do not publish a partially filtered solution when the rejection budget is
  // exhausted.
  rotations->clear();
  summary.used_constraint_indices.clear();
  summary.num_used_constraints = 0;
  summary.num_rejected_constraints = constraints.size();
  return summary;
}

}  // namespace colite
