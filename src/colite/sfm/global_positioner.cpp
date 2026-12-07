#include "colite/sfm/global_positioner.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <set>
#include <stdexcept>

#include <Eigen/SparseCholesky>
#include <Eigen/SparseQR>

namespace colite {
namespace {

struct PositionSolveResult {
  bool success = false;
  std::map<ImageId, Eigen::Vector3d> centers;
  std::vector<double> scales;
};

void PruneDisconnected(
    const std::vector<RelativePoseConstraint>& constraints,
    const ImageId anchor, std::vector<bool>* active) {
  std::map<ImageId, std::vector<ImageId>> adjacency;
  for (std::size_t idx = 0; idx < constraints.size(); ++idx) {
    if (!(*active)[idx]) continue;
    const auto& edge = constraints[idx];
    adjacency[edge.image_id1].push_back(edge.image_id2);
    adjacency[edge.image_id2].push_back(edge.image_id1);
  }
  std::set<ImageId> connected{anchor};
  std::queue<ImageId> pending;
  pending.push(anchor);
  while (!pending.empty()) {
    const ImageId current = pending.front();
    pending.pop();
    for (const ImageId next : adjacency[current]) {
      if (connected.insert(next).second) pending.push(next);
    }
  }
  for (std::size_t idx = 0; idx < constraints.size(); ++idx) {
    (*active)[idx] = (*active)[idx] &&
        connected.count(constraints[idx].image_id1) > 0 &&
        connected.count(constraints[idx].image_id2) > 0;
  }
}

PositionSolveResult SolveReducedPositions(
    const std::vector<RelativePoseConstraint>& constraints,
    const std::vector<bool>& active,
    const std::vector<Eigen::Vector3d>& directions,
    const std::map<ImageId, int>& center_offsets,
    const ImageId anchor,
    const int dimension,
    const int num_active,
    const double scale_regularization) {
  PositionSolveResult result;
  std::vector<Eigen::Matrix3d> diagonal(dimension / 3, Eigen::Matrix3d::Zero());
  std::vector<Eigen::Triplet<double>> coefficients;
  coefficients.reserve((static_cast<std::size_t>(num_active) + diagonal.size()) * 9);
  Eigen::VectorXd rhs = Eigen::VectorXd::Zero(dimension);
  const auto center_offset = [&](ImageId image_id) {
    return image_id == anchor ? -1 : center_offsets.at(image_id);
  };
  for (std::size_t i = 0; i < constraints.size(); ++i) {
    if (!active[i]) continue;
    const auto& edge = constraints[i];
    const auto& direction = directions[i];
    const double denominator = direction.squaredNorm() + scale_regularization;
    const Eigen::Matrix3d weight =
        Eigen::Matrix3d::Identity() - direction * direction.transpose() / denominator;
    const Eigen::Vector3d prior = (scale_regularization / denominator) * direction;
    const int first = center_offset(edge.image_id1);
    const int second = center_offset(edge.image_id2);
    if (first >= 0) {
      diagonal[first / 3] += weight;
      rhs.segment<3>(first) -= prior;
    }
    if (second >= 0) {
      diagonal[second / 3] += weight;
      rhs.segment<3>(second) += prior;
    }
    if (first >= 0 && second >= 0) {
      const int row = std::max(first, second);
      const int col = std::min(first, second);
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
          coefficients.emplace_back(row + r, col + c, -weight(r, c));
        }
      }
    }
  }
  for (int offset = 0; offset < dimension; offset += 3) {
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c <= r; ++c) {
        coefficients.emplace_back(offset + r, offset + c, diagonal[offset / 3](r, c));
      }
    }
  }
  Eigen::SparseMatrix<double> system(dimension, dimension);
  system.setFromTriplets(coefficients.begin(), coefficients.end());
  Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver;
  solver.compute(system);
  if (solver.info() != Eigen::Success) return result;
  const auto pivots = solver.vectorD();
  if (!pivots.allFinite() || pivots.minCoeff() <= 1e-10 * pivots.maxCoeff()) {
    return result;
  }
  const Eigen::VectorXd solution = solver.solve(rhs);
  const Eigen::VectorXd residual = system.selfadjointView<Eigen::Lower>() * solution - rhs;
  if (solver.info() != Eigen::Success || !solution.allFinite() ||
      !residual.allFinite() || residual.norm() > 1e-8 * std::max(1.0, rhs.norm())) {
    return result;
  }
  result.centers.emplace(anchor, Eigen::Vector3d::Zero());
  for (const auto& [image_id, offset] : center_offsets) {
    result.centers.emplace(image_id, solution.segment<3>(offset));
  }
  result.scales.resize(constraints.size(), 0.0);
  for (std::size_t i = 0; i < constraints.size(); ++i) {
    if (!active[i]) continue;
    const auto& edge = constraints[i];
    const auto& direction = directions[i];
    const Eigen::Vector3d delta =
        result.centers.at(edge.image_id2) - result.centers.at(edge.image_id1);
    result.scales[i] =
        (direction.dot(delta) + scale_regularization) /
        (direction.squaredNorm() + scale_regularization);
    if (!std::isfinite(result.scales[i])) return {};
  }
  result.success = true;
  return result;
}

PositionSolveResult SolvePositions(
    const std::vector<RelativePoseConstraint>& constraints,
    const std::vector<bool>& active,
    const std::vector<Eigen::Vector3d>& directions,
    const ImageId anchor_image_id,
    const double scale_regularization) {
  std::map<ImageId, int> center_offsets;
  int num_center_parameters = 0;
  std::set<ImageId> connected{anchor_image_id};
  for (std::size_t idx = 0; idx < constraints.size(); ++idx) {
    if (active[idx]) {
      connected.insert(constraints[idx].image_id1);
      connected.insert(constraints[idx].image_id2);
    }
  }
  for (const ImageId image_id : connected) {
    if (image_id != anchor_image_id) {
      center_offsets.emplace(image_id, num_center_parameters);
      num_center_parameters += 3;
    }
  }
  const int num_active = static_cast<int>(std::count(active.begin(), active.end(), true));
  if (num_active == 0 || num_center_parameters == 0) return {};
  // Each edge minimizes ||delta - s * direction||^2 + lambda * (s - 1)^2.
  // Eliminate its scale s analytically, then solve for the camera centers.
  // Use the full least-squares system for weak priors or poor factorizations.
  if (scale_regularization >= 1e-8) {
    auto reduced = SolveReducedPositions(
        constraints, active, directions, center_offsets, anchor_image_id,
        num_center_parameters, num_active, scale_regularization);
    if (reduced.success) return reduced;
  }
  PositionSolveResult result;
  std::vector<int> scale_offsets(constraints.size(), -1);
  int next_scale_offset = num_center_parameters;
  for (std::size_t edge_idx = 0; edge_idx < constraints.size(); ++edge_idx) {
    if (active[edge_idx]) scale_offsets[edge_idx] = next_scale_offset++;
  }
  result.scales.assign(constraints.size(), 0.0);
  const int rows = 3 * num_active + num_active;
  const int cols = num_center_parameters + num_active;
  Eigen::SparseMatrix<double> system(rows, cols);
  std::vector<Eigen::Triplet<double>> coefficients;
  coefficients.reserve(static_cast<std::size_t>(num_active) * 10);
  Eigen::VectorXd rhs = Eigen::VectorXd::Zero(rows);
  int row = 0;
  int prior_row = 3 * num_active;
  const double prior_weight = std::sqrt(scale_regularization);
  for (std::size_t edge_idx = 0; edge_idx < constraints.size(); ++edge_idx) {
    if (!active[edge_idx]) {
      continue;
    }
    const RelativePoseConstraint& edge = constraints[edge_idx];
    const Eigen::Vector3d& direction = directions[edge_idx];
    for (int axis = 0; axis < 3; ++axis) {
      if (edge.image_id1 != anchor_image_id) {
        coefficients.emplace_back(
            row + axis, center_offsets.at(edge.image_id1) + axis, -1.0);
      }
      if (edge.image_id2 != anchor_image_id) {
        coefficients.emplace_back(
            row + axis, center_offsets.at(edge.image_id2) + axis, 1.0);
      }
      if (direction[axis] != 0.0) {
        coefficients.emplace_back(
            row + axis, scale_offsets[edge_idx], -direction[axis]);
      }
    }
    coefficients.emplace_back(prior_row, scale_offsets[edge_idx], prior_weight);
    rhs[prior_row] = prior_weight;
    row += 3;
    ++prior_row;
  }
  system.setFromTriplets(coefficients.begin(), coefficients.end());
  Eigen::SparseQR<Eigen::SparseMatrix<double>, Eigen::COLAMDOrdering<int>> solver;
  solver.compute(system);
  if (solver.info() != Eigen::Success || solver.rank() != cols) {
    return result;
  }
  const Eigen::VectorXd solution = solver.solve(rhs);
  if (solver.info() != Eigen::Success || !solution.allFinite()) {
    return result;
  }
  result.centers.emplace(anchor_image_id, Eigen::Vector3d::Zero());
  for (const auto& [image_id, offset] : center_offsets) {
    result.centers.emplace(image_id, solution.segment<3>(offset));
  }
  for (std::size_t edge_idx = 0; edge_idx < constraints.size(); ++edge_idx) {
    if (active[edge_idx]) {
      result.scales[edge_idx] = solution[scale_offsets[edge_idx]];
    }
  }
  result.success = true;
  return result;
}

double Median(std::vector<double> values) {
  if (values.empty()) {
    return -1.0;
  }
  const std::size_t middle = values.size() / 2;
  std::nth_element(values.begin(), values.begin() + middle, values.end());
  return values[middle];
}

}  // namespace

GlobalPositioningSummary EstimateGlobalCameraCenters(
    const std::vector<RelativePoseConstraint>& constraints,
    const std::map<ImageId, Eigen::Quaterniond>& rotations,
    const ImageId anchor_image_id,
    const GlobalPositioningOptions& options,
    std::map<ImageId, Eigen::Vector3d>* camera_centers) {
  if (camera_centers == nullptr) {
    throw std::invalid_argument("camera_centers must not be null");
  }
  camera_centers->clear();
  GlobalPositioningSummary summary;
  if (!std::isfinite(options.scale_regularization) ||
      options.scale_regularization <= 0.0) {
    throw std::invalid_argument("Global positioning scale_regularization must be finite and positive");
  }
  if (!std::isfinite(options.max_direction_residual) ||
      options.max_direction_residual < 0.0) {
    throw std::invalid_argument("Invalid global positioning options");
  }
  if (rotations.count(anchor_image_id) == 0 || rotations.size() < 2) {
    return summary;
  }
  constexpr std::size_t kMaxDimension = std::numeric_limits<int>::max();
  if (constraints.size() > kMaxDimension / 4 ||
      rotations.size() > (kMaxDimension - constraints.size()) / 3) {
    throw std::invalid_argument("Global positioning graph exceeds the supported dimensions");
  }
  std::vector<bool> active(constraints.size(), false);
  std::vector<Eigen::Vector3d> directions(constraints.size(), Eigen::Vector3d::Zero());
  for (std::size_t edge_idx = 0; edge_idx < constraints.size(); ++edge_idx) {
    const auto& edge = constraints[edge_idx];
    const auto first = rotations.find(edge.image_id1);
    const auto second = rotations.find(edge.image_id2);
    if (first == rotations.end() || second == rotations.end() || first == second ||
        !first->second.coeffs().allFinite() || !second->second.coeffs().allFinite() ||
        std::abs(first->second.norm() - 1.0) >= 1e-6 ||
        std::abs(second->second.norm() - 1.0) >= 1e-6 ||
        !edge.cam2_from_cam1.t_cw.allFinite()) {
      continue;
    }
    const double length = edge.cam2_from_cam1.t_cw.stableNorm();
    if (!std::isfinite(length) || length <= 1e-12) continue;
    directions[edge_idx] =
        -(second->second.conjugate() * (edge.cam2_from_cam1.t_cw / length));
    active[edge_idx] = true;
  }
  PruneDisconnected(constraints, anchor_image_id, &active);
  std::vector<double> residuals;
  PositionSolveResult solved;
  for (;;) {
    solved = SolvePositions(
        constraints, active, directions, anchor_image_id,
        options.scale_regularization);
    if (!solved.success) {
      return summary;
    }
    residuals.clear();
    bool rejected = false;
    for (std::size_t edge_idx = 0; edge_idx < constraints.size(); ++edge_idx) {
      if (!active[edge_idx]) {
        continue;
      }
      const RelativePoseConstraint& edge = constraints[edge_idx];
      const Eigen::Vector3d& direction = directions[edge_idx];
      const Eigen::Vector3d delta = solved.centers.at(edge.image_id2) -
                                    solved.centers.at(edge.image_id1);
      const double residual = (delta - solved.scales[edge_idx] * direction).norm();
      if (solved.scales[edge_idx] <= 1e-12 || delta.norm() <= 1e-12 ||
          (options.filter_outliers && residual > options.max_direction_residual)) {
        active[edge_idx] = false;
        rejected = true;
      } else {
        residuals.push_back(residual);
      }
    }
    if (!rejected) break;
    PruneDisconnected(constraints, anchor_image_id, &active);
  }
  *camera_centers = std::move(solved.centers);
  summary.num_positions = camera_centers->size();
  summary.num_used_constraints =
      static_cast<std::size_t>(std::count(active.begin(), active.end(), true));
  summary.num_rejected_constraints = constraints.size() - summary.num_used_constraints;
  summary.median_direction_residual = Median(std::move(residuals));
  summary.success = summary.num_positions >= 2 &&
                    summary.num_used_constraints > 0;
  return summary;
}

}  // namespace colite
