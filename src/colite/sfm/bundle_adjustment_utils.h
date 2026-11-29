#pragma once

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <vector>

#include <Eigen/Geometry>
#include <ceres/ceres.h>

#include "colite/sfm/global_bundle_adjuster.h"
#include "colite/core/parallel.h"
#include "reprojection_cost.h"

namespace colite::bundle_internal {

inline BundlePoseBlock MakePoseBlock(const Pose3& pose) {
  BundlePoseBlock block;
  Eigen::Map<Eigen::Vector4d> rotation(block.values);
  Eigen::Map<Eigen::Vector3d> translation(block.values + 4);
  rotation = pose.q_cw.coeffs();
  translation = pose.t_cw;
  return block;
}

inline void WritePoseBlock(const BundlePoseBlock& block, Pose3* pose) {
  pose->q_cw = Eigen::Map<const Eigen::Quaterniond>(block.values).normalized();
  pose->t_cw = Eigen::Map<const Eigen::Vector3d>(block.values + 4);
}

inline void FixPoseBlock(ceres::Problem* problem, BundlePoseBlock* block) {
  problem->AddParameterBlock(block->values, 7);
  problem->SetParameterBlockConstant(block->values);
  block->fixed_rotation =
      Eigen::Map<const Eigen::Quaterniond>(block->values).normalized().toRotationMatrix();
}

inline ceres::Solver::Options CreateSolverOptions(
    const BundleAdjustmentSolverOptions& controls, int max_num_iterations,
    std::size_t num_images, const ceres::Problem& problem) {
  ceres::Solver::Options solver;
  solver.max_num_iterations = max_num_iterations;
  solver.max_linear_solver_iterations = controls.max_linear_solver_iterations;
  solver.function_tolerance = controls.function_tolerance;
  solver.gradient_tolerance = controls.gradient_tolerance;
  solver.parameter_tolerance = controls.parameter_tolerance;
  solver.max_num_consecutive_invalid_steps = 10;
  solver.max_consecutive_nonmonotonic_steps = 10;
  solver.logging_type = ceres::SILENT;
  solver.minimizer_progress_to_stdout = false;
  if (num_images <= static_cast<std::size_t>(controls.max_num_images_direct_dense_cpu_solver)) {
    solver.linear_solver_type = ceres::DENSE_SCHUR;
  } else if (solver.sparse_linear_algebra_library_type != ceres::NO_SPARSE &&
             num_images <= static_cast<std::size_t>(controls.max_num_images_direct_sparse_cpu_solver)) {
    solver.linear_solver_type = ceres::SPARSE_SCHUR;
  } else {
    solver.linear_solver_type = ceres::ITERATIVE_SCHUR;
    solver.preconditioner_type = ceres::SCHUR_JACOBI;
  }
  if (problem.NumResiduals() >= controls.min_num_residuals_for_cpu_multi_threading) {
    solver.num_threads = parallel::getNumThreads();
    if (controls.max_num_threads > 0) {
      solver.num_threads = std::min(solver.num_threads, controls.max_num_threads);
    }
  }
  return solver;
}

// A fixed pose removes six similarity degrees of freedom, but leaves scale.
// Choose a translation coordinate with a nonzero baseline, including when
// the caller already fixed one pose or the first two camera centers coincide.
template <typename PoseBlock>
std::map<ImageId, std::vector<int>> GaugeTranslationConstraints(
    BundleGaugeFixing fixing,
    const std::map<ImageId, PoseBlock>& poses,
    const std::set<ImageId>& constant_poses,
    const std::map<ImageId, std::vector<int>>& explicit_constraints,
    std::set<ImageId>* added_constant_poses) {
  auto constraints = explicit_constraints;
  if (fixing == BundleGaugeFixing::kNone || poses.empty()) return constraints;
  auto anchor = poses.begin();
  bool has_fixed_anchor = false;
  for (const auto id : constant_poses) {
    const auto it = poses.find(id);
    if (it != poses.end()) {
      anchor = it;
      has_fixed_anchor = true;
      break;
    }
  }
  if (!has_fixed_anchor) added_constant_poses->insert(anchor->first);
  if (fixing == BundleGaugeFixing::kFirstImage) return constraints;
  const auto center = [](const PoseBlock& block) -> Eigen::Vector3d {
    const Eigen::Map<const Eigen::Quaterniond> q(block.values);
    return q.normalized().conjugate() *
           (-Eigen::Map<const Eigen::Vector3d>(block.values + 4));
  };
  const Eigen::Vector3d anchor_center = center(anchor->second);
  // Two distinct fixed camera centers already constrain scale.
  for (const auto id : constant_poses) {
    const auto it = poses.find(id);
    if (it != poses.end() &&
        (center(it->second) - anchor_center).norm() > 1e-9) {
      return constraints;
    }
  }
  for (const auto& [id, block] : poses) {
    if (id == anchor->first || constant_poses.count(id)) continue;
    const Eigen::Map<const Eigen::Quaterniond> q(block.values);
    const Eigen::Vector3d baseline =
        q.normalized() * anchor_center +
        Eigen::Map<const Eigen::Vector3d>(block.values + 4);
    Eigen::Index axis;
    if (baseline.cwiseAbs().maxCoeff(&axis) <= 1e-9) continue;
    auto& indices = constraints[id];
    if (std::none_of(indices.begin(), indices.end(), [&](int index) {
          return index >= 0 && index < 3 && std::abs(baseline[index]) > 1e-9;
        })) {
      indices.push_back(static_cast<int>(axis));
    }
    break;
  }
  return constraints;
}

template <typename Summary>
void RecordSolverSummary(const ceres::Solver::Summary& solver, Summary* summary) {
  auto& profile = summary->profile;
  profile.threads = solver.num_threads_used;
  profile.ceres_preprocessor_seconds = std::max(0.0, solver.preprocessor_time_in_seconds);
  profile.minimizer_seconds = std::max(0.0, solver.minimizer_time_in_seconds);
  profile.residual_seconds = std::max(0.0, solver.residual_evaluation_time_in_seconds);
  profile.jacobian_seconds = std::max(0.0, solver.jacobian_evaluation_time_in_seconds);
  profile.linear_solver_seconds = std::max(0.0, solver.linear_solver_time_in_seconds);
  profile.termination = ceres::TerminationTypeToString(solver.termination_type);
  profile.reason = solver.message;
  summary->linear_solver_type = ceres::LinearSolverTypeToString(solver.linear_solver_type_used);
  profile.linear_solver = summary->linear_solver_type;
  summary->solver_num_threads = solver.num_threads_used;
  summary->initial_cost = solver.initial_cost;
  summary->final_cost = solver.final_cost;
  summary->num_unsuccessful_steps = solver.num_unsuccessful_steps;
  for (const auto& iteration : solver.iterations) {
    if (iteration.iteration == 0) continue;
    ++profile.iterations;
    if (!iteration.step_is_valid) ++summary->num_invalid_steps;
  }
  summary->message = solver.BriefReport();
}

template <typename PoseBlocks, typename PointBlocks, typename CameraBlocks>
bool CanCommitSolution(const ceres::Solver::Summary& solver,
                       const PoseBlocks& poses,
                       const PointBlocks& points,
                       const CameraBlocks& cameras) {
  if (!solver.IsSolutionUsable() || !std::isfinite(solver.initial_cost) ||
      !std::isfinite(solver.final_cost) || solver.final_cost < 0 ||
      solver.final_cost > solver.initial_cost +
                              1e-10 * std::max(1.0, solver.initial_cost)) {
    return false;
  }
  for (const auto& [id, block] : poses) {
    const Eigen::Map<const Eigen::Vector4d> q(block.values);
    if (!q.allFinite() || q.norm() <= 0 ||
        !Eigen::Map<const Eigen::Vector3d>(block.values + 4).allFinite()) return false;
  }
  for (const auto& [id, block] : points) {
    if (!Eigen::Map<const Eigen::Vector3d>(block.xyz).allFinite()) return false;
  }
  for (const auto& [id, values] : cameras) {
    if (!std::all_of(values.begin(), values.end(),
                     [](double value) { return std::isfinite(value); })) return false;
  }
  return true;
}

}  // namespace colite::bundle_internal
