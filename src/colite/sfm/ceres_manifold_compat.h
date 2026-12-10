#pragma once

#include <stdexcept>
#include <vector>

#include <ceres/problem.h>
#include <ceres/version.h>

#if CERES_VERSION_MAJOR > 2 || \
    (CERES_VERSION_MAJOR == 2 && CERES_VERSION_MINOR >= 1)
#include <ceres/manifold.h>
#include <ceres/product_manifold.h>
#else
#include <ceres/local_parameterization.h>
#endif

namespace colite::ceres_compat {

inline void AddEigenQuaternionParameterBlock(ceres::Problem* problem,
                                             double* values) {
#if CERES_VERSION_MAJOR > 2 || \
    (CERES_VERSION_MAJOR == 2 && CERES_VERSION_MINOR >= 1)
  problem->AddParameterBlock(values, 4, new ceres::EigenQuaternionManifold());
#else
  problem->AddParameterBlock(
      values, 4, new ceres::EigenQuaternionParameterization());
#endif
}

inline void ValidateConstantIndices(
    int size, const std::vector<int>& indices) {
  if (size <= 0) {
    throw std::invalid_argument("Ceres parameter block size must be positive");
  }
  if (indices.empty()) return;
  std::vector<bool> fixed(size);
  for (const int index : indices) {
    if (index < 0 || index >= size || fixed[index]) {
      throw std::invalid_argument("Invalid or duplicate fixed parameter index");
    }
    fixed[index] = true;
  }
}

inline void SetSubsetParameterization(
    ceres::Problem* problem,
    double* values,
    int size,
    const std::vector<int>& constant_indices) {
  ValidateConstantIndices(size, constant_indices);
#if CERES_VERSION_MAJOR > 2 || \
    (CERES_VERSION_MAJOR == 2 && CERES_VERSION_MINOR >= 1)
  problem->SetManifold(
      values, new ceres::SubsetManifold(size, constant_indices));
#else
  problem->SetParameterization(
      values, new ceres::SubsetParameterization(size, constant_indices));
#endif
}

inline void AddRigidPoseParameterBlock(
    ceres::Problem* problem, double* values, bool constant_rotation,
    const std::vector<int>& constant_translation) {
  ValidateConstantIndices(3, constant_translation);
  if (constant_rotation) {
    std::vector<int> constant_indices{0, 1, 2, 3};
    for (const int index : constant_translation) {
      constant_indices.push_back(4 + index);
    }
    problem->AddParameterBlock(values, 7);
    SetSubsetParameterization(problem, values, 7, constant_indices);
    return;
  }
#if CERES_VERSION_MAJOR > 2 || \
    (CERES_VERSION_MAJOR == 2 && CERES_VERSION_MINOR >= 1)
  if (constant_translation.empty()) {
    using PoseManifold = ceres::ProductManifold<ceres::EigenQuaternionManifold,
                                                ceres::EuclideanManifold<3>>;
    problem->AddParameterBlock(values, 7, new PoseManifold());
  } else {
    using PoseManifold = ceres::ProductManifold<ceres::EigenQuaternionManifold,
                                                ceres::SubsetManifold>;
    problem->AddParameterBlock(
        values, 7, new PoseManifold(ceres::EigenQuaternionManifold(),
                                    ceres::SubsetManifold(3, constant_translation)));
  }
#else
  ceres::LocalParameterization* translation = constant_translation.empty()
      ? static_cast<ceres::LocalParameterization*>(new ceres::IdentityParameterization(3))
      : new ceres::SubsetParameterization(3, constant_translation);
  problem->AddParameterBlock(values, 7, new ceres::ProductParameterization(
      new ceres::EigenQuaternionParameterization(), translation));
#endif
}

}  // namespace colite::ceres_compat
