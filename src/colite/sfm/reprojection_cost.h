#pragma once

#include <cstddef>
#include <optional>

#include <Eigen/Core>
#include <ceres/cost_function.h>
#include <ceres/problem.h>

#include "colite/core/camera.h"

namespace colite::bundle_internal {

struct BundlePoseBlock {
  // Eigen quaternion XYZW followed by the world-to-camera translation.
  double values[7] = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0};
  std::optional<Eigen::Matrix3d> fixed_rotation;
};

void AddBundleReprojectionResidual(ceres::Problem* problem,
                                   const Camera& camera,
                                   const Eigen::Vector2d& observed_xy,
                                   ceres::LossFunction* loss,
                                   BundlePoseBlock* pose, double* world_point,
                                   double* camera_params);

// Parameter blocks: Eigen quaternion XYZW, translation, world point, camera.
// The caller transfers ownership of the returned cost to ceres::Problem.
ceres::CostFunction* CreateReprojectionCost(
    CameraModelId model_id, std::size_t num_camera_params,
    const Eigen::Vector2d& observed_xy);

}  // namespace colite::bundle_internal
