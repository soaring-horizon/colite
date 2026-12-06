#include "colite/sfm/global_bundle_adjuster.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <utility>
#include <vector>

#include <Eigen/Geometry>
#include <ceres/ceres.h>
#include <glog/logging.h>

#include "colite/core/geometry.h"
#include "colite/core/parallel.h"
#include "ceres_manifold_compat.h"
#include "bundle_adjustment_utils.h"
#include "reprojection_cost.h"

namespace colite {
namespace {

using bundle_internal::BundlePoseBlock;
using bundle_internal::MakePoseBlock;
using bundle_internal::WritePoseBlock;

struct PointBlock {
  double xyz[3] = {0.0, 0.0, 0.0};
};

struct Observation {
  ImageId image_id = kInvalidImageId;
  Point3DId point3d_id = kInvalidPoint3DId;
  Point2DIdx point2d_idx = kInvalidPoint2DIdx;
  Eigen::Vector2d xy = Eigen::Vector2d::Zero();
};

struct PositionPriorCost {
  PositionPriorCost(Eigen::Vector3d position, double inverse_stddev)
      : position_(std::move(position)), inverse_stddev_(inverse_stddev) {}

  template <typename T>
  bool operator()(const T* const q_xyzw, T* residuals) const {
    const T* translation = q_xyzw + 4;
    const Eigen::Quaternion<T> rotation(q_xyzw[3], q_xyzw[0], q_xyzw[1],
                                        q_xyzw[2]);
    const Eigen::Matrix<T, 3, 1> t(translation[0], translation[1],
                                   translation[2]);
    const Eigen::Matrix<T, 3, 1> center = rotation.normalized().conjugate() * (-t);
    for (int idx = 0; idx < 3; ++idx) {
      residuals[idx] =
          (center[idx] - T(position_[idx])) * T(inverse_stddev_);
    }
    return true;
  }

  Eigen::Vector3d position_;
  double inverse_stddev_ = 1.0;
};

template <CameraModelId model>
bool ProjectCommonCamera(const double* params, const Eigen::Vector3d& xyz,
                         Eigen::Vector2d* projected,
                         Eigen::Matrix<double, 2, 3>* point_jacobian,
                         double* camera_jacobian) {
  constexpr bool kSeparateFocals = model == CameraModelId::kPinhole;
  constexpr bool kRadial = model == CameraModelId::kSimpleRadial;
  constexpr int kNumParams = kSeparateFocals || kRadial ? 4 : 3;
  constexpr double kEpsilon = std::numeric_limits<double>::epsilon();
  const double fx = params[0];
  const double fy = kSeparateFocals ? params[1] : fx;
  if (xyz.z() < kEpsilon || !xyz.allFinite() ||
      fx <= kEpsilon || fy <= kEpsilon ||
      !std::all_of(params, params + kNumParams,
                   [](double value) { return std::isfinite(value); })) {
    return false;
  }

  const double inverse_z = 1.0 / xyz.z();
  const double x = xyz.x() * inverse_z;
  const double y = xyz.y() * inverse_z;
  const double radius2 = kRadial ? x * x + y * y : 0.0;
  const double radial = kRadial ? params[3] : 0.0;
  const double scale = kRadial ? 1.0 + radial * radius2 : 1.0;
  const double dx = x * scale;
  const double dy = y * scale;
  const int center = kSeparateFocals ? 2 : 1;
  *projected = {fx * dx + params[center], fy * dy + params[center + 1]};
  if (!projected->allFinite()) return false;

  if (point_jacobian) {
    const double xx = (scale + 2.0 * radial * x * x) * fx * inverse_z;
    const double yy = (scale + 2.0 * radial * y * y) * fy * inverse_z;
    const double xy = kRadial ? 2.0 * radial * x * y * fx * inverse_z : 0.0;
    *point_jacobian << xx, xy, -(xx * x + xy * y),
                       xy, yy, -(xy * x + yy * y);
    if (!point_jacobian->allFinite()) return false;
  }
  if (camera_jacobian) {
    Eigen::Map<Eigen::Matrix<double, 2, kNumParams, Eigen::RowMajor>> out(
        camera_jacobian);
    if constexpr (kSeparateFocals) {
      out << x, 0.0, 1.0, 0.0,
             0.0, y, 0.0, 1.0;
    } else if constexpr (kRadial) {
      out << dx, 1.0, 0.0, fx * x * radius2,
             dy, 0.0, 1.0, fy * y * radius2;
    } else {
      out << x, 1.0, 0.0,
             y, 0.0, 1.0;
    }
  }
  return true;
}

bool ProjectBundlePoint(CameraModelId model, const double* params,
                        std::size_t num_params, const Eigen::Vector3d& xyz,
                        Eigen::Vector2d* pixel,
                        Eigen::Matrix<double, 2, 3>* point_jacobian,
                        double* camera_jacobian) {
  switch (model) {
    case CameraModelId::kSimplePinhole:
      return ProjectCommonCamera<CameraModelId::kSimplePinhole>(
          params, xyz, pixel, point_jacobian, camera_jacobian);
    case CameraModelId::kPinhole:
      return ProjectCommonCamera<CameraModelId::kPinhole>(
          params, xyz, pixel, point_jacobian, camera_jacobian);
    case CameraModelId::kSimpleRadial:
      return ProjectCommonCamera<CameraModelId::kSimpleRadial>(
          params, xyz, pixel, point_jacobian, camera_jacobian);
    default:
      break;
  }
  if (!ProjectPointWithCameraParams(model, params, xyz, pixel)) return false;
  constexpr double kStep = 1e-6;
  if (point_jacobian) {
    for (int axis = 0; axis < 3; ++axis) {
      Eigen::Vector3d shifted = xyz;
      shifted[axis] += kStep;
      Eigen::Vector2d shifted_pixel;
      if (!ProjectPointWithCameraParams(model, params, shifted, &shifted_pixel)) {
        return false;
      }
      point_jacobian->col(axis) = (shifted_pixel - *pixel) / kStep;
    }
  }
  if (camera_jacobian) {
    std::vector<double> shifted(params, params + num_params);
    for (std::size_t i = 0; i < num_params; ++i) {
      shifted[i] += kStep;
      Eigen::Vector2d shifted_pixel;
      if (!ProjectPointWithCameraParams(model, shifted.data(), xyz, &shifted_pixel)) {
        return false;
      }
      shifted[i] = params[i];
      camera_jacobian[i] = (shifted_pixel.x() - pixel->x()) / kStep;
      camera_jacobian[num_params + i] = (shifted_pixel.y() - pixel->y()) / kStep;
    }
  }
  return true;
}

Eigen::Matrix<double, 3, 4> AnalyticQuaternionPointJacobian(
    const Eigen::Vector4d& q,
    double norm,
    const Eigen::Vector3d& point_world) {
  if (!std::isfinite(norm) || norm <= 0.0) {
    return Eigen::Matrix<double, 3, 4>::Zero();
  }
  const double x = q[0], y = q[1], z = q[2], w = q[3];
  const double px = point_world.x(), py = point_world.y();
  const double pz = point_world.z();
  Eigen::Matrix<double, 3, 4> unit_jacobian;
  unit_jacobian.col(0) << 2.0 * y * py + 2.0 * z * pz,
      2.0 * y * px - 4.0 * x * py - 2.0 * w * pz,
      2.0 * z * px + 2.0 * w * py - 4.0 * x * pz;
  unit_jacobian.col(1) << -4.0 * y * px + 2.0 * x * py + 2.0 * w * pz,
      2.0 * x * px + 2.0 * z * pz,
      -2.0 * w * px + 2.0 * z * py - 4.0 * y * pz;
  unit_jacobian.col(2) << -4.0 * z * px - 2.0 * w * py + 2.0 * x * pz,
      2.0 * w * px - 4.0 * z * py + 2.0 * y * pz,
      2.0 * x * px + 2.0 * y * py;
  unit_jacobian.col(3) << -2.0 * z * py + 2.0 * y * pz,
      2.0 * z * px - 2.0 * x * pz,
      -2.0 * y * px + 2.0 * x * py;
  // Apply the normalization derivative (I - q*q^T) / norm as a rank-one
  // correction instead of constructing and multiplying a 4x4 matrix.
  const Eigen::Vector3d radial_derivative = unit_jacobian * q;
  return (unit_jacobian - radial_derivative * q.transpose()) / norm;
}

enum class ReprojectionPoseLayout { kSplit, kRigid, kFixed };

template <ReprojectionPoseLayout layout>
class ReprojectionCost final : public ceres::CostFunction {
 public:
  ReprojectionCost(CameraModelId model_id,
                   std::size_t num_camera_params,
                   const Eigen::Vector2d& observed_xy,
                   const BundlePoseBlock* fixed_pose = nullptr)
      : model_id_(model_id),
        num_camera_params_(num_camera_params),
        observed_xy_(observed_xy),
        fixed_pose_(fixed_pose) {
    set_num_residuals(2);
    const int camera_size = static_cast<int>(num_camera_params_);
    if constexpr (layout == ReprojectionPoseLayout::kSplit) {
      *mutable_parameter_block_sizes() = {4, 3, 3, camera_size};
    } else if constexpr (layout == ReprojectionPoseLayout::kRigid) {
      *mutable_parameter_block_sizes() = {7, 3, camera_size};
    } else {
      *mutable_parameter_block_sizes() = {3, camera_size};
    }
  }

  bool Evaluate(double const* const* parameters,
                double* residuals,
                double** jacobians) const override {
    constexpr bool kFixed = layout == ReprojectionPoseLayout::kFixed;
    constexpr bool kSplit = layout == ReprojectionPoseLayout::kSplit;
    constexpr int kPoint = kFixed ? 0 : (kSplit ? 2 : 1);
    const Eigen::Map<const Eigen::Vector3d> point_world(parameters[kPoint]);
    const double* camera_params = parameters[kPoint + 1];
    Eigen::Quaterniond q;
    double quaternion_norm = 0.0;
    Eigen::Vector3d point_camera;
    if constexpr (kFixed) {
      point_camera = *fixed_pose_->fixed_rotation * point_world +
                     Eigen::Map<const Eigen::Vector3d>(fixed_pose_->values + 4);
    } else {
      q = Eigen::Map<const Eigen::Quaterniond>(parameters[0]);
      quaternion_norm = q.norm();
      if (quaternion_norm > 0.0) q.coeffs() /= quaternion_norm;
      const Eigen::Map<const Eigen::Vector3d> translation(
          kSplit ? parameters[1] : parameters[0] + 4);
      point_camera = q * point_world + translation;
    }

    double* pose_jacobian = jacobians && !kFixed ? jacobians[0] : nullptr;
    double* translation_jacobian = jacobians && kSplit ? jacobians[1] : nullptr;
    double* point_jacobian = jacobians ? jacobians[kPoint] : nullptr;
    double* camera_jacobian = jacobians ? jacobians[kPoint + 1] : nullptr;
    const bool needs_point_chain = pose_jacobian || translation_jacobian || point_jacobian;
    Eigen::Matrix<double, 2, 3> projection_jacobian;
    Eigen::Vector2d projected;
    if (!ProjectBundlePoint(model_id_, camera_params, num_camera_params_,
                            point_camera, &projected,
                            needs_point_chain ? &projection_jacobian : nullptr,
                            camera_jacobian)) {
      return false;
    }
    residuals[0] = projected.x() - observed_xy_.x();
    residuals[1] = projected.y() - observed_xy_.y();
    using Jacobian23 = Eigen::Matrix<double, 2, 3, Eigen::RowMajor>;
    if (needs_point_chain) {
      if (point_jacobian) {
        Eigen::Map<Jacobian23> out(point_jacobian);
        if constexpr (kFixed) {
          out = projection_jacobian * *fixed_pose_->fixed_rotation;
        } else {
          out = projection_jacobian * q.toRotationMatrix();
        }
      }
      if constexpr (!kFixed) {
        if (pose_jacobian) {
          const Eigen::Matrix<double, 2, 4> quaternion_jacobian =
              projection_jacobian * AnalyticQuaternionPointJacobian(
                  q.coeffs(), quaternion_norm, point_world);
          if constexpr (kSplit) {
            Eigen::Map<Eigen::Matrix<double, 2, 4, Eigen::RowMajor>> out(pose_jacobian);
            out = quaternion_jacobian;
          } else {
            Eigen::Map<Eigen::Matrix<double, 2, 7, Eigen::RowMajor>> out(pose_jacobian);
            out.leftCols<4>() = quaternion_jacobian;
            out.rightCols<3>() = projection_jacobian;
          }
        }
      }
      if constexpr (kSplit) {
        if (translation_jacobian) {
          Eigen::Map<Jacobian23> out(translation_jacobian);
          out = projection_jacobian;
        }
      }
    }

    return true;
  }

 private:
  CameraModelId model_id_;
  std::size_t num_camera_params_;
  Eigen::Vector2d observed_xy_;
  const BundlePoseBlock* fixed_pose_;
};

std::vector<int> ConstantCameraParameterIndices(
    const Camera& camera,
    CameraParameterGroup refine_groups,
    const std::set<std::string>& refine_param_names) {
  CameraParameterRefinementMask mask;
  mask.groups = refine_groups;
  mask.parameter_names = refine_param_names;
  const std::vector<std::size_t> variable_indices =
      CameraParameterIndicesForMask(camera.model_id, mask);
  std::set<std::size_t> variable_set(variable_indices.begin(),
                                     variable_indices.end());
  std::vector<int> constant_indices;
  for (std::size_t idx = 0; idx < camera.params.size(); ++idx) {
    if (variable_set.find(idx) == variable_set.end()) {
      constant_indices.push_back(static_cast<int>(idx));
    }
  }
  return constant_indices;
}

std::map<ImageId, std::vector<int>> BuildGaugeTranslationConstraints(
    const BundleGaugeFixing gauge_fixing,
    const std::map<ImageId, BundlePoseBlock>& pose_blocks,
    const std::set<ImageId>& constant_pose_image_ids,
    const std::map<ImageId, std::vector<int>>& explicit_constraints,
    std::set<ImageId>* gauge_constant_pose_image_ids) {
  return bundle_internal::GaugeTranslationConstraints(
      gauge_fixing, pose_blocks, constant_pose_image_ids, explicit_constraints,
      gauge_constant_pose_image_ids);
}

PointBlock MakePointBlock(const Point3D& point3d) {
  PointBlock block;
  block.xyz[0] = point3d.xyz.x();
  block.xyz[1] = point3d.xyz.y();
  block.xyz[2] = point3d.xyz.z();
  return block;
}

void WritePointBlock(const PointBlock& block, Point3D* point3d) {
  point3d->xyz = Eigen::Vector3d(block.xyz[0], block.xyz[1], block.xyz[2]);
}

std::vector<Observation> CollectRegisteredObservations(
    const Reconstruction& reconstruction) {
  std::vector<Observation> observations;
  for (const auto& [point3d_id, point3d] : reconstruction.Points3D()) {
    for (const TrackElement& element : point3d.track.elements) {
      if (!reconstruction.IsImageRegistered(element.image_id) ||
          !reconstruction.ExistsImage(element.image_id)) {
        continue;
      }
      const Image& image = reconstruction.GetImage(element.image_id);
      if (!image.HasPose() || element.point2d_idx >= image.points2d.size()) {
        continue;
      }
      observations.push_back({element.image_id, point3d_id, element.point2d_idx,
                              image.points2d[element.point2d_idx].xy});
    }
  }
  return observations;
}

double MeanReprojectionError(const Reconstruction& reconstruction,
                             const std::vector<Observation>& observations) {
  if (observations.empty()) {
    return -1.0;
  }
  double total_error = 0.0;
  std::size_t num_errors = 0;
  for (const Observation& observation : observations) {
    const Image& image = reconstruction.GetImage(observation.image_id);
    const Camera& camera = reconstruction.GetCamera(image.camera_id);
    const Point3D& point3d = reconstruction.GetPoint3D(observation.point3d_id);
    const auto error = ReprojectionError(camera, *image.cam_from_world,
                                         point3d.xyz, observation.xy);
    if (error.has_value()) {
      total_error += *error;
      ++num_errors;
    }
  }
  return num_errors == 0 ? -1.0 : total_error / static_cast<double>(num_errors);
}

bool HasFinitePositionPrior(const Image& image) {
  return image.prior_position.has_value() && image.prior_position->allFinite();
}

double MeanPositionPriorError(const Reconstruction& reconstruction,
                              std::size_t* num_priors) {
  double total_error = 0.0;
  std::size_t count = 0;
  for (const ImageId image_id : reconstruction.RegisteredImageIds()) {
    const Image& image = reconstruction.GetImage(image_id);
    if (!image.cam_from_world.has_value() || !HasFinitePositionPrior(image)) {
      continue;
    }
    total_error +=
        (image.cam_from_world->CameraCenter() - *image.prior_position).norm();
    ++count;
  }
  if (num_priors != nullptr) *num_priors = count;
  return count == 0 ? -1.0 : total_error / static_cast<double>(count);
}

}  // namespace

ceres::CostFunction* bundle_internal::CreateReprojectionCost(
    CameraModelId model_id, std::size_t num_camera_params,
    const Eigen::Vector2d& observed_xy) {
  return new ReprojectionCost<ReprojectionPoseLayout::kSplit>(
      model_id, num_camera_params, observed_xy);
}

void bundle_internal::AddBundleReprojectionResidual(
    ceres::Problem* problem, const Camera& camera,
    const Eigen::Vector2d& observed_xy, ceres::LossFunction* loss,
    BundlePoseBlock* pose, double* world_point, double* camera_params) {
  if (pose->fixed_rotation.has_value()) {
    problem->AddResidualBlock(
        new ReprojectionCost<ReprojectionPoseLayout::kFixed>(
            camera.model_id, camera.params.size(), observed_xy, pose),
        loss, world_point, camera_params);
  } else {
    problem->AddResidualBlock(
        new ReprojectionCost<ReprojectionPoseLayout::kRigid>(
            camera.model_id, camera.params.size(), observed_xy),
        loss, pose->values, world_point, camera_params);
  }
}

GlobalBundleAdjustmentSummary AdjustGlobalBundle(
    const GlobalBundleAdjustmentOptions& options,
    Reconstruction* reconstruction) {
  GlobalBundleAdjustmentSummary summary;
  const auto started = std::chrono::steady_clock::now();
  if (reconstruction == nullptr) {
    summary.message = "Reconstruction is null";
    return summary;
  }

  if (const auto error = options.solver.ValidationError(options.max_num_iterations); !error.empty()) {
    summary.message = error + "; reconstruction unchanged";
    return summary;
  }
  std::vector<Observation> observations =
      CollectRegisteredObservations(*reconstruction);
  const bool had_observations = !observations.empty();
  if (options.min_track_length > 0) {
    observations.erase(std::remove_if(observations.begin(), observations.end(),
        [&](const Observation& observation) {
          return reconstruction->GetPoint3D(observation.point3d_id).track.Length() < options.min_track_length;
        }), observations.end());
  }
  summary.num_residuals = observations.size();
  summary.initial_mean_reprojection_error =
      MeanReprojectionError(*reconstruction, observations);
  summary.initial_mean_position_error =
      MeanPositionPriorError(*reconstruction, &summary.num_position_priors);
  if (observations.empty() && had_observations) {
    summary.success = true;
    summary.final_mean_reprojection_error = summary.initial_mean_reprojection_error;
    summary.final_mean_position_error = summary.initial_mean_position_error;
    summary.message = "No observations meet min_track_length; reconstruction unchanged";
    return summary;
  }
  if (reconstruction->RegisteredImageIds().empty() ||
      reconstruction->Points3D().empty() || observations.empty()) {
    summary.message = "Global bundle has no observations";
    return summary;
  }

  std::map<ImageId, BundlePoseBlock> pose_blocks;
  std::set<ImageId> observed_image_ids;
  std::map<Point3DId, std::size_t> point_observation_counts;
  for (const auto& observation : observations) {
    observed_image_ids.insert(observation.image_id);
    ++point_observation_counts[observation.point3d_id];
  }
  for (const ImageId image_id : observed_image_ids) {
    const Image& image = reconstruction->GetImage(image_id);
    if (image.HasPose()) {
      pose_blocks.emplace(image_id, MakePoseBlock(*image.cam_from_world));
    }
  }

  std::map<Point3DId, PointBlock> point_blocks;
  for (const auto& [point3d_id, count] : point_observation_counts) {
    point_blocks.emplace(point3d_id,
                         MakePointBlock(reconstruction->GetPoint3D(point3d_id)));
  }

  std::map<CameraId, std::vector<double>> camera_blocks;
  for (const auto& [image_id, pose] : pose_blocks) {
    const auto camera_id = reconstruction->GetImage(image_id).camera_id;
    camera_blocks.emplace(camera_id, reconstruction->GetCamera(camera_id).params);
  }

  ceres::Problem problem;
  std::set<ImageId> constant_pose_image_ids = options.constant_image_ids;
  const std::map<ImageId, std::vector<int>> constant_translation_idxs =
      BuildGaugeTranslationConstraints(
          options.gauge_fixing, pose_blocks, constant_pose_image_ids,
          options.constant_image_translation_idxs,
          &summary.gauge_constant_pose_image_ids);
  constant_pose_image_ids.insert(summary.gauge_constant_pose_image_ids.begin(),
                                 summary.gauge_constant_pose_image_ids.end());
  summary.gauge_constant_translation_idxs = constant_translation_idxs;

  for (auto& [image_id, block] : pose_blocks) {
    const bool constant_pose =
        !options.refine_poses ||
        constant_pose_image_ids.find(image_id) !=
            constant_pose_image_ids.end();
    if (constant_pose) {
      bundle_internal::FixPoseBlock(&problem, &block);
    } else {
      ++summary.num_variable_images;
      const auto translation_it = constant_translation_idxs.find(image_id);
      const std::vector<int> no_translation_constraints;
      const auto& translation_constraints =
          translation_it == constant_translation_idxs.end()
              ? no_translation_constraints : translation_it->second;
      ceres_compat::AddRigidPoseParameterBlock(
          &problem, block.values, options.constant_pose_rotation ||
              options.constant_rotation_image_ids.count(image_id) > 0, translation_constraints);
      if (!translation_constraints.empty()) {
        ++summary.num_gauge_constant_translation_images;
      }
    }
  }

  for (auto& [point3d_id, block] : point_blocks) {
    problem.AddParameterBlock(block.xyz, 3);
    const auto count = point_observation_counts.at(point3d_id);
    if (!options.refine_points || count < 2 ||
        count < reconstruction->GetPoint3D(point3d_id).track.Length()) {
      problem.SetParameterBlockConstant(block.xyz);
    } else {
      (void)point3d_id;
      ++summary.num_variable_points;
    }
  }

  for (auto& [camera_id, params] : camera_blocks) {
    Camera& camera = reconstruction->GetCamera(camera_id);
    problem.AddParameterBlock(params.data(),
                              static_cast<int>(params.size()));
    const CameraModelSpec& spec = GetCameraModelSpec(camera.model_id);
    for (const std::size_t idx : spec.focal_length_idxs) {
      problem.SetParameterLowerBound(
          params.data(), static_cast<int>(idx), 1e-8);
    }
    if (camera.model_id == CameraModelId::kFOV) {
      const int omega_idx = static_cast<int>(spec.distortion_idxs.front());
      const double limit = std::acos(-1.0) - 1e-8;
      problem.SetParameterLowerBound(params.data(), omega_idx, -limit);
      problem.SetParameterUpperBound(params.data(), omega_idx, limit);
    }
    const std::vector<int> constant_indices =
        ConstantCameraParameterIndices(camera, options.refine_camera_params,
                                       options.refine_camera_param_names);
    if (constant_indices.size() == params.size()) {
      problem.SetParameterBlockConstant(params.data());
    } else {
      ++summary.num_variable_cameras;
      if (!constant_indices.empty()) {
        ceres_compat::SetSubsetParameterization(
            &problem, params.data(), static_cast<int>(params.size()),
            constant_indices);
      }
    }
  }

  ceres::LossFunction* reprojection_loss =
      options.loss_scale > 0.0 ? new ceres::SoftLOneLoss(options.loss_scale)
                               : nullptr;
  for (const Observation& observation : observations) {
    const Image& image = reconstruction->GetImage(observation.image_id);
    const Camera& camera = reconstruction->GetCamera(image.camera_id);
    bundle_internal::AddBundleReprojectionResidual(
        &problem, camera, observation.xy, reprojection_loss,
        &pose_blocks.at(observation.image_id),
        point_blocks.at(observation.point3d_id).xyz,
        camera_blocks.at(image.camera_id).data());
  }

  if (options.use_position_priors) {
    if (!std::isfinite(options.position_prior_stddev) ||
        options.position_prior_stddev <= 0.0) {
      summary.message = "Position prior standard deviation must be positive";
      return summary;
    }
    for (const auto& [image_id, block] : pose_blocks) {
      const Image& image = reconstruction->GetImage(image_id);
      if (!HasFinitePositionPrior(image)) continue;
      ceres::LossFunction* loss =
          options.position_prior_loss_scale > 0.0
              ? new ceres::HuberLoss(options.position_prior_loss_scale /
                                     options.position_prior_stddev)
              : nullptr;
      problem.AddResidualBlock(
          new ceres::AutoDiffCostFunction<PositionPriorCost, 3, 7>(
              new PositionPriorCost(*image.prior_position,
                                    1.0 / options.position_prior_stddev)),
          loss, pose_blocks.at(image_id).values);
    }
  }

  const ceres::Solver::Options solver_options = bundle_internal::CreateSolverOptions(
      options.solver, options.max_num_iterations, pose_blocks.size(), problem);
  summary.requested_linear_solver_type = ceres::LinearSolverTypeToString(solver_options.linear_solver_type);
  summary.solver_num_threads = solver_options.num_threads;
  summary.solver_max_num_iterations = solver_options.max_num_iterations;
  summary.solver_gradient_tolerance = solver_options.gradient_tolerance;
  summary.num_scalar_residuals = problem.NumResiduals();
  summary.profile.residuals = problem.NumResiduals();
  summary.profile.gradient_tolerance = solver_options.gradient_tolerance;
  summary.profile.max_iterations = solver_options.max_num_iterations;
  summary.profile.problem_seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - started).count();

  ceres::Solver::Summary solver_summary;
  VLOG(1) << "Global BA begin: images=" << pose_blocks.size()
          << " points=" << point_blocks.size()
          << " observations=" << observations.size();
  ceres::Solve(solver_options, &problem, &solver_summary);
  VLOG(1) << "Global BA end: " << solver_summary.BriefReport()
          << " unsuccessful_steps=" << solver_summary.num_unsuccessful_steps;
  bundle_internal::RecordSolverSummary(solver_summary, &summary);
  summary.success = bundle_internal::CanCommitSolution(
      solver_summary, pose_blocks, point_blocks, camera_blocks);
  if (!summary.success) {
    summary.final_mean_reprojection_error = summary.initial_mean_reprojection_error;
    summary.final_mean_position_error = summary.initial_mean_position_error;
    summary.message += "; reconstruction unchanged (unusable or non-finite solution)";
    return summary;
  }

  for (const auto& [image_id, block] : pose_blocks) {
    Image& image = reconstruction->GetImage(image_id);
    WritePoseBlock(block, &image.cam_from_world.value());
  }
  for (const auto& [point3d_id, block] : point_blocks) {
    WritePointBlock(block, &reconstruction->GetPoint3D(point3d_id));
  }
  for (const auto& [camera_id, params] : camera_blocks) {
    reconstruction->GetCamera(camera_id).params = params;
  }

  summary.final_mean_reprojection_error =
      MeanReprojectionError(*reconstruction, observations);
  summary.final_mean_position_error =
      MeanPositionPriorError(*reconstruction, nullptr);
  return summary;
}

}  // namespace colite
