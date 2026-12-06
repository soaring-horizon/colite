#include "colite/core/reconstruction.h"

#include <stdexcept>
#include <string>

#include <gtest/gtest.h>

namespace colite {
namespace {

Camera MakeCamera() {
  Camera camera;
  camera.id = 1;
  camera.model_id = CameraModelId::kPinhole;
  camera.width = 640;
  camera.height = 480;
  camera.params = InitializeCameraParams(camera.model_id, 500.0, 640, 480);
  return camera;
}

Image MakeImage(ImageId image_id) {
  Image image;
  image.id = image_id;
  image.camera_id = 1;
  image.name = "image_" + std::to_string(image_id) + ".jpg";
  image.points2d.push_back({Eigen::Vector2d(10.0, 20.0), 0, kInvalidPoint3DId});
  image.points2d.push_back({Eigen::Vector2d(30.0, 40.0), 1, kInvalidPoint3DId});
  return image;
}

TEST(ReconstructionTest, AddsPoint3DAndLinksImageObservations) {
  Reconstruction reconstruction;
  reconstruction.AddCamera(MakeCamera());
  reconstruction.AddImage(MakeImage(1));
  reconstruction.AddImage(MakeImage(2));

  Track track;
  track.AddElement(1, 0);
  track.AddElement(2, 1);

  const Point3DId point_id =
      reconstruction.AddPoint3D(Eigen::Vector3d(1.0, 2.0, 3.0), track);

  EXPECT_TRUE(reconstruction.ExistsPoint3D(point_id));
  EXPECT_EQ(reconstruction.GetImage(1).points2d[0].point3d_id, point_id);
  EXPECT_EQ(reconstruction.GetImage(2).points2d[1].point3d_id, point_id);
  EXPECT_EQ(reconstruction.GetPoint3D(point_id).track.Length(), 2);
}

TEST(ReconstructionTest, RejectsInvalidPointTrackWithoutChangingObservations) {
  Reconstruction reconstruction;
  reconstruction.AddCamera(MakeCamera());
  reconstruction.AddImage(MakeImage(1));
  reconstruction.AddImage(MakeImage(2));
  Track track;
  track.AddElement(1, 0);
  track.AddElement(2, 2);
  const auto next_id = reconstruction.NextPoint3DId();
  const auto epoch = reconstruction.Point3DChangeVersion();
  EXPECT_THROW(reconstruction.AddPoint3D(Eigen::Vector3d::Zero(), track),
               std::out_of_range);
  EXPECT_EQ(reconstruction.NextPoint3DId(), next_id);
  EXPECT_EQ(reconstruction.Point3DChangeVersion(), epoch);
  EXPECT_FALSE(reconstruction.GetImage(1).points2d[0].HasPoint3D());
  EXPECT_TRUE(reconstruction.Points3D().empty());
}

TEST(ReconstructionTest, DeregistrationRemovesObservationsAndShortTracks) {
  Reconstruction reconstruction;
  reconstruction.AddCamera(MakeCamera());
  for (const ImageId id : {1U, 2U, 3U}) {
    Image image = MakeImage(id);
    image.cam_from_world = Pose3{};
    image.registered = true;
    reconstruction.AddImage(std::move(image));
  }

  Track long_track;
  for (const ImageId id : {1U, 2U, 3U}) long_track.AddElement(id, 0);
  Track short_track;
  short_track.AddElement(1, 1);
  short_track.AddElement(2, 1);
  const auto kept = reconstruction.AddPoint3D(Eigen::Vector3d::UnitX(), long_track);
  const auto removed = reconstruction.AddPoint3D(Eigen::Vector3d::UnitZ(), short_track);

  reconstruction.DeregisterImage(1);
  EXPECT_FALSE(reconstruction.IsImageRegistered(1));
  EXPECT_FALSE(reconstruction.GetImage(1).HasPose());
  EXPECT_EQ(reconstruction.GetImage(1).NumPoints3D(), 0U);
  EXPECT_EQ(reconstruction.GetPoint3D(kept).track.Length(), 2U);
  EXPECT_EQ(reconstruction.GetImage(2).points2d[0].point3d_id, kept);
  EXPECT_FALSE(reconstruction.ExistsPoint3D(removed));
  EXPECT_FALSE(reconstruction.GetImage(2).points2d[1].HasPoint3D());
}

TEST(ReconstructionTest, RegistersImageOnlyWhenPoseExists) {
  Reconstruction reconstruction;
  reconstruction.AddCamera(MakeCamera());
  reconstruction.AddImage(MakeImage(1));

  EXPECT_THROW(reconstruction.RegisterImage(1), std::invalid_argument);
  Image missing_pose = MakeImage(2);
  missing_pose.registered = true;
  EXPECT_THROW(reconstruction.AddImage(missing_pose), std::invalid_argument);
  EXPECT_FALSE(reconstruction.ExistsImage(2));

  Image duplicate = MakeImage(1);
  duplicate.cam_from_world = Pose3{};
  duplicate.registered = true;
  EXPECT_THROW(reconstruction.AddImage(duplicate), std::invalid_argument);
  EXPECT_FALSE(reconstruction.IsImageRegistered(1));
  reconstruction.GetImage(1).cam_from_world = Pose3{};
  reconstruction.RegisterImage(1);

  EXPECT_TRUE(reconstruction.IsImageRegistered(1));
  EXPECT_TRUE(reconstruction.GetImage(1).registered);
}

}  // namespace
}  // namespace colite
