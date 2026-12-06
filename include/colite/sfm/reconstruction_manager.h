#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "colite/core/match_graph.h"
#include "colite/core/reconstruction.h"
#include "colite/sfm/incremental_mapper.h"

namespace colite {

struct ModelMergeOptions {
  std::size_t min_num_correspondences = 6;
  double max_alignment_error_ratio = 0.02;
  std::size_t max_num_hypotheses = 2048;
  // Maximum change in an added image's projected points when using the
  // target camera calibration.
  double max_intrinsic_projection_difference_px = 2.0;
};

struct ModelMergeSummary {
  bool success = false;
  std::size_t num_correspondences = 0;
  std::size_t num_inliers = 0;
  std::size_t num_added_images = 0;
  std::size_t num_added_points = 0;
  std::size_t num_merged_points = 0;
  double scale = 1.0;
  double max_alignment_error = 0.0;
  std::string message;
};

// Estimate a robust Sim(3) from verified 3D-3D correspondences and merge
// source into target. At least one new registered image must be added.
// Failure is non-destructive.
ModelMergeSummary MergeReconstructions(
    const MatchGraph& graph,
    const ModelMergeOptions& options,
    const Reconstruction& source,
    Reconstruction* target);

struct MultiModelMappingOptions {
  IncrementalMappingOptions mapping;
  ModelMergeOptions merging;
  std::size_t max_num_models = 50;
  // First nonempty successful model is always kept. Subsequent models must
  // meet min(configured size, floor(connected input images / 2)). Zero disables
  // the size filter; initialization still requires a valid two-view model.
  std::size_t min_num_images_per_model = 2;
  // COLMAP incremental mapping preserves separate models; merging is opt-in.
  bool merge_models = false;
};

struct MultiModelMappingResult {
  std::vector<Reconstruction> models;
  std::vector<IncrementalMappingSummary> mapping_summaries;
  std::vector<ModelMergeSummary> merge_summaries;
  std::size_t num_unregistered_images = 0;
};

// Continue an optional seed reconstruction, then repeatedly initialize
// remaining verified components. The schema reconstruction must contain every
// workspace camera and image; its registered images/points form the resume
// seed when present.
MultiModelMappingResult RunIncrementalMappingMultiple(
    const MatchGraph& graph,
    const MultiModelMappingOptions& options,
    Reconstruction schema_or_seed);

}  // namespace colite
