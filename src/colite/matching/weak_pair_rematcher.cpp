#include "colite/matching/weak_pair_rematcher.h"

#include <algorithm>
#include <chrono>
#include <map>
#include <memory>
#include <utility>
#include <vector>

#include "colite/core/parallel.h"

namespace colite {
namespace {

bool IsNearbyPair(const ImagePair& pair, std::size_t nearby_image_window,
                  const std::map<ImageId, std::size_t>& image_order) {
  if (nearby_image_window == 0) return true;
  const auto first = image_order.find(pair.image_id1);
  const auto second = image_order.find(pair.image_id2);
  if (first == image_order.end() || second == image_order.end()) return false;
  const auto lo = std::min(first->second, second->second);
  const auto hi = std::max(first->second, second->second);
  return hi - lo <= nearby_image_window;
}

bool IsUsableGeometry(const TwoViewGeometry& geometry) {
  return geometry.HasUsableCorrespondences();
}

struct RematchCandidate {
  bool checked = false;
  bool rematched = false;
  bool improved = false;
  TwoViewGeometry geometry;
  GuidedDescriptorMatchingStats guided_stats;
  double geometry_verification_seconds = 0.0;
};

const Camera* FindCamera(const std::map<ImageId, Camera>& cameras_by_image,
                         ImageId image_id) {
  const auto it = cameras_by_image.find(image_id);
  return it == cameras_by_image.end() ? nullptr : &it->second;
}

}  // namespace

WeakPairRematchingSummary RematchWeakImagePairs(
    const std::map<ImageId, Camera>& cameras_by_image,
    const WeakPairRematchingOptions& options,
    MatchGraph* graph,
    const PreparedFeatureMatcherCache* prepared_cache,
    const std::vector<ImageId>& image_ids) {
  WeakPairRematchingSummary summary;
  if (graph == nullptr) {
    return summary;
  }

  const std::vector<ImagePair> pairs = [&graph]() {
    std::vector<ImagePair> result;
    result.reserve(graph->matches.size());
    for (const auto& [pair, matches] : graph->matches) {
      (void)matches;
      result.push_back(pair);
    }
    return result;
  }();

  std::map<ImageId, std::size_t> image_order;
  if (image_ids.empty()) {
    for (const auto& entry : graph->features) {
      image_order.emplace(entry.first, image_order.size());
    }
  } else {
    for (std::size_t i = 0; i < image_ids.size(); ++i) image_order.emplace(image_ids[i], i);
  }

  std::vector<RematchCandidate> candidates(pairs.size());
  PreparedFeatureMatcherCache owned_prepared;
  if (prepared_cache == nullptr) {
    for (const auto& [image_id, features] : graph->features) {
      owned_prepared.emplace(
          image_id, std::make_unique<PreparedFeatureMatcher>(
                        features, options.relaxed_matching.backend));
    }
  }
  const auto& prepared_features = prepared_cache == nullptr
      ? owned_prepared : *prepared_cache;
  parallel::parallel_for_(
      parallel::Range(0, static_cast<int>(pairs.size())),
      [&](const parallel::Range& range) {
        for (int pair_idx = range.start; pair_idx < range.end; ++pair_idx) {
          const ImagePair& pair =
              pairs[static_cast<std::size_t>(pair_idx)];
          RematchCandidate& candidate =
              candidates[static_cast<std::size_t>(pair_idx)];
          if (!IsNearbyPair(pair, options.nearby_image_window, image_order)) {
            continue;
          }
          candidate.checked = true;

          const FeatureSet* features1 = FindFeatures(*graph, pair.image_id1);
          const FeatureSet* features2 = FindFeatures(*graph, pair.image_id2);
          const auto prepared1_it = prepared_features.find(pair.image_id1);
          const auto prepared2_it = prepared_features.find(pair.image_id2);
          const Camera* camera1 = FindCamera(cameras_by_image, pair.image_id1);
          const Camera* camera2 = FindCamera(cameras_by_image, pair.image_id2);
          const TwoViewGeometry* old_geometry =
              FindVerifiedGeometry(*graph, pair.image_id1, pair.image_id2);
          if (features1 == nullptr || features2 == nullptr ||
              prepared1_it == prepared_features.end() ||
              prepared2_it == prepared_features.end() ||
              camera1 == nullptr || camera2 == nullptr ||
              old_geometry == nullptr || !IsUsableGeometry(*old_geometry) ||
              !HasGuidedMatchingModel(*old_geometry)) {
            continue;
          }
          const std::size_t old_num_inliers =
              old_geometry->inlier_matches.size();
          const std::vector<FeatureMatch>* old_matches =
              FindMatches(*graph, pair.image_id1, pair.image_id2);
          const std::size_t old_num_matches =
              old_matches == nullptr ? 0 : old_matches->size();
          auto guided_matches =
              MatchPreparedFeaturePairGuided(
                  *camera1, *features1, *prepared1_it->second,
                  *camera2, *features2, *prepared2_it->second, *old_geometry,
                  options.guided_matching.max_sampson_error_px,
                  options.relaxed_matching, &candidate.guided_stats);
          candidate.rematched = true;
          if (guided_matches.size() < old_num_inliers ||
              guided_matches.size() - old_num_inliers < options.min_inlier_gain) {
            continue;
          }

          const auto verify_start = std::chrono::steady_clock::now();
          candidate.geometry = *old_geometry;
          candidate.improved = TryUpdateGuidedMatches(
              *camera1, *features1, *camera2, *features2, options.verification,
              old_num_matches, options.min_inlier_gain, std::move(guided_matches),
              &candidate.geometry);
          candidate.geometry_verification_seconds = std::chrono::duration<double>(
              std::chrono::steady_clock::now() - verify_start).count();

        }
      });

  for (std::size_t pair_idx = 0; pair_idx < pairs.size(); ++pair_idx) {
    RematchCandidate& candidate = candidates[pair_idx];
    summary.num_checked_pairs += candidate.checked ? 1 : 0;
    summary.num_rematched_pairs += candidate.rematched ? 1 : 0;
    summary.candidate_generation_work_seconds +=
        candidate.guided_stats.candidate_generation_seconds;
    summary.descriptor_search_work_seconds +=
        candidate.guided_stats.descriptor_search_seconds;
    summary.geometry_verification_work_seconds +=
        candidate.geometry_verification_seconds;
    if (!candidate.improved) {
      continue;
    }
    const ImagePair& pair = pairs[pair_idx];
    SetMatches(graph, pair.image_id1, pair.image_id2, candidate.geometry.inlier_matches);
    SetVerifiedGeometry(graph, pair.image_id1, pair.image_id2,
                        std::move(candidate.geometry));
    ++summary.num_improved_pairs;
  }

  return summary;
}

}  // namespace colite
