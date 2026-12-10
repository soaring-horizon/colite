#include "colite/controllers/sequential_matcher.h"
#include "colite/core/progress.h"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <memory>

#include <glog/logging.h>

#include "colite/core/parallel.h"
#include "colite/core/memory.h"
#include "colite/io/sfm_workspace.h"
#include "colite/controllers/sfm_options.h"
#include "colite/matching/two_view_geometry_batch.h"
#include "colite/matching/match_graph_consistency.h"
#include "colite/matching/weak_pair_rematcher.h"
#include "colite/matching/sift_matching_pipeline.h"

namespace colite::controllers {
namespace {

std::string MatchingStrategyName(MatchingStrategy strategy) {
  switch (strategy) {
    case MatchingStrategy::kExhaustive:
      return "exhaustive";
    case MatchingStrategy::kSequential:
      return "sequential";
    case MatchingStrategy::kSpatial:
      return "spatial";
    case MatchingStrategy::kVocabTree:
      return "vocab_tree";
    case MatchingStrategy::kTransitive:
      return "transitive";
  }
  return "unknown";
}

std::string MatcherBackendName(DescriptorMatcherBackend backend) {
  switch (backend) {
    case DescriptorMatcherBackend::kBruteForce:
      return "bf";
    case DescriptorMatcherBackend::kFlann:
      return "flann";
    case DescriptorMatcherBackend::kCudaBruteForce:
      return "cuda";
  }
  return "unknown";
}

std::string ToConfigValue(double value) {
  std::ostringstream stream;
  stream << std::setprecision(17) << value;
  return stream.str();
}

std::string ToConfigValue(std::filesystem::file_time_type value) {
  return std::to_string(value.time_since_epoch().count());
}

std::string CurrentFeatureCacheHash(
    const std::filesystem::path& workspace_path,
    const std::vector<Image>& images) {
  const WorkspaceCacheMetadata metadata =
      ReadWorkspaceCacheMetadata(workspace_path, "features");
  if (!metadata.config_hash.empty() &&
      WorkspaceCacheIsValid(workspace_path, "features",
                            metadata.config_hash)) {
    return metadata.config_hash;
  }

  std::vector<std::pair<std::string, std::string>> entries;
  entries.emplace_back("stage", "feature_files");
  for (const Image& image : images) {
    const std::filesystem::path feature_path =
        WorkspaceFeaturesPath(workspace_path) /
        (std::to_string(image.id) + ".bin");
    entries.emplace_back("feature_" + std::to_string(image.id) + "_path",
                         feature_path.lexically_normal().string());
    if (std::filesystem::exists(feature_path)) {
      entries.emplace_back("feature_" + std::to_string(image.id) + "_size",
                           std::to_string(std::filesystem::file_size(feature_path)));
      entries.emplace_back(
          "feature_" + std::to_string(image.id) + "_mtime",
          ToConfigValue(std::filesystem::last_write_time(feature_path)));
    } else {
      entries.emplace_back("feature_" + std::to_string(image.id) + "_missing",
                           "1");
    }
  }
  return StableConfigHash(entries);
}

std::vector<std::pair<std::string, std::string>> RawMatchCacheEntries(
    const SequentialMatcherControllerOptions& options,
    const std::vector<Image>& images,
    const std::string& feature_hash) {
  std::vector<std::pair<std::string, std::string>> entries{
          {"stage", "matches"},
          {"algorithm_version", options.matching_strategy == MatchingStrategy::kTransitive
                                    ? "typed_matcher_v3_usable_transitive_edges"
                                    : "typed_matcher_v2_transitive"},
          {"feature_hash", feature_hash},
          {"num_images", std::to_string(images.size())},
          {"matching_strategy", MatchingStrategyName(options.matching_strategy)},
          {"overlap", std::to_string(options.overlap)},
          {"quadratic_overlap", options.quadratic_overlap ? "1" : "0"},
          {"spatial_max_num_neighbors",
           std::to_string(options.spatial_max_num_neighbors)},
          {"spatial_max_distance", ToConfigValue(options.spatial_max_distance)},
          {"vocab_tree_num_images",
           std::to_string(options.vocab_tree_num_images)},
          {"vocab_tree_num_visual_words",
           std::to_string(options.vocab_tree_num_visual_words)},
          {"vocab_tree_branching",
           std::to_string(options.vocab_tree_branching)},
          {"vocab_tree_num_iterations",
           std::to_string(options.vocab_tree_num_iterations)},
          {"vocab_tree_max_num_features",
           std::to_string(options.vocab_tree_max_num_features)},
          {"vocab_tree_sequential_overlap",
           std::to_string(options.vocab_tree_sequential_overlap)},
          {"vocab_tree_path", options.vocab_tree_path.lexically_normal().string()},
          {"transitive_max_path_length",
           std::to_string(options.transitive_max_path_length)},
          {"transitive_max_num_neighbors",
           std::to_string(options.transitive_max_num_neighbors)},
          {"matcher_backend", MatcherBackendName(options.matcher_backend)},
          {"matcher_type", std::to_string(static_cast<int>(options.matcher_type))},
          {"learned_matcher_model_path",
           options.learned_matcher_model_path.lexically_normal().string()},
          {"min_cosine_similarity", ToConfigValue(options.min_cosine_similarity)},
          {"lightglue_min_score", ToConfigValue(options.lightglue_min_score)},
          {"learned_execution_provider",
           std::to_string(static_cast<int>(options.learned_execution_provider))},
          {"learned_gpu_index", std::to_string(options.learned_gpu_index)},
          {"learned_cuda_memory_limit_mb",
           std::to_string(options.learned_cuda_memory_limit_mb)},
          {"learned_use_io_binding",
           options.learned_use_io_binding ? "1" : "0"},
          {"max_ratio", ToConfigValue(options.max_ratio)},
          {"max_distance", ToConfigValue(options.max_distance)},
          {"mutual_check", options.mutual_check ? "1" : "0"}};
  if (options.matching_strategy == MatchingStrategy::kVocabTree &&
      !options.vocab_tree_path.empty()) {
    entries.emplace_back("vocab_tree_content", FileContentFingerprint(options.vocab_tree_path));
  }
  if ((options.matcher_type == FeatureMatcherType::kSiftLightGlue ||
       options.matcher_type == FeatureMatcherType::kAlikedLightGlue) &&
      !options.learned_matcher_model_path.empty()) {
    entries.emplace_back("learned_matcher_model_content",
                         FileContentFingerprint(options.learned_matcher_model_path));
  }
  return entries;
}

std::string MatchingGraphFingerprint(const std::filesystem::path& workspace) {
  std::vector<std::pair<std::string, std::string>> entries;
  for (const char* name : {"raw_matches.tsv", "verified_matches.tsv"}) {
    const auto path = WorkspaceMatchesPath(workspace) / name;
    entries.emplace_back(name, std::filesystem::exists(path)
                                   ? FileContentFingerprint(path) : "missing");
  }
  return StableConfigHash(entries);
}

std::vector<std::pair<std::string, std::string>> GeometryCacheEntries(
    const SequentialMatcherControllerOptions& options,
    const std::string& raw_match_hash) {
  return {{"stage", "geometry"},
          {"raw_match_hash", raw_match_hash},
          {"two_view_geometry", SfmGeometryKey(options.two_view_geometry)},
          {"guided_matching", options.guided_matching ? "1" : "0"},
          {"guided_match_ratio", ToConfigValue(options.guided_match_ratio)},
          {"guided_min_inlier_gain",
           std::to_string(options.guided_min_inlier_gain)},
          {"keep_degenerate", "1"},
          {"algorithm_version",
           "two_view_colmap4_v12_guided_postprocessing"},
          {"min_num_iterations", std::to_string(options.two_view_geometry.min_num_iterations)},
          {"max_num_iterations", std::to_string(options.two_view_geometry.max_num_iterations)},
          {"confidence", SfmNumberKey(options.two_view_geometry.confidence)}};
}

std::optional<std::size_t> ReadCacheSizeValue(
    const std::filesystem::path& workspace_path,
    const std::string& stage,
    const std::string& config_hash,
    const std::string& key) {
  if (!WorkspaceCacheIsValid(workspace_path, stage, config_hash)) {
    return std::nullopt;
  }
  const WorkspaceCacheMetadata metadata =
      ReadWorkspaceCacheMetadata(workspace_path, stage);
  const auto it = metadata.values.find(key);
  if (it == metadata.values.end()) {
    return std::nullopt;
  }
  return static_cast<std::size_t>(std::stoull(it->second));
}

}  // namespace

SequentialMatcherController::SequentialMatcherController(
    SequentialMatcherControllerOptions options)
    : options_(std::move(options)) {
  if (options_.matcher_type == FeatureMatcherType::kSiftBruteForce && options_.execution.use_gpu.has_value())
    options_.matcher_backend = ResolveSfmMatchingBackend(options_.execution);
  if (options_.matcher_type == FeatureMatcherType::kAlikedBruteForce && options_.execution.use_gpu.value_or(false))
    throw std::invalid_argument("ALIKED_BRUTEFORCE currently supports FeatureMatching.use_gpu=0 only");
  if (options_.execution.use_gpu.has_value()) options_.learned_execution_provider =
      *options_.execution.use_gpu ? OnnxExecutionProvider::kCuda : OnnxExecutionProvider::kCpu;
  options_.learned_gpu_index = std::max(0, options_.execution.gpu_index);
}

SequentialMatcherControllerSummary SequentialMatcherController::Run() const {
  options_.two_view_geometry.Check();
  const parallel::ScopedNumThreads threads(options_.execution.num_threads);
  SequentialMatcherControllerSummary summary;
  const std::vector<Camera> cameras =
      ReadWorkspaceCameras(options_.workspace_path);
  const std::vector<Image> images = ReadWorkspaceImages(options_.workspace_path);
  if (cameras.empty() || images.size() < 2) {
    throw std::runtime_error("Workspace must contain at least two images");
  }
  if (options_.matcher_type != FeatureMatcherType::kSiftBruteForce &&
      options_.guided_matching) {
    throw std::invalid_argument(
        "Guided descriptor re-search currently requires the SIFT brute-force matcher");
  }
  LOG(INFO) << "Matching: images=" << images.size()
            << " strategy=" << MatchingStrategyName(options_.matching_strategy)
            << " backend=" << static_cast<int>(options_.matcher_backend)
            << " ratio=" << options_.max_ratio
            << " guided=" << (options_.guided_matching ? 1 : 0)
            << " guided_ratio=" << options_.guided_match_ratio;

  MatchGraph graph;
  PreparedFeatureMatcherCache prepared_features;
  using Clock = std::chrono::steady_clock;
  auto elapsed = [](Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); };
  const std::string feature_hash =
      CurrentFeatureCacheHash(options_.workspace_path, images);
  std::string raw_match_hash =
      StableConfigHash(RawMatchCacheEntries(options_, images, feature_hash));
  const bool transitive = options_.matching_strategy == MatchingStrategy::kTransitive;
  std::string transitive_config_hash;
  std::string transitive_seed;
  if (transitive) {
    transitive_config_hash = StableConfigHash(GeometryCacheEntries(options_, raw_match_hash));
    transitive_seed = MatchingGraphFingerprint(options_.workspace_path);
    const auto previous =
        ReadWorkspaceCacheMetadata(options_.workspace_path, "transitive");
    const auto output = previous.values.find("output_graph");
    const auto seed = previous.values.find("seed_graph");
    // A repeat may see this stage's own output at the canonical paths. Reuse
    // its original seed identity only while those published bytes match.
    if (previous.config_hash == transitive_config_hash &&
        output != previous.values.end() && output->second == transitive_seed &&
        seed != previous.values.end() && !seed->second.empty()) {
      transitive_seed = seed->second;
    }
    raw_match_hash = StableConfigHash({
        {"matching_config", raw_match_hash}, {"seed_graph", transitive_seed}});
  }
  const std::string geometry_hash =
      StableConfigHash(GeometryCacheEntries(options_, raw_match_hash));
  const auto cached_num_pairs = ReadCacheSizeValue(
      options_.workspace_path, "matches", raw_match_hash, "pairs");
  const bool geometry_cache_valid = WorkspaceCacheIsValid(
      options_.workspace_path, "geometry", geometry_hash);

  const bool needs_descriptors = !cached_num_pairs.has_value() ||
      (!geometry_cache_valid && options_.guided_matching);
  if (needs_descriptors) {
    const auto load_start = Clock::now();
    if (options_.matcher_type == FeatureMatcherType::kSiftBruteForce &&
        options_.matching_strategy != MatchingStrategy::kVocabTree) {
      // SIFT matching consumes quantized descriptors. Prepare one image at a
      // time so the entire float workspace and the byte cache never coexist.
      // Vocabulary retrieval still needs the original descriptor matrices.
      for (const Image& image : images) {
        FeatureSet features = ReadWorkspaceFeatureSet(options_.workspace_path, image.id);
        const auto prepare_start = Clock::now();
        prepared_features.emplace(image.id, std::make_unique<PreparedFeatureMatcher>(
            features, options_.matcher_backend));
        summary.descriptor_preparation_seconds += elapsed(prepare_start);
        features.descriptors.resize(0, 0);
        graph.features.emplace(image.id, std::move(features));
      }
    } else {
      ReadWorkspaceFeatureSets(options_.workspace_path, &graph);
    }
    summary.feature_loading_seconds = elapsed(load_start) - summary.descriptor_preparation_seconds;
  } else if (!geometry_cache_valid) {
    const auto load_start = Clock::now();
    ReadWorkspaceFeatureSets(options_.workspace_path, &graph, WorkspaceFeatureLoading::kDeferredDescriptors);
    summary.feature_loading_seconds = elapsed(load_start);
  }
  if (transitive && (!cached_num_pairs || !geometry_cache_valid)) {
    if (!cached_num_pairs) ReadWorkspaceMatches(options_.workspace_path, &graph);
    ReadWorkspaceVerifiedGeometries(options_.workspace_path, &graph);
  }

  DescriptorMatchingOptions matching_options;
  matching_options.backend = options_.matcher_backend;
  matching_options.matcher_type = options_.matcher_type;
  matching_options.max_ratio = options_.max_ratio;
  matching_options.max_distance = options_.max_distance;
  matching_options.mutual_check = options_.mutual_check;

  std::map<ImageId, Camera> cameras_by_image;
  for (const Image& image : images) {
    const auto camera_it = std::find_if(
        cameras.begin(), cameras.end(),
        [&](const Camera& camera) { return camera.id == image.camera_id; });
    if (camera_it == cameras.end()) {
      throw std::runtime_error("Workspace image references missing camera");
    }
    cameras_by_image.emplace(image.id, *camera_it);
  }

  MatchingPairGeneratorOptions pair_options;
  pair_options.strategy = options_.matching_strategy;
  pair_options.sequential_overlap = options_.overlap;
  pair_options.sequential_quadratic_overlap = options_.quadratic_overlap;
  pair_options.spatial_max_num_neighbors = options_.spatial_max_num_neighbors;
  pair_options.spatial_max_distance = options_.spatial_max_distance;
  pair_options.vocab_tree_num_images = options_.vocab_tree_num_images;
  pair_options.vocab_tree_num_visual_words =
      options_.vocab_tree_num_visual_words;
  pair_options.vocab_tree_branching = options_.vocab_tree_branching;
  pair_options.vocab_tree_num_iterations = options_.vocab_tree_num_iterations;
  pair_options.vocab_tree_max_num_features =
      options_.vocab_tree_max_num_features;
  pair_options.vocab_tree_sequential_overlap =
      options_.vocab_tree_sequential_overlap;
  pair_options.vocab_tree_path = options_.vocab_tree_path;
  pair_options.transitive_max_path_length =
      options_.transitive_max_path_length;
  pair_options.transitive_max_num_neighbors =
      options_.transitive_max_num_neighbors;

  if (cached_num_pairs) {
    ReadWorkspaceMatches(options_.workspace_path, &graph);
    summary.num_pairs = *cached_num_pairs;
    summary.raw_match_cache_hit = true;
    const WorkspaceCacheMetadata metadata =
        ReadWorkspaceCacheMetadata(options_.workspace_path, "matches");
    const auto read_size = [&](const std::string& key) {
      const auto it = metadata.values.find(key);
      return it == metadata.values.end()
                 ? std::size_t{0}
                 : static_cast<std::size_t>(std::stoull(it->second));
    };
    summary.pair_generation.num_retrieval_pairs =
        read_size("retrieval_pairs");
    summary.pair_generation.num_sequential_guard_pairs =
        read_size("sequential_guard_pairs");
    summary.pair_generation.num_sequential_pairs_added =
        read_size("sequential_pairs_added");
    summary.pair_generation.num_connected_components =
        read_size("connected_components");
    summary.pair_generation.min_degree = read_size("min_degree");
    summary.pair_generation.max_degree = read_size("max_degree");
    if (const auto it = metadata.values.find("sequential_pair_recall");
        it != metadata.values.end()) {
      summary.pair_generation.sequential_pair_recall = std::stod(it->second);
    }
    if (const auto it = metadata.values.find("mean_degree");
        it != metadata.values.end()) {
      summary.pair_generation.mean_degree = std::stod(it->second);
    }
  } else {
    const std::vector<ImagePair> pairs =
        GenerateMatchingPairs(images, graph, pair_options,
                              &summary.pair_generation);

    const auto prepare_start = Clock::now();
    std::vector<std::unique_ptr<PreparedFeatureMatcher>> prepared(images.size());
    if (options_.matcher_type == FeatureMatcherType::kSiftBruteForce &&
        prepared_features.empty()) {
      parallel::parallel_for_(
          parallel::Range(0, static_cast<int>(images.size())),
          [&](const parallel::Range& range) {
            for (int image_idx = range.start; image_idx < range.end; ++image_idx) {
              const FeatureSet* features = FindFeatures(
                  graph, images[static_cast<std::size_t>(image_idx)].id);
              if (features == nullptr) {
                throw std::runtime_error("Workspace features are incomplete");
              }
              prepared[static_cast<std::size_t>(image_idx)] =
                  std::make_unique<PreparedFeatureMatcher>(
                      *features, matching_options.backend);
            }
          });
      for (std::size_t idx = 0; idx < images.size(); ++idx) {
        prepared_features.emplace(images[idx].id, std::move(prepared[idx]));
      }
    }

    summary.descriptor_preparation_seconds += elapsed(prepare_start);
    const auto match_start = Clock::now();
    std::vector<std::vector<FeatureMatch>> pair_matches(pairs.size());
    if (options_.matcher_type == FeatureMatcherType::kSiftBruteForce &&
        options_.matcher_backend == DescriptorMatcherBackend::kCudaBruteForce &&
        !geometry_cache_valid && !transitive) {
      SiftMatchingPipelineOptions pipeline_options;
      pipeline_options.retain_matches = false;
      pipeline_options.matching = matching_options;
      pipeline_options.geometry.keep_degenerate = true;
      pipeline_options.geometry.geometry_options = options_.two_view_geometry;
      pipeline_options.guided_matching = options_.guided_matching;
      pipeline_options.guided.nearby_image_window = 0;
      pipeline_options.guided.min_inlier_gain = options_.guided_min_inlier_gain;
      pipeline_options.guided.relaxed_matching = matching_options;
      pipeline_options.guided.relaxed_matching.max_ratio = options_.guided_match_ratio;
      pipeline_options.guided.verification = options_.two_view_geometry;
      pipeline_options.guided.guided_matching.max_sampson_error_px = options_.two_view_geometry.max_error_px;
      std::vector<ImageId> image_ids;
      for (const auto& image : images) image_ids.push_back(image.id);
      const auto pipeline = RunSiftMatchingPipeline(
          image_ids, pairs, cameras_by_image, prepared_features, pipeline_options,
          &graph, &pair_matches);
      summary.frontend_pipeline_used = true;
      summary.frontend_pipeline_seconds = pipeline.wall_seconds;
      summary.descriptor_matching_seconds = pipeline.matching_work_seconds;
      summary.geometry_verification_seconds = pipeline.geometry_work_seconds;
      summary.guided_matching_seconds = pipeline.guided_work_seconds;
      summary.guided_matching = pipeline.guided;
    } else {
      ProgressCounter progress("descriptor_matching", pairs.size());
      parallel::parallel_for_(
          parallel::Range(0, static_cast<int>(pairs.size())),
          [&](const parallel::Range& range) {
            const ScopedLightGlueThreadCache inference_cache_scope;
            for (int pair_idx = range.start; pair_idx < range.end; ++pair_idx) {
              const ImagePair& pair = pairs[static_cast<std::size_t>(pair_idx)];
              if (options_.matcher_type ==
                  FeatureMatcherType::kSiftBruteForce) {
                pair_matches[static_cast<std::size_t>(pair_idx)] =
                    MatchPreparedFeatureSets(
                        *prepared_features.at(pair.image_id1),
                        *prepared_features.at(pair.image_id2),
                        matching_options);
              } else {
                const FeatureSet* features1 = FindFeatures(graph, pair.image_id1);
                const FeatureSet* features2 = FindFeatures(graph, pair.image_id2);
                if (features1 == nullptr || features2 == nullptr) {
                  throw std::runtime_error("Workspace features are incomplete");
                }
                if (options_.matcher_type ==
                    FeatureMatcherType::kAlikedBruteForce) {
                  CosineMatchingOptions learned_options;
                  learned_options.min_cosine_similarity =
                      static_cast<float>(options_.min_cosine_similarity);
                  learned_options.max_ratio =
                      static_cast<float>(options_.max_ratio);
                  learned_options.mutual_check = options_.mutual_check;
                  pair_matches[static_cast<std::size_t>(pair_idx)] =
                      MatchAlikedDescriptors(*features1, *features2,
                                             learned_options);
                } else {
                  LightGlueMatchingOptions learned_options;
                  learned_options.matcher_type = options_.matcher_type;
                  learned_options.model_path =
                      options_.learned_matcher_model_path;
                  learned_options.min_score =
                      static_cast<float>(options_.lightglue_min_score);
                  learned_options.num_threads =
                      options_.learned_matcher_num_threads;
                  learned_options.execution_provider =
                      options_.learned_execution_provider;
                  learned_options.gpu_index = options_.learned_gpu_index;
                  learned_options.cuda_memory_limit_mb =
                      options_.learned_cuda_memory_limit_mb;
                  learned_options.use_io_binding =
                      options_.learned_use_io_binding;
                  const Camera& camera1 = cameras_by_image.at(pair.image_id1);
                  const Camera& camera2 = cameras_by_image.at(pair.image_id2);
                  pair_matches[static_cast<std::size_t>(pair_idx)] =
                      MatchFeatureSetsLightGlue(
                          *features1, static_cast<int>(camera1.width),
                          static_cast<int>(camera1.height), *features2,
                          static_cast<int>(camera2.width),
                          static_cast<int>(camera2.height), learned_options);
                }
              }
              progress.Advance();
            }
          });
      for (std::size_t pair_idx = 0; pair_idx < pairs.size(); ++pair_idx) {
        const ImagePair& pair = pairs[pair_idx];
        SetMatches(&graph, pair.image_id1, pair.image_id2,
                   pair_matches[pair_idx]);
      }
      summary.descriptor_matching_seconds = elapsed(match_start);
    }
    summary.num_pairs = pairs.size();
    const auto raw_write_start = Clock::now();
    if (summary.frontend_pipeline_used) {
      MatchGraph raw_graph;
      for (std::size_t i = 0; i < pairs.size(); ++i) {
        raw_graph.matches.emplace(pairs[i], std::move(pair_matches[i]));
      }
      WriteWorkspaceMatches(options_.workspace_path, raw_graph);
    } else {
      WriteWorkspaceMatches(options_.workspace_path, graph);
    }
    summary.workspace_write_seconds += elapsed(raw_write_start);
    WriteWorkspaceCacheMetadata(options_.workspace_path, "matches",
                                raw_match_hash,
                                {{"pairs", std::to_string(summary.num_pairs)},
                                 {"retrieval_pairs", std::to_string(summary.pair_generation.num_retrieval_pairs)},
                                 {"sequential_guard_pairs", std::to_string(summary.pair_generation.num_sequential_guard_pairs)},
                                 {"sequential_pairs_added", std::to_string(summary.pair_generation.num_sequential_pairs_added)},
                                 {"sequential_pair_recall", ToConfigValue(summary.pair_generation.sequential_pair_recall)},
                                 {"connected_components", std::to_string(summary.pair_generation.num_connected_components)},
                                 {"min_degree", std::to_string(summary.pair_generation.min_degree)},
                                 {"max_degree", std::to_string(summary.pair_generation.max_degree)},
                                 {"mean_degree", ToConfigValue(summary.pair_generation.mean_degree)}},
                                {"matches/raw_matches.tsv", "features", "cameras.txt", "images.tsv"});
  }

  TwoViewGeometryBatchOptions geometry_options;
  geometry_options.keep_degenerate = true;
  geometry_options.geometry_options = options_.two_view_geometry;
  if (geometry_cache_valid) {
    ReadWorkspaceVerifiedGeometries(options_.workspace_path, &graph);
    const WorkspaceCacheMetadata metadata =
        ReadWorkspaceCacheMetadata(options_.workspace_path, "geometry");
    summary.num_verified_pairs = static_cast<std::size_t>(
        std::stoull(metadata.values.at("verified_pairs")));
    summary.num_verified_inliers = static_cast<std::size_t>(
        std::stoull(metadata.values.at("verified_inliers")));
    const auto read_guided_size = [&](const std::string& key) {
      const auto it = metadata.values.find(key);
      return it == metadata.values.end()
                 ? std::size_t{0}
                 : static_cast<std::size_t>(std::stoull(it->second));
    };
    summary.guided_matching.num_checked_pairs =
        read_guided_size("guided_checked_pairs");
    summary.guided_matching.num_rematched_pairs =
        read_guided_size("guided_rematched_pairs");
    summary.guided_matching.num_improved_pairs =
        read_guided_size("guided_improved_pairs");
    summary.geometry_cache_hit = true;
  } else {
    if (!summary.frontend_pipeline_used) {
      std::map<ImagePair, TwoViewGeometry> seed_geometries;
      if (transitive) {
        // The raw graph has already been saved. Keep verified seed edges
        // intact while the verifier and guided re-search process new pairs.
        for (auto& [pair, geometry] : graph.verified_geometries) {
          if (!geometry.HasUsableCorrespondences()) continue;
          seed_geometries.emplace(pair, std::move(geometry));
          graph.matches.erase(pair);
        }
      }
      const auto verify_start = Clock::now();
      VerifyMatchGraphGeometries(cameras_by_image, &graph, geometry_options);
      summary.geometry_verification_seconds = elapsed(verify_start);
      if (options_.guided_matching) {
        WeakPairRematchingOptions guided_options;
        guided_options.nearby_image_window = 0;
        guided_options.min_inlier_gain = options_.guided_min_inlier_gain;
        guided_options.relaxed_matching = matching_options;
        guided_options.relaxed_matching.max_ratio = options_.guided_match_ratio;
        guided_options.relaxed_matching.mutual_check = matching_options.mutual_check;
        guided_options.guided_matching.max_sampson_error_px =
            geometry_options.geometry_options.max_error_px;
        guided_options.verification = geometry_options.geometry_options;
        const auto guided_start = Clock::now();
        summary.guided_matching =
            RematchWeakImagePairs(cameras_by_image, guided_options, &graph,
                                 prepared_features.empty() ? nullptr : &prepared_features);
        summary.guided_matching_seconds = elapsed(guided_start);
      }
      graph.verified_geometries.merge(seed_geometries);
    }
    prepared_features.clear();
    ReleaseDescriptorMatcherWorkspace();
    // Raw data has already been persisted. Consistency and geometry export
    // only consume verified pairs; do not overlap their scratch with raw pairs.
    graph.matches.clear();
    ReleaseUnusedMemory();
    const auto consistency_start = Clock::now();
    EnforceVerifiedMatchGraphConsistency(&graph);
    summary.graph_consistency_seconds = elapsed(consistency_start);
    const auto geometry_write_start = Clock::now();
    WriteWorkspaceVerifiedGeometries(options_.workspace_path, graph);
    summary.workspace_write_seconds += elapsed(geometry_write_start);

    for (const auto& [pair, geometry] : graph.verified_geometries) {
      (void)pair;
      if (geometry.HasUsableCorrespondences()) {
        ++summary.num_verified_pairs;
        summary.num_verified_inliers += geometry.inlier_matches.size();
      }
    }
    WriteWorkspaceCacheMetadata(
        options_.workspace_path, "geometry", geometry_hash,
        {{"verified_pairs", std::to_string(summary.num_verified_pairs)},
         {"verified_inliers", std::to_string(summary.num_verified_inliers)},
         {"guided_checked_pairs", std::to_string(
              summary.guided_matching.num_checked_pairs)},
         {"guided_rematched_pairs", std::to_string(
              summary.guided_matching.num_rematched_pairs)},
         {"guided_improved_pairs", std::to_string(
              summary.guided_matching.num_improved_pairs)}},
        {"matches/verified_matches.tsv", "features", "cameras.txt", "images.tsv"});
  }

  if (transitive && (!summary.raw_match_cache_hit || !summary.geometry_cache_hit)) {
    WriteWorkspaceCacheMetadata(
        options_.workspace_path, "transitive", transitive_config_hash,
        {{"seed_graph", transitive_seed},
         {"output_graph", MatchingGraphFingerprint(options_.workspace_path)}},
        {"matches/raw_matches.tsv", "matches/verified_matches.tsv"});
  }

  std::filesystem::create_directories(
      WorkspaceMatchesPath(options_.workspace_path));
  std::ofstream summary_file(WorkspaceMatchesPath(options_.workspace_path) /
                             "summary.txt");
  summary_file << "frontend_pipeline_used " << summary.frontend_pipeline_used
      << "\nfrontend_pipeline_seconds " << summary.frontend_pipeline_seconds << "\n";
  summary_file << "feature_loading_seconds " << summary.feature_loading_seconds
      << "\ndescriptor_preparation_seconds " << summary.descriptor_preparation_seconds
      << "\ndescriptor_matching_seconds " << summary.descriptor_matching_seconds
      << "\ngeometry_verification_seconds " << summary.geometry_verification_seconds
      << "\nguided_matching_seconds " << summary.guided_matching_seconds
      << "\ngraph_consistency_seconds " << summary.graph_consistency_seconds
      << "\nworkspace_write_seconds " << summary.workspace_write_seconds << "\n";
  summary_file << "pairs " << summary.num_pairs << "\n"
               << "verified_pairs " << summary.num_verified_pairs << "\n"
               << "verified_inliers " << summary.num_verified_inliers
               << "\nguided_checked_pairs "
               << summary.guided_matching.num_checked_pairs
               << "\nguided_rematched_pairs "
               << summary.guided_matching.num_rematched_pairs
               << "\nguided_improved_pairs "
               << summary.guided_matching.num_improved_pairs
               << "\nretrieval_pairs "
               << summary.pair_generation.num_retrieval_pairs
               << "\nsequential_guard_pairs "
               << summary.pair_generation.num_sequential_guard_pairs
               << "\nsequential_pairs_added "
               << summary.pair_generation.num_sequential_pairs_added
               << "\nsequential_pair_recall "
               << summary.pair_generation.sequential_pair_recall
               << "\nconnected_components "
               << summary.pair_generation.num_connected_components
               << "\nmin_degree " << summary.pair_generation.min_degree
               << "\nmax_degree " << summary.pair_generation.max_degree
               << "\nmean_degree " << summary.pair_generation.mean_degree
               << "\n";

  summary.success = true;
  summary.num_images = images.size();
  // Neither the result summary nor the persisted checkpoints borrow these
  // buffers. Return their pages before CUDA runtime/library shutdown can
  // overlap its own cleanup allocations with the completed match graph.
  prepared_features.clear();
  ReleaseDescriptorMatcherWorkspace();
  graph = MatchGraph{};
  ReleaseUnusedMemory();
  LOG(INFO) << "Matching complete: pairs=" << summary.num_pairs
            << " verified_pairs=" << summary.num_verified_pairs
            << " verified_inliers=" << summary.num_verified_inliers
            << " raw_cache_hit=" << (summary.raw_match_cache_hit ? 1 : 0)
            << " geometry_cache_hit="
            << (summary.geometry_cache_hit ? 1 : 0);
  return summary;
}

}  // namespace colite::controllers
