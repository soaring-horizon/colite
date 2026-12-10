#include "cpu_features.h"

#include <opencv2/core/utility.hpp>

namespace colite::cpu_internal {

bool Avx2FmaAvailable() {
#if defined(COLITE_ENABLE_AVX2)
  // OpenCV also checks OS support for saving the YMM register state.
  static const bool available = cv::checkHardwareSupport(CV_CPU_AVX2) &&
                                cv::checkHardwareSupport(CV_CPU_FMA3);
  return available;
#else
  return false;
#endif
}

}  // namespace colite::cpu_internal
