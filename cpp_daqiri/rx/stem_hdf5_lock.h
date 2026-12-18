/* SPDX-License-Identifier: Apache-2.0 */
#pragma once

#include <mutex>

namespace stem {

// The HDF5 library may be built without thread safety, and several threads of the receiver use it
// (burst writer, counted output, dark loading from the control thread, HDF5 replay). Hold this lock
// around every group of HDF5 calls that can run while another of them is active.
inline std::mutex& hdf5_mutex() {
  static std::mutex mutex;
  return mutex;
}

}  // namespace stem
