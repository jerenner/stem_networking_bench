/* SPDX-License-Identifier: Apache-2.0 */
#include "stem_counted_output.h"

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "stem_capture_counter.h"
#include "stem_hdf5_lock.h"

#ifdef STEM_DAQIRI_HAVE_HDF5
#include <hdf5.h>
#endif

namespace stem {
namespace {

void check_cuda(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) { return; }
  throw std::runtime_error(std::string("counted output: ") + operation + ": " +
                           cudaGetErrorString(status));
}

constexpr uint8_t kFrameIncompleteBucket = 1;  // packets of this frame's bucket were missing
constexpr uint8_t kFrameOverflow = 2;          // too many hits for the buffer; none are stored
constexpr double kLengthUnit = 0.02;  // kClusterLengthUnit without float rounding

// What is stored per hit. A buffer for n hits holds n entries of the first array, then n of the
// second, and so on; the order keeps every array aligned.
struct HitLayout {
  enum Array { kPixel, kCluster, kCentroid, kPatch, kArrays };
  std::array<size_t, kArrays> bytes{};  // per hit; 0 = not stored

  explicit HitLayout(const CountedOutputRuntime& runtime) {
    bytes[kPixel] = sizeof(uint32_t);
    bytes[kCluster] = runtime.cluster ? sizeof(CountedCluster) : 0;
    bytes[kCentroid] = runtime.centroid ? 2 * sizeof(int8_t) : 0;
    bytes[kPatch] = static_cast<size_t>(runtime.patch) * runtime.patch * sizeof(int16_t);
  }
  size_t per_hit() const { return std::accumulate(bytes.begin(), bytes.end(), size_t{0}); }
  size_t offset(size_t array, size_t hits) const {
    return hits * std::accumulate(bytes.begin(), bytes.begin() + array, size_t{0});
  }
  template <typename T>
  T* at(void* buffer, Array array, size_t hits) const {
    return bytes[array] == 0
               ? nullptr : reinterpret_cast<T*>(static_cast<uint8_t*>(buffer) + offset(array, hits));
  }
};

// The hits of one bucket in host memory.
struct Batch {
  explicit Batch(const HitLayout& value) : layout(value) {}
  BatchMetadata metadata;
  HitLayout layout;
  std::vector<uint32_t> frame_offsets;  // frames + 1
  std::unique_ptr<uint8_t[]> data;
  uint32_t stored_frames = 0;  // leading frames whose hits are all in `data`
  size_t hits() const { return frame_offsets.empty() ? 0 : frame_offsets[stored_frames]; }
  size_t bytes() const { return hits() * layout.per_hit(); }
  template <typename T>
  T* array(HitLayout::Array which) const { return layout.at<T>(data.get(), which, hits()); }
};

struct RecordingInfo {
  CountedOutputRuntime runtime;
  uint32_t height = 0;
  uint32_t width = 0;
  uint32_t zlp_width = 0;
  uint32_t frames_per_bucket = 0;
  uint32_t receiver_count = 0;
  uint64_t capture_index = 0;
  uint64_t first_frame = 0;
};

struct RecordingTotals {
  uint64_t frames = 0;
  uint64_t events = 0;
  uint64_t buckets_dropped = 0;
  uint64_t frames_overflowed = 0;
  uint64_t incomplete_buckets = 0;
};

#ifdef STEM_DAQIRI_HAVE_HDF5
// ---------------------------------------------------------------------------
// HDF5 files (C API; the caller holds hdf5_mutex()).
// ---------------------------------------------------------------------------
class Handle {
 public:
  Handle() = default;
  Handle(hid_t id, herr_t (*close)(hid_t), const char* what) : id_(id), close_(close) {
    if (id < 0) { throw std::runtime_error(std::string("HDF5 failed to ") + what); }
  }
  ~Handle() { reset(); }
  Handle(Handle&& other) noexcept : id_(other.id_), close_(other.close_) { other.id_ = -1; }
  Handle& operator=(Handle&& other) noexcept {
    if (this != &other) { reset(); id_ = other.id_; close_ = other.close_; other.id_ = -1; }
    return *this;
  }
  hid_t get() const { return id_; }
  void reset() { if (id_ >= 0) { close_(id_); id_ = -1; } }

 private:
  hid_t id_ = -1;
  herr_t (*close_)(hid_t) = nullptr;
};

void check_h5(herr_t status, const char* what) {
  if (status < 0) { throw std::runtime_error(std::string("HDF5 failed to ") + what); }
}

void write_attribute(hid_t object, const char* name, hid_t type, const void* value) {
  Handle space(H5Screate(H5S_SCALAR), H5Sclose, "create attribute space");
  Handle attribute(H5Acreate2(object, name, type, space.get(), H5P_DEFAULT, H5P_DEFAULT),
                   H5Aclose, name);
  check_h5(H5Awrite(attribute.get(), type, value), name);
}
void write_attribute(hid_t object, const char* name, int64_t value) {
  write_attribute(object, name, H5T_NATIVE_INT64, &value);
}
void write_attribute(hid_t object, const char* name, double value) {
  write_attribute(object, name, H5T_NATIVE_DOUBLE, &value);
}
void write_attribute(hid_t object, const char* name, const std::string& value) {
  Handle type(H5Tcopy(H5T_C_S1), H5Tclose, "create string type");
  check_h5(H5Tset_size(type.get(), H5T_VARIABLE), "set string size");
  check_h5(H5Tset_cset(type.get(), H5T_CSET_UTF8), "set string encoding");
  const char* pointer = value.c_str();
  write_attribute(object, name, type.get(), &pointer);
}
// The boolean h5py (and so stempy) writes.
void write_bool_attribute(hid_t object, const char* name, bool value) {
  Handle type(H5Tenum_create(H5T_NATIVE_INT8), H5Tclose, "create boolean type");
  const int8_t no = 0, yes = 1, stored = value ? 1 : 0;
  check_h5(H5Tenum_insert(type.get(), "FALSE", &no), "define boolean type");
  check_h5(H5Tenum_insert(type.get(), "TRUE", &yes), "define boolean type");
  write_attribute(object, name, type.get(), &stored);
}

double region_value(double value, double fallback) { return value < 0.0 ? fallback : value; }

// How the hits were made. Goes on /counted or, in a stempy file, on /metadata/stem_daqiri.
void write_provenance(hid_t group, const RecordingInfo& info, const BatchMetadata& first) {
  const CountingThresholds& t = info.runtime.thresholds;
  write_attribute(group, "schema", std::string("stem.counted.v1"));
  write_attribute(group, "method", std::string(counting_method_name(t.method)));
  write_attribute(group, "low_threshold", t.low);
  write_attribute(group, "high_threshold", t.high);
  if (info.zlp_width > 0) {
    write_attribute(group, "zlp_width", static_cast<int64_t>(info.zlp_width));
    write_attribute(group, "zlp_low_threshold", region_value(t.zlp_low, t.low));
    write_attribute(group, "zlp_high_threshold", region_value(t.zlp_high, t.high));
  }
  write_attribute(group, "excluded_edge_rows", static_cast<int64_t>(t.excluded_edge_rows));
  write_attribute(group, "select", std::string(counting_selection_name(t.select)));
  if (t.select != CountingSelection::kAll || info.runtime.cluster) {
    write_attribute(group, "cluster_low_threshold", t.cluster_low > 0.0 ? t.cluster_low : t.low);
    if (info.zlp_width > 0) {
      write_attribute(group, "zlp_cluster_low_threshold",
                      t.cluster_low > 0.0 ? t.cluster_low : region_value(t.zlp_low, t.low));
    }
    write_attribute(group, "cluster_window", static_cast<int64_t>(kClusterWindow));
  }
  if (t.select == CountingSelection::kPristine) {
    write_attribute(group, "pristine_max_size", static_cast<int64_t>(t.pristine_max_size));
    write_attribute(group, "pristine_max_length", t.pristine_max_length);
  }
  write_attribute(group, "frame_height", static_cast<int64_t>(info.height));
  write_attribute(group, "frame_width", static_cast<int64_t>(info.width));
  write_attribute(group, "first_frame", static_cast<int64_t>(info.first_frame));
  write_attribute(group, "frames_per_bucket", static_cast<int64_t>(info.frames_per_bucket));
  write_attribute(group, "receivers", static_cast<int64_t>(info.receiver_count));
  write_attribute(group, "capture_index", static_cast<int64_t>(info.capture_index));
  if (info.runtime.scan_rows > 0) {
    write_attribute(group, "scan_rows", static_cast<int64_t>(info.runtime.scan_rows));
    write_attribute(group, "scan_columns", static_cast<int64_t>(info.runtime.scan_columns));
    write_attribute(group, "frames_per_position",
                    static_cast<int64_t>(info.runtime.frames_per_position));
  }
  write_attribute(group, "assembly_mode", std::string(first.assembly_mode()));
  write_attribute(group, "flip_top_imaging_rows",
                  static_cast<int64_t>(first.row_flips.flip_top_imaging_rows));
  write_attribute(group, "flip_bottom_reference_rows",
                  static_cast<int64_t>(first.row_flips.flip_bottom_reference_rows));
  write_attribute(group, "detector_row_layout_version",
                  static_cast<int64_t>(first.row_flips.layout_version));
  write_attribute(group, "sensor_remap", sensor_remap_description());
  write_attribute(group, "processing_state", processing_state_description());
}

void write_totals(hid_t group, const RecordingTotals& totals) {
  write_attribute(group, "frames", static_cast<int64_t>(totals.frames));
  write_attribute(group, "events", static_cast<int64_t>(totals.events));
  write_attribute(group, "buckets_dropped", static_cast<int64_t>(totals.buckets_dropped));
  write_attribute(group, "frames_overflowed", static_cast<int64_t>(totals.frames_overflowed));
  write_attribute(group, "incomplete_buckets", static_cast<int64_t>(totals.incomplete_buckets));
}

class CountedFile {
 public:
  virtual ~CountedFile() = default;
  virtual void write(const Batch& batch) = 0;
  virtual void close(const RecordingTotals& totals) = 0;
};

Handle create_file(const std::string& path) {
  const std::filesystem::path filesystem_path(path);
  if (filesystem_path.has_parent_path()) {
    std::filesystem::create_directories(filesystem_path.parent_path());
  }
  return Handle(H5Fcreate(path.c_str(), H5F_ACC_EXCL, H5P_DEFAULT, H5P_DEFAULT), H5Fclose,
                ("create " + path).c_str());
}

Handle create_group(hid_t parent, const char* name) {
  return Handle(H5Gcreate2(parent, name, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Gclose, name);
}

// Growing dataset of values or, with `row`, of small arrays of that shape. Counts are in rows.
// Writes whole chunks only, so HDF5 never has to read a chunk back.
template <typename T>
class Appender {
 public:
  Appender(hid_t group, const char* name, hid_t type, size_t chunk, std::vector<hsize_t> row = {})
      : type_(type), chunk_(chunk), shape_(std::move(row)) {
    for (const hsize_t length : shape_) { row_items_ *= length; }
    shape_.insert(shape_.begin(), 0);
    std::vector<hsize_t> limit = shape_, chunk_dims = shape_;
    limit[0] = H5S_UNLIMITED;
    chunk_dims[0] = chunk;
    Handle space(H5Screate_simple(rank(), shape_.data(), limit.data()), H5Sclose,
                 "create dataset space");
    Handle properties(H5Pcreate(H5P_DATASET_CREATE), H5Pclose, "create dataset properties");
    check_h5(H5Pset_chunk(properties.get(), rank(), chunk_dims.data()), "set chunk size");
    dataset_ = Handle(H5Dcreate2(group, name, type, space.get(), H5P_DEFAULT, properties.get(),
                                 H5P_DEFAULT), H5Dclose, name);
    pending_.reserve(chunk * row_items_);
  }
  void append(const T* values, size_t count) {
    while (count > 0) {
      if (pending_.empty() && count >= chunk_) {  // whole chunks straight from the source
        const size_t direct = count - count % chunk_;
        write(values, direct);
        values += direct * row_items_;
        count -= direct;
        continue;
      }
      const size_t take = std::min(count, chunk_ - pending_rows());
      pending_.insert(pending_.end(), values, values + take * row_items_);
      values += take * row_items_;
      count -= take;
      if (pending_rows() == chunk_) { flush(); }
    }
  }
  void append(T value) { append(&value, 1); }
  void flush() {
    if (!pending_.empty()) { write(pending_.data(), pending_rows()); pending_.clear(); }
  }
  uint64_t size() const { return written_ + pending_rows(); }
  hid_t id() const { return dataset_.get(); }

 private:
  int rank() const { return static_cast<int>(shape_.size()); }
  size_t pending_rows() const { return pending_.size() / row_items_; }
  void write(const T* values, size_t count) {
    std::vector<hsize_t> start(shape_.size(), 0), length = shape_, total = shape_;
    start[0] = written_;
    length[0] = count;
    total[0] = written_ + count;
    check_h5(H5Dset_extent(dataset_.get(), total.data()), "extend dataset");
    Handle file_space(H5Dget_space(dataset_.get()), H5Sclose, "get dataset space");
    check_h5(H5Sselect_hyperslab(file_space.get(), H5S_SELECT_SET, start.data(), nullptr,
                                 length.data(), nullptr), "select dataset range");
    Handle memory(H5Screate_simple(rank(), length.data(), nullptr), H5Sclose,
                  "create memory space");
    check_h5(H5Dwrite(dataset_.get(), type_, memory.get(), file_space.get(), H5P_DEFAULT, values),
             "write dataset");
    written_ += count;
  }
  hid_t type_;
  size_t chunk_;                // rows
  std::vector<hsize_t> shape_;  // of the dataset; the first entry is a placeholder
  size_t row_items_ = 1;
  Handle dataset_;
  std::vector<T> pending_;
  uint64_t written_ = 0;        // rows
};

Handle cluster_type() {
  Handle type(H5Tcreate(H5T_COMPOUND, sizeof(CountedCluster)), H5Tclose, "create cluster type");
  const auto add = [&](const char* name, size_t offset, hid_t member) {
    check_h5(H5Tinsert(type.get(), name, offset, member), "define cluster type");
  };
  add("charge", offsetof(CountedCluster, charge), H5T_NATIVE_FLOAT);
  add("peak", offsetof(CountedCluster, peak), H5T_NATIVE_INT16);
  add("size", offsetof(CountedCluster, size), H5T_NATIVE_UINT8);
  add("hits", offsetof(CountedCluster, hits), H5T_NATIVE_UINT8);
  add("length", offsetof(CountedCluster, length), H5T_NATIVE_UINT8);
  add("width", offsetof(CountedCluster, width), H5T_NATIVE_UINT8);
  add("flags", offsetof(CountedCluster, flags), H5T_NATIVE_UINT8);
  return type;
}

// /counted/{events, frame_number, event_start, event_count, frame_flags}. Frames appear in the order
// their buckets arrived, so with several receivers frame_number is not sorted. Optional datasets with
// one row per entry of `events`: cluster, centroid, patch.
class EventsFile : public CountedFile {
 public:
  EventsFile(const std::string& path, const RecordingInfo& info, const BatchMetadata& first)
      : file_(create_file(path)),
        group_(create_group(file_.get(), "counted")),
        events_(group_.get(), "events", H5T_NATIVE_UINT32, 1u << 20),
        frame_number_(group_.get(), "frame_number", H5T_NATIVE_UINT64, 1u << 13),
        event_start_(group_.get(), "event_start", H5T_NATIVE_UINT64, 1u << 13),
        event_count_(group_.get(), "event_count", H5T_NATIVE_UINT32, 1u << 13),
        frame_flags_(group_.get(), "frame_flags", H5T_NATIVE_UINT8, 1u << 13) {
    write_provenance(group_.get(), info, first);
    if (info.runtime.cluster) {
      cluster_type_ = cluster_type();
      clusters_ = std::make_unique<Appender<CountedCluster>>(group_.get(), "cluster",
                                                             cluster_type_.get(), 1u << 18);
      write_attribute(clusters_->id(), "length_unit_pixels", kLengthUnit);
      write_attribute(clusters_->id(), "flag_largest_hit", int64_t{kClusterLargest});
      write_attribute(clusters_->id(), "flag_reaches_window_edge", int64_t{kClusterOpen});
    }
    if (info.runtime.centroid) {
      centroids_ = std::make_unique<Appender<int8_t>>(group_.get(), "centroid", H5T_NATIVE_INT8,
                                                      1u << 20, std::vector<hsize_t>{2});
      write_attribute(centroids_->id(), "unit_pixels", static_cast<double>(kCentroidUnit));
    }
    if (info.runtime.patch > 0) {
      const hsize_t side = info.runtime.patch;
      patches_ = std::make_unique<Appender<int16_t>>(
          group_.get(), "patch", H5T_NATIVE_INT16, (2u << 20) / (side * side),
          std::vector<hsize_t>{side, side});
      write_attribute(patches_->id(), "outside_image", int64_t{kPatchNoPixel});
    }
  }
  void write(const Batch& batch) override {
    const uint64_t base = events_.size();
    const uint8_t flags = batch.metadata.complete ? 0 : kFrameIncompleteBucket;
    for (uint32_t frame = 0; frame < batch.metadata.frames; ++frame) {
      const bool stored = frame < batch.stored_frames;
      frame_number_.append(batch.metadata.first_frame + frame);
      event_start_.append(base + batch.frame_offsets[std::min(frame, batch.stored_frames)]);
      event_count_.append(stored ? batch.frame_offsets[frame + 1] - batch.frame_offsets[frame] : 0);
      frame_flags_.append(static_cast<uint8_t>(flags | (stored ? 0 : kFrameOverflow)));
    }
    const size_t hits = batch.hits();
    events_.append(batch.array<uint32_t>(HitLayout::kPixel), hits);
    if (clusters_) { clusters_->append(batch.array<CountedCluster>(HitLayout::kCluster), hits); }
    if (centroids_) { centroids_->append(batch.array<int8_t>(HitLayout::kCentroid), hits); }
    if (patches_) { patches_->append(batch.array<int16_t>(HitLayout::kPatch), hits); }
  }
  void close(const RecordingTotals& totals) override {
    events_.flush();
    if (clusters_) { clusters_->flush(); }
    if (centroids_) { centroids_->flush(); }
    if (patches_) { patches_->flush(); }
    frame_number_.flush();
    event_start_.flush();
    event_count_.flush();
    frame_flags_.flush();
    write_totals(group_.get(), totals);
    check_h5(H5Fflush(file_.get(), H5F_SCOPE_GLOBAL), "flush file");
  }

 private:
  Handle file_;
  Handle group_;
  Appender<uint32_t> events_;
  Appender<uint64_t> frame_number_;
  Appender<uint64_t> event_start_;
  Appender<uint32_t> event_count_;
  Appender<uint8_t> frame_flags_;
  Handle cluster_type_;
  std::unique_ptr<Appender<CountedCluster>> clusters_;
  std::unique_ptr<Appender<int8_t>> centroids_;
  std::unique_ptr<Appender<int16_t>> patches_;
};

// Same objects, types and attributes as stempy.io.SparseArray.write_to_hdf5 (VERSION 3), plus a
// /metadata/stem_daqiri group, which stempy loads as one more metadata dictionary. Scan positions
// count up with the detector frame number from the first recorded frame; frames that were not
// received stay empty.
class StempyFile : public CountedFile {
 public:
  StempyFile(const std::string& path, const RecordingInfo& info, const BatchMetadata& first)
      : file_(create_file(path)),
        first_frame_(info.first_frame),
        total_frames_(static_cast<uint64_t>(info.runtime.scan_rows) * info.runtime.scan_columns *
                      info.runtime.frames_per_position) {
    write_attribute(file_.get(), "version", int64_t{3});
    Handle group = create_group(file_.get(), "electron_events");

    const hsize_t positions =
        static_cast<hsize_t>(info.runtime.scan_rows) * info.runtime.scan_columns;
    std::vector<int64_t> indices(positions);
    for (size_t i = 0; i < indices.size(); ++i) { indices[i] = static_cast<int64_t>(i); }
    Handle position_space(H5Screate_simple(1, &positions, nullptr), H5Sclose, "create scan space");
    Handle scan(H5Dcreate2(group.get(), "scan_positions", H5T_NATIVE_INT64, position_space.get(),
                           H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Dclose, "create scan_positions");
    check_h5(H5Dwrite(scan.get(), H5T_NATIVE_INT64, H5S_ALL, H5S_ALL, H5P_DEFAULT, indices.data()),
             "write scan_positions");
    write_attribute(scan.get(), "Nx", static_cast<int64_t>(info.runtime.scan_columns));
    write_attribute(scan.get(), "Ny", static_cast<int64_t>(info.runtime.scan_rows));

    type_ = Handle(H5Tvlen_create(H5T_NATIVE_UINT32), H5Tclose, "create event list type");
    const hsize_t frames = total_frames_;
    Handle frame_space(H5Screate_simple(1, &frames, nullptr), H5Sclose, "create frame space");
    frames_ = Handle(H5Dcreate2(group.get(), "frames", type_.get(), frame_space.get(), H5P_DEFAULT,
                                H5P_DEFAULT, H5P_DEFAULT), H5Dclose, "create frames");
    // stempy's naming: Nx is the first axis of the frame (rows) and Ny the second.
    write_attribute(frames_.get(), "Nx", static_cast<int64_t>(info.height));
    write_attribute(frames_.get(), "Ny", static_cast<int64_t>(info.width));

    Handle metadata = create_group(file_.get(), "metadata");
    Handle counting = create_group(metadata.get(), "electron_counting");
    const CountingThresholds& t = info.runtime.thresholds;
    write_bool_attribute(counting.get(), "threshold_calculated", false);
    write_attribute(counting.get(), "background_threshold", t.low);
    write_attribute(counting.get(), "x_ray_threshold", t.high > 0.0 ? t.high : DBL_MAX);
    // Statistics stempy stores when it derives the thresholds itself. Not used here.
    write_attribute(counting.get(), "number_of_samples", int64_t{0});
    write_attribute(counting.get(), "number_of_bins", int64_t{0});
    for (const char* name : {"min_sample", "max_sample", "mean", "variance", "std_dev",
                             "x_ray_threshold_n_sigma", "background_threshold_n_sigma",
                             "optimized_mean", "optimized_std_dev"}) {
      write_attribute(counting.get(), name, 0.0);
    }
    provenance_ = create_group(metadata.get(), "stem_daqiri");
    write_provenance(provenance_.get(), info, first);
  }

  void write(const Batch& batch) override {
    const uint64_t first = batch.metadata.first_frame;
    const uint64_t begin = std::max(first, first_frame_);
    const uint64_t end = std::min(first + batch.stored_frames, first_frame_ + total_frames_);
    if (begin >= end) { return; }
    uint32_t* const events = batch.array<uint32_t>(HitLayout::kPixel);
    lists_.resize(end - begin);
    for (uint64_t frame = begin; frame < end; ++frame) {
      const uint32_t offset = batch.frame_offsets[frame - first];
      const uint32_t count = batch.frame_offsets[frame - first + 1] - offset;
      lists_[frame - begin].len = count;
      lists_[frame - begin].p = count > 0 ? events + offset : nullptr;
    }
    const hsize_t start = begin - first_frame_, length = end - begin;
    Handle file_space(H5Dget_space(frames_.get()), H5Sclose, "get frame space");
    check_h5(H5Sselect_hyperslab(file_space.get(), H5S_SELECT_SET, &start, nullptr, &length,
                                 nullptr), "select frames");
    Handle memory(H5Screate_simple(1, &length, nullptr), H5Sclose, "create memory space");
    check_h5(H5Dwrite(frames_.get(), type_.get(), memory.get(), file_space.get(), H5P_DEFAULT,
                      lists_.data()), "write event lists");
    written_ += length;
  }
  void close(const RecordingTotals& totals) override {
    write_totals(provenance_.get(), totals);
    write_attribute(provenance_.get(), "scan_frames_missing",
                    static_cast<int64_t>(total_frames_ - std::min(written_, total_frames_)));
    check_h5(H5Fflush(file_.get(), H5F_SCOPE_GLOBAL), "flush file");
  }

 private:
  Handle file_;
  Handle type_;
  Handle frames_;
  Handle provenance_;
  uint64_t first_frame_;
  uint64_t total_frames_;
  uint64_t written_ = 0;
  std::vector<hvl_t> lists_;
};
#endif  // STEM_DAQIRI_HAVE_HDF5

void replace_all(std::string& value, const std::string& needle, const std::string& replacement) {
  for (size_t at = 0; (at = value.find(needle, at)) != std::string::npos; at += replacement.size()) {
    value.replace(at, needle.size(), replacement);
  }
}

}  // namespace

CountingMethod parse_counting_method(const std::string& value) {
  if (value == "local_max") { return CountingMethod::kLocalMax; }
  if (value == "threshold") { return CountingMethod::kThreshold; }
  throw std::runtime_error("counting.method must be local_max or threshold");
}
const char* counting_method_name(CountingMethod method) {
  return method == CountingMethod::kLocalMax ? "local_max" : "threshold";
}
CountedFormat parse_counted_format(const std::string& value) {
  if (value == "events") { return CountedFormat::kEvents; }
  if (value == "stempy") { return CountedFormat::kStempy; }
  throw std::runtime_error("counting.format must be events or stempy");
}
const char* counted_format_name(CountedFormat format) {
  return format == CountedFormat::kEvents ? "events" : "stempy";
}

CountingSelection parse_counting_selection(const std::string& value) {
  if (value == "all") { return CountingSelection::kAll; }
  if (value == "clusters") { return CountingSelection::kClusters; }
  if (value == "pristine") { return CountingSelection::kPristine; }
  throw std::runtime_error("counting.select must be all, clusters or pristine");
}
const char* counting_selection_name(CountingSelection selection) {
  switch (selection) {
    case CountingSelection::kClusters: return "clusters";
    case CountingSelection::kPristine: return "pristine";
    default: return "all";
  }
}

struct CountedOutput::Impl {
  struct Slot {
    void* hits = nullptr;               // device, slot_bytes; divided up by `output`
    CountingOutput output;
    HitLayout layout{CountedOutputRuntime{}};
    uint32_t* frame_offsets = nullptr;  // pinned host
    cudaEvent_t ready = nullptr;
    bool leased = false;
    BatchMetadata metadata;
  };

  Impl(const CountedOutputConfig& value, uint32_t frame_height, uint32_t frame_width,
       uint32_t bucket_frames, uint32_t receivers, uint32_t zlp_columns)
      : config(value), height(frame_height), width(frame_width), frames_per_bucket(bucket_frames),
        receiver_count(receivers), zlp_width(std::min(zlp_columns, frame_width)),
        runtime(value.runtime) {
    if (!config.enabled) { return; }
#ifndef STEM_DAQIRI_HAVE_HDF5
    throw std::runtime_error("counting.enabled=true requires HDF5 support in stem_daqiri_rx");
#else
    validate(runtime);
    if (config.max_events_per_frame == 0 || config.buffers_per_receiver == 0 ||
        config.host_buffer_mb == 0 || receiver_count == 0 || frames_per_bucket == 0) {
      throw std::runtime_error("counting: max_events_per_frame, buffers_per_receiver and "
                               "host_buffer_mb must be positive");
    }
    const uint64_t pixels = static_cast<uint64_t>(frames_per_bucket) * height * width;
    slot_bytes = HitLayout(runtime).per_hit() * static_cast<size_t>(std::min<uint64_t>(
        {static_cast<uint64_t>(config.max_events_per_frame) * frames_per_bucket, pixels,
         std::numeric_limits<uint32_t>::max()}));
    counter = std::make_unique<CaptureCounter>(config.capture_counter_file);
    try {
      scratch.resize(receiver_count);
      for (auto& item : scratch) {
        allocate_counting_scratch(item, frames_per_bucket, height, width);
      }
      slots.resize(static_cast<size_t>(config.buffers_per_receiver) * receiver_count);
      for (auto& slot : slots) {
        check_cuda(cudaMalloc(&slot.hits, slot_bytes), "allocate hit buffer");
        check_cuda(cudaMallocHost(&slot.frame_offsets,
                                  (static_cast<size_t>(frames_per_bucket) + 1) * sizeof(uint32_t)),
                   "allocate frame offsets");
        check_cuda(cudaEventCreateWithFlags(&slot.ready,
                                            cudaEventDisableTiming | cudaEventBlockingSync),
                   "create event");
      }
      check_cuda(cudaMallocHost(&staging, slot_bytes), "allocate copy buffer");
      check_cuda(cudaStreamCreate(&copy_stream), "create copy stream");
      check_cuda(cudaEventCreateWithFlags(&copied, cudaEventDisableTiming | cudaEventBlockingSync),
                 "create event");
    } catch (...) {
      free_buffers();
      throw;
    }
    receiver_done.assign(receiver_count, false);
    copier = std::thread(&Impl::copy_loop, this);
    writer = std::thread(&Impl::write_loop, this);
    if (config.start_recording) { start(); }
#endif
  }

  ~Impl() {
    if (!config.enabled) { return; }
    drain();
    {
      std::lock_guard<std::mutex> lock(mu);
      stopping = true;
    }
    changed.notify_all();
    if (copier.joinable()) { copier.join(); }
    if (writer.joinable()) { writer.join(); }
    free_buffers();
  }

  void free_buffers() {
    for (auto& item : scratch) { free_counting_scratch(item); }
    for (auto& slot : slots) {
      if (slot.hits) { cudaFree(slot.hits); }
      if (slot.frame_offsets) { cudaFreeHost(slot.frame_offsets); }
      if (slot.ready) { cudaEventDestroy(slot.ready); }
    }
    scratch.clear();
    slots.clear();
    if (staging) { cudaFreeHost(staging); staging = nullptr; }
    if (copied) { cudaEventDestroy(copied); copied = nullptr; }
    if (copy_stream) { cudaStreamDestroy(copy_stream); copy_stream = nullptr; }
  }

  void validate(const CountedOutputRuntime& value) const {
    const CountingThresholds& t = value.thresholds;
    const auto check_pair = [](double low, double high, const char* name) {
      if (!(low >= 0.0) || !(high >= 0.0) || (high > 0.0 && high <= low)) {
        throw std::runtime_error(std::string("counting: ") + name +
                                 " thresholds need 0 <= low < high (high 0 = no upper threshold)");
      }
    };
    check_pair(t.low, t.high, "");
    check_pair(t.zlp_low < 0.0 ? t.low : t.zlp_low, t.zlp_high < 0.0 ? t.high : t.zlp_high, "zlp");
    if (2ULL * t.excluded_edge_rows >= height) {
      throw std::runtime_error("counting.excluded_edge_rows leaves no image rows");
    }
    const double zlp_low = t.zlp_low < 0.0 ? t.low : t.zlp_low;
    if (!(t.cluster_low >= 0.0) || t.cluster_low > t.low || t.cluster_low > zlp_low) {
      throw std::runtime_error("counting.cluster_low must be between 0 and the hit threshold");
    }
    if (t.select == CountingSelection::kPristine) {
      if (t.method != CountingMethod::kLocalMax) {
        throw std::runtime_error("counting.select=pristine needs method local_max");
      }
      if (t.pristine_max_size == 0 || !(t.pristine_max_length >= 0.0)) {
        throw std::runtime_error("counting: pristine_max_size must be positive and "
                                 "pristine_max_length not negative");
      }
    }
    if (value.patch != 0 && value.patch != 3 && value.patch != 5 && value.patch != 7) {
      throw std::runtime_error("counting.patch must be 0, 3, 5 or 7");
    }
    if (value.format == CountedFormat::kStempy &&
        (value.centroid || value.cluster || value.patch > 0)) {
      throw std::runtime_error("counting: stempy files hold pixel positions only; use format events "
                               "for centroid, cluster and patch");
    }
    if (value.filepath_template.empty()) {
      throw std::runtime_error("counting.filepath_template cannot be empty");
    }
    if (value.filepath_template.find("{receiver}") != std::string::npos) {
      throw std::runtime_error("counting.filepath_template: {receiver} is not available, all "
                               "receivers of a process share one file");
    }
    if ((value.scan_rows == 0) != (value.scan_columns == 0) || value.frames_per_position == 0) {
      throw std::runtime_error("counting.scan_shape needs [rows, columns] > 0 and "
                               "frames_per_position > 0");
    }
    if (value.format == CountedFormat::kStempy && value.scan_rows == 0) {
      throw std::runtime_error("counting.format=stempy needs counting.scan_shape");
    }
  }

  // Hits of one bucket that fit into a buffer with these settings.
  uint32_t capacity(const HitLayout& layout) const {
    const uint64_t pixels = static_cast<uint64_t>(frames_per_bucket) * height * width;
    return static_cast<uint32_t>(std::min<uint64_t>(
        {slot_bytes / layout.per_hit(), pixels, std::numeric_limits<uint32_t>::max()}));
  }

  // Detector frames covered by one recording, counted from its first frame. 0 = no limit.
  uint64_t frame_span() const {
    const uint64_t scan = static_cast<uint64_t>(runtime.scan_rows) * runtime.scan_columns *
                          runtime.frames_per_position;
    if (runtime.format == CountedFormat::kStempy || runtime.max_frames == 0) { return scan; }
    return scan == 0 ? runtime.max_frames : std::min(scan, runtime.max_frames);
  }

  void finish_if_all_done_locked() {
    if (std::all_of(receiver_done.begin(), receiver_done.end(), [](bool done) { return done; })) {
      recording = false;
    }
  }

  void submit(const void* frames, SampleType type, const BatchMetadata& metadata,
              cudaStream_t stream) {
    if (!config.enabled || metadata.frames == 0) { return; }
    if (metadata.receiver_id >= receiver_count || metadata.frames > frames_per_bucket) {
      throw std::runtime_error("counted output: bucket does not match the configuration");
    }
    Slot* slot = nullptr;
    CountingLimits limits;
    {
      std::lock_guard<std::mutex> lock(mu);
      if (!recording) { return; }
      if (!origin_known) {
        origin = metadata.first_frame;
        origin_known = true;
      }
      const uint64_t span = frame_span();
      if (span > 0) {
        const uint64_t end = origin + span;
        if (metadata.first_frame + metadata.frames >= end) {
          receiver_done[metadata.receiver_id] = true;
        }
        // Do not wait for ever for a receiver that gets no data.
        if (metadata.first_frame >= end + 16ULL * frames_per_bucket * receiver_count) {
          std::fill(receiver_done.begin(), receiver_done.end(), true);
        }
        finish_if_all_done_locked();
        if (metadata.first_frame >= end) { changed.notify_all(); return; }
      }
      for (auto& candidate : slots) {
        if (!candidate.leased) { slot = &candidate; break; }
      }
      if (slot == nullptr) {
        totals.buckets_dropped++;
        changed.notify_all();
        return;
      }
      slot->leased = true;
      slot->metadata = metadata;
      pending++;
      limits = kernel_limits();
      const HitLayout layout(runtime);
      CountingOutput& output = slot->output;
      output.capacity = capacity(layout);
      output.patch = runtime.patch;
      output.events = layout.at<uint32_t>(slot->hits, HitLayout::kPixel, output.capacity);
      output.clusters = layout.at<CountedCluster>(slot->hits, HitLayout::kCluster, output.capacity);
      output.centroids = layout.at<int8_t>(slot->hits, HitLayout::kCentroid, output.capacity);
      output.patches = layout.at<int16_t>(slot->hits, HitLayout::kPatch, output.capacity);
      slot->layout = layout;
    }
    try {
      stem_count_electrons(frames, type, metadata.frames, height, width, limits,
                           scratch[metadata.receiver_id], slot->output, slot->frame_offsets, stream);
      check_cuda(cudaEventRecord(slot->ready, stream), "record event");
    } catch (...) {
      std::lock_guard<std::mutex> lock(mu);
      slot->leased = false;
      pending--;
      changed.notify_all();
      throw;
    }
    {
      std::lock_guard<std::mutex> lock(mu);
      copy_queue.push_back(slot);
    }
    changed.notify_all();
  }

  CountingLimits kernel_limits() const {
    const CountingThresholds& t = runtime.thresholds;
    const auto high = [](double value) {
      return counting_high_limit(value > 0.0 ? value : DBL_MAX);
    };
    CountingLimits limits;
    limits.low = counting_low_limit(t.low);
    limits.high = high(t.high);
    limits.zlp_low = counting_low_limit(t.zlp_low < 0.0 ? t.low : t.zlp_low);
    limits.zlp_high = high(t.zlp_high < 0.0 ? t.high : t.zlp_high);
    limits.split_column = zlp_width;
    limits.excluded_edge_rows = t.excluded_edge_rows;
    limits.local_max = t.method == CountingMethod::kLocalMax;
    limits.cluster_low = t.cluster_low > 0.0 ? counting_low_limit(t.cluster_low) : limits.low;
    limits.zlp_cluster_low =
        t.cluster_low > 0.0 ? counting_low_limit(t.cluster_low) : limits.zlp_low;
    limits.select = t.select;
    limits.pristine_max_size = t.pristine_max_size;
    // The largest stored length that does not exceed the limit, so the same cut can be made in a file.
    limits.pristine_max_length =
        static_cast<uint32_t>(std::floor(std::min(t.pristine_max_length, 10.0) / kLengthUnit + 1e-6));
    return limits;
  }

  // GPU -> host memory. Frees the GPU buffer quickly, whatever the disk does.
  void copy_loop() {
    for (;;) {
      Slot* slot = nullptr;
      {
        std::unique_lock<std::mutex> lock(mu);
        changed.wait(lock, [&] { return stopping || !copy_queue.empty(); });
        if (copy_queue.empty()) { return; }
        slot = copy_queue.front();
        copy_queue.pop_front();
      }
      auto batch = std::make_unique<Batch>(slot->layout);
      std::string failure;
      try {
        check_cuda(cudaEventSynchronize(slot->ready), "wait for counting");
        const uint32_t frames = slot->metadata.frames;
        batch->metadata = slot->metadata;
        batch->frame_offsets.assign(slot->frame_offsets, slot->frame_offsets + frames + 1);
        while (batch->stored_frames < frames &&
               batch->frame_offsets[batch->stored_frames + 1] <= slot->output.capacity) {
          batch->stored_frames++;
        }
        const size_t hits = batch->hits(), bytes = batch->bytes();
        if (bytes > 0) {
          const HitLayout& layout = slot->layout;
          for (size_t array = 0; array < HitLayout::kArrays; ++array) {
            if (layout.bytes[array] == 0) { continue; }
            check_cuda(cudaMemcpyAsync(
                static_cast<uint8_t*>(staging) + layout.offset(array, hits),
                static_cast<const uint8_t*>(slot->hits) + layout.offset(array, slot->output.capacity),
                hits * layout.bytes[array], cudaMemcpyDeviceToHost, copy_stream), "copy hits");
          }
          check_cuda(cudaEventRecord(copied, copy_stream), "record copy");
          check_cuda(cudaEventSynchronize(copied), "wait for copy");
          batch->data.reset(new uint8_t[bytes]);
          std::memcpy(batch->data.get(), staging, bytes);
        }
      } catch (const std::exception& error) {
        failure = error.what();
      }
      std::unique_lock<std::mutex> lock(mu);
      slot->leased = false;
      if (!failure.empty()) {
        fail_locked(failure);
        pending--;
        lock.unlock();
        changed.notify_all();
        continue;
      }
      const uint32_t frames = batch->metadata.frames;
      last_events_per_frame = static_cast<double>(batch->frame_offsets[frames]) / frames;
      const size_t bytes = batch->bytes();
      const size_t limit = static_cast<size_t>(config.host_buffer_mb) << 20;
      changed.wait(lock, [&] { return host_bytes == 0 || host_bytes + bytes <= limit; });
      host_bytes += bytes;
      write_queue.push_back(std::move(batch));
      lock.unlock();
      changed.notify_all();
    }
  }

  void fail_locked(const std::string& message) {
    std::fprintf(stderr, "counted output failed: %s\n", message.c_str());
    errors++;
    last_error = message;
    failed = true;
    recording = false;
  }

  // Host memory -> HDF5. Closes the file when recording has stopped and everything is written.
  void write_loop() {
    for (;;) {
      std::unique_lock<std::mutex> lock(mu);
      const auto can_close = [&] { return session_open && !recording && pending == 0; };
      changed.wait(lock, [&] { return stopping || !write_queue.empty() || can_close(); });
      if (!write_queue.empty()) {
        std::unique_ptr<Batch> batch = std::move(write_queue.front());
        write_queue.pop_front();
        const bool skip = failed;
        lock.unlock();
        std::string failure;
        if (!skip) { failure = guarded([&] { write_batch(*batch); }); }
        const size_t bytes = batch->bytes();
        lock.lock();
        if (!skip && failure.empty()) {
          totals.frames += batch->metadata.frames;
          totals.events += batch->frame_offsets[batch->stored_frames];
          totals.frames_overflowed += batch->metadata.frames - batch->stored_frames;
          if (!batch->metadata.complete) { totals.incomplete_buckets++; }
        } else if (!failure.empty()) {
          fail_locked(failure);
        }
        host_bytes -= bytes;
        pending--;
        lock.unlock();
        changed.notify_all();
      } else if (can_close()) {
        const RecordingTotals final_totals = totals;
        const bool complete = !failed;
        lock.unlock();
        const bool had_file = has_file();
        const std::string failure = guarded([&] { close_file(final_totals, complete); });
        lock.lock();
        if (!failure.empty()) { fail_locked(failure); }
        else if (had_file && complete) { files_written++; }
        session_open = false;
        lock.unlock();
        changed.notify_all();
      } else {
        return;  // stopping, and nothing left to do
      }
    }
  }

  template <typename Function>
  static std::string guarded(Function function) {
    try {
      function();
      return {};
    } catch (const std::exception& error) {
      return error.what();
    }
  }

#ifdef STEM_DAQIRI_HAVE_HDF5
  bool has_file() const { return file != nullptr; }
  void write_batch(const Batch& batch) {
    std::lock_guard<std::mutex> hdf5(hdf5_mutex());
    if (!file) {
      RecordingInfo info;
      {
        std::lock_guard<std::mutex> lock(mu);
        info.runtime = runtime;
        info.first_frame = origin;
      }
      info.height = height;
      info.width = width;
      info.zlp_width = zlp_width;
      info.frames_per_bucket = frames_per_bucket;
      info.receiver_count = receiver_count;
      info.capture_index = counter->session_base(info.runtime.filepath_template);
      std::string path = info.runtime.filepath_template;
      replace_all(path, "{capture}", std::to_string(info.capture_index));
      replace_all(path, "{first_frame}", std::to_string(info.first_frame));
      path = CaptureCounter::unique_path(path);
      if (info.runtime.format == CountedFormat::kStempy) {
        file = std::make_unique<StempyFile>(path, info, batch.metadata);
      } else {
        file = std::make_unique<EventsFile>(path, info, batch.metadata);
      }
      counter->commit(info.capture_index);
      std::lock_guard<std::mutex> lock(mu);
      current_file = path;
    }
    file->write(batch);
  }
  void close_file(const RecordingTotals& final_totals, bool complete) {
    std::lock_guard<std::mutex> hdf5(hdf5_mutex());
    const std::unique_ptr<CountedFile> closing = std::move(file);
    if (closing && complete) { closing->close(final_totals); }
  }
  std::unique_ptr<CountedFile> file;  // writer thread only
#else
  bool has_file() const { return false; }
  void write_batch(const Batch&) {}
  void close_file(const RecordingTotals&, bool) {}
#endif

  void require_capability() const {
    if (!config.enabled) {
      throw std::runtime_error("electron counting was not allocated; set counting.enabled=true "
                               "and restart");
    }
  }

  void configure(const CountedOutputRuntime& value) {
    require_capability();
    validate(value);
    std::lock_guard<std::mutex> lock(mu);
    if (session_open) {
      throw std::runtime_error("counting settings can only change while nothing is being recorded "
                               "or written");
    }
    runtime = value;
  }

  void start() {
    require_capability();
    std::lock_guard<std::mutex> lock(mu);
    if (recording) { return; }
    if (session_open) {
      throw std::runtime_error("the previous counted recording is still being written");
    }
    totals = RecordingTotals{};
    origin_known = false;
    failed = false;
    last_error.clear();
    std::fill(receiver_done.begin(), receiver_done.end(), false);
    session_open = true;
    recording = true;
  }

  void stop() {
    {
      std::lock_guard<std::mutex> lock(mu);
      recording = false;
    }
    changed.notify_all();
  }

  void drain() {
    if (!config.enabled) { return; }
    stop();
    std::unique_lock<std::mutex> lock(mu);
    changed.wait(lock, [&] { return !session_open; });
  }

  CountedOutputState snapshot() const {
    std::lock_guard<std::mutex> lock(mu);
    CountedOutputState state;
    state.capability_enabled = config.enabled;
    state.recording = recording;
    state.busy = session_open;
    state.config = runtime;
    state.current_file = current_file;
    state.frames = totals.frames;
    state.events = totals.events;
    state.buckets_dropped = totals.buckets_dropped;
    state.frames_overflowed = totals.frames_overflowed;
    state.incomplete_buckets = totals.incomplete_buckets;
    state.last_events_per_frame = last_events_per_frame;
    if (config.enabled) {
      const HitLayout layout(runtime);
      state.bytes_per_event = static_cast<uint32_t>(layout.per_hit());
      state.max_events_per_frame = capacity(layout) / frames_per_bucket;
    }
    state.host_buffer_bytes = host_bytes;
    state.files_written = files_written;
    state.errors = errors;
    state.last_error = last_error;
    return state;
  }

  const CountedOutputConfig config;
  const uint32_t height;
  const uint32_t width;
  const uint32_t frames_per_bucket;
  const uint32_t receiver_count;
  const uint32_t zlp_width;
  size_t slot_bytes = 0;  // of one hit buffer

  std::vector<CountingScratch> scratch;  // per receiver: its buckets are queued on one stream
  std::vector<Slot> slots;
  void* staging = nullptr;  // pinned host, slot_bytes
  cudaStream_t copy_stream = nullptr;
  cudaEvent_t copied = nullptr;
  std::unique_ptr<CaptureCounter> counter;

  mutable std::mutex mu;
  std::condition_variable changed;
  CountedOutputRuntime runtime;
  bool recording = false;
  bool session_open = false;  // from start() until the file is closed
  bool failed = false;
  bool stopping = false;
  bool origin_known = false;
  uint64_t origin = 0;
  std::vector<bool> receiver_done;
  uint64_t pending = 0;  // buckets between submit() and the disk
  std::deque<Slot*> copy_queue;
  std::deque<std::unique_ptr<Batch>> write_queue;
  size_t host_bytes = 0;
  RecordingTotals totals;
  std::string current_file;
  double last_events_per_frame = 0.0;
  uint64_t files_written = 0;
  uint64_t errors = 0;
  std::string last_error;
  std::thread copier;
  std::thread writer;
};

CountedOutput::CountedOutput(const CountedOutputConfig& config, uint32_t height, uint32_t width,
                             uint32_t frames_per_bucket, uint32_t receiver_count, uint32_t zlp_width)
    : impl_(std::make_unique<Impl>(config, height, width, frames_per_bucket, receiver_count,
                                   zlp_width)) {}
CountedOutput::~CountedOutput() = default;
bool CountedOutput::enabled() const { return impl_->config.enabled; }
void CountedOutput::submit(const void* frames, SampleType type, const BatchMetadata& metadata,
                           cudaStream_t stream) {
  impl_->submit(frames, type, metadata, stream);
}
void CountedOutput::configure(const CountedOutputRuntime& runtime) { impl_->configure(runtime); }
void CountedOutput::start() { impl_->start(); }
void CountedOutput::stop() { impl_->stop(); }
void CountedOutput::drain() { impl_->drain(); }
CountedOutputState CountedOutput::state() const { return impl_->snapshot(); }

}  // namespace stem
