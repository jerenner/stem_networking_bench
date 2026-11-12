// Monotonic burst/capture numbering shared by all receivers of one process.
//
// The number substituted for {capture} in the burst file name must never go back (restart, new arm, other client):
//   * persisted: the next free number lives in a small counter file (atomic rename on update);
//   * self-healing: when the counter file is missing/behind, the highest number already present in the target
//     folder (files matching the filepath template) plus one is used;
//   * never overwrite: unique_path() returns a "_dupN" name if the file exists anyway.
// Header-only so it can be unit-tested without CUDA/HDF5 (tests/test_capture_counter.cpp).
#pragma once

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <regex>
#include <string>
#include <system_error>

namespace stem {

class CaptureCounter {
 public:
  explicit CaptureCounter(std::string counter_file = "") : file_(std::move(counter_file)) {
    next_ = read_file();
  }

  // First number of a new capture session: max(persisted next, 1 + highest number already in the folder).
  uint64_t session_base(const std::string& filepath_template) {
    std::lock_guard<std::mutex> lock(mu_);
    const uint64_t persisted = read_file();
    if (persisted > next_) { next_ = persisted; }
    const uint64_t scanned = scan_next(filepath_template);
    if (scanned > next_) { next_ = scanned; }
    return next_;
  }

  // The number `used` has been handed out: next free number is at least used + 1 (persisted).
  void commit(uint64_t used) {
    std::lock_guard<std::mutex> lock(mu_);
    if (used + 1 > next_) {
      next_ = used + 1;
      write_file(next_);
    }
  }

  uint64_t next() const {
    std::lock_guard<std::mutex> lock(mu_);
    return next_;
  }

  // 1 + highest {capture} among files in the template's folder that match the template (0 if none / unscannable).
  static uint64_t scan_next(const std::string& tmpl) {
    namespace fs = std::filesystem;
    const fs::path path(tmpl);
    const fs::path dir = path.has_parent_path() ? path.parent_path() : fs::path(".");
    if (dir.string().find('{') != std::string::npos) { return 0; }
    std::string pattern;   // regex from the file name part
    const std::string name = path.filename().string();
    for (size_t i = 0; i < name.size();) {
      if (name[i] == '{') {
        const size_t end = name.find('}', i);
        if (end == std::string::npos) { return 0; }
        const std::string key = name.substr(i + 1, end - i - 1);
        if (key == "capture") pattern += "([0-9]+)";
        else if (key == "receiver" || key == "first_frame") pattern += "[0-9]+";
        else if (key == "stage") pattern += "[A-Za-z0-9_]+";
        else return 0;
        i = end + 1;
      } else {
        const char c = name[i++];
        if (std::string("\\^$.|?*+()[]{}").find(c) != std::string::npos) pattern += '\\';
        pattern += c;
      }
    }
    if (name.find("{capture}") == std::string::npos) { return 0; }
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) { return 0; }
    const std::regex re(pattern);
    uint64_t best = 0;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
      std::smatch m;
      const std::string fname = it->path().filename().string();
      if (std::regex_match(fname, m, re) && m.size() > 1) {
        try {
          const uint64_t n = std::stoull(m[1].str());
          if (n + 1 > best) { best = n + 1; }
        } catch (...) {}
      }
    }
    return best;
  }

  // A path that does not exist yet: `path` itself, else path with _dup1, _dup2, ... before the extension.
  static std::string unique_path(const std::string& path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::exists(path, ec)) { return path; }
    const fs::path p(path);
    for (int i = 1; i < 10000; ++i) {
      fs::path q = p.parent_path() / (p.stem().string() + "_dup" + std::to_string(i) + p.extension().string());
      if (!fs::exists(q, ec)) { return q.string(); }
    }
    return path;
  }

 private:
  uint64_t read_file() const {
    if (file_.empty()) { return 0; }
    std::ifstream in(file_);
    uint64_t v = 0;
    if (in >> v) { return v; }
    return 0;
  }
  void write_file(uint64_t v) const {
    if (file_.empty()) { return; }
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path p(file_);
    if (p.has_parent_path()) { fs::create_directories(p.parent_path(), ec); }
    const std::string tmp = file_ + ".tmp";
    {
      std::ofstream out(tmp, std::ios::trunc);
      out << v << "\n";
      if (!out) { std::fprintf(stderr, "capture counter: cannot write %s\n", tmp.c_str()); return; }
    }
    fs::rename(tmp, file_, ec);
    if (ec) { std::fprintf(stderr, "capture counter: cannot update %s: %s\n", file_.c_str(), ec.message().c_str()); }
  }

  mutable std::mutex mu_;
  std::string file_;
  uint64_t next_ = 0;
};

}  // namespace stem
