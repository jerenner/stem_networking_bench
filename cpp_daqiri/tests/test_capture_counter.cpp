#include "../rx/stem_capture_counter.h"
#include <cassert>
#include <iostream>
namespace fs = std::filesystem;
static void touch(const fs::path& p) { std::ofstream(p).put('x'); }
int main() {
  const fs::path d = fs::temp_directory_path() / "stem_counter_test";
  fs::remove_all(d); fs::create_directories(d);
  const std::string tmpl = (d / "stem_burst_rx{receiver}_{capture}_{stage}.h5").string();
  const std::string cf = (d / ".counter").string();
  { stem::CaptureCounter c(cf);
    assert(c.session_base(tmpl) == 0);                 // empty folder, no file
    c.commit(0); c.commit(1); c.commit(2);             // 3 captures used (rx0 and rx1 share the numbers)
    assert(c.session_base(tmpl) == 3); }
  { stem::CaptureCounter c(cf);                        // "restart": counter file survives
    assert(c.session_base(tmpl) == 3); }
  fs::remove(cf);                                      // counter file lost -> folder scan
  touch(d / "stem_burst_rx0_0_raw.h5"); touch(d / "stem_burst_rx1_7_raw.h5"); touch(d / "other_rx0_99_raw.h5");
  { stem::CaptureCounter c(cf);
    assert(c.session_base(tmpl) == 8);
    c.commit(8);
    assert(c.session_base(tmpl) == 9); }
  { stem::CaptureCounter c(cf);                        // files archived away, counter file remembers
    fs::remove(d / "stem_burst_rx1_7_raw.h5");
    assert(c.session_base(tmpl) == 9); }
  { stem::CaptureCounter c("");                        // no counter file: scan only
    assert(c.session_base(tmpl) == 1); }
  assert(stem::CaptureCounter::scan_next((d / "dark_20260101_rx{receiver}_{stage}.h5").string()) == 0);  // no {capture}
  const std::string f = (d / "x.h5").string();
  assert(stem::CaptureCounter::unique_path(f) == f);
  touch(f); assert(stem::CaptureCounter::unique_path(f) == (d / "x_dup1.h5").string());
  touch(d / "x_dup1.h5"); assert(stem::CaptureCounter::unique_path(f) == (d / "x_dup2.h5").string());
  fs::remove_all(d);
  std::cout << "capture counter tests OK\n";
}
