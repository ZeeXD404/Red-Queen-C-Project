#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#if defined(__linux__)
#include <unistd.h>
#endif

namespace redqueen::core {

struct ExperimentFingerprint {
  std::string experiment_suite;
  std::string source_hash;
  std::string binary_hash;
  std::string compiler;
  std::string compiler_flags;
  std::string fp_contract;
  bool avx2_enabled = false;
  bool fma_enabled = false;
  bool asan_enabled = false;
  std::string architecture;
  std::string working_dir;
  std::string timestamp_utc;
  std::string config_summary;
  std::string experiment_params;
  std::vector<std::uint64_t> seeds;

  static std::string fnv1a_hex(std::uint64_t h) {
    std::ostringstream oss;
    oss << std::hex << std::setfill('0') << std::setw(16) << h;
    return oss.str();
  }

  static void fnv1a_mix(std::uint64_t& h, const char* data, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
      h ^= static_cast<unsigned char>(data[i]);
      h *= 1099511628211ULL;
    }
  }

  static std::string hash_file(const std::filesystem::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) return "unavailable";
    std::uint64_t h = 14695981039346656037ULL;
    std::array<char, 8192> buf{};
    while (ifs.read(buf.data(), static_cast<std::streamsize>(buf.size())) || ifs.gcount() > 0) {
      fnv1a_mix(h, buf.data(), static_cast<std::size_t>(ifs.gcount()));
    }
    return fnv1a_hex(h);
  }

  static std::string hash_source_tree() {
    namespace fs = std::filesystem;
    std::vector<fs::path> roots = {"include", "src", "experiments", "tests", "scripts", "Makefile",
                                   "redqueen/include", "redqueen/src", "redqueen/experiments",
                                   "redqueen/tests", "redqueen/scripts", "redqueen/Makefile"};
    std::vector<fs::path> files;
    std::error_code ec;
    for (const auto& r : roots) {
      if (!fs::exists(r, ec)) continue;
      if (fs::is_regular_file(r, ec)) {
        files.push_back(r);
      } else if (fs::is_directory(r, ec)) {
        for (fs::recursive_directory_iterator it(r, ec), end; it != end; it.increment(ec)) {
          if (ec) break;
          if (it->is_regular_file(ec)) files.push_back(it->path());
        }
      }
      // Prefer local redqueen dir if running from inside redqueen/
      if (r == "Makefile" && !files.empty()) break;
    }
    if (files.empty()) return "unavailable";
    std::sort(files.begin(), files.end());
    files.erase(std::unique(files.begin(), files.end()), files.end());
    std::uint64_t h = 14695981039346656037ULL;
    for (const auto& f : files) {
      const std::string s = f.generic_string();
      fnv1a_mix(h, s.data(), s.size());
      std::ifstream ifs(f, std::ios::binary);
      std::array<char, 4096> buf{};
      while (ifs.read(buf.data(), static_cast<std::streamsize>(buf.size())) || ifs.gcount() > 0) {
        fnv1a_mix(h, buf.data(), static_cast<std::size_t>(ifs.gcount()));
      }
    }
    return fnv1a_hex(h) + " (" + std::to_string(files.size()) + " files)";
  }

  static std::string escape_json(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
      if (c == '\\') out += "\\\\";
      else if (c == '"') out += "\\\"";
      else if (c == '\n') out += "\\n";
      else out += c;
    }
    return out;
  }

  static ExperimentFingerprint capture(const std::string& suite,
                                       const std::string& config_desc,
                                       const std::string& params_desc,
                                       const std::vector<std::uint64_t>& seed_list) {
    ExperimentFingerprint fp;
    fp.experiment_suite = suite;
    fp.source_hash = hash_source_tree();
#if defined(__linux__)
    char exe_buf[4096]{};
    const ssize_t n = ::readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
    if (n > 0) {
      exe_buf[n] = '\0';
      fp.binary_hash = hash_file(std::filesystem::path(exe_buf));
    } else {
      fp.binary_hash = "unavailable";
    }
#else
    fp.binary_hash = "unavailable";
#endif
#if defined(__VERSION__)
    fp.compiler = std::string("g++/clang ") + __VERSION__;
#else
    fp.compiler = "unknown";
#endif
#if defined(RQ_COMPILER_FLAGS)
    fp.compiler_flags = RQ_COMPILER_FLAGS;
#else
    fp.compiler_flags = "external";
#endif
#if defined(__FP_FAST_FMA)
    fp.fp_contract = "fast_fma_active";
#else
    fp.fp_contract = "ieee754_no_fma_contraction";
#endif
#if defined(__AVX2__)
    fp.avx2_enabled = true;
#endif
#if defined(__FMA__)
    fp.fma_enabled = true;
#endif
#if defined(__SANITIZE_ADDRESS__)
    fp.asan_enabled = true;
#endif
#if defined(__x86_64__)
    fp.architecture = "x86_64";
#elif defined(__aarch64__)
    fp.architecture = "aarch64";
#else
    fp.architecture = "other";
#endif
    std::error_code ec;
    fp.working_dir = std::filesystem::current_path(ec).generic_string();
    const auto now = std::chrono::system_clock::now();
    const std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tm_utc{};
    gmtime_r(&tt, &tm_utc);
    char tbuf[32]{};
    std::strftime(tbuf, sizeof(tbuf), "%Y-%m-%dT%H:%M:%SZ", &tm_utc);
    fp.timestamp_utc = tbuf;
    fp.config_summary = config_desc;
    fp.experiment_params = params_desc;
    fp.seeds = seed_list;
    return fp;
  }

  std::string to_json(const std::string& indent = "  ") const {
    std::ostringstream js;
    js << indent << "\"fingerprint\": {\n";
    js << indent << "  \"suite\": \"" << escape_json(experiment_suite) << "\",\n";
    js << indent << "  \"source_hash\": \"" << escape_json(source_hash) << "\",\n";
    js << indent << "  \"binary_hash\": \"" << escape_json(binary_hash) << "\",\n";
    js << indent << "  \"compiler\": \"" << escape_json(compiler) << "\",\n";
    js << indent << "  \"compiler_flags\": \"" << escape_json(compiler_flags) << "\",\n";
    js << indent << "  \"fp_contract\": \"" << escape_json(fp_contract) << "\",\n";
    js << indent << "  \"avx2\": " << (avx2_enabled ? "true" : "false") << ",\n";
    js << indent << "  \"fma\": " << (fma_enabled ? "true" : "false") << ",\n";
    js << indent << "  \"asan\": " << (asan_enabled ? "true" : "false") << ",\n";
    js << indent << "  \"arch\": \"" << escape_json(architecture) << "\",\n";
    js << indent << "  \"cwd\": \"" << escape_json(working_dir) << "\",\n";
    js << indent << "  \"timestamp_utc\": \"" << escape_json(timestamp_utc) << "\",\n";
    js << indent << "  \"config\": \"" << escape_json(config_summary) << "\",\n";
    js << indent << "  \"params\": \"" << escape_json(experiment_params) << "\",\n";
    js << indent << "  \"seeds\": [";
    for (std::size_t i = 0; i < seeds.size(); ++i) {
      js << seeds[i] << ((i + 1 < seeds.size()) ? ", " : "");
    }
    js << "]\n" << indent << "}";
    return js.str();
  }
};

}  // namespace redqueen::core
