#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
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

  static void fnv1a_mix_u64(std::uint64_t& h, std::uint64_t val) {
    for (int b = 0; b < 8; ++b) {
      const char byte = static_cast<char>((val >> (b * 8)) & 0xFFULL);
      fnv1a_mix(h, &byte, 1);
    }
  }

  static bool is_allowed_source_extension(const std::filesystem::path& p) {
    const std::string ext = p.extension().string();
    return ext == ".hpp" || ext == ".h" || ext == ".cpp" || ext == ".cc" ||
           ext == ".c" || ext == ".sh" || ext == ".py" || ext == ".cmake";
  }

  static bool is_ignored_filename(const std::filesystem::path& p) {
    const std::string name = p.filename().string();
    if (name.empty() || name[0] == '.') return true;
    if (name.back() == '~') return true;
    const std::string ext = p.extension().string();
    return ext == ".o" || ext == ".d" || ext == ".tmp" || ext == ".bak" ||
           ext == ".swp" || ext == ".log" || ext == ".json" || ext == ".csv";
  }

  static std::string& project_root_override_storage() {
    static std::string override_path;
    return override_path;
  }

  static void set_project_root_override(const std::string& path) {
    project_root_override_storage() = path;
  }

  static bool is_valid_project_root(const std::filesystem::path& p) {
    namespace fs = std::filesystem;
    std::error_code ec;
    return !p.empty() && fs::is_regular_file(p / "Makefile", ec) &&
           fs::is_directory(p / "include" / "redqueen", ec);
  }

  static std::filesystem::path probe_ancestors_for_root(std::filesystem::path cur, int max_depth = 10) {
    namespace fs = std::filesystem;
    std::error_code ec;
    for (int depth = 0; depth < max_depth && !cur.empty(); ++depth) {
      if (is_valid_project_root(cur)) {
        return fs::canonical(cur, ec);
      }
      if (is_valid_project_root(cur / "redqueen")) {
        return fs::canonical(cur / "redqueen", ec);
      }
      if (!cur.has_parent_path() || cur == cur.parent_path()) break;
      cur = cur.parent_path();
    }
    return {};
  }

  static std::filesystem::path find_project_root(bool allow_exe_fallback = true) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!project_root_override_storage().empty()) {
      auto r = probe_ancestors_for_root(fs::path(project_root_override_storage()), 4);
      if (!r.empty()) return r;
    }
    if (const char* env_root = std::getenv("RQ_PROJECT_ROOT")) {
      if (env_root[0] != '\0') {
        auto r = probe_ancestors_for_root(fs::path(env_root), 4);
        if (!r.empty()) return r;
      }
    }
    fs::path cur = fs::current_path(ec);
    if (!ec) {
      auto r = probe_ancestors_for_root(cur, 8);
      if (!r.empty()) return r;
    }
    if (allow_exe_fallback) {
#if defined(__linux__)
      char exe_buf[4096]{};
      const ssize_t n = ::readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
      if (n > 0) {
        exe_buf[n] = '\0';
        auto r = probe_ancestors_for_root(fs::path(exe_buf).parent_path(), 10);
        if (!r.empty()) return r;
      }
#endif
    }
    return {};
  }

  static std::string hash_directory_tree(const std::filesystem::path& base) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (base.empty() || !fs::is_directory(base, ec)) return "unavailable";
    const fs::path canon_base = fs::canonical(base, ec);
    if (ec) return "unavailable";

    std::vector<fs::path> subdirs = {"include", "src", "experiments", "tests", "scripts"};
    std::vector<fs::path> build_files = {"Makefile"};
    std::vector<std::pair<std::string, fs::path>> entries;

    for (const auto& bf : build_files) {
      const fs::path p = canon_base / bf;
      if (fs::is_regular_file(p, ec)) {
        entries.emplace_back(bf.generic_string(), p);
      }
    }
    for (const auto& sd : subdirs) {
      const fs::path dir = canon_base / sd;
      if (!fs::is_directory(dir, ec)) continue;
      for (fs::recursive_directory_iterator it(dir, fs::directory_options::skip_permission_denied, ec), end;
           it != end; it.increment(ec)) {
        if (ec) break;
        const fs::path p = it->path();
        const std::string fname = p.filename().string();
        if (it->is_directory(ec)) {
          if (!fname.empty() && (fname[0] == '.' || fname == "build" || fname == "logs")) {
            it.disable_recursion_pending();
          }
          continue;
        }
        if (!it->is_regular_file(ec)) continue;
        if (is_ignored_filename(p) || !is_allowed_source_extension(p)) continue;
        const fs::path rel = fs::relative(p, canon_base, ec);
        if (ec) continue;
        entries.emplace_back(rel.generic_string(), p);
      }
    }
    if (entries.empty()) return "unavailable";
    std::sort(entries.begin(), entries.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    entries.erase(std::unique(entries.begin(), entries.end(),
                              [](const auto& a, const auto& b) { return a.first == b.first; }),
                  entries.end());

    // Unambiguous length-prefixed, delimited FNV-1a-64 hash
    std::uint64_t h = 14695981039346656037ULL;
    const char sep_zero = '\0';
    const char sep_end = static_cast<char>(0xFF);
    fnv1a_mix_u64(h, static_cast<std::uint64_t>(entries.size()));
    fnv1a_mix(h, &sep_zero, 1);

    for (const auto& [rel_str, full_path] : entries) {
      const std::uint64_t path_len = static_cast<std::uint64_t>(rel_str.size());
      fnv1a_mix_u64(h, path_len);
      fnv1a_mix(h, &sep_zero, 1);
      fnv1a_mix(h, rel_str.data(), rel_str.size());
      fnv1a_mix(h, &sep_zero, 1);

      const auto file_size = fs::file_size(full_path, ec);
      const std::uint64_t content_len = ec ? 0ULL : static_cast<std::uint64_t>(file_size);
      fnv1a_mix_u64(h, content_len);
      fnv1a_mix(h, &sep_zero, 1);

      std::ifstream ifs(full_path, std::ios::binary);
      std::array<char, 4096> buf{};
      while (ifs.read(buf.data(), static_cast<std::streamsize>(buf.size())) || ifs.gcount() > 0) {
        fnv1a_mix(h, buf.data(), static_cast<std::size_t>(ifs.gcount()));
      }
      fnv1a_mix(h, &sep_end, 1);
    }
    return fnv1a_hex(h) + " (" + std::to_string(entries.size()) + " files)";
  }

  static std::string hash_source_tree() {
    const auto root = find_project_root(false);
    return hash_directory_tree(root);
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
