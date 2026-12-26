#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <memory>
#include <new>
#include <sstream>
#include <stdexcept>
#include <string>

namespace redqueen::core {

// Tracks ONLY explicit AlignedBuffer allocations (NOT std::vector, std::string, or general STL heap).
// Use ASan/LSan (detect_leaks=1) for full heap leak verification.
struct MemorySnapshot {
  std::size_t tracked_live_bytes = 0;   // AlignedBuffer live bytes only (excludes STL heap)
  std::size_t tracked_peak_bytes = 0;   // AlignedBuffer peak bytes only (excludes STL heap)
  std::size_t os_vm_rss_kb = 0;
  std::size_t os_vm_peak_kb = 0;
  bool excludes_stl_heap = true;

  static constexpr const char* tracking_scope() noexcept {
    return "aligned_buffer_only_excludes_stl_heap";
  }
};

class MemoryTracker {
 public:
  static constexpr const char* tracking_scope() noexcept {
    return "aligned_buffer_only_excludes_stl_heap";
  }
  static MemoryTracker& instance() {
    static MemoryTracker tracker;
    return tracker;
  }

  void record_alloc(std::size_t bytes) noexcept {
    const std::size_t live = live_bytes_.fetch_add(bytes, std::memory_order_relaxed) + bytes;
    std::size_t peak = peak_bytes_.load(std::memory_order_relaxed);
    while (live > peak && !peak_bytes_.compare_exchange_weak(peak, live, std::memory_order_relaxed)) {
    }
  }

  void record_free(std::size_t bytes) noexcept {
    live_bytes_.fetch_sub(bytes, std::memory_order_relaxed);
  }

  MemorySnapshot snapshot() const {
    MemorySnapshot snap;
    snap.tracked_live_bytes = live_bytes_.load(std::memory_order_relaxed);
    snap.tracked_peak_bytes = peak_bytes_.load(std::memory_order_relaxed);
    read_proc_status(snap.os_vm_rss_kb, snap.os_vm_peak_kb);
    return snap;
  }

 private:
  MemoryTracker() = default;

  static void read_proc_status(std::size_t& rss_kb, std::size_t& peak_kb) {
    std::ifstream ifs("/proc/self/status");
    if (!ifs.is_open()) {
      return;
    }
    std::size_t vm_hwm = 0;
    std::size_t vm_peak = 0;
    std::string line;
    while (std::getline(ifs, line)) {
      if (line.rfind("VmRSS:", 0) == 0) {
        std::istringstream iss(line.substr(6));
        iss >> rss_kb;
      } else if (line.rfind("VmHWM:", 0) == 0) {
        std::istringstream iss(line.substr(6));
        iss >> vm_hwm;
      } else if (line.rfind("VmPeak:", 0) == 0) {
        std::istringstream iss(line.substr(7));
        iss >> vm_peak;
      }
    }
    peak_kb = (vm_hwm > 0) ? vm_hwm : vm_peak;
  }

  std::atomic<std::size_t> live_bytes_{0};
  std::atomic<std::size_t> peak_bytes_{0};
};

template <typename T, std::size_t Alignment = 64>
class AlignedBuffer {
  static_assert(Alignment >= sizeof(void*) && (Alignment & (Alignment - 1)) == 0,
                "AlignedBuffer Alignment must be a power of two >= sizeof(void*)");

 public:
  AlignedBuffer() = default;

  explicit AlignedBuffer(std::size_t count) {
    allocate(count);
  }

  ~AlignedBuffer() {
    release();
  }

  AlignedBuffer(const AlignedBuffer& other) {
    if (other.size_ > 0) {
      allocate(other.size_);
      for (std::size_t i = 0; i < size_; ++i) {
        data_[i] = other.data_[i];
      }
    }
  }

  AlignedBuffer& operator=(const AlignedBuffer& other) {
    if (this == &other) {
      return *this;
    }
    if (size_ != other.size_) {
      release();
      if (other.size_ > 0) {
        allocate(other.size_);
      }
    }
    for (std::size_t i = 0; i < size_; ++i) {
      data_[i] = other.data_[i];
    }
    return *this;
  }

  AlignedBuffer(AlignedBuffer&& other) noexcept
      : data_(other.data_), size_(other.size_), alloc_bytes_(other.alloc_bytes_) {
    other.data_ = nullptr;
    other.size_ = 0;
    other.alloc_bytes_ = 0;
  }

  AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
    if (this != &other) {
      release();
      data_ = other.data_;
      size_ = other.size_;
      alloc_bytes_ = other.alloc_bytes_;
      other.data_ = nullptr;
      other.size_ = 0;
      other.alloc_bytes_ = 0;
    }
    return *this;
  }

  T* data() noexcept { return data_; }
  const T* data() const noexcept { return data_; }
  std::size_t size() const noexcept { return size_; }

 private:
  void allocate(std::size_t count) {
    if (count == 0) {
      return;
    }
    constexpr std::size_t kMaxSize = std::numeric_limits<std::size_t>::max();
    if (count > kMaxSize / sizeof(T)) {
      throw std::bad_alloc();
    }
    const std::size_t raw_bytes = count * sizeof(T);
    if (raw_bytes > kMaxSize - (Alignment - 1)) {
      throw std::bad_alloc();
    }
    const std::size_t padded_bytes = ((raw_bytes + Alignment - 1) / Alignment) * Alignment;
    void* ptr = std::aligned_alloc(Alignment, padded_bytes);
    if (!ptr) {
      throw std::bad_alloc();
    }
    data_ = static_cast<T*>(ptr);
    size_ = count;
    alloc_bytes_ = padded_bytes;
    MemoryTracker::instance().record_alloc(alloc_bytes_);
    for (std::size_t i = 0; i < size_; ++i) {
      data_[i] = T{};
    }
  }

  void release() noexcept {
    if (data_) {
      std::free(data_);
      MemoryTracker::instance().record_free(alloc_bytes_);
      data_ = nullptr;
      size_ = 0;
      alloc_bytes_ = 0;
    }
  }

  T* data_ = nullptr;
  std::size_t size_ = 0;
  std::size_t alloc_bytes_ = 0;
};

class BumpArena {
 public:
  explicit BumpArena(std::size_t capacity_bytes)
      : storage_(capacity_bytes), capacity_(capacity_bytes), offset_(0) {}

  void* allocate(std::size_t bytes, std::size_t alignment = 64) {
    if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
      throw std::invalid_argument("BumpArena alignment must be a non-zero power of two");
    }
    constexpr std::size_t kMaxSize = std::numeric_limits<std::size_t>::max();
    if (offset_ > kMaxSize - (alignment - 1)) {
      throw std::bad_alloc();
    }
    const std::size_t aligned_offset = ((offset_ + alignment - 1) / alignment) * alignment;
    if (bytes > capacity_ || aligned_offset > capacity_ - bytes) {
      throw std::bad_alloc();
    }
    void* ptr = storage_.data() + aligned_offset;
    offset_ = aligned_offset + bytes;
    return ptr;
  }

  void reset() noexcept { offset_ = 0; }
  std::size_t used_bytes() const noexcept { return offset_; }
  std::size_t capacity_bytes() const noexcept { return capacity_; }

 private:
  AlignedBuffer<std::uint8_t, 64> storage_;
  std::size_t capacity_ = 0;
  std::size_t offset_ = 0;
};

}  // namespace redqueen::core
