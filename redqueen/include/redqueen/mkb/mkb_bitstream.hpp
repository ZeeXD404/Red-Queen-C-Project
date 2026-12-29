#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace redqueen::mkb {

// Format and schema version constants (bump minor for backward-compatible additions,
// major for breaking layout changes).
inline constexpr std::uint32_t kMkbMagic = 0x52424B4DU;  // "MKBR" little-endian
inline constexpr std::uint16_t kMkbFormatVersionMajor = 1;
inline constexpr std::uint16_t kMkbFormatVersionMinor = 0;
inline constexpr std::uint16_t kMkbSchemaVersion = 1;

// Snapshot header flags
inline constexpr std::uint32_t kMkbFlagNone = 0;
inline constexpr std::uint32_t kMkbFlagNoLexicalSurface = 1U << 0;  // Zero raw source text embedded
inline constexpr std::uint32_t kMkbFlagIncludesExperiences = 1U << 1;
inline constexpr std::uint32_t kMkbFlagIncludesIndices = 1U << 2;

enum class MkbError : std::uint16_t {
  Ok = 0,
  InvalidUtf8 = 1,
  InvalidCodepoint = 2,
  UnexpectedEof = 3,
  InvalidMagic = 4,
  UnsupportedVersion = 5,
  ChecksumMismatch = 6,
  CollisionDetected = 7,
  NotFound = 8,
  InvalidArgument = 9,
  InvalidNumberFormat = 10,
  NumericOverflow = 11,
  DivisionByZero = 12,
  CorruptedFraming = 13,
  CapacityExceeded = 14,
  CycleDetected = 15,
  TypeMismatch = 16,
  ConflictUnresolved = 17,
  UnknownLexicalForm = 18,
  UnknownCharIdentity = 19,
  InvalidState = 20
};

const char* mkb_error_name(MkbError err) noexcept;

struct MkbStatus {
  MkbError error = MkbError::Ok;
  std::string message;

  bool ok() const noexcept { return error == MkbError::Ok; }
  explicit operator bool() const noexcept { return ok(); }

  static MkbStatus success() { return {}; }
  static MkbStatus fail(MkbError e, std::string msg = {}) {
    return MkbStatus{e, std::move(msg)};
  }
};

template <typename T>
struct MkbResult {
  MkbStatus status;
  T value{};

  bool ok() const noexcept { return status.ok(); }
  explicit operator bool() const noexcept { return ok(); }

  static MkbResult<T> success(T v) {
    MkbResult<T> r;
    r.status = MkbStatus::success();
    r.value = std::move(v);
    return r;
  }
  static MkbResult<T> fail(MkbError e, std::string msg = {}) {
    MkbResult<T> r;
    r.status = MkbStatus::fail(e, std::move(msg));
    return r;
  }
};

// Self-contained deterministic SHA-256 (FIPS 180-4) for binary snapshot integrity.
using Sha256Digest = std::array<std::uint8_t, 32>;
Sha256Digest sha256_bytes(const std::uint8_t* data, std::size_t len) noexcept;
Sha256Digest sha256_bytes(const std::vector<std::uint8_t>& data) noexcept;
std::string sha256_hex(const Sha256Digest& digest);

// CRC32C (Castagnoli) fast integrity check for individual framing blocks.
std::uint32_t crc32c(const std::uint8_t* data, std::size_t len) noexcept;
std::uint32_t crc32c(const std::vector<std::uint8_t>& data) noexcept;

// Bit-level deterministic MSB-first writer for variable-length / prefix-free binary codes.
class BitWriter {
 public:
  BitWriter() = default;
  void reserve_bits(std::size_t bits) { bytes_.reserve((bits + 7) / 8); }

  void write_bit(bool bit);
  void write_bits(std::uint64_t value, std::uint8_t num_bits);
  void write_byte_aligned(std::uint8_t byte);
  void align_to_byte();

  // Returns exact number of payload bits written (excluding zero padding in final byte).
  std::size_t bit_count() const noexcept { return bit_count_; }
  std::size_t byte_count() const noexcept { return bytes_.size(); }
  const std::vector<std::uint8_t>& bytes() const noexcept { return bytes_; }
  std::vector<std::uint8_t> take_bytes() noexcept { return std::move(bytes_); }

  // Renders payload bits as '0'/'1' string for inspection/debugging (capped optionally).
  std::string to_bitstring(std::size_t max_bits = 0) const;

 private:
  std::vector<std::uint8_t> bytes_;
  std::size_t bit_count_ = 0;
};

// Bit-level deterministic MSB-first reader with strict bounds checks.
class BitReader {
 public:
  BitReader(const std::uint8_t* data, std::size_t byte_len, std::size_t valid_bits) noexcept
      : data_(data), byte_len_(byte_len), valid_bits_(valid_bits) {}
  BitReader(const std::vector<std::uint8_t>& buf, std::size_t valid_bits) noexcept
      : data_(buf.data()), byte_len_(buf.size()), valid_bits_(valid_bits) {}

  std::size_t bit_pos() const noexcept { return bit_pos_; }
  std::size_t bits_remaining() const noexcept {
    return (bit_pos_ <= valid_bits_) ? (valid_bits_ - bit_pos_) : 0;
  }
  bool eof() const noexcept { return bit_pos_ >= valid_bits_; }

  bool read_bit(bool& out_bit) noexcept;
  bool read_bits(std::uint8_t num_bits, std::uint64_t& out_value) noexcept;
  bool skip_to_byte_boundary() noexcept;

 private:
  const std::uint8_t* data_ = nullptr;
  std::size_t byte_len_ = 0;
  std::size_t valid_bits_ = 0;
  std::size_t bit_pos_ = 0;
};

// Byte-level deterministic little-endian binary writer/reader with ULEB128/SLEB128 varints.
class BinaryWriter {
 public:
  BinaryWriter() = default;
  void reserve(std::size_t n) { buf_.reserve(n); }

  void write_u8(std::uint8_t v);
  void write_u16(std::uint16_t v);
  void write_u32(std::uint32_t v);
  void write_u64(std::uint64_t v);
  void write_i64(std::int64_t v);
  void write_f64(double v);
  void write_bool(bool v);
  void write_varuint(std::uint64_t v);
  void write_varint(std::int64_t v);
  void write_raw(const std::uint8_t* data, std::size_t len);
  void write_bytes(const std::vector<std::uint8_t>& v);
  void write_string(std::string_view s);
  void write_f64_vec(const std::vector<double>& v);

  std::size_t size() const noexcept { return buf_.size(); }
  const std::vector<std::uint8_t>& data() const noexcept { return buf_; }
  std::vector<std::uint8_t>& mutable_data() noexcept { return buf_; }
  std::vector<std::uint8_t> take() noexcept { return std::move(buf_); }

 private:
  std::vector<std::uint8_t> buf_;
};

class BinaryReader {
 public:
  BinaryReader(const std::uint8_t* data, std::size_t len) noexcept
      : data_(data), len_(len) {}
  explicit BinaryReader(const std::vector<std::uint8_t>& buf) noexcept
      : data_(buf.data()), len_(buf.size()) {}

  std::size_t pos() const noexcept { return pos_; }
  std::size_t remaining() const noexcept { return (pos_ <= len_) ? (len_ - pos_) : 0; }
  bool eof() const noexcept { return pos_ >= len_; }

  MkbStatus read_u8(std::uint8_t& out);
  MkbStatus read_u16(std::uint16_t& out);
  MkbStatus read_u32(std::uint32_t& out);
  MkbStatus read_u64(std::uint64_t& out);
  MkbStatus read_i64(std::int64_t& out);
  MkbStatus read_f64(double& out);
  MkbStatus read_bool(bool& out);
  MkbStatus read_varuint(std::uint64_t& out);
  MkbStatus read_varint(std::int64_t& out);
  MkbStatus read_raw(std::uint8_t* out, std::size_t len);
  MkbStatus read_bytes(std::vector<std::uint8_t>& out, std::size_t max_len = 64ULL * 1024ULL * 1024ULL);
  MkbStatus read_string(std::string& out, std::size_t max_len = 16ULL * 1024ULL * 1024ULL);
  MkbStatus read_f64_vec(std::vector<double>& out, std::size_t max_len = 1048576ULL);

 private:
  const std::uint8_t* data_ = nullptr;
  std::size_t len_ = 0;
  std::size_t pos_ = 0;
};

// Versioned framing header written at the start of every MKB binary snapshot.
struct MkbSnapshotHeader {
  std::uint32_t magic = kMkbMagic;
  std::uint16_t format_major = kMkbFormatVersionMajor;
  std::uint16_t format_minor = kMkbFormatVersionMinor;
  std::uint16_t schema_version = kMkbSchemaVersion;
  std::uint16_t reserved = 0;
  std::uint32_t flags = kMkbFlagNone;
  std::uint64_t payload_size = 0;
  Sha256Digest payload_sha256{};

  static constexpr std::size_t kSerializedSize = 4 + 2 + 2 + 2 + 2 + 4 + 8 + 32;  // 56 bytes
};

std::vector<std::uint8_t> wrap_mkb_snapshot(const std::vector<std::uint8_t>& payload,
                                            std::uint32_t flags,
                                            std::uint16_t schema_version = kMkbSchemaVersion);

MkbResult<std::vector<std::uint8_t>> unwrap_mkb_snapshot(
    const std::vector<std::uint8_t>& blob,
    MkbSnapshotHeader* out_header = nullptr);

}  // namespace redqueen::mkb
