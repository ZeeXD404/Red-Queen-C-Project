#include "redqueen/mkb/mkb_bitstream.hpp"

#include <algorithm>
#include <cstring>
#include <iomanip>
#include <limits>
#include <sstream>

namespace redqueen::mkb {

const char* mkb_error_name(MkbError err) noexcept {
  switch (err) {
    case MkbError::Ok: return "Ok";
    case MkbError::InvalidUtf8: return "InvalidUtf8";
    case MkbError::InvalidCodepoint: return "InvalidCodepoint";
    case MkbError::UnexpectedEof: return "UnexpectedEof";
    case MkbError::InvalidMagic: return "InvalidMagic";
    case MkbError::UnsupportedVersion: return "UnsupportedVersion";
    case MkbError::ChecksumMismatch: return "ChecksumMismatch";
    case MkbError::CollisionDetected: return "CollisionDetected";
    case MkbError::NotFound: return "NotFound";
    case MkbError::InvalidArgument: return "InvalidArgument";
    case MkbError::InvalidNumberFormat: return "InvalidNumberFormat";
    case MkbError::NumericOverflow: return "NumericOverflow";
    case MkbError::DivisionByZero: return "DivisionByZero";
    case MkbError::CorruptedFraming: return "CorruptedFraming";
    case MkbError::CapacityExceeded: return "CapacityExceeded";
    case MkbError::CycleDetected: return "CycleDetected";
    case MkbError::TypeMismatch: return "TypeMismatch";
    case MkbError::ConflictUnresolved: return "ConflictUnresolved";
    case MkbError::UnknownLexicalForm: return "UnknownLexicalForm";
    case MkbError::UnknownCharIdentity: return "UnknownCharIdentity";
    case MkbError::InvalidState: return "InvalidState";
  }
  return "Unknown";
}

namespace {

inline std::uint32_t rotr32(std::uint32_t x, std::uint32_t n) noexcept {
  return (x >> n) | (x << (32U - n));
}

constexpr std::array<std::uint32_t, 64> kSha256K = {
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
    0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
    0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
    0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
    0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
    0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
    0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U
};

inline void sha256_transform(std::uint32_t state[8], const std::uint8_t block[64]) noexcept {
  std::uint32_t w[64]{};
  for (std::size_t i = 0; i < 16; ++i) {
    w[i] = (static_cast<std::uint32_t>(block[i * 4]) << 24) |
           (static_cast<std::uint32_t>(block[i * 4 + 1]) << 16) |
           (static_cast<std::uint32_t>(block[i * 4 + 2]) << 8) |
           static_cast<std::uint32_t>(block[i * 4 + 3]);
  }
  for (std::size_t i = 16; i < 64; ++i) {
    const std::uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
    const std::uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }
  std::uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
  std::uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
  for (std::size_t i = 0; i < 64; ++i) {
    const std::uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
    const std::uint32_t ch = (e & f) ^ ((~e) & g);
    const std::uint32_t t1 = h + S1 + ch + kSha256K[i] + w[i];
    const std::uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
    const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
    const std::uint32_t t2 = S0 + maj;
    h = g;
    g = f;
    f = e;
    e = d + t1;
    d = c;
    c = b;
    b = a;
    a = t1 + t2;
  }
  state[0] += a;
  state[1] += b;
  state[2] += c;
  state[3] += d;
  state[4] += e;
  state[5] += f;
  state[6] += g;
  state[7] += h;
}

}  // namespace

Sha256Digest sha256_bytes(const std::uint8_t* data, std::size_t len) noexcept {
  std::uint32_t state[8] = {
      0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
      0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U
  };
  std::size_t offset = 0;
  while (len - offset >= 64) {
    sha256_transform(state, data + offset);
    offset += 64;
  }
  std::uint8_t tail[128]{};
  const std::size_t rem = len - offset;
  if (rem > 0 && data != nullptr) {
    std::memcpy(tail, data + offset, rem);
  }
  tail[rem] = 0x80U;
  const std::size_t pad_len = (rem < 56) ? 64 : 128;
  const std::uint64_t bit_len = static_cast<std::uint64_t>(len) * 8ULL;
  for (int i = 0; i < 8; ++i) {
    tail[pad_len - 1 - static_cast<std::size_t>(i)] =
        static_cast<std::uint8_t>((bit_len >> (i * 8)) & 0xFFULL);
  }
  sha256_transform(state, tail);
  if (pad_len == 128) sha256_transform(state, tail + 64);

  Sha256Digest out{};
  for (std::size_t i = 0; i < 8; ++i) {
    out[i * 4] = static_cast<std::uint8_t>((state[i] >> 24) & 0xFFU);
    out[i * 4 + 1] = static_cast<std::uint8_t>((state[i] >> 16) & 0xFFU);
    out[i * 4 + 2] = static_cast<std::uint8_t>((state[i] >> 8) & 0xFFU);
    out[i * 4 + 3] = static_cast<std::uint8_t>(state[i] & 0xFFU);
  }
  return out;
}

Sha256Digest sha256_bytes(const std::vector<std::uint8_t>& data) noexcept {
  return sha256_bytes(data.data(), data.size());
}

std::string sha256_hex(const Sha256Digest& digest) {
  std::ostringstream oss;
  oss << std::hex << std::setfill('0');
  for (std::uint8_t b : digest) {
    oss << std::setw(2) << static_cast<unsigned>(b);
  }
  return oss.str();
}

std::uint32_t crc32c(const std::uint8_t* data, std::size_t len) noexcept {
  std::uint32_t crc = 0xFFFFFFFFU;
  for (std::size_t i = 0; i < len; ++i) {
    crc ^= data[i];
    for (int k = 0; k < 8; ++k) {
      const std::uint32_t mask = (crc & 1U) ? 0xFFFFFFFFU : 0U;
      crc = (crc >> 1) ^ (0x82F63B78U & mask);
    }
  }
  return ~crc;
}

std::uint32_t crc32c(const std::vector<std::uint8_t>& data) noexcept {
  return crc32c(data.data(), data.size());
}

// --- BitWriter ---

void BitWriter::write_bit(bool bit) {
  const std::size_t byte_idx = bit_count_ >> 3;
  const std::size_t bit_in_byte = 7U - (bit_count_ & 7U);
  if (byte_idx >= bytes_.size()) {
    bytes_.push_back(0U);
  }
  if (bit) {
    bytes_[byte_idx] |= static_cast<std::uint8_t>(1U << bit_in_byte);
  }
  ++bit_count_;
}

void BitWriter::write_bits(std::uint64_t value, std::uint8_t num_bits) {
  for (int i = static_cast<int>(num_bits) - 1; i >= 0; --i) {
    write_bit(((value >> i) & 1ULL) != 0ULL);
  }
}

void BitWriter::write_byte_aligned(std::uint8_t byte) {
  align_to_byte();
  bytes_.push_back(byte);
  bit_count_ += 8;
}

void BitWriter::align_to_byte() {
  const std::size_t rem = bit_count_ & 7U;
  if (rem != 0) {
    bit_count_ += (8U - rem);
  }
}

std::string BitWriter::to_bitstring(std::size_t max_bits) const {
  const std::size_t n = (max_bits > 0 && max_bits < bit_count_) ? max_bits : bit_count_;
  std::string out;
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t byte_idx = i >> 3;
    const std::size_t bit_in_byte = 7U - (i & 7U);
    const bool b = ((bytes_[byte_idx] >> bit_in_byte) & 1U) != 0U;
    out.push_back(b ? '1' : '0');
  }
  return out;
}

// --- BitReader ---

bool BitReader::read_bit(bool& out_bit) noexcept {
  if (bit_pos_ >= valid_bits_) return false;
  const std::size_t byte_idx = bit_pos_ >> 3;
  if (byte_idx >= byte_len_) return false;
  const std::size_t bit_in_byte = 7U - (bit_pos_ & 7U);
  out_bit = ((data_[byte_idx] >> bit_in_byte) & 1U) != 0U;
  ++bit_pos_;
  return true;
}

bool BitReader::read_bits(std::uint8_t num_bits, std::uint64_t& out_value) noexcept {
  if (num_bits > 64) return false;
  std::uint64_t v = 0;
  for (std::uint8_t i = 0; i < num_bits; ++i) {
    bool b = false;
    if (!read_bit(b)) return false;
    v = (v << 1) | (b ? 1ULL : 0ULL);
  }
  out_value = v;
  return true;
}

bool BitReader::skip_to_byte_boundary() noexcept {
  const std::size_t rem = bit_pos_ & 7U;
  if (rem == 0) return true;
  const std::size_t pad = 8U - rem;
  if (bit_pos_ + pad > valid_bits_) return false;
  bit_pos_ += pad;
  return true;
}

// --- BinaryWriter ---

void BinaryWriter::write_u8(std::uint8_t v) { buf_.push_back(v); }

void BinaryWriter::write_u16(std::uint16_t v) {
  buf_.push_back(static_cast<std::uint8_t>(v & 0xFFU));
  buf_.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFU));
}

void BinaryWriter::write_u32(std::uint32_t v) {
  for (int i = 0; i < 4; ++i) buf_.push_back(static_cast<std::uint8_t>((v >> (i * 8)) & 0xFFU));
}

void BinaryWriter::write_u64(std::uint64_t v) {
  for (int i = 0; i < 8; ++i) buf_.push_back(static_cast<std::uint8_t>((v >> (i * 8)) & 0xFFULL));
}

void BinaryWriter::write_i64(std::int64_t v) {
  std::uint64_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  write_u64(u);
}

void BinaryWriter::write_f64(double v) {
  std::uint64_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  write_u64(u);
}

void BinaryWriter::write_bool(bool v) { write_u8(v ? 1U : 0U); }

void BinaryWriter::write_varuint(std::uint64_t v) {
  do {
    std::uint8_t b = static_cast<std::uint8_t>(v & 0x7FULL);
    v >>= 7;
    if (v != 0) b |= 0x80U;
    buf_.push_back(b);
  } while (v != 0);
}

void BinaryWriter::write_varint(std::int64_t v) {
  // ZigZag encoding maps signed integers to unsigned so small negative numbers use 1 byte.
  const std::uint64_t uv = static_cast<std::uint64_t>(v);
  const std::uint64_t sign_mask = (v < 0) ? ~0ULL : 0ULL;
  const std::uint64_t zz = (uv << 1) ^ sign_mask;
  write_varuint(zz);
}

void BinaryWriter::write_raw(const std::uint8_t* data, std::size_t len) {
  if (len == 0) return;
  buf_.insert(buf_.end(), data, data + len);
}

void BinaryWriter::write_bytes(const std::vector<std::uint8_t>& v) {
  write_varuint(static_cast<std::uint64_t>(v.size()));
  write_raw(v.data(), v.size());
}

void BinaryWriter::write_string(std::string_view s) {
  write_varuint(static_cast<std::uint64_t>(s.size()));
  if (!s.empty()) {
    const auto* p = reinterpret_cast<const std::uint8_t*>(s.data());
    buf_.insert(buf_.end(), p, p + s.size());
  }
}

void BinaryWriter::write_f64_vec(const std::vector<double>& v) {
  write_varuint(static_cast<std::uint64_t>(v.size()));
  for (double d : v) write_f64(d);
}

// --- BinaryReader ---

MkbStatus BinaryReader::read_u8(std::uint8_t& out) {
  if (remaining() < 1) return MkbStatus::fail(MkbError::UnexpectedEof, "u8");
  out = data_[pos_++];
  return MkbStatus::success();
}

MkbStatus BinaryReader::read_u16(std::uint16_t& out) {
  if (remaining() < 2) return MkbStatus::fail(MkbError::UnexpectedEof, "u16");
  out = static_cast<std::uint16_t>(data_[pos_]) |
        (static_cast<std::uint16_t>(data_[pos_ + 1]) << 8);
  pos_ += 2;
  return MkbStatus::success();
}

MkbStatus BinaryReader::read_u32(std::uint32_t& out) {
  if (remaining() < 4) return MkbStatus::fail(MkbError::UnexpectedEof, "u32");
  std::uint32_t v = 0;
  for (int i = 0; i < 4; ++i) v |= static_cast<std::uint32_t>(data_[pos_ + i]) << (i * 8);
  pos_ += 4;
  out = v;
  return MkbStatus::success();
}

MkbStatus BinaryReader::read_u64(std::uint64_t& out) {
  if (remaining() < 8) return MkbStatus::fail(MkbError::UnexpectedEof, "u64");
  std::uint64_t v = 0;
  for (int i = 0; i < 8; ++i) v |= static_cast<std::uint64_t>(data_[pos_ + i]) << (i * 8);
  pos_ += 8;
  out = v;
  return MkbStatus::success();
}

MkbStatus BinaryReader::read_i64(std::int64_t& out) {
  std::uint64_t u = 0;
  auto st = read_u64(u);
  if (!st.ok()) return st;
  std::memcpy(&out, &u, sizeof(out));
  return MkbStatus::success();
}

MkbStatus BinaryReader::read_f64(double& out) {
  std::uint64_t u = 0;
  auto st = read_u64(u);
  if (!st.ok()) return st;
  std::memcpy(&out, &u, sizeof(out));
  return MkbStatus::success();
}

MkbStatus BinaryReader::read_bool(bool& out) {
  std::uint8_t b = 0;
  auto st = read_u8(b);
  if (!st.ok()) return st;
  if (b > 1U) return MkbStatus::fail(MkbError::CorruptedFraming, "invalid bool byte");
  out = (b == 1U);
  return MkbStatus::success();
}

MkbStatus BinaryReader::read_varuint(std::uint64_t& out) {
  std::uint64_t result = 0;
  int shift = 0;
  while (true) {
    if (remaining() < 1) return MkbStatus::fail(MkbError::UnexpectedEof, "varuint");
    if (shift >= 64) return MkbStatus::fail(MkbError::CorruptedFraming, "varuint overflow");
    const std::uint8_t b = data_[pos_++];
    if (shift == 63 && (b & 0x7FU) > 1U) {
      return MkbStatus::fail(MkbError::CorruptedFraming, "varuint 65th bit");
    }
    result |= static_cast<std::uint64_t>(b & 0x7FU) << shift;
    if ((b & 0x80U) == 0) break;
    shift += 7;
  }
  out = result;
  return MkbStatus::success();
}

MkbStatus BinaryReader::read_varint(std::int64_t& out) {
  std::uint64_t zz = 0;
  auto st = read_varuint(zz);
  if (!st.ok()) return st;
  const std::uint64_t neg_mask = (zz & 1ULL) ? ~0ULL : 0ULL;
  const std::uint64_t raw = (zz >> 1) ^ neg_mask;
  std::memcpy(&out, &raw, sizeof(out));
  return MkbStatus::success();
}

MkbStatus BinaryReader::read_raw(std::uint8_t* out, std::size_t len) {
  if (remaining() < len) return MkbStatus::fail(MkbError::UnexpectedEof, "raw");
  if (len > 0) std::memcpy(out, data_ + pos_, len);
  pos_ += len;
  return MkbStatus::success();
}

MkbStatus BinaryReader::read_bytes(std::vector<std::uint8_t>& out, std::size_t max_len) {
  std::uint64_t n = 0;
  auto st = read_varuint(n);
  if (!st.ok()) return st;
  if (n > max_len) return MkbStatus::fail(MkbError::CapacityExceeded, "bytes length");
  if (remaining() < static_cast<std::size_t>(n)) return MkbStatus::fail(MkbError::UnexpectedEof, "bytes");
  out.resize(static_cast<std::size_t>(n));
  if (n > 0) std::memcpy(out.data(), data_ + pos_, static_cast<std::size_t>(n));
  pos_ += static_cast<std::size_t>(n);
  return MkbStatus::success();
}

MkbStatus BinaryReader::read_string(std::string& out, std::size_t max_len) {
  std::uint64_t n = 0;
  auto st = read_varuint(n);
  if (!st.ok()) return st;
  if (n > max_len) return MkbStatus::fail(MkbError::CapacityExceeded, "string length");
  if (remaining() < static_cast<std::size_t>(n)) return MkbStatus::fail(MkbError::UnexpectedEof, "string");
  out.assign(reinterpret_cast<const char*>(data_ + pos_), static_cast<std::size_t>(n));
  pos_ += static_cast<std::size_t>(n);
  return MkbStatus::success();
}

MkbStatus BinaryReader::read_f64_vec(std::vector<double>& out, std::size_t max_len) {
  std::uint64_t n = 0;
  auto st = read_varuint(n);
  if (!st.ok()) return st;
  if (n > max_len) return MkbStatus::fail(MkbError::CapacityExceeded, "f64_vec length");
  if (remaining() < static_cast<std::size_t>(n) * 8) {
    return MkbStatus::fail(MkbError::UnexpectedEof, "f64_vec");
  }
  out.resize(static_cast<std::size_t>(n));
  for (std::size_t i = 0; i < static_cast<std::size_t>(n); ++i) {
    st = read_f64(out[i]);
    if (!st.ok()) return st;
  }
  return MkbStatus::success();
}

// --- Snapshot Framing ---

std::vector<std::uint8_t> wrap_mkb_snapshot(const std::vector<std::uint8_t>& payload,
                                            std::uint32_t flags,
                                            std::uint16_t schema_version) {
  const Sha256Digest digest = sha256_bytes(payload);
  BinaryWriter w;
  w.reserve(MkbSnapshotHeader::kSerializedSize + payload.size());
  w.write_u32(kMkbMagic);
  w.write_u16(kMkbFormatVersionMajor);
  w.write_u16(kMkbFormatVersionMinor);
  w.write_u16(schema_version);
  w.write_u16(0U);
  w.write_u32(flags);
  w.write_u64(static_cast<std::uint64_t>(payload.size()));
  w.write_raw(digest.data(), digest.size());
  w.write_raw(payload.data(), payload.size());
  return w.take();
}

MkbResult<std::vector<std::uint8_t>> unwrap_mkb_snapshot(
    const std::vector<std::uint8_t>& blob,
    MkbSnapshotHeader* out_header) {
  if (blob.size() < MkbSnapshotHeader::kSerializedSize) {
    return MkbResult<std::vector<std::uint8_t>>::fail(
        MkbError::UnexpectedEof, "snapshot smaller than header");
  }
  BinaryReader r(blob);
  MkbSnapshotHeader hdr;
  if (!r.read_u32(hdr.magic) || !r.read_u16(hdr.format_major) ||
      !r.read_u16(hdr.format_minor) || !r.read_u16(hdr.schema_version) ||
      !r.read_u16(hdr.reserved) || !r.read_u32(hdr.flags) ||
      !r.read_u64(hdr.payload_size) ||
      !r.read_raw(hdr.payload_sha256.data(), hdr.payload_sha256.size())) {
    return MkbResult<std::vector<std::uint8_t>>::fail(
        MkbError::CorruptedFraming, "failed to read snapshot header");
  }
  if (hdr.magic != kMkbMagic) {
    return MkbResult<std::vector<std::uint8_t>>::fail(
        MkbError::InvalidMagic, "bad MKB snapshot magic");
  }
  if (hdr.format_major != kMkbFormatVersionMajor) {
    return MkbResult<std::vector<std::uint8_t>>::fail(
        MkbError::UnsupportedVersion, "unsupported MKB format major version");
  }
  if (hdr.payload_size != r.remaining()) {
    return MkbResult<std::vector<std::uint8_t>>::fail(
        MkbError::CorruptedFraming, "payload length mismatch");
  }
  std::vector<std::uint8_t> payload(static_cast<std::size_t>(hdr.payload_size));
  if (!payload.empty()) {
    std::memcpy(payload.data(), blob.data() + r.pos(), payload.size());
  }
  const Sha256Digest actual = sha256_bytes(payload);
  if (actual != hdr.payload_sha256) {
    return MkbResult<std::vector<std::uint8_t>>::fail(
        MkbError::ChecksumMismatch, "snapshot SHA-256 verification failed");
  }
  if (out_header) *out_header = hdr;
  return MkbResult<std::vector<std::uint8_t>>::success(std::move(payload));
}

}  // namespace redqueen::mkb
