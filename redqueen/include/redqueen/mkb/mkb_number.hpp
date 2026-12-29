#pragma once

#include "redqueen/mkb/mkb_bitstream.hpp"
#include "redqueen/mkb/mkb_char_codec.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace redqueen::mkb {

// Arbitrary-precision signed integer (exact base-10^9 limbs, zero floating-point loss).
class BigInt {
 public:
  BigInt() = default;
  explicit BigInt(std::int64_t v);

  static MkbResult<BigInt> from_decimal_string(std::string_view s);
  std::string to_decimal_string() const;

  bool is_zero() const noexcept { return limbs_.empty(); }
  bool is_negative() const noexcept { return neg_ && !limbs_.empty(); }
  std::size_t limb_count() const noexcept { return limbs_.size(); }

  BigInt abs() const;
  BigInt negated() const;

  // Returns -1 if *this < other, 0 if equal, +1 if *this > other.
  int compare(const BigInt& other) const noexcept;
  int compare_abs(const BigInt& other) const noexcept;

  static BigInt add(const BigInt& a, const BigInt& b);
  static BigInt sub(const BigInt& a, const BigInt& b);
  static BigInt mul(const BigInt& a, const BigInt& b);
  static MkbResult<std::pair<BigInt, BigInt>> divmod(const BigInt& a, const BigInt& b);
  static BigInt gcd(BigInt a, BigInt b);

  static BigInt pow10(std::uint32_t exp);

  std::vector<std::uint8_t> serialize() const;
  static MkbResult<BigInt> deserialize(BinaryReader& r);

  bool operator==(const BigInt& o) const noexcept { return compare(o) == 0; }
  bool operator!=(const BigInt& o) const noexcept { return compare(o) != 0; }

  // Safe checked conversion to int64_t (returns NumericOverflow if out of range).
  MkbResult<std::int64_t> to_i64() const noexcept;
  double to_double() const noexcept;

  std::size_t estimated_ram_bytes() const noexcept {
    return sizeof(BigInt) + limbs_.capacity() * sizeof(std::uint32_t);
  }

 private:
  static constexpr std::uint32_t kBase = 1000000000U;  // 10^9
  void trim() noexcept;
  static BigInt add_abs(const BigInt& a, const BigInt& b);
  static BigInt sub_abs(const BigInt& a, const BigInt& b);  // assumes |a| >= |b|

  bool neg_ = false;
  std::vector<std::uint32_t> limbs_;  // little-endian base-10^9
};

enum class NumericKind : std::uint8_t {
  Integer = 0,   // Exact arbitrary-precision signed integer
  Decimal = 1,   // Exact mantissa * 10^(-scale), scale >= 0
  Rational = 2   // Exact reduced numerator / denominator, denominator > 0
};

// Numeric VALUE representation (strictly distinct from lexical BinaryDigitSequence).
struct BinaryNumericValue {
  NumericKind kind = NumericKind::Integer;
  BigInt mantissa;      // Value for Integer, scaled mantissa for Decimal, numerator for Rational
  std::uint32_t scale = 0;  // Decimal places for Decimal
  BigInt denominator = BigInt(1);  // Strictly positive for Rational

  static BinaryNumericValue from_i64(std::int64_t v);
  static BinaryNumericValue from_bigint(BigInt v);
  static MkbResult<BinaryNumericValue> from_decimal(BigInt mantissa, std::uint32_t scale);
  static MkbResult<BinaryNumericValue> from_rational(BigInt num, BigInt den);
  static MkbResult<BinaryNumericValue> parse_text(std::string_view text);

  // Exact arithmetic promoting cleanly across Integer / Decimal / Rational.
  static MkbResult<BinaryNumericValue> add(const BinaryNumericValue& a, const BinaryNumericValue& b);
  static MkbResult<BinaryNumericValue> sub(const BinaryNumericValue& a, const BinaryNumericValue& b);
  static MkbResult<BinaryNumericValue> mul(const BinaryNumericValue& a, const BinaryNumericValue& b);
  static MkbResult<BinaryNumericValue> div(const BinaryNumericValue& a, const BinaryNumericValue& b,
                                           std::uint32_t decimal_precision = 18);
  BinaryNumericValue negated() const;
  int compare(const BinaryNumericValue& other) const;

  std::string to_canonical_string() const;
  double to_double() const noexcept;

  std::vector<std::uint8_t> serialize() const;
  static MkbResult<BinaryNumericValue> deserialize(BinaryReader& r);
  static MkbResult<BinaryNumericValue> deserialize(const std::vector<std::uint8_t>& blob);

  std::size_t estimated_ram_bytes() const noexcept {
    return sizeof(BinaryNumericValue) + mantissa.estimated_ram_bytes() + denominator.estimated_ram_bytes();
  }
};

// Separated lexical digit representation using unique MKB character identities.
struct BinaryDigitRepresentation {
  std::vector<std::uint32_t> char_ids;  // Sign, digits, optional '.' or '/', in CharacterRegistry IDs
  BinaryTextSequence bit_sequence;      // Packed binary encoding of the lexical digits
};

// Encodes numeric text (e.g. "-125.75", "1/3", "٩٨٧") into BOTH:
//   (1) Lexical BinaryDigitRepresentation (preserving exact script digit identities)
//   (2) Numeric BinaryNumericValue (exact arithmetic representation)
MkbResult<std::pair<BinaryDigitRepresentation, BinaryNumericValue>> encode_dual_number(
    std::string_view text,
    CharacterRegistry& reg,
    CharEncodingScheme scheme = CharEncodingScheme::PrefixFreeTiered);

// Converts a lexical BinaryDigitRepresentation back into an exact BinaryNumericValue.
MkbResult<BinaryNumericValue> digit_representation_to_value(
    const BinaryDigitRepresentation& digits,
    const CharacterRegistry& reg);

// Renders a BinaryNumericValue back into a BinaryDigitRepresentation using registry digit IDs.
MkbResult<BinaryDigitRepresentation> value_to_digit_representation(
    const BinaryNumericValue& val,
    CharacterRegistry& reg,
    CharEncodingScheme scheme = CharEncodingScheme::PrefixFreeTiered);

}  // namespace redqueen::mkb
