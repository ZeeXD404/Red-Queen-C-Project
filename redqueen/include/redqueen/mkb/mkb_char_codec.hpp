#pragma once

#include "redqueen/mkb/mkb_bitstream.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace redqueen::mkb {

// Binary character encoding strategies compared experimentally in Phase 1.
enum class CharEncodingScheme : std::uint8_t {
  Fixed21 = 0,               // Fixed 21-bit Unicode codepoint identity (covers U+0000..U+10FFFF)
  VariableVarint = 1,        // 7-bit LEB128 continuation-framed codepoint identity
  PrefixFreeTiered = 2,      // Prefix-free tiered code (7b core / 9b ASCII / 14b Latin+Intl / 20b BMP / 25b Supp)
  HierarchicalNamespace = 3  // Explicit namespace prefix + local code (prefix-free & class-structured)
};

const char* char_encoding_scheme_name(CharEncodingScheme s) noexcept;

// High-level Unicode character namespace for MKB identity isolation.
enum class CharNamespace : std::uint8_t {
  CoreLatinLetter = 0,   // A-Z, a-z
  ExtendedLetter = 1,    // Accented Latin, Greek, Cyrillic, Arabic, Hebrew, Devanagari, CJK, Kana, Hangul, ...
  Digit = 2,             // ASCII 0-9 + Unicode decimal digits (Arabic-Indic, Devanagari, Fullwidth, ...)
  Punctuation = 3,       // .,!?;:'"-()[]{}...
  MathOrLogicOp = 4,     // + - * / = < > ^ & | ~ ¬ ∧ ∨ ∀ ∃ ∑ √ ≤ ≥ ≠ ...
  CurrencyOrSymbol = 5,  // $ € £ ¥ ¢ Rp-style, © ® ™ ° § ...
  WhitespaceControl = 6, // space, tab, LF, CR, control/separators
  CombiningMark = 7,     // U+0300..U+036F etc.
  Supplementary = 8,     // U+10000..U+10FFFF (emoji, historic scripts, math alphanum)
  Other = 9
};

const char* char_namespace_name(CharNamespace ns) noexcept;

enum class CharClass : std::uint8_t {
  UpperLetter = 0,
  LowerLetter = 1,
  OtherLetter = 2,
  DecimalDigit = 3,
  OtherDigit = 4,
  Punctuation = 5,
  MathOperator = 6,
  LogicOperator = 7,
  Currency = 8,
  Symbol = 9,
  Whitespace = 10,
  Control = 11,
  CombiningMark = 12,
  Other = 13
};

// Versioned binary character identity record.
struct CharIdentityRecord {
  std::uint32_t char_id = 0;       // Stable unique MKB character ID (schema-scoped, monotonic)
  char32_t codepoint = 0;          // Canonical Unicode scalar value
  CharNamespace ns = CharNamespace::Other;
  CharClass char_class = CharClass::Other;
  std::uint16_t schema_version = kMkbSchemaVersion;
  std::int8_t digit_numeric_value = -1;  // 0..9 for decimal digits, else -1
  std::uint64_t code_bits = 0;           // Precomputed deterministic bit code (PrefixFreeTiered)
  std::uint8_t code_bit_len = 0;
};

// Encoded binary word / sentence sequence (strictly lexical — distinct from concept identity).
struct BinaryTextSequence {
  CharEncodingScheme scheme = CharEncodingScheme::PrefixFreeTiered;
  std::uint16_t schema_version = kMkbSchemaVersion;
  std::size_t char_count = 0;
  std::size_t bit_count = 0;
  std::vector<std::uint8_t> bits;  // Packed MSB-first bitstream

  std::string to_bitstring(std::size_t max_bits = 0) const;
  std::size_t byte_size() const noexcept { return bits.size(); }
  std::vector<std::uint8_t> serialize() const;
  static MkbResult<BinaryTextSequence> deserialize(const std::vector<std::uint8_t>& blob);
};

// UTF-8 & Unicode normalization utilities (self-contained C++20, no external ICU dependency).
MkbResult<std::vector<char32_t>> utf8_decode(std::string_view utf8);
MkbResult<std::string> utf8_encode(const std::vector<char32_t>& codepoints);
bool is_valid_unicode_scalar(char32_t cp) noexcept;

// Canonical normalization supporting:
// - NFC composition for common combining sequences (e.g., e + U+0301 -> é)
// - Optional compatibility folding (fullwidth ASCII/digits, compatibility spaces, math digits)
std::vector<char32_t> normalize_unicode(const std::vector<char32_t>& cps,
                                        bool compatibility_fold = false);

CharClass classify_codepoint(char32_t cp) noexcept;
CharNamespace namespace_of_codepoint(char32_t cp) noexcept;
std::int8_t decimal_digit_value(char32_t cp) noexcept;  // Returns 0..9 or -1

// Low-level deterministic codepoint <-> binary encoding under any of the 4 schemes.
MkbStatus encode_codepoints_to_bits(const std::vector<char32_t>& cps,
                                    CharEncodingScheme scheme,
                                    BinaryTextSequence& out);

MkbResult<std::vector<char32_t>> decode_bits_to_codepoints(const BinaryTextSequence& seq);

// High-level text <-> binary word/sentence construction (UTF-8 + optional NFC normalization).
MkbResult<BinaryTextSequence> encode_text_binary(std::string_view utf8,
                                                 CharEncodingScheme scheme = CharEncodingScheme::PrefixFreeTiered,
                                                 bool normalize_nfc = true,
                                                 bool compatibility_fold = false);

MkbResult<std::string> decode_binary_text(const BinaryTextSequence& seq);

// Stable, versioned Character Identity Registry with collision detection.
// Separates allocated internal character identity IDs from raw Unicode codepoints.
class CharacterRegistry {
 public:
  CharacterRegistry();

  // Pre-seeds core ASCII + common punctuation/operators/whitespace deterministically (schema v1).
  void seed_core_v1();

  // Allocates or returns existing unique character identity for a Unicode scalar value.
  // Returns CollisionDetected if a custom fixed_id conflicts with a different codepoint.
  MkbResult<std::uint32_t> register_char(char32_t cp,
                                         std::uint32_t optional_fixed_id = 0,
                                         bool check_collision = true);

  // Registers every character in a UTF-8 string and encodes as a sequence of stable char_ids.
  MkbResult<std::vector<std::uint32_t>> encode_word_ids(std::string_view utf8,
                                                        bool normalize_nfc = true,
                                                        bool compatibility_fold = false);

  MkbResult<std::string> decode_word_ids(const std::vector<std::uint32_t>& ids) const;

  // Deterministic framed binary encoding of a word/sentence using stable char_ids.
  MkbResult<BinaryTextSequence> encode_word_binary(
      std::string_view utf8,
      CharEncodingScheme scheme = CharEncodingScheme::PrefixFreeTiered,
      bool normalize_nfc = true,
      bool compatibility_fold = false);

  MkbResult<std::string> decode_word_binary(const BinaryTextSequence& seq) const;

  const CharIdentityRecord* find_by_codepoint(char32_t cp) const noexcept;
  const CharIdentityRecord* find_by_id(std::uint32_t char_id) const noexcept;

  std::size_t size() const noexcept { return by_id_.size(); }
  std::uint16_t schema_version() const noexcept { return schema_version_; }
  std::uint64_t collision_count() const noexcept { return collisions_; }

  // Schema evolution: bumps version while keeping ALL previously assigned char_ids immutable.
  void bump_schema_version() noexcept { ++schema_version_; }

  std::vector<std::uint8_t> serialize() const;
  static MkbResult<CharacterRegistry> deserialize(const std::vector<std::uint8_t>& blob);

 private:
  std::uint16_t schema_version_ = kMkbSchemaVersion;
  std::uint32_t next_id_ = 1;
  std::uint64_t collisions_ = 0;
  std::unordered_map<char32_t, std::uint32_t> cp_to_id_;
  std::unordered_map<std::uint32_t, CharIdentityRecord> by_id_;
};

// Returns prefix-free bitcode (code, bit_len) for a single codepoint under PrefixFreeTiered.
void prefix_free_code_for_cp(char32_t cp, std::uint64_t& out_code, std::uint8_t& out_len) noexcept;

// Helper computing estimated overhead of the character registry itself.
std::size_t estimate_char_registry_ram_bytes(const CharacterRegistry& reg) noexcept;

}  // namespace redqueen::mkb
