#include "redqueen/mkb/mkb_char_codec.hpp"

#include <algorithm>
#include <array>
#include <utility>

namespace redqueen::mkb {

const char* char_encoding_scheme_name(CharEncodingScheme s) noexcept {
  switch (s) {
    case CharEncodingScheme::Fixed21: return "Fixed21";
    case CharEncodingScheme::VariableVarint: return "VariableVarint";
    case CharEncodingScheme::PrefixFreeTiered: return "PrefixFreeTiered";
    case CharEncodingScheme::HierarchicalNamespace: return "HierarchicalNamespace";
  }
  return "Unknown";
}

const char* char_namespace_name(CharNamespace ns) noexcept {
  switch (ns) {
    case CharNamespace::CoreLatinLetter: return "CoreLatinLetter";
    case CharNamespace::ExtendedLetter: return "ExtendedLetter";
    case CharNamespace::Digit: return "Digit";
    case CharNamespace::Punctuation: return "Punctuation";
    case CharNamespace::MathOrLogicOp: return "MathOrLogicOp";
    case CharNamespace::CurrencyOrSymbol: return "CurrencyOrSymbol";
    case CharNamespace::WhitespaceControl: return "WhitespaceControl";
    case CharNamespace::CombiningMark: return "CombiningMark";
    case CharNamespace::Supplementary: return "Supplementary";
    case CharNamespace::Other: return "Other";
  }
  return "Other";
}

bool is_valid_unicode_scalar(char32_t cp) noexcept {
  if (cp > 0x10FFFFU) return false;
  if (cp >= 0xD800U && cp <= 0xDFFFU) return false;
  return true;
}

MkbResult<std::vector<char32_t>> utf8_decode(std::string_view utf8) {
  std::vector<char32_t> out;
  out.reserve(utf8.size());
  const auto* p = reinterpret_cast<const std::uint8_t*>(utf8.data());
  const std::size_t n = utf8.size();
  std::size_t i = 0;
  while (i < n) {
    const std::uint8_t b0 = p[i];
    if (b0 < 0x80U) {
      out.push_back(static_cast<char32_t>(b0));
      ++i;
    } else if ((b0 & 0xE0U) == 0xC0U) {
      if (i + 1 >= n) return MkbResult<std::vector<char32_t>>::fail(MkbError::InvalidUtf8, "truncated 2-byte");
      const std::uint8_t b1 = p[i + 1];
      if ((b1 & 0xC0U) != 0x80U) return MkbResult<std::vector<char32_t>>::fail(MkbError::InvalidUtf8, "bad cont 2-byte");
      const char32_t cp = (static_cast<char32_t>(b0 & 0x1FU) << 6) | static_cast<char32_t>(b1 & 0x3FU);
      if (cp < 0x80U) return MkbResult<std::vector<char32_t>>::fail(MkbError::InvalidUtf8, "overlong 2-byte");
      out.push_back(cp);
      i += 2;
    } else if ((b0 & 0xF0U) == 0xE0U) {
      if (i + 2 >= n) return MkbResult<std::vector<char32_t>>::fail(MkbError::InvalidUtf8, "truncated 3-byte");
      const std::uint8_t b1 = p[i + 1], b2 = p[i + 2];
      if ((b1 & 0xC0U) != 0x80U || (b2 & 0xC0U) != 0x80U) {
        return MkbResult<std::vector<char32_t>>::fail(MkbError::InvalidUtf8, "bad cont 3-byte");
      }
      const char32_t cp = (static_cast<char32_t>(b0 & 0x0FU) << 12) |
                          (static_cast<char32_t>(b1 & 0x3FU) << 6) |
                          static_cast<char32_t>(b2 & 0x3FU);
      if (cp < 0x800U || (cp >= 0xD800U && cp <= 0xDFFFU)) {
        return MkbResult<std::vector<char32_t>>::fail(MkbError::InvalidUtf8, "invalid 3-byte scalar");
      }
      out.push_back(cp);
      i += 3;
    } else if ((b0 & 0xF8U) == 0xF0U) {
      if (i + 3 >= n) return MkbResult<std::vector<char32_t>>::fail(MkbError::InvalidUtf8, "truncated 4-byte");
      const std::uint8_t b1 = p[i + 1], b2 = p[i + 2], b3 = p[i + 3];
      if ((b1 & 0xC0U) != 0x80U || (b2 & 0xC0U) != 0x80U || (b3 & 0xC0U) != 0x80U) {
        return MkbResult<std::vector<char32_t>>::fail(MkbError::InvalidUtf8, "bad cont 4-byte");
      }
      const char32_t cp = (static_cast<char32_t>(b0 & 0x07U) << 18) |
                          (static_cast<char32_t>(b1 & 0x3FU) << 12) |
                          (static_cast<char32_t>(b2 & 0x3FU) << 6) |
                          static_cast<char32_t>(b3 & 0x3FU);
      if (cp < 0x10000U || cp > 0x10FFFFU) {
        return MkbResult<std::vector<char32_t>>::fail(MkbError::InvalidUtf8, "invalid 4-byte scalar");
      }
      out.push_back(cp);
      i += 4;
    } else {
      return MkbResult<std::vector<char32_t>>::fail(MkbError::InvalidUtf8, "invalid leading byte");
    }
  }
  return MkbResult<std::vector<char32_t>>::success(std::move(out));
}

MkbResult<std::string> utf8_encode(const std::vector<char32_t>& codepoints) {
  std::string out;
  out.reserve(codepoints.size());
  for (char32_t cp : codepoints) {
    if (!is_valid_unicode_scalar(cp)) {
      return MkbResult<std::string>::fail(MkbError::InvalidCodepoint, "non-scalar codepoint");
    }
    if (cp < 0x80U) {
      out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800U) {
      out.push_back(static_cast<char>(0xC0U | (cp >> 6)));
      out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else if (cp < 0x10000U) {
      out.push_back(static_cast<char>(0xE0U | (cp >> 12)));
      out.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
      out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else {
      out.push_back(static_cast<char>(0xF0U | (cp >> 18)));
      out.push_back(static_cast<char>(0x80U | ((cp >> 12) & 0x3FU)));
      out.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
      out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    }
  }
  return MkbResult<std::string>::success(std::move(out));
}

namespace {

struct ComposePair {
  char32_t base;
  char32_t comb;
  char32_t composed;
};

// Focused deterministic NFC table covering Latin-1/Extended-A common accented sequences.
constexpr std::array<ComposePair, 44> kNfcPairs = {{
    {'A', 0x0300, 0x00C0}, {'A', 0x0301, 0x00C1}, {'A', 0x0302, 0x00C2}, {'A', 0x0303, 0x00C3},
    {'A', 0x0308, 0x00C4}, {'A', 0x030A, 0x00C5}, {'C', 0x0327, 0x00C7},
    {'E', 0x0300, 0x00C8}, {'E', 0x0301, 0x00C9}, {'E', 0x0302, 0x00CA}, {'E', 0x0308, 0x00CB},
    {'I', 0x0300, 0x00CC}, {'I', 0x0301, 0x00CD}, {'I', 0x0302, 0x00CE}, {'I', 0x0308, 0x00CF},
    {'N', 0x0303, 0x00D1}, {'O', 0x0300, 0x00D2}, {'O', 0x0301, 0x00D3}, {'O', 0x0302, 0x00D4},
    {'O', 0x0303, 0x00D5}, {'O', 0x0308, 0x00D6}, {'U', 0x0300, 0x00D9}, {'U', 0x0301, 0x00DA},
    {'U', 0x0302, 0x00DB}, {'U', 0x0308, 0x00DC}, {'Y', 0x0301, 0x00DD},
    {'a', 0x0300, 0x00E0}, {'a', 0x0301, 0x00E1}, {'a', 0x0302, 0x00E2}, {'a', 0x0303, 0x00E3},
    {'a', 0x0308, 0x00E4}, {'a', 0x030A, 0x00E5}, {'c', 0x0327, 0x00E7},
    {'e', 0x0300, 0x00E8}, {'e', 0x0301, 0x00E9}, {'e', 0x0302, 0x00EA}, {'e', 0x0308, 0x00EB},
    {'i', 0x0300, 0x00EC}, {'i', 0x0301, 0x00ED}, {'i', 0x0302, 0x00EE}, {'i', 0x0308, 0x00EF},
    {'n', 0x0303, 0x00F1}, {'o', 0x0301, 0x00F3}, {'u', 0x0301, 0x00FA}
}};

char32_t compose_pair(char32_t base, char32_t comb) noexcept {
  for (const auto& p : kNfcPairs) {
    if (p.base == base && p.comb == comb) return p.composed;
  }
  // Additional vowel/tilde/umlaut forms outside the primary table.
  if (base == 'o' && comb == 0x0300) return 0x00F2;
  if (base == 'o' && comb == 0x0302) return 0x00F4;
  if (base == 'o' && comb == 0x0303) return 0x00F5;
  if (base == 'o' && comb == 0x0308) return 0x00F6;
  if (base == 'u' && comb == 0x0300) return 0x00F9;
  if (base == 'u' && comb == 0x0302) return 0x00FB;
  if (base == 'u' && comb == 0x0308) return 0x00FC;
  if (base == 'y' && comb == 0x0301) return 0x00FD;
  if (base == 'y' && comb == 0x0308) return 0x00FF;
  return 0;
}

char32_t compat_fold_cp(char32_t cp) noexcept {
  // Fullwidth ASCII forms (U+FF01..U+FF5E -> U+0021..U+007E)
  if (cp >= 0xFF01U && cp <= 0xFF5EU) return cp - 0xFEE0U;
  // Ideographic space & NBSP -> ASCII space
  if (cp == 0x3000U || cp == 0x00A0U || cp == 0x2007U || cp == 0x202FU) return 0x0020U;
  // Unicode minus sign -> ASCII hyphen-minus
  if (cp == 0x2212U) return 0x002DU;
  return cp;
}

// Frequent 64-character tier for PrefixFreeTiered (1-bit '0' prefix + 6-bit index = 7 bits).
constexpr std::array<char32_t, 64> kCoreTier64 = {
    ' ', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O',
    'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', 'a', 'b', 'c', 'd', 'e',
    'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p', 'q', 'r', 's', 't', 'u',
    'v', 'w', 'x', 'y', 'z', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '.'
};

int core_tier_index(char32_t cp) noexcept {
  if (cp == ' ') return 0;
  if (cp >= 'A' && cp <= 'Z') return 1 + static_cast<int>(cp - 'A');
  if (cp >= 'a' && cp <= 'z') return 27 + static_cast<int>(cp - 'a');
  if (cp >= '0' && cp <= '9') return 53 + static_cast<int>(cp - '0');
  if (cp == '.') return 63;
  return -1;
}

}  // namespace

std::vector<char32_t> normalize_unicode(const std::vector<char32_t>& cps,
                                        bool compatibility_fold) {
  std::vector<char32_t> out;
  out.reserve(cps.size());
  for (char32_t raw : cps) {
    const char32_t cp = compatibility_fold ? compat_fold_cp(raw) : raw;
    if (!out.empty() && cp >= 0x0300U && cp <= 0x036FU) {
      const char32_t merged = compose_pair(out.back(), cp);
      if (merged != 0) {
        out.back() = merged;
        continue;
      }
    }
    out.push_back(cp);
  }
  return out;
}

std::int8_t decimal_digit_value(char32_t cp) noexcept {
  if (cp >= '0' && cp <= '9') return static_cast<std::int8_t>(cp - '0');
  if (cp >= 0x0660U && cp <= 0x0669U) return static_cast<std::int8_t>(cp - 0x0660U);  // Arabic-Indic
  if (cp >= 0x06F0U && cp <= 0x06F9U) return static_cast<std::int8_t>(cp - 0x06F0U);  // Extended Arabic-Indic
  if (cp >= 0x0966U && cp <= 0x096FU) return static_cast<std::int8_t>(cp - 0x0966U);  // Devanagari
  if (cp >= 0x0E50U && cp <= 0x0E59U) return static_cast<std::int8_t>(cp - 0x0E50U);  // Thai
  if (cp >= 0xFF10U && cp <= 0xFF19U) return static_cast<std::int8_t>(cp - 0xFF10U);  // Fullwidth
  return -1;
}

CharClass classify_codepoint(char32_t cp) noexcept {
  if (cp >= 'A' && cp <= 'Z') return CharClass::UpperLetter;
  if (cp >= 'a' && cp <= 'z') return CharClass::LowerLetter;
  if (decimal_digit_value(cp) >= 0) return CharClass::DecimalDigit;
  if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v' ||
      cp == 0x00A0U || cp == 0x3000U || cp == 0x2009U || cp == 0x202FU) {
    return CharClass::Whitespace;
  }
  if (cp < 0x20U || (cp >= 0x7FU && cp <= 0x9FU)) return CharClass::Control;
  if (cp >= 0x0300U && cp <= 0x036FU) return CharClass::CombiningMark;
  if (cp == '$' || cp == 0x00A2U || cp == 0x00A3U || cp == 0x00A4U || cp == 0x00A5U ||
      cp == 0x20ACU || cp == 0x20B9U || cp == 0x20A9U || cp == 0x20B1U || cp == 0x20BDU) {
    return CharClass::Currency;
  }
  if (cp == '+' || cp == '-' || cp == '*' || cp == '/' || cp == '=' || cp == '<' ||
      cp == '>' || cp == '%' || cp == 0x00B1U || cp == 0x00D7U || cp == 0x00F7U ||
      cp == 0x2212U || (cp >= 0x2200U && cp <= 0x22FFU)) {
    // Distinguish pure logic symbols inside U+2200..U+22FF.
    if (cp == 0x2200U || cp == 0x2203U || cp == 0x2204U || cp == 0x2227U || cp == 0x2228U ||
        cp == 0x2260U || cp == 0x2261U || cp == 0x22A2U || cp == 0x22A8U || cp == 0x22BBU) {
      return CharClass::LogicOperator;
    }
    return CharClass::MathOperator;
  }
  if (cp == '&' || cp == '|' || cp == '!' || cp == '~' || cp == '^' ||
      cp == 0x00ACU || cp == 0x2192U || cp == 0x2194U || cp == 0x21D2U || cp == 0x21D4U) {
    return CharClass::LogicOperator;
  }
  if ((cp >= 0x21U && cp <= 0x2FU) || (cp >= 0x3AU && cp <= 0x40U) ||
      (cp >= 0x5BU && cp <= 0x60U) || (cp >= 0x7BU && cp <= 0x7EU) ||
      (cp >= 0x2000U && cp <= 0x206FU) || (cp >= 0x3001U && cp <= 0x303FU)) {
    return CharClass::Punctuation;
  }
  if (cp == 0x00B2U || cp == 0x00B3U || cp == 0x00B9U || (cp >= 0x2150U && cp <= 0x218FU)) {
    return CharClass::OtherDigit;
  }
  if ((cp >= 0x00C0U && cp <= 0x024FU) || (cp >= 0x0370U && cp <= 0x052FU) ||
      (cp >= 0x0590U && cp <= 0x06FFU) || (cp >= 0x0900U && cp <= 0x0DFFU) ||
      (cp >= 0x0E00U && cp <= 0x0E7FU) || (cp >= 0x3040U && cp <= 0x30FFU) ||
      (cp >= 0x4E00U && cp <= 0x9FFFU) || (cp >= 0xAC00U && cp <= 0xD7AFU) ||
      (cp >= 0x1E00U && cp <= 0x1EFFU)) {
    return CharClass::OtherLetter;
  }
  if ((cp >= 0x00A1U && cp <= 0x00BFU) || (cp >= 0x2300U && cp <= 0x27BFU) ||
      (cp >= 0x1F300U && cp <= 0x1FAFFU)) {
    return CharClass::Symbol;
  }
  return CharClass::Other;
}

CharNamespace namespace_of_codepoint(char32_t cp) noexcept {
  if (cp > 0xFFFFU) return CharNamespace::Supplementary;
  const CharClass cc = classify_codepoint(cp);
  switch (cc) {
    case CharClass::UpperLetter:
    case CharClass::LowerLetter:
      return CharNamespace::CoreLatinLetter;
    case CharClass::OtherLetter:
      return CharNamespace::ExtendedLetter;
    case CharClass::DecimalDigit:
    case CharClass::OtherDigit:
      return CharNamespace::Digit;
    case CharClass::Punctuation:
      return CharNamespace::Punctuation;
    case CharClass::MathOperator:
    case CharClass::LogicOperator:
      return CharNamespace::MathOrLogicOp;
    case CharClass::Currency:
    case CharClass::Symbol:
      return CharNamespace::CurrencyOrSymbol;
    case CharClass::Whitespace:
    case CharClass::Control:
      return CharNamespace::WhitespaceControl;
    case CharClass::CombiningMark:
      return CharNamespace::CombiningMark;
    case CharClass::Other:
      return CharNamespace::Other;
  }
  return CharNamespace::Other;
}

void prefix_free_code_for_cp(char32_t cp, std::uint64_t& out_code, std::uint8_t& out_len) noexcept {
  const int core = core_tier_index(cp);
  if (core >= 0) {
    // '0' + 6 bits = 7 bits
    out_code = static_cast<std::uint64_t>(core);
    out_len = 7;
    return;
  }
  if (cp < 0x80U) {
    // '10' + 7 bits = 9 bits
    out_code = (0b10ULL << 7) | static_cast<std::uint64_t>(cp);
    out_len = 9;
    return;
  }
  if (cp < 0x800U) {
    // '110' + 11 bits = 14 bits
    out_code = (0b110ULL << 11) | static_cast<std::uint64_t>(cp);
    out_len = 14;
    return;
  }
  if (cp < 0x10000U) {
    // '1110' + 16 bits = 20 bits
    out_code = (0b1110ULL << 16) | static_cast<std::uint64_t>(cp);
    out_len = 20;
    return;
  }
  // '1111' + 21 bits = 25 bits
  out_code = (0b1111ULL << 21) | static_cast<std::uint64_t>(cp & 0x1FFFFFU);
  out_len = 25;
}

std::string BinaryTextSequence::to_bitstring(std::size_t max_bits) const {
  const std::size_t n = (max_bits > 0 && max_bits < bit_count) ? max_bits : bit_count;
  std::string out;
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t byte_idx = i >> 3;
    const std::size_t bit_in_byte = 7U - (i & 7U);
    out.push_back((((bits[byte_idx] >> bit_in_byte) & 1U) != 0U) ? '1' : '0');
  }
  return out;
}

std::vector<std::uint8_t> BinaryTextSequence::serialize() const {
  BinaryWriter w;
  w.write_u8(static_cast<std::uint8_t>(scheme));
  w.write_u16(schema_version);
  w.write_varuint(static_cast<std::uint64_t>(char_count));
  w.write_varuint(static_cast<std::uint64_t>(bit_count));
  w.write_bytes(bits);
  return w.take();
}

MkbResult<BinaryTextSequence> BinaryTextSequence::deserialize(const std::vector<std::uint8_t>& blob) {
  BinaryReader r(blob);
  std::uint8_t s = 0;
  std::uint16_t ver = 0;
  std::uint64_t cc = 0, bc = 0;
  std::vector<std::uint8_t> data;
  if (!r.read_u8(s) || !r.read_u16(ver) || !r.read_varuint(cc) || !r.read_varuint(bc) ||
      !r.read_bytes(data)) {
    return MkbResult<BinaryTextSequence>::fail(MkbError::CorruptedFraming, "bad BinaryTextSequence");
  }
  if (s > static_cast<std::uint8_t>(CharEncodingScheme::HierarchicalNamespace)) {
    return MkbResult<BinaryTextSequence>::fail(MkbError::InvalidArgument, "unknown scheme");
  }
  if ((bc + 7) / 8 > data.size()) {
    return MkbResult<BinaryTextSequence>::fail(MkbError::CorruptedFraming, "bit_count exceeds bytes");
  }
  BinaryTextSequence seq;
  seq.scheme = static_cast<CharEncodingScheme>(s);
  seq.schema_version = ver;
  seq.char_count = static_cast<std::size_t>(cc);
  seq.bit_count = static_cast<std::size_t>(bc);
  seq.bits = std::move(data);
  return MkbResult<BinaryTextSequence>::success(std::move(seq));
}

MkbStatus encode_codepoints_to_bits(const std::vector<char32_t>& cps,
                                    CharEncodingScheme scheme,
                                    BinaryTextSequence& out) {
  BitWriter bw;
  bw.reserve_bits(cps.size() * 8);
  for (char32_t cp : cps) {
    if (!is_valid_unicode_scalar(cp)) {
      return MkbStatus::fail(MkbError::InvalidCodepoint, "invalid scalar value");
    }
    switch (scheme) {
      case CharEncodingScheme::Fixed21: {
        bw.write_bits(static_cast<std::uint64_t>(cp), 21);
        break;
      }
      case CharEncodingScheme::VariableVarint: {
        std::uint64_t v = static_cast<std::uint64_t>(cp);
        do {
          std::uint8_t b = static_cast<std::uint8_t>(v & 0x7FU);
          v >>= 7;
          if (v != 0) b |= 0x80U;
          bw.write_bits(b, 8);
        } while (v != 0);
        break;
      }
      case CharEncodingScheme::PrefixFreeTiered: {
        std::uint64_t code = 0;
        std::uint8_t len = 0;
        prefix_free_code_for_cp(cp, code, len);
        bw.write_bits(code, len);
        break;
      }
      case CharEncodingScheme::HierarchicalNamespace: {
        // Explicit namespace-tagged prefix-free encoding separating character classes.
        const CharNamespace ns = namespace_of_codepoint(cp);
        if (ns == CharNamespace::CoreLatinLetter) {
          // 00 + 6-bit local offset (0..25 A-Z, 26..51 a-z) = 8 bits
          const std::uint64_t local = (cp <= 'Z') ? (cp - 'A') : (26U + (cp - 'a'));
          bw.write_bits(0b00ULL, 2);
          bw.write_bits(local, 6);
        } else if (ns == CharNamespace::Digit && cp >= '0' && cp <= '9') {
          // 010 + 4-bit digit = 7 bits
          bw.write_bits(0b010ULL, 3);
          bw.write_bits(cp - '0', 4);
        } else if (ns == CharNamespace::WhitespaceControl && cp < 0x80U) {
          // 011 + 7-bit control/ws = 10 bits
          bw.write_bits(0b011ULL, 3);
          bw.write_bits(cp, 7);
        } else if (ns == CharNamespace::Punctuation && cp < 0x80U) {
          // 100 + 7-bit ASCII punct = 10 bits
          bw.write_bits(0b100ULL, 3);
          bw.write_bits(cp, 7);
        } else if (ns == CharNamespace::MathOrLogicOp && cp < 0x80U) {
          // 101 + 7-bit ASCII op = 10 bits
          bw.write_bits(0b101ULL, 3);
          bw.write_bits(cp, 7);
        } else if (cp < 0x10000U) {
          // 110 + 4-bit namespace + 16-bit BMP scalar = 23 bits
          bw.write_bits(0b110ULL, 3);
          bw.write_bits(static_cast<std::uint64_t>(ns), 4);
          bw.write_bits(cp, 16);
        } else {
          // 111 + 4-bit namespace + 21-bit supplementary scalar = 28 bits
          bw.write_bits(0b111ULL, 3);
          bw.write_bits(static_cast<std::uint64_t>(ns), 4);
          bw.write_bits(cp, 21);
        }
        break;
      }
    }
  }
  out.scheme = scheme;
  out.schema_version = kMkbSchemaVersion;
  out.char_count = cps.size();
  out.bit_count = bw.bit_count();
  out.bits = bw.take_bytes();
  return MkbStatus::success();
}

MkbResult<std::vector<char32_t>> decode_bits_to_codepoints(const BinaryTextSequence& seq) {
  BitReader br(seq.bits, seq.bit_count);
  std::vector<char32_t> out;
  out.reserve(seq.char_count);

  for (std::size_t idx = 0; idx < seq.char_count; ++idx) {
    char32_t cp = 0;
    switch (seq.scheme) {
      case CharEncodingScheme::Fixed21: {
        std::uint64_t v = 0;
        if (!br.read_bits(21, v)) {
          return MkbResult<std::vector<char32_t>>::fail(MkbError::UnexpectedEof, "Fixed21 truncated");
        }
        cp = static_cast<char32_t>(v);
        break;
      }
      case CharEncodingScheme::VariableVarint: {
        std::uint64_t v = 0;
        int shift = 0;
        while (true) {
          std::uint64_t b = 0;
          if (!br.read_bits(8, b)) {
            return MkbResult<std::vector<char32_t>>::fail(MkbError::UnexpectedEof, "Varint truncated");
          }
          if (shift >= 28) {
            return MkbResult<std::vector<char32_t>>::fail(MkbError::CorruptedFraming, "Varint overflow");
          }
          v |= (b & 0x7FULL) << shift;
          if ((b & 0x80ULL) == 0) break;
          shift += 7;
        }
        cp = static_cast<char32_t>(v);
        break;
      }
      case CharEncodingScheme::PrefixFreeTiered: {
        bool b = false;
        if (!br.read_bit(b)) {
          return MkbResult<std::vector<char32_t>>::fail(MkbError::UnexpectedEof, "PrefixFree p0");
        }
        if (!b) {
          std::uint64_t ci = 0;
          if (!br.read_bits(6, ci) || ci >= 64) {
            return MkbResult<std::vector<char32_t>>::fail(MkbError::UnexpectedEof, "PrefixFree core");
          }
          cp = kCoreTier64[static_cast<std::size_t>(ci)];
        } else {
          if (!br.read_bit(b)) {
            return MkbResult<std::vector<char32_t>>::fail(MkbError::UnexpectedEof, "PrefixFree p1");
          }
          if (!b) {
            std::uint64_t v = 0;
            if (!br.read_bits(7, v)) {
              return MkbResult<std::vector<char32_t>>::fail(MkbError::UnexpectedEof, "PrefixFree ascii");
            }
            cp = static_cast<char32_t>(v);
          } else {
            if (!br.read_bit(b)) {
              return MkbResult<std::vector<char32_t>>::fail(MkbError::UnexpectedEof, "PrefixFree p2");
            }
            if (!b) {
              std::uint64_t v = 0;
              if (!br.read_bits(11, v)) {
                return MkbResult<std::vector<char32_t>>::fail(MkbError::UnexpectedEof, "PrefixFree 11b");
              }
              cp = static_cast<char32_t>(v);
            } else {
              if (!br.read_bit(b)) {
                return MkbResult<std::vector<char32_t>>::fail(MkbError::UnexpectedEof, "PrefixFree p3");
              }
              if (!b) {
                std::uint64_t v = 0;
                if (!br.read_bits(16, v)) {
                  return MkbResult<std::vector<char32_t>>::fail(MkbError::UnexpectedEof, "PrefixFree bmp");
                }
                cp = static_cast<char32_t>(v);
              } else {
                std::uint64_t v = 0;
                if (!br.read_bits(21, v)) {
                  return MkbResult<std::vector<char32_t>>::fail(MkbError::UnexpectedEof, "PrefixFree supp");
                }
                cp = static_cast<char32_t>(v);
              }
            }
          }
        }
        break;
      }
      case CharEncodingScheme::HierarchicalNamespace: {
        std::uint64_t tag2 = 0;
        if (!br.read_bits(2, tag2)) {
          return MkbResult<std::vector<char32_t>>::fail(MkbError::UnexpectedEof, "HierNS tag2");
        }
        if (tag2 == 0b00ULL) {
          std::uint64_t local = 0;
          if (!br.read_bits(6, local) || local >= 52) {
            return MkbResult<std::vector<char32_t>>::fail(MkbError::CorruptedFraming, "HierNS latin");
          }
          cp = (local < 26) ? static_cast<char32_t>('A' + local)
                            : static_cast<char32_t>('a' + (local - 26));
        } else {
          bool t3 = false;
          if (!br.read_bit(t3)) {
            return MkbResult<std::vector<char32_t>>::fail(MkbError::UnexpectedEof, "HierNS tag3");
          }
          const std::uint64_t tag3 = (tag2 << 1) | (t3 ? 1ULL : 0ULL);
          if (tag3 == 0b010ULL) {
            std::uint64_t d = 0;
            if (!br.read_bits(4, d) || d > 9) {
              return MkbResult<std::vector<char32_t>>::fail(MkbError::CorruptedFraming, "HierNS digit");
            }
            cp = static_cast<char32_t>('0' + d);
          } else if (tag3 == 0b011ULL || tag3 == 0b100ULL || tag3 == 0b101ULL) {
            std::uint64_t v = 0;
            if (!br.read_bits(7, v)) {
              return MkbResult<std::vector<char32_t>>::fail(MkbError::UnexpectedEof, "HierNS ascii");
            }
            cp = static_cast<char32_t>(v);
          } else if (tag3 == 0b110ULL) {
            std::uint64_t ns = 0, v = 0;
            if (!br.read_bits(4, ns) || !br.read_bits(16, v)) {
              return MkbResult<std::vector<char32_t>>::fail(MkbError::UnexpectedEof, "HierNS bmp");
            }
            cp = static_cast<char32_t>(v);
          } else {
            std::uint64_t ns = 0, v = 0;
            if (!br.read_bits(4, ns) || !br.read_bits(21, v)) {
              return MkbResult<std::vector<char32_t>>::fail(MkbError::UnexpectedEof, "HierNS supp");
            }
            cp = static_cast<char32_t>(v);
          }
        }
        break;
      }
    }
    if (!is_valid_unicode_scalar(cp)) {
      return MkbResult<std::vector<char32_t>>::fail(MkbError::InvalidCodepoint, "decoded invalid scalar");
    }
    out.push_back(cp);
  }
  if (!br.eof()) {
    return MkbResult<std::vector<char32_t>>::fail(MkbError::CorruptedFraming, "trailing unconsumed bits");
  }
  return MkbResult<std::vector<char32_t>>::success(std::move(out));
}

MkbResult<BinaryTextSequence> encode_text_binary(std::string_view utf8,
                                                 CharEncodingScheme scheme,
                                                 bool normalize_nfc,
                                                 bool compatibility_fold) {
  auto dec = utf8_decode(utf8);
  if (!dec.ok()) return MkbResult<BinaryTextSequence>::fail(dec.status.error, dec.status.message);
  std::vector<char32_t> cps = (normalize_nfc || compatibility_fold)
                                  ? normalize_unicode(dec.value, compatibility_fold)
                                  : std::move(dec.value);
  BinaryTextSequence seq;
  auto st = encode_codepoints_to_bits(cps, scheme, seq);
  if (!st.ok()) return MkbResult<BinaryTextSequence>::fail(st.error, st.message);
  return MkbResult<BinaryTextSequence>::success(std::move(seq));
}

MkbResult<std::string> decode_binary_text(const BinaryTextSequence& seq) {
  auto cps = decode_bits_to_codepoints(seq);
  if (!cps.ok()) return MkbResult<std::string>::fail(cps.status.error, cps.status.message);
  return utf8_encode(cps.value);
}

// --- CharacterRegistry ---

CharacterRegistry::CharacterRegistry() {
  seed_core_v1();
}

void CharacterRegistry::seed_core_v1() {
  // Stable deterministic ordering: printable ASCII (0x20..0x7E), tab, LF, CR.
  (void)register_char(U'\t');
  (void)register_char(U'\n');
  (void)register_char(U'\r');
  for (char32_t cp = 0x20U; cp <= 0x7EU; ++cp) {
    (void)register_char(cp);
  }
}

MkbResult<std::uint32_t> CharacterRegistry::register_char(char32_t cp,
                                                          std::uint32_t optional_fixed_id,
                                                          bool check_collision) {
  if (!is_valid_unicode_scalar(cp)) {
    return MkbResult<std::uint32_t>::fail(MkbError::InvalidCodepoint, "invalid Unicode scalar");
  }
  auto it = cp_to_id_.find(cp);
  if (it != cp_to_id_.end()) {
    if (check_collision && optional_fixed_id != 0 && it->second != optional_fixed_id) {
      ++collisions_;
      return MkbResult<std::uint32_t>::fail(MkbError::CollisionDetected,
                                            "codepoint already bound to different char_id");
    }
    return MkbResult<std::uint32_t>::success(it->second);
  }
  std::uint32_t id = optional_fixed_id;
  if (id != 0) {
    auto id_it = by_id_.find(id);
    if (id_it != by_id_.end() && id_it->second.codepoint != cp) {
      ++collisions_;
      return MkbResult<std::uint32_t>::fail(MkbError::CollisionDetected,
                                            "char_id already bound to different codepoint");
    }
    if (id >= next_id_) next_id_ = id + 1;
  } else {
    while (by_id_.find(next_id_) != by_id_.end()) ++next_id_;
    id = next_id_++;
  }

  CharIdentityRecord rec;
  rec.char_id = id;
  rec.codepoint = cp;
  rec.ns = namespace_of_codepoint(cp);
  rec.char_class = classify_codepoint(cp);
  rec.schema_version = schema_version_;
  rec.digit_numeric_value = decimal_digit_value(cp);
  prefix_free_code_for_cp(cp, rec.code_bits, rec.code_bit_len);

  cp_to_id_[cp] = id;
  by_id_[id] = rec;
  return MkbResult<std::uint32_t>::success(id);
}

MkbResult<std::vector<std::uint32_t>> CharacterRegistry::encode_word_ids(std::string_view utf8,
                                                                         bool normalize_nfc,
                                                                         bool compatibility_fold) {
  auto dec = utf8_decode(utf8);
  if (!dec.ok()) return MkbResult<std::vector<std::uint32_t>>::fail(dec.status.error, dec.status.message);
  std::vector<char32_t> cps = (normalize_nfc || compatibility_fold)
                                  ? normalize_unicode(dec.value, compatibility_fold)
                                  : std::move(dec.value);
  std::vector<std::uint32_t> ids;
  ids.reserve(cps.size());
  for (char32_t cp : cps) {
    auto r = register_char(cp);
    if (!r.ok()) return MkbResult<std::vector<std::uint32_t>>::fail(r.status.error, r.status.message);
    ids.push_back(r.value);
  }
  return MkbResult<std::vector<std::uint32_t>>::success(std::move(ids));
}

MkbResult<std::string> CharacterRegistry::decode_word_ids(const std::vector<std::uint32_t>& ids) const {
  std::vector<char32_t> cps;
  cps.reserve(ids.size());
  for (std::uint32_t id : ids) {
    const auto* rec = find_by_id(id);
    if (!rec) {
      return MkbResult<std::string>::fail(MkbError::UnknownCharIdentity, "unknown char_id");
    }
    cps.push_back(rec->codepoint);
  }
  return utf8_encode(cps);
}

MkbResult<BinaryTextSequence> CharacterRegistry::encode_word_binary(
    std::string_view utf8,
    CharEncodingScheme scheme,
    bool normalize_nfc,
    bool compatibility_fold) {
  auto dec = utf8_decode(utf8);
  if (!dec.ok()) return MkbResult<BinaryTextSequence>::fail(dec.status.error, dec.status.message);
  std::vector<char32_t> cps = (normalize_nfc || compatibility_fold)
                                  ? normalize_unicode(dec.value, compatibility_fold)
                                  : std::move(dec.value);
  for (char32_t cp : cps) {
    auto r = register_char(cp);
    if (!r.ok()) return MkbResult<BinaryTextSequence>::fail(r.status.error, r.status.message);
  }
  BinaryTextSequence seq;
  auto st = encode_codepoints_to_bits(cps, scheme, seq);
  if (!st.ok()) return MkbResult<BinaryTextSequence>::fail(st.error, st.message);
  seq.schema_version = schema_version_;
  return MkbResult<BinaryTextSequence>::success(std::move(seq));
}

MkbResult<std::string> CharacterRegistry::decode_word_binary(const BinaryTextSequence& seq) const {
  auto cps = decode_bits_to_codepoints(seq);
  if (!cps.ok()) return MkbResult<std::string>::fail(cps.status.error, cps.status.message);
  return utf8_encode(cps.value);
}

const CharIdentityRecord* CharacterRegistry::find_by_codepoint(char32_t cp) const noexcept {
  auto it = cp_to_id_.find(cp);
  if (it == cp_to_id_.end()) return nullptr;
  auto it2 = by_id_.find(it->second);
  return (it2 == by_id_.end()) ? nullptr : &it2->second;
}

const CharIdentityRecord* CharacterRegistry::find_by_id(std::uint32_t char_id) const noexcept {
  auto it = by_id_.find(char_id);
  return (it == by_id_.end()) ? nullptr : &it->second;
}

std::vector<std::uint8_t> CharacterRegistry::serialize() const {
  std::vector<const CharIdentityRecord*> sorted;
  sorted.reserve(by_id_.size());
  for (const auto& [id, rec] : by_id_) sorted.push_back(&rec);
  std::sort(sorted.begin(), sorted.end(),
            [](const CharIdentityRecord* a, const CharIdentityRecord* b) {
              return a->char_id < b->char_id;
            });

  BinaryWriter w;
  w.write_u16(schema_version_);
  w.write_varuint(next_id_);
  w.write_varuint(collisions_);
  w.write_varuint(static_cast<std::uint64_t>(sorted.size()));
  for (const auto* rec : sorted) {
    w.write_varuint(rec->char_id);
    w.write_varuint(static_cast<std::uint64_t>(rec->codepoint));
    w.write_u16(rec->schema_version);
  }
  return w.take();
}

MkbResult<CharacterRegistry> CharacterRegistry::deserialize(const std::vector<std::uint8_t>& blob) {
  BinaryReader r(blob);
  std::uint16_t sv = 0;
  std::uint64_t next_id = 0, coll = 0, n = 0;
  if (!r.read_u16(sv) || !r.read_varuint(next_id) || !r.read_varuint(coll) || !r.read_varuint(n)) {
    return MkbResult<CharacterRegistry>::fail(MkbError::CorruptedFraming, "bad CharacterRegistry header");
  }
  CharacterRegistry reg;
  reg.by_id_.clear();
  reg.cp_to_id_.clear();
  reg.schema_version_ = sv;
  reg.next_id_ = 1;
  reg.collisions_ = coll;

  for (std::uint64_t i = 0; i < n; ++i) {
    std::uint64_t cid = 0, cp = 0;
    std::uint16_t rsv = 0;
    if (!r.read_varuint(cid) || !r.read_varuint(cp) || !r.read_u16(rsv)) {
      return MkbResult<CharacterRegistry>::fail(MkbError::UnexpectedEof, "truncated CharacterRegistry entry");
    }
    auto st = reg.register_char(static_cast<char32_t>(cp), static_cast<std::uint32_t>(cid), true);
    if (!st.ok()) return MkbResult<CharacterRegistry>::fail(st.status.error, st.status.message);
    reg.by_id_[static_cast<std::uint32_t>(cid)].schema_version = rsv;
  }
  if (next_id > reg.next_id_) reg.next_id_ = static_cast<std::uint32_t>(next_id);
  return MkbResult<CharacterRegistry>::success(std::move(reg));
}

std::size_t estimate_char_registry_ram_bytes(const CharacterRegistry& reg) noexcept {
  // Accounts for record storage plus two unordered_map node allocations (approx 48 bytes/node).
  return sizeof(CharacterRegistry) + reg.size() * (sizeof(CharIdentityRecord) + 96);
}

}  // namespace redqueen::mkb
