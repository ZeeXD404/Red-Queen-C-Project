#include "redqueen/mkb/mkb_number.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>

namespace redqueen::mkb {

BigInt::BigInt(std::int64_t v) {
  if (v == 0) return;
  std::uint64_t u = 0;
  if (v < 0) {
    neg_ = true;
    u = static_cast<std::uint64_t>(-(v + 1)) + 1ULL;
  } else {
    u = static_cast<std::uint64_t>(v);
  }
  while (u > 0) {
    limbs_.push_back(static_cast<std::uint32_t>(u % kBase));
    u /= kBase;
  }
}

void BigInt::trim() noexcept {
  while (!limbs_.empty() && limbs_.back() == 0U) limbs_.pop_back();
  if (limbs_.empty()) neg_ = false;
}

MkbResult<BigInt> BigInt::from_decimal_string(std::string_view s) {
  if (s.empty()) {
    return MkbResult<BigInt>::fail(MkbError::InvalidNumberFormat, "empty integer");
  }
  std::size_t idx = 0;
  bool neg = false;
  if (s[idx] == '+') {
    ++idx;
  } else if (s[idx] == '-') {
    neg = true;
    ++idx;
  }
  if (idx >= s.size()) {
    return MkbResult<BigInt>::fail(MkbError::InvalidNumberFormat, "sign without digits");
  }
  for (std::size_t i = idx; i < s.size(); ++i) {
    if (s[i] < '0' || s[i] > '9') {
      return MkbResult<BigInt>::fail(MkbError::InvalidNumberFormat, "non-digit character");
    }
  }
  BigInt res;
  res.neg_ = neg;
  std::size_t end = s.size();
  while (end > idx) {
    const std::size_t start = (end > idx + 9) ? (end - 9) : idx;
    std::uint32_t limb = 0;
    for (std::size_t i = start; i < end; ++i) {
      limb = limb * 10U + static_cast<std::uint32_t>(s[i] - '0');
    }
    res.limbs_.push_back(limb);
    end = start;
  }
  res.trim();
  return MkbResult<BigInt>::success(std::move(res));
}

std::string BigInt::to_decimal_string() const {
  if (limbs_.empty()) return "0";
  std::string out;
  out.reserve(limbs_.size() * 9 + (neg_ ? 1 : 0));
  if (neg_) out.push_back('-');
  out += std::to_string(limbs_.back());
  for (std::size_t i = limbs_.size() - 1; i-- > 0;) {
    std::string chunk = std::to_string(limbs_[i]);
    if (chunk.size() < 9) out.append(9 - chunk.size(), '0');
    out += chunk;
  }
  return out;
}

BigInt BigInt::abs() const {
  BigInt r = *this;
  r.neg_ = false;
  return r;
}

BigInt BigInt::negated() const {
  BigInt r = *this;
  if (!r.limbs_.empty()) r.neg_ = !r.neg_;
  return r;
}

int BigInt::compare_abs(const BigInt& other) const noexcept {
  if (limbs_.size() != other.limbs_.size()) {
    return (limbs_.size() < other.limbs_.size()) ? -1 : 1;
  }
  for (std::size_t i = limbs_.size(); i-- > 0;) {
    if (limbs_[i] != other.limbs_[i]) {
      return (limbs_[i] < other.limbs_[i]) ? -1 : 1;
    }
  }
  return 0;
}

int BigInt::compare(const BigInt& other) const noexcept {
  if (neg_ != other.neg_) {
    return neg_ ? -1 : 1;
  }
  const int ca = compare_abs(other);
  return neg_ ? -ca : ca;
}

BigInt BigInt::add_abs(const BigInt& a, const BigInt& b) {
  BigInt r;
  const std::size_t n = std::max(a.limbs_.size(), b.limbs_.size());
  r.limbs_.reserve(n + 1);
  std::uint64_t carry = 0;
  for (std::size_t i = 0; i < n || carry != 0; ++i) {
    const std::uint64_t da = (i < a.limbs_.size()) ? a.limbs_[i] : 0ULL;
    const std::uint64_t db = (i < b.limbs_.size()) ? b.limbs_[i] : 0ULL;
    const std::uint64_t sum = da + db + carry;
    r.limbs_.push_back(static_cast<std::uint32_t>(sum % kBase));
    carry = sum / kBase;
  }
  r.trim();
  return r;
}

BigInt BigInt::sub_abs(const BigInt& a, const BigInt& b) {
  BigInt r;
  r.limbs_.reserve(a.limbs_.size());
  std::int64_t borrow = 0;
  for (std::size_t i = 0; i < a.limbs_.size(); ++i) {
    std::int64_t diff = static_cast<std::int64_t>(a.limbs_[i]) - borrow -
                        ((i < b.limbs_.size()) ? static_cast<std::int64_t>(b.limbs_[i]) : 0LL);
    if (diff < 0) {
      diff += static_cast<std::int64_t>(kBase);
      borrow = 1;
    } else {
      borrow = 0;
    }
    r.limbs_.push_back(static_cast<std::uint32_t>(diff));
  }
  r.trim();
  return r;
}

BigInt BigInt::add(const BigInt& a, const BigInt& b) {
  if (a.neg_ == b.neg_) {
    BigInt r = add_abs(a, b);
    r.neg_ = a.neg_;
    r.trim();
    return r;
  }
  const int ca = a.compare_abs(b);
  if (ca == 0) return BigInt(0);
  if (ca > 0) {
    BigInt r = sub_abs(a, b);
    r.neg_ = a.neg_;
    r.trim();
    return r;
  }
  BigInt r = sub_abs(b, a);
  r.neg_ = b.neg_;
  r.trim();
  return r;
}

BigInt BigInt::sub(const BigInt& a, const BigInt& b) {
  return add(a, b.negated());
}

BigInt BigInt::mul(const BigInt& a, const BigInt& b) {
  if (a.is_zero() || b.is_zero()) return BigInt(0);
  BigInt r;
  r.limbs_.assign(a.limbs_.size() + b.limbs_.size(), 0U);
  for (std::size_t i = 0; i < a.limbs_.size(); ++i) {
    std::uint64_t carry = 0;
    for (std::size_t j = 0; j < b.limbs_.size() || carry != 0; ++j) {
      const std::uint64_t cur = static_cast<std::uint64_t>(r.limbs_[i + j]) +
                                static_cast<std::uint64_t>(a.limbs_[i]) *
                                    (j < b.limbs_.size() ? static_cast<std::uint64_t>(b.limbs_[j]) : 0ULL) +
                                carry;
      r.limbs_[i + j] = static_cast<std::uint32_t>(cur % kBase);
      carry = cur / kBase;
    }
  }
  r.neg_ = (a.neg_ != b.neg_);
  r.trim();
  return r;
}

MkbResult<std::pair<BigInt, BigInt>> BigInt::divmod(const BigInt& a, const BigInt& b) {
  if (b.is_zero()) {
    return MkbResult<std::pair<BigInt, BigInt>>::fail(MkbError::DivisionByZero, "BigInt div by zero");
  }
  if (a.compare_abs(b) < 0) {
    return MkbResult<std::pair<BigInt, BigInt>>::success({BigInt(0), a});
  }
  const BigInt abs_b = b.abs();
  BigInt rem;
  BigInt quot;
  quot.limbs_.assign(a.limbs_.size(), 0U);

  // Limb-by-limb long division with binary search for quotient digit in [0, 10^9 - 1].
  for (std::size_t i = a.limbs_.size(); i-- > 0;) {
    rem.limbs_.insert(rem.limbs_.begin(), a.limbs_[i]);
    rem.trim();
    if (rem.compare_abs(abs_b) < 0) {
      quot.limbs_[i] = 0U;
      continue;
    }
    std::uint32_t lo = 1, hi = kBase - 1, best = 0;
    while (lo <= hi) {
      const std::uint32_t mid = lo + (hi - lo) / 2U;
      BigInt prod = mul(abs_b, BigInt(static_cast<std::int64_t>(mid)));
      const int cmp = prod.compare_abs(rem);
      if (cmp <= 0) {
        best = mid;
        lo = mid + 1;
      } else {
        if (mid == 0) break;
        hi = mid - 1;
      }
    }
    quot.limbs_[i] = best;
    rem = sub_abs(rem, mul(abs_b, BigInt(static_cast<std::int64_t>(best))));
  }
  quot.neg_ = (a.neg_ != b.neg_);
  rem.neg_ = a.neg_;
  quot.trim();
  rem.trim();
  return MkbResult<std::pair<BigInt, BigInt>>::success({std::move(quot), std::move(rem)});
}

BigInt BigInt::gcd(BigInt a, BigInt b) {
  a = a.abs();
  b = b.abs();
  while (!b.is_zero()) {
    auto dm = divmod(a, b);
    if (!dm.ok()) break;
    a = std::move(b);
    b = std::move(dm.value.second);
  }
  return a;
}

BigInt BigInt::pow10(std::uint32_t exp) {
  std::string s;
  s.reserve(static_cast<std::size_t>(exp) + 1);
  s.push_back('1');
  s.append(exp, '0');
  auto r = from_decimal_string(s);
  return r.ok() ? std::move(r.value) : BigInt(1);
}

std::vector<std::uint8_t> BigInt::serialize() const {
  BinaryWriter w;
  w.write_bool(neg_);
  w.write_varuint(static_cast<std::uint64_t>(limbs_.size()));
  for (std::uint32_t l : limbs_) w.write_varuint(l);
  return w.take();
}

MkbResult<BigInt> BigInt::deserialize(BinaryReader& r) {
  bool neg = false;
  std::uint64_t n = 0;
  auto st = r.read_bool(neg);
  if (!st.ok()) return MkbResult<BigInt>::fail(st.error, st.message);
  st = r.read_varuint(n);
  if (!st.ok()) return MkbResult<BigInt>::fail(st.error, st.message);
  if (n > 100000ULL) return MkbResult<BigInt>::fail(MkbError::CapacityExceeded, "BigInt limb count");
  BigInt bi;
  bi.neg_ = neg;
  bi.limbs_.reserve(static_cast<std::size_t>(n));
  for (std::uint64_t i = 0; i < n; ++i) {
    std::uint64_t limb = 0;
    st = r.read_varuint(limb);
    if (!st.ok()) return MkbResult<BigInt>::fail(st.error, st.message);
    if (limb >= kBase) return MkbResult<BigInt>::fail(MkbError::CorruptedFraming, "BigInt limb >= 10^9");
    bi.limbs_.push_back(static_cast<std::uint32_t>(limb));
  }
  bi.trim();
  return MkbResult<BigInt>::success(std::move(bi));
}

MkbResult<std::int64_t> BigInt::to_i64() const noexcept {
  if (limbs_.empty()) return MkbResult<std::int64_t>::success(0);
  if (limbs_.size() > 3) {
    return MkbResult<std::int64_t>::fail(MkbError::NumericOverflow, "exceeds int64_t range");
  }
  std::uint64_t mag = 0;
  for (std::size_t i = limbs_.size(); i-- > 0;) {
    if (mag > (std::numeric_limits<std::uint64_t>::max() - limbs_[i]) / kBase) {
      return MkbResult<std::int64_t>::fail(MkbError::NumericOverflow, "int64_t overflow");
    }
    mag = mag * kBase + limbs_[i];
  }
  constexpr std::uint64_t max_pos = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
  constexpr std::uint64_t max_neg = max_pos + 1ULL;
  if (!neg_) {
    if (mag > max_pos) return MkbResult<std::int64_t>::fail(MkbError::NumericOverflow, "int64_t overflow");
    return MkbResult<std::int64_t>::success(static_cast<std::int64_t>(mag));
  }
  if (mag > max_neg) return MkbResult<std::int64_t>::fail(MkbError::NumericOverflow, "int64_t underflow");
  if (mag == max_neg) return MkbResult<std::int64_t>::success(std::numeric_limits<std::int64_t>::min());
  return MkbResult<std::int64_t>::success(-static_cast<std::int64_t>(mag));
}

double BigInt::to_double() const noexcept {
  double v = 0.0;
  for (std::size_t i = limbs_.size(); i-- > 0;) {
    v = v * static_cast<double>(kBase) + static_cast<double>(limbs_[i]);
  }
  return neg_ ? -v : v;
}

// --- BinaryNumericValue ---

BinaryNumericValue BinaryNumericValue::from_i64(std::int64_t v) {
  BinaryNumericValue out;
  out.kind = NumericKind::Integer;
  out.mantissa = BigInt(v);
  out.scale = 0;
  out.denominator = BigInt(1);
  return out;
}

BinaryNumericValue BinaryNumericValue::from_bigint(BigInt v) {
  BinaryNumericValue out;
  out.kind = NumericKind::Integer;
  out.mantissa = std::move(v);
  out.scale = 0;
  out.denominator = BigInt(1);
  return out;
}

MkbResult<BinaryNumericValue> BinaryNumericValue::from_decimal(BigInt mantissa, std::uint32_t scale) {
  if (scale > 10000U) {
    return MkbResult<BinaryNumericValue>::fail(MkbError::NumericOverflow, "decimal scale > 10000");
  }
  // Normalize trailing fractional zeros cleanly.
  if (scale > 0 && !mantissa.is_zero()) {
    std::string s = mantissa.to_decimal_string();
    while (scale > 0 && s.size() > 1 && s.back() == '0') {
      s.pop_back();
      --scale;
    }
    auto nm = BigInt::from_decimal_string(s);
    if (!nm.ok()) return MkbResult<BinaryNumericValue>::fail(nm.status.error, nm.status.message);
    mantissa = std::move(nm.value);
  }
  BinaryNumericValue out;
  out.kind = (scale == 0) ? NumericKind::Integer : NumericKind::Decimal;
  out.mantissa = std::move(mantissa);
  out.scale = scale;
  out.denominator = BigInt(1);
  return MkbResult<BinaryNumericValue>::success(std::move(out));
}

MkbResult<BinaryNumericValue> BinaryNumericValue::from_rational(BigInt num, BigInt den) {
  if (den.is_zero()) {
    return MkbResult<BinaryNumericValue>::fail(MkbError::DivisionByZero, "zero denominator");
  }
  if (den.is_negative()) {
    num = num.negated();
    den = den.negated();
  }
  const BigInt g = BigInt::gcd(num, den);
  if (g.compare(BigInt(1)) > 0) {
    auto qn = BigInt::divmod(num, g);
    auto qd = BigInt::divmod(den, g);
    if (!qn.ok() || !qd.ok()) {
      return MkbResult<BinaryNumericValue>::fail(MkbError::DivisionByZero, "gcd reduce failed");
    }
    num = std::move(qn.value.first);
    den = std::move(qd.value.first);
  }
  BinaryNumericValue out;
  if (den == BigInt(1)) {
    out.kind = NumericKind::Integer;
    out.mantissa = std::move(num);
    out.scale = 0;
    out.denominator = BigInt(1);
  } else {
    out.kind = NumericKind::Rational;
    out.mantissa = std::move(num);
    out.scale = 0;
    out.denominator = std::move(den);
  }
  return MkbResult<BinaryNumericValue>::success(std::move(out));
}

MkbResult<BinaryNumericValue> BinaryNumericValue::parse_text(std::string_view text) {
  if (text.empty()) {
    return MkbResult<BinaryNumericValue>::fail(MkbError::InvalidNumberFormat, "empty numeric text");
  }
  // Normalize Unicode decimal digits and minus sign into ASCII digits before exact parse.
  auto dec = utf8_decode(text);
  if (!dec.ok()) return MkbResult<BinaryNumericValue>::fail(dec.status.error, dec.status.message);
  std::string norm;
  norm.reserve(dec.value.size());
  for (char32_t cp : dec.value) {
    const std::int8_t d = decimal_digit_value(cp);
    if (d >= 0) {
      norm.push_back(static_cast<char>('0' + d));
    } else if (cp == 0x2212U || cp == 0xFF0DU) {
      norm.push_back('-');
    } else if (cp == 0xFF0BU) {
      norm.push_back('+');
    } else if (cp == 0xFF0EU) {
      norm.push_back('.');
    } else if (cp == 0xFF0FU || cp == 0x2044U) {
      norm.push_back('/');
    } else if (cp < 0x80U) {
      norm.push_back(static_cast<char>(cp));
    } else {
      return MkbResult<BinaryNumericValue>::fail(MkbError::InvalidNumberFormat, "unsupported numeric char");
    }
  }
  const auto slash_pos = norm.find('/');
  if (slash_pos != std::string::npos) {
    if (norm.find('/', slash_pos + 1) != std::string::npos) {
      return MkbResult<BinaryNumericValue>::fail(MkbError::InvalidNumberFormat, "multiple slashes");
    }
    auto num = BigInt::from_decimal_string(std::string_view(norm).substr(0, slash_pos));
    auto den = BigInt::from_decimal_string(std::string_view(norm).substr(slash_pos + 1));
    if (!num.ok()) return MkbResult<BinaryNumericValue>::fail(num.status.error, num.status.message);
    if (!den.ok()) return MkbResult<BinaryNumericValue>::fail(den.status.error, den.status.message);
    return from_rational(std::move(num.value), std::move(den.value));
  }
  const auto dot_pos = norm.find('.');
  if (dot_pos == std::string::npos) {
    auto bi = BigInt::from_decimal_string(norm);
    if (!bi.ok()) return MkbResult<BinaryNumericValue>::fail(bi.status.error, bi.status.message);
    return MkbResult<BinaryNumericValue>::success(from_bigint(std::move(bi.value)));
  }
  if (norm.find('.', dot_pos + 1) != std::string::npos) {
    return MkbResult<BinaryNumericValue>::fail(MkbError::InvalidNumberFormat, "multiple decimal points");
  }
  std::string int_part = norm.substr(0, dot_pos);
  std::string frac_part = norm.substr(dot_pos + 1);
  if (frac_part.empty()) {
    auto bi = BigInt::from_decimal_string(int_part);
    if (!bi.ok()) return MkbResult<BinaryNumericValue>::fail(bi.status.error, bi.status.message);
    return MkbResult<BinaryNumericValue>::success(from_bigint(std::move(bi.value)));
  }
  for (char c : frac_part) {
    if (c < '0' || c > '9') {
      return MkbResult<BinaryNumericValue>::fail(MkbError::InvalidNumberFormat, "bad fractional digit");
    }
  }
  bool neg = false;
  if (!int_part.empty() && (int_part[0] == '-' || int_part[0] == '+')) {
    neg = (int_part[0] == '-');
    int_part.erase(int_part.begin());
  }
  if (int_part.empty()) int_part = "0";
  std::string combined = (neg ? "-" : "") + int_part + frac_part;
  auto m = BigInt::from_decimal_string(combined);
  if (!m.ok()) return MkbResult<BinaryNumericValue>::fail(m.status.error, m.status.message);
  return from_decimal(std::move(m.value), static_cast<std::uint32_t>(frac_part.size()));
}

namespace {
std::pair<BigInt, BigInt> to_rational_pair(const BinaryNumericValue& v) {
  if (v.kind == NumericKind::Integer) return {v.mantissa, BigInt(1)};
  if (v.kind == NumericKind::Decimal) return {v.mantissa, BigInt::pow10(v.scale)};
  return {v.mantissa, v.denominator};
}
}  // namespace

MkbResult<BinaryNumericValue> BinaryNumericValue::add(const BinaryNumericValue& a, const BinaryNumericValue& b) {
  if (a.kind == NumericKind::Integer && b.kind == NumericKind::Integer) {
    return MkbResult<BinaryNumericValue>::success(from_bigint(BigInt::add(a.mantissa, b.mantissa)));
  }
  if (a.kind != NumericKind::Rational && b.kind != NumericKind::Rational) {
    const std::uint32_t sc = std::max(a.scale, b.scale);
    const BigInt ma = (a.scale < sc) ? BigInt::mul(a.mantissa, BigInt::pow10(sc - a.scale)) : a.mantissa;
    const BigInt mb = (b.scale < sc) ? BigInt::mul(b.mantissa, BigInt::pow10(sc - b.scale)) : b.mantissa;
    return from_decimal(BigInt::add(ma, mb), sc);
  }
  const auto [an, ad] = to_rational_pair(a);
  const auto [bn, bd] = to_rational_pair(b);
  return from_rational(BigInt::add(BigInt::mul(an, bd), BigInt::mul(bn, ad)), BigInt::mul(ad, bd));
}

MkbResult<BinaryNumericValue> BinaryNumericValue::sub(const BinaryNumericValue& a, const BinaryNumericValue& b) {
  return add(a, b.negated());
}

MkbResult<BinaryNumericValue> BinaryNumericValue::mul(const BinaryNumericValue& a, const BinaryNumericValue& b) {
  if (a.kind == NumericKind::Integer && b.kind == NumericKind::Integer) {
    return MkbResult<BinaryNumericValue>::success(from_bigint(BigInt::mul(a.mantissa, b.mantissa)));
  }
  if (a.kind != NumericKind::Rational && b.kind != NumericKind::Rational) {
    return from_decimal(BigInt::mul(a.mantissa, b.mantissa), a.scale + b.scale);
  }
  const auto [an, ad] = to_rational_pair(a);
  const auto [bn, bd] = to_rational_pair(b);
  return from_rational(BigInt::mul(an, bn), BigInt::mul(ad, bd));
}

MkbResult<BinaryNumericValue> BinaryNumericValue::div(const BinaryNumericValue& a, const BinaryNumericValue& b,
                                                      std::uint32_t decimal_precision) {
  if (b.mantissa.is_zero()) {
    return MkbResult<BinaryNumericValue>::fail(MkbError::DivisionByZero, "division by zero");
  }
  if (a.kind == NumericKind::Rational || b.kind == NumericKind::Rational) {
    const auto [an, ad] = to_rational_pair(a);
    const auto [bn, bd] = to_rational_pair(b);
    return from_rational(BigInt::mul(an, bd), BigInt::mul(ad, bn));
  }
  // Exact decimal division when terminating within decimal_precision; else exact rational.
  const BigInt num = BigInt::mul(a.mantissa, BigInt::pow10(b.scale));
  const BigInt den = BigInt::mul(b.mantissa, BigInt::pow10(a.scale));
  const BigInt scaled_num = BigInt::mul(num, BigInt::pow10(decimal_precision));
  auto dm = BigInt::divmod(scaled_num, den);
  if (!dm.ok()) return MkbResult<BinaryNumericValue>::fail(dm.status.error, dm.status.message);
  if (dm.value.second.is_zero()) {
    return from_decimal(std::move(dm.value.first), decimal_precision);
  }
  return from_rational(num, den);
}

BinaryNumericValue BinaryNumericValue::negated() const {
  BinaryNumericValue r = *this;
  r.mantissa = r.mantissa.negated();
  return r;
}

int BinaryNumericValue::compare(const BinaryNumericValue& other) const {
  const auto [an, ad] = to_rational_pair(*this);
  const auto [bn, bd] = to_rational_pair(other);
  return BigInt::mul(an, bd).compare(BigInt::mul(bn, ad));
}

std::string BinaryNumericValue::to_canonical_string() const {
  if (kind == NumericKind::Integer) return mantissa.to_decimal_string();
  if (kind == NumericKind::Rational) {
    return mantissa.to_decimal_string() + "/" + denominator.to_decimal_string();
  }
  std::string s = mantissa.to_decimal_string();
  const bool neg = (!s.empty() && s[0] == '-');
  if (neg) s.erase(s.begin());
  if (s.size() <= scale) {
    s.insert(0, static_cast<std::size_t>(scale) - s.size() + 1, '0');
  }
  s.insert(s.size() - scale, 1, '.');
  while (s.size() > 1 && s.back() == '0') s.pop_back();
  if (s.back() == '.') s.pop_back();
  if (neg && s != "0") s.insert(s.begin(), '-');
  return s;
}

double BinaryNumericValue::to_double() const noexcept {
  if (kind == NumericKind::Integer) return mantissa.to_double();
  if (kind == NumericKind::Decimal) {
    return mantissa.to_double() / std::pow(10.0, static_cast<double>(scale));
  }
  const double d = denominator.to_double();
  return (d == 0.0) ? std::numeric_limits<double>::quiet_NaN() : (mantissa.to_double() / d);
}

std::vector<std::uint8_t> BinaryNumericValue::serialize() const {
  BinaryWriter w;
  w.write_u8(static_cast<std::uint8_t>(kind));
  const auto mb = mantissa.serialize();
  w.write_raw(mb.data(), mb.size());
  if (kind == NumericKind::Decimal) {
    w.write_varuint(scale);
  } else if (kind == NumericKind::Rational) {
    const auto db = denominator.serialize();
    w.write_raw(db.data(), db.size());
  }
  return w.take();
}

MkbResult<BinaryNumericValue> BinaryNumericValue::deserialize(BinaryReader& r) {
  std::uint8_t k = 0;
  auto st = r.read_u8(k);
  if (!st.ok()) return MkbResult<BinaryNumericValue>::fail(st.error, st.message);
  if (k > static_cast<std::uint8_t>(NumericKind::Rational)) {
    return MkbResult<BinaryNumericValue>::fail(MkbError::CorruptedFraming, "invalid NumericKind");
  }
  auto m = BigInt::deserialize(r);
  if (!m.ok()) return MkbResult<BinaryNumericValue>::fail(m.status.error, m.status.message);
  BinaryNumericValue out;
  out.kind = static_cast<NumericKind>(k);
  out.mantissa = std::move(m.value);
  if (out.kind == NumericKind::Decimal) {
    std::uint64_t sc = 0;
    st = r.read_varuint(sc);
    if (!st.ok()) return MkbResult<BinaryNumericValue>::fail(st.error, st.message);
    if (sc > 10000U) return MkbResult<BinaryNumericValue>::fail(MkbError::NumericOverflow, "bad scale");
    out.scale = static_cast<std::uint32_t>(sc);
  } else if (out.kind == NumericKind::Rational) {
    auto d = BigInt::deserialize(r);
    if (!d.ok()) return MkbResult<BinaryNumericValue>::fail(d.status.error, d.status.message);
    if (d.value.is_zero()) return MkbResult<BinaryNumericValue>::fail(MkbError::DivisionByZero, "zero den");
    out.denominator = std::move(d.value);
  }
  return MkbResult<BinaryNumericValue>::success(std::move(out));
}

MkbResult<BinaryNumericValue> BinaryNumericValue::deserialize(const std::vector<std::uint8_t>& blob) {
  BinaryReader r(blob);
  return deserialize(r);
}

MkbResult<std::pair<BinaryDigitRepresentation, BinaryNumericValue>> encode_dual_number(
    std::string_view text,
    CharacterRegistry& reg,
    CharEncodingScheme scheme) {
  auto val = BinaryNumericValue::parse_text(text);
  if (!val.ok()) {
    return MkbResult<std::pair<BinaryDigitRepresentation, BinaryNumericValue>>::fail(
        val.status.error, val.status.message);
  }
  auto ids = reg.encode_word_ids(text, false, false);
  if (!ids.ok()) {
    return MkbResult<std::pair<BinaryDigitRepresentation, BinaryNumericValue>>::fail(
        ids.status.error, ids.status.message);
  }
  auto bits = reg.encode_word_binary(text, scheme, false, false);
  if (!bits.ok()) {
    return MkbResult<std::pair<BinaryDigitRepresentation, BinaryNumericValue>>::fail(
        bits.status.error, bits.status.message);
  }
  BinaryDigitRepresentation dr;
  dr.char_ids = std::move(ids.value);
  dr.bit_sequence = std::move(bits.value);
  return MkbResult<std::pair<BinaryDigitRepresentation, BinaryNumericValue>>::success(
      {std::move(dr), std::move(val.value)});
}

MkbResult<BinaryNumericValue> digit_representation_to_value(
    const BinaryDigitRepresentation& digits,
    const CharacterRegistry& reg) {
  auto txt = reg.decode_word_ids(digits.char_ids);
  if (!txt.ok()) return MkbResult<BinaryNumericValue>::fail(txt.status.error, txt.status.message);
  return BinaryNumericValue::parse_text(txt.value);
}

MkbResult<BinaryDigitRepresentation> value_to_digit_representation(
    const BinaryNumericValue& val,
    CharacterRegistry& reg,
    CharEncodingScheme scheme) {
  const std::string s = val.to_canonical_string();
  auto ids = reg.encode_word_ids(s, false, false);
  if (!ids.ok()) return MkbResult<BinaryDigitRepresentation>::fail(ids.status.error, ids.status.message);
  auto bits = reg.encode_word_binary(s, scheme, false, false);
  if (!bits.ok()) return MkbResult<BinaryDigitRepresentation>::fail(bits.status.error, bits.status.message);
  BinaryDigitRepresentation dr;
  dr.char_ids = std::move(ids.value);
  dr.bit_sequence = std::move(bits.value);
  return MkbResult<BinaryDigitRepresentation>::success(std::move(dr));
}

}  // namespace redqueen::mkb
