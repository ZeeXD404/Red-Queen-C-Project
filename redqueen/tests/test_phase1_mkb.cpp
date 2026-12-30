#include "redqueen/engine/red_queen_agent.hpp"
#include "redqueen/mkb/mkb_bitstream.hpp"
#include "redqueen/mkb/mkb_bridge.hpp"
#include "redqueen/mkb/mkb_char_codec.hpp"
#include "redqueen/mkb/mkb_concept_store.hpp"
#include "redqueen/mkb/mkb_decoders.hpp"
#include "redqueen/mkb/mkb_efficiency.hpp"
#include "redqueen/mkb/mkb_number.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace redqueen;
using namespace redqueen::mkb;
using namespace redqueen::engine;

namespace {

math::Vector make_vec(std::initializer_list<double> vals) {
  math::Vector v(vals.size(), 0.0);
  std::size_t idx = 0;
  for (double x : vals) v[idx++] = x;
  return v;
}

BinaryRelationType make_rel_spec(bool transitive, bool symmetric, bool antisymmetric) {
  BinaryRelationType rt;
  rt.is_transitive = transitive;
  rt.is_symmetric = symmetric;
  rt.is_antisymmetric = antisymmetric;
  return rt;
}

void test_bitstream_and_crypto() {
  std::cout << "[TEST] Bitstream, LEB128/ZigZag, CRC32C, SHA-256, Snapshot Framing...\n";
  // Known FIPS 180-4 test vector: SHA-256("abc") = ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad
  const std::uint8_t abc[3] = {'a', 'b', 'c'};
  const auto digest = sha256_bytes(abc, 3);
  const auto hex = sha256_hex(digest);
  assert(hex == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

  BitWriter bw;
  bw.write_bit(true);
  bw.write_bits(0b10110ULL, 5);
  bw.write_bits(0xDEADULL, 16);
  bw.align_to_byte();
  assert(bw.bit_count() == 24);
  BitReader br(bw.bytes(), bw.bit_count());
  bool b0 = false;
  std::uint64_t v1 = 0, v2 = 0;
  assert(br.read_bit(b0) && b0);
  assert(br.read_bits(5, v1) && v1 == 0b10110ULL);
  assert(br.read_bits(16, v2) && v2 == 0xDEADULL);

  BinaryWriter binw;
  binw.write_varuint(0ULL);
  binw.write_varuint(16385ULL);
  binw.write_varint(-9876543210LL);
  binw.write_f64(-3.1415926535);
  binw.write_string("mkb_test");

  auto snap = wrap_mkb_snapshot(binw.data(), kMkbFlagNoLexicalSurface, kMkbSchemaVersion);
  MkbSnapshotHeader hdr;
  auto unwrapped = unwrap_mkb_snapshot(snap, &hdr);
  assert(unwrapped.ok());
  assert(hdr.schema_version == kMkbSchemaVersion);
  assert((hdr.flags & kMkbFlagNoLexicalSurface) != 0);

  BinaryReader binr(unwrapped.value);
  std::uint64_t u0 = 99, u1 = 0;
  std::int64_t s0 = 0;
  double d0 = 0.0;
  std::string str0;
  assert(binr.read_varuint(u0) && u0 == 0ULL);
  assert(binr.read_varuint(u1) && u1 == 16385ULL);
  assert(binr.read_varint(s0) && s0 == -9876543210LL);
  assert(binr.read_f64(d0) && std::abs(d0 + 3.1415926535) < 1e-12);
  assert(binr.read_string(str0) && str0 == "mkb_test");

  // Corruption detection
  auto corrupted = snap;
  corrupted[corrupted.size() - 2] ^= 0x55U;
  auto bad = unwrap_mkb_snapshot(corrupted);
  assert(!bad.ok());
  assert(bad.status.error == MkbError::ChecksumMismatch);
}

void test_character_encoding_and_words() {
  std::cout << "[TEST] Character Encoding (4 schemes), Normalization, Collisions & Words...\n";
  const std::string rich_sample =
      "AZaz 0123456789 +-*/=<>^&|~ \t\n.,!?;:'\"()[]{} $€£¥ "
      "éñ αβ я ع क 猫 🚀 ∧∨∀∃∑√≤≥≠";

  const CharEncodingScheme schemes[4] = {
      CharEncodingScheme::Fixed21,
      CharEncodingScheme::VariableVarint,
      CharEncodingScheme::PrefixFreeTiered,
      CharEncodingScheme::HierarchicalNamespace,
  };
  for (CharEncodingScheme sch : schemes) {
    auto enc = encode_text_binary(rich_sample, sch, true, false);
    assert(enc.ok());
    assert(enc.value.char_count > 30);
    auto dec = decode_binary_text(enc.value);
    assert(dec.ok());
    assert(dec.value == rich_sample);

    auto blob = enc.value.serialize();
    auto enc2 = BinaryTextSequence::deserialize(blob);
    assert(enc2.ok());
    auto dec2 = decode_binary_text(enc2.value);
    assert(dec2.ok() && dec2.value == rich_sample);
  }

  // Invalid UTF-8 rejection
  const std::string bad_utf8("\xFF\xFE\x80", 3);
  assert(!utf8_decode(bad_utf8).ok());

  // NFC combining normalization: 'e' + U+0301 -> U+00E9 ('é')
  const std::string decomposed = std::string("cafe") + "\xCC\x81";
  auto nfc_enc = encode_text_binary(decomposed, CharEncodingScheme::PrefixFreeTiered, true, false);
  assert(nfc_enc.ok());
  auto nfc_dec = decode_binary_text(nfc_enc.value);
  assert(nfc_dec.ok() && nfc_dec.value == "café");

  // Compatibility folding: fullwidth '１２３ＡＢ' -> '123AB'
  const std::string fullwidth = "\xEF\xBC\x91\xEF\xBC\x92\xEF\xBC\x93\xEF\xBC\xA1\xEF\xBC\xA2";
  auto fw_enc = encode_text_binary(fullwidth, CharEncodingScheme::PrefixFreeTiered, true, true);
  assert(fw_enc.ok());
  auto fw_dec = decode_binary_text(fw_enc.value);
  assert(fw_dec.ok() && fw_dec.value == "123AB");

  // CharacterRegistry uniqueness, collision check & schema evolution
  CharacterRegistry reg;
  const std::size_t seeded = reg.size();
  assert(seeded >= 80);

  auto id_a1 = reg.register_char(U'A');
  auto id_a2 = reg.register_char(U'a');
  auto id_cat = reg.register_char(0x732B);  // 猫
  auto id_rocket = reg.register_char(0x1F680);  // 🚀
  assert(id_a1.ok() && id_a2.ok() && id_cat.ok() && id_rocket.ok());
  assert(id_a1.value != id_a2.value);
  assert(id_cat.value != id_rocket.value);

  // Requesting the same fixed ID for a different codepoint triggers CollisionDetected
  auto col = reg.register_char(0x03B1, id_a1.value, true);  // α vs 'A'
  assert(!col.ok());
  assert(col.status.error == MkbError::CollisionDetected);
  assert(reg.collision_count() >= 1);

  // Schema bump preserves existing immutable IDs
  reg.bump_schema_version();
  assert(reg.schema_version() == kMkbSchemaVersion + 1);
  assert(reg.find_by_codepoint(U'A')->char_id == id_a1.value);

  // Word ID roundtrip + persistence
  auto wids = reg.encode_word_ids("RedQueen-2026: α+β=γ!");
  assert(wids.ok());
  auto wdec = reg.decode_word_ids(wids.value);
  assert(wdec.ok() && wdec.value == "RedQueen-2026: α+β=γ!");

  auto reg_blob = reg.serialize();
  auto reg2 = CharacterRegistry::deserialize(reg_blob);
  assert(reg2.ok());
  assert(reg2.value.find_by_codepoint(0x1F680)->char_id == id_rocket.value);
}

void test_binary_numbers() {
  std::cout << "[TEST] Binary Numbers (BigInt, Decimal, Rational, Arithmetic, Dual Representation)...\n";
  // Arbitrary precision integer > int64_t
  auto b1 = BigInt::from_decimal_string("99999999999999999999999999999");
  auto b2 = BigInt::from_decimal_string("-42000000000000000000000000000");
  assert(b1.ok() && b2.ok());
  auto sum_big = BigInt::add(b1.value, b2.value);
  assert(sum_big.to_decimal_string() == "57999999999999999999999999999");
  assert(!b1.value.to_i64().ok());
  assert(b1.value.to_i64().status.error == MkbError::NumericOverflow);

  // Decimal & Rational exactness
  auto n_dec1 = BinaryNumericValue::parse_text("-125.75");
  auto n_dec2 = BinaryNumericValue::parse_text("0.25");
  assert(n_dec1.ok() && n_dec2.ok());
  auto dec_sum = BinaryNumericValue::add(n_dec1.value, n_dec2.value);
  assert(dec_sum.ok());
  assert(std::abs(dec_sum.value.to_double() - (-125.5)) < 1e-12);

  auto r1 = BinaryNumericValue::parse_text("1/3");
  auto r2 = BinaryNumericValue::parse_text("1/6");
  assert(r1.ok() && r2.ok());
  auto r_sum = BinaryNumericValue::add(r1.value, r2.value);
  assert(r_sum.ok());
  assert(r_sum.value.kind == NumericKind::Rational);
  assert(r_sum.value.to_canonical_string() == "1/2");

  // Multiplication and division + zero guard
  auto r_mul = BinaryNumericValue::mul(r1.value, r2.value);
  assert(r_mul.ok() && r_mul.value.to_canonical_string() == "1/18");
  auto zero = BinaryNumericValue::from_i64(0);
  auto div0 = BinaryNumericValue::div(r1.value, zero);
  assert(!div0.ok() && div0.status.error == MkbError::DivisionByZero);

  // Strict separation of lexical digits vs numeric value:
  // Arabic-Indic "٩٨٧" vs ASCII "987"
  CharacterRegistry reg;
  auto dual_ascii = encode_dual_number("987", reg);
  auto dual_arab = encode_dual_number("\xD9\xA9\xD9\xA8\xD9\xA7", reg);  // ٩٨٧
  assert(dual_ascii.ok() && dual_arab.ok());
  assert(dual_ascii.value.first.char_ids != dual_arab.value.first.char_ids);  // Distinct lexical char IDs!
  assert(dual_ascii.value.second.compare(dual_arab.value.second) == 0);       // Identical arithmetic value 987!

  auto back_val = digit_representation_to_value(dual_arab.value.first, reg);
  assert(back_val.ok() && back_val.value.compare(BinaryNumericValue::from_i64(987)) == 0);

  auto back_digits = value_to_digit_representation(r_sum.value, reg);
  assert(back_digits.ok());
  auto back_txt = reg.decode_word_binary(back_digits.value.bit_sequence);
  assert(back_txt.ok() && back_txt.value == "1/2");

  // Serialization roundtrip
  auto nblob = n_dec1.value.serialize();
  auto n2 = BinaryNumericValue::deserialize(nblob);
  assert(n2.ok() && n2.value.compare(n_dec1.value) == 0);
}

void test_concept_identity_lexical_separation_and_semantic_decoder() {
  std::cout << "[TEST] Concept Identity, Lexical Separation & Text-Free SemanticDecoder...\n";
  MkbConceptStore store;
  auto c_cat = store.create_concept(1, 1);
  auto c_car = store.create_concept(1, 1);
  auto c_bat = store.create_concept(1, 1);
  assert(c_cat.ok() && c_car.ok() && c_bat.ok());

  // Namespace bit isolation check
  auto a_mammal = store.register_attribute_schema(AttributeValueKind::Boolean, true, 0, 1);
  auto a_color = store.register_attribute_schema(AttributeValueKind::BinaryNumber, false, 1, 1);
  auto rt_is_a = store.register_relation_type(make_rel_spec(true, false, true));
  assert(a_mammal.ok() && a_color.ok() && rt_is_a.ok());
  assert(extract_id_namespace(c_cat.value) == MkbIdNamespace::Concept);
  assert(extract_id_namespace(a_mammal.value) == MkbIdNamespace::Attribute);
  assert(extract_id_namespace(rt_is_a.value) == MkbIdNamespace::RelationType);
  assert(format_binary_identity(c_cat.value).find("0010:") == 0);

  // Set numeric prototype centroids so SemanticDecoder reconstructs meaningful features
  store.update_prototype_state(c_cat.value, {1.0, 0.0, 0.5}, {0.9, 0.1}, {0.8, 0.2}, 0.12, 6, 2);

  AttributeValue v_true;
  v_true.kind = AttributeValueKind::Boolean;
  v_true.bool_val = true;
  assert(store.assert_attribute(c_cat.value, a_mammal.value, v_true, Polarity::Affirmed, 0.95, 2).ok());
  // Reinforce essential attribute
  assert(store.assert_attribute(c_cat.value, a_mammal.value, v_true, Polarity::Affirmed, 0.96, 3).ok());

  AttributeValue v_var1, v_var2;
  v_var1.kind = AttributeValueKind::BinaryNumber;
  v_var1.num_val = BinaryNumericValue::from_i64(1);
  v_var2.kind = AttributeValueKind::BinaryNumber;
  v_var2.num_val = BinaryNumericValue::from_i64(2);
  bool conflict_triggered = false;
  assert(store.assert_attribute(c_cat.value, a_color.value, v_var1, Polarity::Affirmed, 0.70, 2).ok());
  assert(store.assert_attribute(c_cat.value, a_color.value, v_var2, Polarity::Affirmed, 0.85, 4,
                                kInvalidMkbId, &conflict_triggered).ok());
  assert(conflict_triggered);

  // Bind multiple multilingual lexical words to ONE concept ID (KUCING / CAT / GATO)
  // AND verify similar words CAT / CAR / BAT do NOT merge concepts.
  {
    LexicalDecoder lex(true);
    assert(lex.bind_lexical_form(c_cat.value, "KUCING", "id", 1.0, true).ok());
    assert(lex.bind_lexical_form(c_cat.value, "CAT", "en", 0.98, false).ok());
    assert(lex.bind_lexical_form(c_cat.value, "GATO", "es", 0.95, false).ok());
    assert(lex.bind_lexical_form(c_car.value, "CAR", "en", 1.0, true).ok());
    assert(lex.bind_lexical_form(c_bat.value, "BAT", "en", 1.0, true).ok());

    assert(lex.realize_id(c_cat.value, "id").text == "KUCING");
    assert(lex.realize_id(c_cat.value, "en").text == "CAT");
    assert(lex.realize_id(c_cat.value, "es").text == "GATO");
    assert(lex.lookup_candidates("CAT").front().first == c_cat.value);
    assert(lex.lookup_candidates("CAR").front().first == c_car.value);
    assert(lex.lookup_candidates("BAT").front().first == c_bat.value);

    // Disable lexical decoder and confirm SemanticDecoder still works 100%
    lex.set_enabled(false);
    assert(!lex.realize_id(c_cat.value, "en").status.ok());

    SemanticDecoder sem(true);
    auto rec = sem.decode_concept(store, c_cat.value);
    assert(rec.found);
    assert(rec.has_conflicts);
    assert(rec.epistemic_state == EpistemicState::Contradictory);
    assert(rec.features.expected_target.size() == 2);
    assert(std::abs(rec.features.expected_target[0] - 0.8) < 1e-9);
  }
  // Here LexicalDecoder is COMPLETELY OUT OF SCOPE / DELETED.
  // Serialize with strip_token_payloads=true and deserialize into a fresh store!
  const auto binary_snapshot = store.serialize_binary(true, true);
  MkbSnapshotHeader hdr;
  auto restored = MkbConceptStore::deserialize_binary(binary_snapshot, &hdr);
  assert(restored.ok());
  assert((hdr.flags & kMkbFlagNoLexicalSurface) != 0);

  // Confirm raw snapshot contains ZERO source text strings ("KUCING", "CAT", "GATO")
  const std::string blob_str(reinterpret_cast<const char*>(binary_snapshot.data()),
                             binary_snapshot.size());
  assert(blob_str.find("KUCING") == std::string::npos);
  assert(blob_str.find("GATO") == std::string::npos);
  assert(blob_str.find("CAT") == std::string::npos);

  SemanticDecoder pure_sem(true);
  auto dec = pure_sem.decode_concept(restored.value, c_cat.value);
  assert(dec.found);
  assert(dec.identity.canonical_id == c_cat.value);
  assert(dec.active_attributes.size() >= 2);
  assert(pure_sem.evaluate_attribute_query(restored.value, c_cat.value, a_mammal.value, &v_true) ==
         SemanticDecoder::QueryVerdict::Supported);
  assert(pure_sem.evaluate_attribute_query(restored.value, c_cat.value, a_color.value) ==
         SemanticDecoder::QueryVerdict::Contradictory);

  // Resolve conflict cleanly while preserving historical attribute versions!
  std::uint64_t chosen_ver = 0;
  for (const auto& ab : restored.value.find_concept(c_cat.value)->attributes) {
    if (ab.attr_id == a_color.value && ab.value.equals_semantic(v_var2)) {
      chosen_ver = ab.version;
    }
  }
  assert(chosen_ver > 0);
  assert(restored.value.resolve_attribute_conflict(c_cat.value, a_color.value, chosen_ver, 5).ok());
  auto after_res = pure_sem.decode_concept(restored.value, c_cat.value);
  assert(!after_res.has_conflicts);
  assert(!after_res.historical_attributes.empty());  // History preserved!
}

void test_relations_multihop_and_composition() {
  std::cout << "[TEST] Directed Relations, Antisymmetry, Multi-Hop & Novel Composition...\n";
  MkbConceptStore store;
  auto a = store.create_concept(1).value;
  auto b = store.create_concept(1).value;
  auto c = store.create_concept(1).value;

  store.update_prototype_state(a, {1.0, 0.0, 0.0}, {1.0, 0.0}, {0.6, 0.2}, 0.1, 5, 1);
  store.update_prototype_state(b, {0.0, 1.0, 0.0}, {0.0, 1.0}, {0.2, 0.8}, 0.1, 5, 1);
  store.update_prototype_state(c, {0.0, 0.0, 1.0}, {0.5, 0.5}, {0.5, 0.5}, 0.1, 5, 1);

  auto attr1 = store.register_attribute_schema(AttributeValueKind::Boolean, true, 0, 1).value;
  auto attr2 = store.register_attribute_schema(AttributeValueKind::Boolean, true, 1, 1).value;
  AttributeValue vt;
  vt.kind = AttributeValueKind::Boolean;
  vt.bool_val = true;
  store.assert_attribute(a, attr1, vt, Polarity::Affirmed, 0.9, 1);
  store.assert_attribute(a, attr1, vt, Polarity::Affirmed, 0.9, 2);
  store.assert_attribute(b, attr2, vt, Polarity::Affirmed, 0.9, 1);
  store.assert_attribute(b, attr2, vt, Polarity::Affirmed, 0.9, 2);

  // Antisymmetric transitive relation IS_A + non-transitive relation NEXT_TO
  auto r_isa = store.register_relation_type(make_rel_spec(true, false, true)).value;
  auto r_next = store.register_relation_type(make_rel_spec(false, false, true)).value;

  // A -> IS_A -> B, B -> IS_A -> C, and test cycle C -> IS_A -> A
  bool c_anti = false;
  assert(store.assert_relation(a, r_isa, b, 0.95, 1, 0, Polarity::Affirmed, kInvalidMkbId, &c_anti).ok());
  assert(!c_anti);
  // Reverse direction B -> IS_A -> A on antisymmetric relation MUST detect conflict!
  assert(store.assert_relation(b, r_isa, a, 0.40, 2, 0, Polarity::Affirmed, kInvalidMkbId, &c_anti).ok());
  assert(c_anti);
  // Verify directional check: A->B exists while B->C only exists forward
  assert(store.assert_relation(b, r_isa, c, 0.90, 2).ok());
  assert(store.assert_relation(c, r_isa, a, 0.85, 3).ok());  // Intentional cycle edge in KB

  SemanticDecoder sem(true);
  // A -> C via B (2 hops) succeeds without infinite loop despite C->A cycle!
  auto paths_ac = sem.reason_multi_hop(store, a, c, 4, 4, r_isa);
  assert(!paths_ac.empty());
  assert(paths_ac[0].reached_target);
  assert(paths_ac[0].nodes.size() == 3);

  // Non-transitive relation must NOT chain over 2 hops when required_rel_type = r_next
  auto x = store.create_concept(1).value;
  auto y = store.create_concept(1).value;
  auto z = store.create_concept(1).value;
  assert(store.assert_relation(x, r_next, y, 0.9, 1).ok());
  assert(store.assert_relation(y, r_next, z, 0.9, 1).ok());
  auto paths_xz_nontrans = sem.reason_multi_hop(store, x, z, 4, 4, r_next);
  assert(paths_xz_nontrans.empty());  // Blocked because r_next is not transitive!

  // Phase 1.1: 2-hop composition rule (r_first, r_second) -> r_comp succeeds while partial 1-hop is rejected!
  auto r_second = store.register_relation_type(make_rel_spec(false, false, false)).value;
  auto r_comp = store.register_relation_type(make_rel_spec(false, false, false)).value;
  auto r_first_spec = make_rel_spec(false, false, false);
  r_first_spec.compositions.push_back(BinaryCompositionRule{r_second, r_comp, 0.90, true});
  auto r_first = store.register_relation_type(r_first_spec).value;
  auto p1 = store.create_concept(1).value;
  auto p2 = store.create_concept(1).value;
  auto p3 = store.create_concept(1).value;
  assert(store.assert_relation(p1, r_first, p2, 0.95, 1).ok());
  assert(store.assert_relation(p2, r_second, p3, 0.90, 2).ok());
  auto paths_xz_comp = sem.reason_multi_hop(store, p1, p3, 4, 4, r_comp);
  assert(!paths_xz_comp.empty());
  assert(paths_xz_comp[0].reached_target);
  assert(paths_xz_comp[0].nodes.size() == 3);
  assert(std::abs(paths_xz_comp[0].cumulative_confidence - 0.95 * 0.90 * 0.90) < 1e-9);
  auto paths_xy_incomplete = sem.reason_multi_hop(store, p1, p2, 4, 4, r_comp);
  assert(paths_xy_incomplete.empty());  // Partial 1-hop must NOT falsely satisfy r_comp!

  // Compositional concept formation on unseen (a, r_next, c) with empirical verification
  const std::vector<double> emp_obs = {0.5, 0.0, 0.5};
  const std::vector<double> emp_tgt = {0.55, 0.35};
  auto comp1 = store.compose_concepts(a, r_next, c, true, 5, emp_obs, emp_tgt);
  assert(comp1.status.ok());
  assert(comp1.is_novel);
  assert(comp1.empirically_verified);
  assert(comp1.empirical_mse >= 0.0 && comp1.empirical_mse < 0.01);
  assert(comp1.composed_concept_id != kInvalidMkbId);
  assert(!comp1.inherited_attributes.empty());

  // Repeating identical composition must report is_novel == false (no fake novelty!)
  auto comp2 = store.compose_concepts(a, r_next, c, true, 6, emp_obs, emp_tgt);
  assert(comp2.status.ok());
  assert(!comp2.is_novel);
  assert(comp2.composed_concept_id == comp1.composed_concept_id);
}

void test_incremental_learning_and_red_queen_integration() {
  std::cout << "[TEST] Incremental Learning & RedQueenAgent Cognitive Core Integration...\n";
  RedQueenConfig cfg;
  cfg.obs_dim = 4;
  cfg.action_dim = 2;
  cfg.target_dim = 2;
  cfg.pc_hidden_dim = 16;
  cfg.latent_dim = 8;
  cfg.vsa_dim = 64;
  cfg.wm_slots = 8;
  cfg.enable_mkb_cognitive_coupling = true;
  cfg.seed = 42ULL;

  RedQueenAgent agent(cfg);

  // Train agent cleanly on two distinct well-separated patterns so concepts form & predict well
  const math::Vector obs1 = make_vec({1.0, 0.0, 0.0, 0.0});
  const math::Vector tgt1 = make_vec({0.8, 0.2});
  const math::Vector obs2 = make_vec({0.0, 1.0, 0.0, 0.0});
  const math::Vector tgt2 = make_vec({0.2, 0.8});

  DeliberationResult last1, last2;
  for (int i = 0; i < 8; ++i) {
    DeliberationInput in1;
    in1.observation = obs1;
    in1.target = tgt1;
    in1.dt = 0.05;
    in1.base_lr = 0.05;
    in1.enable_plasticity = true;
    last1 = agent.deliberate_step(in1);

    DeliberationInput in2;
    in2.observation = obs2;
    in2.target = tgt2;
    in2.dt = 0.05;
    in2.base_lr = 0.05;
    in2.enable_plasticity = true;
    last2 = agent.deliberate_step(in2);
  }

  assert(!agent.discovered_concepts().empty());
  const auto mkb_stats = agent.mkb_store().compute_stats();
  assert(mkb_stats.active_concept_count >= 2);
  assert(last1.active_mkb_concept_id != kInvalidMkbId);
  assert(last2.active_mkb_concept_id != kInvalidMkbId);
  assert(last1.active_mkb_concept_id != last2.active_mkb_concept_id);
  assert(last1.mkb_gate_used);

  // Decode MKB concepts and verify decode MSE < 0.05
  auto dec1 = agent.decode_mkb_concept(last1.active_mkb_concept_id);
  assert(dec1.found && dec1.expected_target.size() == 2);
  double mse1 = 0.5 * ((dec1.expected_target[0] - tgt1[0]) * (dec1.expected_target[0] - tgt1[0]) +
                       (dec1.expected_target[1] - tgt1[1]) * (dec1.expected_target[1] - tgt1[1]));
  assert(mse1 < 0.05);

  // Consolidate and verify MKB binary anchor created (not just literal text tag)
  agent.snapshot_consolidation_anchors();
  agent.consolidate(4, 0.01);
  const auto* c_rec1 = agent.mkb_store().find_concept(last1.active_mkb_concept_id);
  assert(c_rec1 != nullptr);
  bool has_binary_anchor_attr = false;
  for (const auto& ab : c_rec1->attributes) {
    if (ab.active && ab.value.kind == AttributeValueKind::Boolean && ab.value.bool_val) {
      has_binary_anchor_attr = true;
    }
  }
  assert(has_binary_anchor_attr);

  // Register VSA relation checked -> mirrored into MKB store + LexicalDecoder
  auto vw = agent.register_relation_checked("CONCEPT_ALPHA", "CAUSES", "CONCEPT_BETA", 0.9, "exp", true);
  assert(vw.stored);
  assert(agent.mkb_store().compute_stats().relation_instance_count >= 1);

  // OOD query on unified MKB Uncertainty Gate MUST abstain
  const math::Vector obs_ood = make_vec({0.0, 0.0, 0.0, 1.0});
  auto gate_ood = agent.evaluate_mkb_gate(obs_ood);
  assert(gate_ood.should_abstain);
  assert(gate_ood.state == EpistemicState::Unknown ||
         gate_ood.state == EpistemicState::OutOfDistribution);

  // Inject an unresolved attribute conflict on MKB concept 1 -> gate & reason_about() must see it
  auto attr_test = agent.mkb_store().register_attribute_schema(AttributeValueKind::Boolean, false, -1, 50).value;
  AttributeValue vt, vf;
  vt.kind = AttributeValueKind::Boolean;
  vt.bool_val = true;
  vf.kind = AttributeValueKind::Boolean;
  vf.bool_val = false;
  assert(agent.mkb_store().assert_attribute(last1.active_mkb_concept_id, attr_test, vt, Polarity::Affirmed, 0.9, 51).ok());
  assert(agent.mkb_store().assert_attribute(last1.active_mkb_concept_id, attr_test, vf, Polarity::Affirmed, 0.9, 52).ok());
  auto gate_conflict = agent.evaluate_mkb_gate(obs1);
  assert(gate_conflict.has_conflict);
  assert(gate_conflict.state == EpistemicState::Contradictory);
  auto r_res = agent.reason_about(obs1);
  assert(r_res.epistemic_uncertainty >= 0.45);

  // Disable LexicalDecoder and confirm SemanticDecoder + deliberate_step continue working!
  // Train a pure MKB/Concept entry (allow_dam_write = false) so SemanticDecoder supplies
  // fast semantic concept prediction directly without DAM shadowing.
  const math::Vector obs3 = make_vec({0.0, 0.0, 0.8, 0.6});
  const math::Vector tgt3 = make_vec({0.6, 0.9});
  DeliberationResult last3;
  for (int i = 0; i < 6; ++i) {
    DeliberationInput in3;
    in3.observation = obs3;
    in3.target = tgt3;
    in3.dt = 0.05;
    in3.base_lr = 0.05;
    in3.enable_plasticity = true;
    in3.allow_dam_write = false;
    last3 = agent.deliberate_step(in3);
  }
  agent.mkb_lexical_decoder().set_enabled(false);
  DeliberationInput probe;
  probe.observation = obs3;
  probe.dt = 0.05;
  probe.force_strategy = true;
  probe.forced_strategy = CognitiveStrategy::FastAssociativeRecall;
  auto probe_res = agent.deliberate_step(probe);
  assert(probe_res.active_mkb_concept_id == last3.active_mkb_concept_id);
  assert(probe_res.mkb_decoded_prediction_used);

  // Phase 3 Perception readiness interface test
  agent.mkb_lexical_decoder().set_enabled(true);
  PerceptionConceptInput pinp;
  pinp.modality_source_code = 0x3001U;
  pinp.domain_code = 7;
  pinp.feature_vector = {0.5, 0.5, 0.5, 0.5};
  pinp.confidence = 0.88;
  pinp.epistemic_uncertainty = 0.22;
  pinp.step = 60;
  auto p_res = agent.ingest_perception_concept(pinp);
  assert(p_res.ok());
  assert(agent.mkb_store().find_concept(p_res.value) != nullptr);
}

void test_efficiency_accounting() {
  std::cout << "[TEST] Honest 14-Metric Efficiency Benchmark (Small vs Large)...\n";
  auto chars = benchmark_char_encoding_schemes();
  assert(chars.size() == 12);
  for (const auto& c : chars) {
    assert(c.exact_roundtrip);
    assert(c.encoded_bits > 0);
  }

  // Small dataset (high fixed schema/decoder overhead) -> should report honest overhead
  auto small = benchmark_mkb_dataset("small_test", 4, 2, 1, 1, 1, CharEncodingScheme::PrefixFreeTiered);
  assert(small.raw_text_bytes > 0);
  assert(small.total_serialized_with_lex_bytes >= small.total_serialized_no_lex_bytes);
  assert(small.reconstruction_accuracy >= 0.99);

  // Large reusable multi-experience dataset -> MKB binary store smaller than raw JSON text
  auto large = benchmark_mkb_dataset("large_test", 400, 12, 4, 3, 6, CharEncodingScheme::PrefixFreeTiered);
  assert(large.total_serialized_no_lex_bytes < large.raw_text_bytes);
  assert(large.compression_ratio_no_lex > 1.0);
  assert(large.saves_memory_no_lex);
  assert(large.mkb_semantic_only_bytes == large.total_serialized_no_lex_bytes);
  assert(large.mkb_lex_plus_sem_bytes == large.total_serialized_with_lex_bytes);
  assert(large.interned_text_dict_bytes > 0);
}

void test_phase1_1_legacy_isolation_and_gmem_gate() {
  std::cout << "[TEST] Phase 1.1 Legacy Coupling Isolation & g_mem Gate Consistency...\n";
  RedQueenConfig def_cfg;
  assert(!def_cfg.enable_mkb_cognitive_coupling);

  auto run_default_sequence = []() {
    RedQueenConfig cfg;
    cfg.obs_dim = 4;
    cfg.action_dim = 2;
    cfg.target_dim = 2;
    cfg.vsa_dim = 64;
    cfg.seed = 777ULL;
    RedQueenAgent ag(cfg);
    std::ostringstream oss;
    for (int i = 0; i < 6; ++i) {
      DeliberationInput di;
      di.observation = make_vec({1.0, 0.2 * i, 0.0, 0.0});
      di.target = make_vec({0.7, 0.3});
      auto r = ag.deliberate_step(di);
      assert(!r.mkb_gate_used);
      assert(!r.mkb_decoded_prediction_used);
      assert(r.active_mkb_concept_id == kInvalidMkbId);
      oss << r.output_prediction[0] << ":" << r.output_prediction[1] << "|";
    }
    ag.register_relation_checked("A", "REL", "B", 0.9, "exp", false);
    assert(ag.mkb_store().concepts().empty());
    assert(ag.mkb_store().relations().empty());
    assert(ag.mkb_store().experiences().empty());
    return oss.str();
  };
  assert(run_default_sequence() == run_default_sequence());

  // Coupled mode: g_mem >= 0.7 gate freezes expected_target updates identically for cp & mkb
  RedQueenConfig ccfg;
  ccfg.obs_dim = 4;
  ccfg.action_dim = 2;
  ccfg.target_dim = 2;
  ccfg.vsa_dim = 64;
  ccfg.enable_mkb_cognitive_coupling = true;
  ccfg.seed = 888ULL;
  RedQueenAgent coupled(ccfg);
  const math::Vector o1 = make_vec({1.0, 0.0, 0.0, 0.0});
  const math::Vector t1 = make_vec({0.85, 0.15});
  DeliberationResult first;
  for (int i = 0; i < 3; ++i) {
    DeliberationInput di;
    di.observation = o1;
    di.target = t1;
    di.enable_plasticity = true;
    first = coupled.deliberate_step(di);
  }
  assert(first.active_mkb_concept_id != kInvalidMkbId);
  const auto before_mc = coupled.mkb_store().find_concept(first.active_mkb_concept_id)->expected_target;
  const auto before_cp = coupled.discovered_concepts()[first.active_concept_id].expected_target;

  // Force FastAssociativeRecall (drives g_mem high >= 0.7) with adversarial flipped target:
  // both cp and MKB expected_target must resist corruption when g_mem >= 0.7!
  DeliberationInput high_mem_in;
  high_mem_in.observation = o1;
  high_mem_in.target = make_vec({-5.0, 5.0});
  high_mem_in.enable_plasticity = true;
  high_mem_in.force_strategy = true;
  high_mem_in.forced_strategy = CognitiveStrategy::FastAssociativeRecall;
  auto high_res = coupled.deliberate_step(high_mem_in);
  assert(high_res.strategy_gains[0] >= 0.7);
  const auto after_mc = coupled.mkb_store().find_concept(first.active_mkb_concept_id)->expected_target;
  const auto after_cp = coupled.discovered_concepts()[first.active_concept_id].expected_target;
  assert(after_mc == before_mc);
  assert(std::abs(after_cp[0] - before_cp[0]) < 1e-12);
}

void test_phase1_1_vsa_mkb_bidirectional_conflict_sync() {
  std::cout << "[TEST] Phase 1.1 Bidirectional Provenance-Locked VSA <-> MKB Conflict Sync...\n";
  RedQueenConfig cfg;
  cfg.obs_dim = 4;
  cfg.action_dim = 2;
  cfg.target_dim = 2;
  cfg.vsa_dim = 256;
  cfg.enable_mkb_cognitive_coupling = true;
  cfg.seed = 999ULL;
  RedQueenAgent agent(cfg);

  auto w1 = agent.register_relation_checked("ANIMAL_1", "HABITAT", "FOREST", 0.9, "obs_a", false);
  auto w2 = agent.register_relation_checked("ANIMAL_1", "HABITAT", "OCEAN", 0.85, "obs_b", false);
  assert(w1.stored && w2.stored && w2.conflict_triggered);
  assert(agent.vsa_conflict_count() == 2);
  assert(agent.mkb_store().compute_stats().conflict_count >= 1);

  // Unresolved conflicts must NOT be silently erased by remove_relation_triple
  const auto* c_src = agent.mkb_store().find_by_vsa_hash(MkbConceptStore::hash_symbol_key("ANIMAL_1"));
  const auto* c_for = agent.mkb_store().find_by_vsa_hash(MkbConceptStore::hash_symbol_key("FOREST"));
  assert(c_src && c_for);
  auto out_before = agent.mkb_store().outgoing_relations(c_src->concept_id, true);
  assert(out_before.size() == 2);
  assert(!agent.mkb_store().remove_relation_triple(
      c_src->concept_id, out_before[0]->relation_type_id, c_for->concept_id, 0, false));

  // Resolving in VSA must resolve MKB too while preserving historical provenance!
  assert(agent.resolve_relation_conflict("ANIMAL_1", "HABITAT", "OCEAN", "field_verification"));
  assert(agent.vsa_conflict_count() == 0);
  assert(agent.mkb_store().compute_stats().conflict_count == 0);
  auto out_active = agent.mkb_store().outgoing_relations(c_src->concept_id, true);
  auto out_all = agent.mkb_store().outgoing_relations(c_src->concept_id, false);
  assert(out_active.size() == 1);
  assert(out_all.size() == 2);
  assert(out_active[0]->resolved && !out_active[0]->has_conflict);
}

void test_phase1_1_long_horizon_memory_plateau() {
  std::cout << "[TEST] Phase 1.1 Long-Horizon Memory Plateau (7.5k steps, MKB OFF vs ON)...\n";
  auto off_rows = benchmark_mkb_long_horizon(false, 7500);
  auto on_rows = benchmark_mkb_long_horizon(true, 7500);
  assert(!off_rows.empty() && !on_rows.empty());
  assert(off_rows.back().active_concepts == 0);
  assert(off_rows.back().experience_count == 0);
  // Bounded by <=48 observation prototypes + bounded VSA symbolic entities (<= 2*48) + retired buffer (<=16)
  assert(on_rows.back().active_concepts <= 144);
  assert(on_rows.back().retired_concepts <= 16);
  assert(on_rows.size() >= 3 &&
         on_rows.back().active_concepts == on_rows[on_rows.size() - 2].active_concepts);
  assert(on_rows.back().experience_count > 0 && on_rows.back().experience_count <= 256);
  assert(on_rows.back().vsa_fact_count <= 48);
  assert(on_rows.back().tracked_bytes_per_step < on_rows.front().tracked_bytes_per_step);
}

}  // namespace

int main() {
  test_bitstream_and_crypto();
  test_character_encoding_and_words();
  test_binary_numbers();
  test_concept_identity_lexical_separation_and_semantic_decoder();
  test_relations_multihop_and_composition();
  test_incremental_learning_and_red_queen_integration();
  test_efficiency_accounting();
  test_phase1_1_legacy_isolation_and_gmem_gate();
  test_phase1_1_vsa_mkb_bidirectional_conflict_sync();
  test_phase1_1_long_horizon_memory_plateau();
  std::cout << "ALL PHASE 1 / 1.1 MKB TESTS PASSED.\n";
  return 0;
}
