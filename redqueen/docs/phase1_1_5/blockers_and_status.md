# Phase 1.1.5 — Known Blockers & Honest Completion Status

- **Phase 0 Rebuilt Binary Parity (`BLOCKED`):** No git repository and no archived Phase 0 source tree or reference binaries exist on disk. Current `phase0_validation_lab` matches all published Phase 0 numeric anchors to 6 decimal places (`Selective ret=0.684499 fgt=0.163405`, `NoReplay ret=0.574349 fgt=0.246461`), and `test_phase0_p0_closure` passes `30/30`, but direct rebuilt-vs-archived binary bit comparison remains impossible and is honestly marked **`BLOCKED`**.
- **`test_stage6_2_integrity_repair` cwd note:** When run from `/tmp` to preserve historical `logs/`, 3 relative-path checks (`BA-1`, `BA-9`, `BA-10`) fail strictly because `logs/` and `src/` are not under `/tmp`; all 37 functional integrity checks pass.
- **Boundary Compliance:** Phase 1.2 and Phase 2 were NOT started. `/README.md` and all historical logs (`logs/phase0/`, `logs/phase1/`, `logs/phase1_1/`, `logs/phase1_1_1/`, `logs/stage6_*/`) remain untouched.
