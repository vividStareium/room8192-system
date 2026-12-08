# Licensing & Third-Party Notices

## 1. Upstream Simulator (`upstream/`)
- Source: `kachi-dev/uma-race-simulator` pinned at revision `83b3ae13f54fceecbc69e45347176986e3cf074a`
- License: MIT License — full text in `UPSTREAM-LICENSE.txt` and `upstream/LICENSE`
- Community patch: `first-quarter.patch` (SHA256 `e4c1dd30f5cdb21633e521a9a68c5607578d49bb3f5e9746fd98fbe55860312f`), pre-applied with LF line endings to `upstream/src/sim/record.rs`, `upstream/src/sim/skill/trigger/kind.rs`, and `upstream/src/sim/skill/trigger/window.rs`.

## 2. Rust Crate Dependencies (`Cargo.lock`)
- Full notice texts for the locked crates used on the Windows reference build are reproduced verbatim in `THIRD-PARTY-NOTICES.txt`.
- Linux builds using the identical locked `Cargo.lock` also compile target-conditional Unix crate `libc 0.2.191` (`MIT OR Apache-2.0`, https://github.com/rust-lang/libc). `syn 2.0.119` (`MIT OR Apache-2.0`) and `zerocopy-derive 0.8.62` (`BSD-2-Clause OR Apache-2.0 OR MIT`) also appear in `Cargo.lock` as optional/feature-conditional entries.
- `rusqlite 0.32.1` (`MIT`) compiles bundled SQLite via `libsqlite3-sys 0.30.1` (`MIT`; SQLite itself is in the public domain).

## 3. Separate Pinned Data Assets (`data-rival-final/`)
- The pinned data files (`master_sim.db`, `race_paramdefine.json`, `courseeventparam/10606.json`, `coursepath/*.json`, `alpha_selected.json`) are separately sourced runtime data pinned by SHA256 in `rival_data_manifest.final.json` (`3b5a7a45432b3eb0e523598bd4d8b457a74fd55edf61c9b55bccdda4ad80e60b`) and are outside the MIT source license of `uma_race_sim`.
