# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Project rebranded from qwengine-ampere to **Inferion**
- Initial repository structure and governance documents
- Discovery phase artifacts (archived in Polish, translation pending)
- Project identity files (README, LICENSE, NOTICE, AGENTS.md, etc.)
- CI workflow scaffolding
- Upstream source provenance documentation
- Machine-readable provenance manifest (docs/provenance.json)
- Acknowledgements & Upstream Projects section in README

### Changed
- Repository URL updated to https://github.com/michupeel/inferion
- CLI name: `inferion`
- C++ namespace: `inferion`
- CMake project: `Inferion`
- Environment variable prefix: `INFERION_`
- NOTICE and THIRD_PARTY_NOTICES.md updated to reflect that Inferion is not a clean-room implementation

### Notes
- This project is in the **Discovery / Research phase**
- No end-to-end inference implementation exists yet
- All performance figures referenced in documentation are from upstream projects on different hardware