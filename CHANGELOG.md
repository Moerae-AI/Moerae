# Changelog

All notable changes to this project will be documented in this file.

## [1.2.2] - 2026-08-22

### Bug Fixes

- Nfpm --target needs an existing directory, not an auto-name hint
## [1.2.1] - 2026-08-22

### Bug Fixes

- Make .deb/.rpm packaging actually run, via cargo-dist publish-jobs

### Miscellaneous Tasks

- *(release)* Prepare v1.2.1
## [1.2.0] - 2026-08-22

### Bug Fixes

- Search without -c must not create a conversation; refuse instead of guessing

### Miscellaneous Tasks

- *(release)* Prepare v1.2.0
## [1.1.0] - 2026-08-22

### Features

- *(release)* Generate CHANGELOG.md with git-cliff, consumed by cargo-dist

### Bug Fixes

- Restore real stderr before printing CLI error messages
- Point repository URLs at Moerae-AI/Moerae, drop dead .deb/.rpm install docs

### Miscellaneous Tasks

- *(release)* Prepare v1.0.2
- *(release)* Retarget staged release to v1.1.0
## [1.0.1] - 2026-04-09

### Bug Fixes

- Display metadata and not data when exceed token limit
## [1.0.0] - 2026-04-09

### Features

- Initial version of Moerae
[1.2.2]: https://github.com/Moerae-AI/Moerae/compare/v1.2.1..v1.2.2
[1.2.1]: https://github.com/Moerae-AI/Moerae/compare/v1.2.0..v1.2.1
[1.2.0]: https://github.com/Moerae-AI/Moerae/compare/v1.1.0..v1.2.0
[1.1.0]: https://github.com/Moerae-AI/Moerae/compare/v1.0.1..v1.1.0
[1.0.1]: https://github.com/Moerae-AI/Moerae/compare/v1.0.0..v1.0.1
[1.0.0]: https://github.com/Moerae-AI/Moerae/tree/v1.0.0

