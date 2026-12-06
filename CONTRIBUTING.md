# Contributing to qwengine-ampere

Thank you for your interest in contributing!

## Current Status

This project is in the **Discovery phase**. The primary contribution opportunity
at this stage is reviewing and validating the architectural analysis, kernel
compatibility findings, and proposed port strategies.

## How to Contribute

### Reporting Issues
- Use GitHub Issues for bug reports, feature requests, and discussion
- Include your GPU model, driver version, and CUDA toolkit version when reporting hardware-specific issues
- Search existing issues before opening a new one

### Submitting Changes
1. Fork the repository
2. Create a feature branch (`feat/`, `fix/`, `docs/`, etc.)
3. Make your changes following the code style (see `.clang-format` and `.editorconfig`)
4. Ensure all documentation is in English
5. Commit with conventional commit messages (`type(scope): description`)
6. Submit a pull request against `main`

### Code Style
- C++20 / CUDA: Follow `.clang-format` configuration
- Documentation: Markdown, English only
- Commit messages: Conventional Commits format

### Research Contributions
- All technical claims must include evidence classification (VERIFIED, ESTIMATED, HYPOTHESIS, FAILED, NOT TESTED)
- Benchmark results must include full reproduction metadata
- Cite upstream sources with pinned commit SHAs

## License

By contributing, you agree that your contributions will be licensed under the
Apache License 2.0.