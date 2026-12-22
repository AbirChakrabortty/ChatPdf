# Contributing

ChatPDF is a learning-oriented PDF Q&A project. Bug reports and concrete suggestions are welcome.

1. Search existing issues, then describe the problem, expected behavior and reproduction steps.
2. Include your Python version and platform. Use a synthetic or publicly shareable PDF, never personal documents or API keys.
3. For a proposed code change, create a branch, keep changes focused and explain why the change is useful.
4. Run `python -m unittest discover -s tests -v` and `python evaluate.py`. With dependencies installed, the Chroma integration test should also run rather than skip.
5. Update documentation and tests when behavior changes. Report skipped tests honestly.

There is no code license yet. Discuss licensing and contribution terms with the maintainer before submitting code for inclusion. Do not contribute material you do not have permission to share. For potential security issues, see [SECURITY.md](SECURITY.md).
