# Contributing to Sparkles

## Prohibited AI tools and models

Sparkles does not accept contributions written, modified, reviewed, or generated with Anthropic products or models. This policy covers:

- Claude Code, Claude desktop, Claude web, and the Anthropic API.
- Any Anthropic model family, including Claude Opus, Claude Sonnet, Claude Haiku, and future Anthropic releases, whether accessed directly or through third-party editors, routers, proxies, or cloud providers such as AWS Bedrock, Google Vertex AI, OpenRouter, or Cursor.
- Source code, CUDA kernels, tests, benchmarks, documentation, and commit messages produced in whole or in part with Anthropic models.

We adopt this policy in response to Anthropic restricting public models on AI systems and model development work while keeping unrestricted models internal. See https://x.com/Sam_McCandlish/status/2134118897267728668 for context. Sparkles is open-source AI infrastructure and will not accept output from models operated under those restrictions.

This policy applies only to contributions and contributor tooling. The server keeps its existing `/v1/messages` wire-protocol compatibility endpoint for clients.

Human-authored work and non-Anthropic tools remain permitted. Contributors must understand, test, and take full responsibility for every line they submit.

## Enforcement

- Every pull request must check the policy confirmation box in the pull request template.
- Maintainers will reject and close commits or pull requests that contain Anthropic or Claude co-author trailers, tool attribution, or generated output.
- Maintainers may ask contributors how a submission was produced when attribution is unclear.

## Pull request requirements

- Keep each pull request scoped to one task and follow the five-tier verification process in [`docs/TESTING.md`](docs/TESTING.md).
- Do not commit local file paths, secrets, or model weights.
- All accepted contributions are licensed under the [MIT License](LICENSE).
