# Contributing to DeepEP-for-sail

Thank you for your interest in contributing to DeepEP-for-sail, a PPU-oriented fork of DeepEP. We welcome improvements to expert-parallel communication, PPU support, and the experience of building and using the library.

## Before You Start

- **Open an issue first** for significant changes, new features, or public API changes so maintainers can discuss the approach before implementation.
- **Check existing issues and pull requests** to avoid duplicating work.
- **Keep changes focused** on a single problem or feature. Separate unrelated refactoring and formatting from functional changes.
- **Respect licenses**: follow [LICENSE](LICENSE) and the licenses applicable to dependencies and third-party files. Preserve existing copyright and attribution notices, including those from DeepSeek.

## Getting Started

1. **Fork this repository** and clone your fork locally.
2. **Create a working branch**. Prefer `<type>/<short-description>`, using lowercase letters, digits, and hyphens, such as `fix/dispatch-layout`, `perf/icn-combine`, or `docs/contribution-guide`.

   ```bash
   git checkout -b fix/dispatch-layout
   ```

3. **Make and validate your changes** using the development and testing instructions below.
4. **Commit with a DCO sign-off**, reference the relevant issue, and push your branch. Replace the example file, branch, and issue reference with those for your contribution.

   ```bash
   git add path/to/changed-file
   git commit -s -m "fix: correct dispatch layout" -m "Explain the problem, solution, and relevant limitations." -m "Refs #<issue-number>"
   git push --set-upstream origin fix/dispatch-layout
   ```

5. **Open a pull request** against the appropriate target branch, normally `master`, and include the validation results.

## What We're Looking For

- **Correctness fixes**: reproducible dispatch/combine failures, synchronization bugs, memory-safety issues, and build or runtime problems.
- **Performance improvements**: measured optimizations to communication, quantization, scheduling, or communication-computation overlap.
- **PPU and transport support**: improvements for Zhenwu 810 / 810E / M890, ICN Link and ICN Switch domains, and supported RDMA NICs/providers.
- **Usability and testing**: clearer diagnostics, reliable distributed tests, and better integration with PPU-enabled PyTorch.
- **Documentation**: accurate installation instructions, API examples, workload descriptions, and benchmark methodology.

## Development and Validation

### Build Environment

Set up the SAIL SDK, PPU-enabled PyTorch, and the communication dependencies described in [README.md](README.md#quick-start). Build and run device tests on a compatible PPU host.

- **Legacy V1** uses `Buffer` with either `sailshmem` or `pccl_gin`, selected at build time with `DEEPEP_BACKEND`.
- **V2** uses `ElasticBuffer` and requires GIN-capable PCCL, independently of the selected Legacy backend.
- Legacy supports both AOT and JIT; heavyweight AOT kernels are disabled by default. V2 uses HGCC JIT.
- Keep the SDK compiler, dependency headers, and required libraries available at runtime for JIT compilation.

For an in-place Legacy sailSHMEM build, initialize the SDK environment and set `PPU_SDK`, `PPU_PATH`, and `SAILSHMEM_DIR`, then run:

```bash
DEEPEP_BACKEND=sailshmem python setup.py build_ext --inplace
```

To validate a PCCL GIN build, configure `PCCL_HOME` for a compatible PCCL installation and run:

```bash
DEEPEP_BACKEND=pccl_gin python setup.py build_ext --inplace
```

When changing shared Legacy kernel implementations or compilation paths, also validate an AOT-enabled build with `DEEPEP_DISABLE_AOT=0`. Select AOT with `DEEPEP_USE_JIT=0` only when that build includes it. Warm up each JIT kernel configuration outside graph capture before testing graph execution.

### Functional Tests

Use the repository's functional and performance tests. The following commands are examples for an eight-card M890 host; adjust ranks, workload sizes, and topology options to your environment.

**Legacy intranode and low-latency communication**:

```bash
python tests/legacy/test_intranode.py --num-pernode 8 --num-tokens 1024 --hidden-size 7168 --num-experts 384 --num-topk 6
python tests/legacy/test_low_latency.py --num-pernode 8 --num-tokens 128 --hidden-size 7168 --num-experts 384 --num-topk 6
```

**Legacy quantized low-latency communication on M890**:

```bash
python tests/legacy/test_low_latency.py --num-pernode 8 --num-tokens 128 --hidden-size 7168 --num-experts 384 --num-topk 6 --use-fp8 --quant-mode group
python tests/legacy/test_low_latency.py --num-pernode 8 --num-tokens 128 --hidden-size 7168 --num-experts 384 --num-topk 6 --use-mxfp4
```

**V2 expert-parallel communication**, when the build includes V2:

```bash
python tests/elastic/test_ep.py --num-processes 8 --num-tokens 1024 --hidden 7168 --num-experts 384 --num-topk 6 --allow-hybrid-mode 0
```

For cross-host validation, use [Legacy internode tests](tests/legacy/test_internode.py), [Legacy low-latency tests](tests/legacy/test_low_latency.py), and [V2 EP tests](tests/elastic/test_ep.py) as appropriate. Launch each script once per host: the script spawns its local PPU workers. Set `WORLD_SIZE` to the number of hosts, `RANK` to the host rank, and the same `MASTER_ADDR` and `MASTER_PORT` on every host. The test launcher also uses `DEEPEP_TEST_STORE_PORT`, which defaults to `MASTER_PORT + 1`; ensure both ports are reachable.

Run V2 hybrid tests with `--allow-hybrid-mode 1` on a suitable ICN + RDMA topology. ICN-only and RDMA paths are different validation cases; changing the mode flag does not change the physical topology. Use each test's `--help` for workload, graph, overlap, and stress-test options.

For changes to the distributed test launcher, [tests/test_distributed_launcher.py](tests/test_distributed_launcher.py) provides host-side shutdown and failure-handling checks without running DeepEP communication kernels. Changes to other V2 primitives should include the corresponding tests under [tests/elastic](tests/elastic).

### Validation Coverage

Select tests based on the affected code and describe the coverage in your pull request:

- Legacy V1 and V2 paths, where shared code is changed.
- Legacy sailSHMEM and PCCL GIN builds, where backend-independent code is changed.
- AOT and JIT behavior, including first-use compilation and cached execution.
- Relevant EP sizes, hidden dimensions, expert counts, TopK values, and balanced or imbalanced routing.
- BF16, INT8, FP8, and MXFP4 paths supported by the affected API and hardware. FP8/MXFP4 tests require M890; do not assume every format is supported by both V1 and V2.
- Cached handles, expanded layouts, asynchronous stream dependencies, receive hooks, graph replay, and SBO when affected.
- Initialization, resource teardown, invalid inputs, timeout behavior, and repeated execution when affected.

Keep correctness checks enabled when reporting functional validation. A single test case or compilation alone does not establish full feature coverage. State clearly which hardware-dependent tests were not run and why; documentation-only changes do not require communication benchmarks.

### Performance Results

For performance changes, provide before/after measurements on the same hardware, software, workload, and settings:

- Identify the PPU model, EP size, host count, ICN/RDMA topology, NIC/provider, SDK, PyTorch, and communication-library versions.
- Specify tokens per rank, hidden dimension, total experts, TopK, data types, quantization scale layout, and SM/QP configuration.
- Report latency in microseconds or bandwidth in GB/s with the traffic-accounting method. Distinguish physical link bandwidth from logical bandwidth and state whether local traffic is included.
- Separate main communication-kernel time from copy/reduction epilogues, GEMM, and end-to-end time.
- Exclude JIT compilation and warmup from steady-state measurements; report compilation changes separately when relevant.
- Include repeated measurements and correctness results, and explain any performance or numerical-accuracy tradeoffs.

## Code Style

### General Guidelines

- Match the existing style of the files you modify. Python and most C++/HGGC code use four spaces for indentation; do not introduce tabs or reformat unrelated code.
- Use clear names and follow the existing module's conventions, including `deep_ep` namespaces and type suffixes such as `_t`.
- Follow the surrounding C++ brace and template style. Prefer readable wrapping for long lines rather than enforcing a new repository-wide format.
- Keep public names, parameter defaults, return layouts, and handle semantics consistent with the documented API.
- Use the formatter/linter versions in [requirements-lint.txt](requirements-lint.txt) and limit formatting changes to files within your contribution.
- Check whitespace before submitting:

  ```bash
  git diff --check
  ```

### PPU Kernels and Compilation

- Follow the existing host launchers and JIT runtime rather than introducing a separate kernel-launch or compilation framework.
- Keep shared AOT/JIT implementations consistent. Device implementations live under [deep_ep/include/deep_ep](deep_ep/include/deep_ep); host bindings and launchers live under [csrc](csrc).
- Account for register use, shared memory, occupancy, transfer alignment, and warp divergence when changing performance-critical code.
- Preserve synchronization and memory-ordering invariants. Removing a barrier or fence requires a correctness argument and validation on the affected transport and PPU configurations.
- Do not add device instructions or quantization formats unsupported by the target product.

### Errors and Resource Management

- Use existing host/device assertions and error helpers appropriate to the module, such as `EP_HOST_ASSERT`, `EP_DEVICE_ASSERT`, `HGGC_CHECK`, `HG_CHECK`, and `PCCL_CHECK`.
- Keep device-side failure and timeout diagnostics actionable; do not replace a useful diagnostic with an unexplained termination.
- Follow the existing allocation, registration, ownership, and cleanup paths for communication buffers and transport resources.
- Preserve stream/event dependencies and tensor lifetimes, including low-latency buffer reuse and cached routing metadata.
- Release resources only after their users have finished, in dependency order.

### Comments and Documentation

- Explain non-obvious constraints, algorithmic assumptions, and synchronization invariants rather than restating the code.
- Update API examples and environment-variable descriptions when changing public behavior.
- Keep public documentation in English and describe PPU platforms by product model. Do not present upstream measurements as results from this fork.

## Significant Changes and New Features

Changes to public APIs, token/scale layouts, transport protocols, or supported platforms require design discussion. Explain the impact on both Legacy V1 and V2, compatibility, dependencies, memory consumption, numerical behavior, and validation requirements.

For a substantial feature:

1. Open an issue describing the use case and proposed scope.
2. Discuss its fit with DeepEP-for-sail maintainers.
3. Document the design, testing plan, and expected performance impact in the issue or an agreed design document.
4. Agree on the approach before implementation.
5. Submit a focused pull request referencing the discussion and design.

Discuss workarounds for external SDK, driver, framework, or communication-library issues before adding them. Explain the root cause and the circumstances in which a workaround is needed.

## Pull Request Guidelines

- Use a clear title and explain the problem, solution, and relevant limitations.
- Reference the related issue. Use `Refs #123` for related or partial work and `Closes #123` only when the pull request resolves it.
- Summarize functional validation and before/after performance results, with commands and configurations sufficient to reproduce them.
- Resolve conflicts with the target branch and address relevant integration changes before merging. Being behind alone does not require rewriting published history.
- Avoid force-pushing branches used by other contributors. If you rewrite your own published branch, coordinate with reviewers and use `--force-with-lease` rather than an unconditional force push.
- Keep generated build outputs, caches, machine-specific settings, credentials, and unrelated files out of the contribution.

### Commit Messages

Write concise English messages describing the complete change:

- Use a nonempty imperative title and leave the second line blank.
- Explain the problem, solution, and relevant limitations. For breaking changes, describe the impact and migration.
- Reference a real, relevant issue. Use `Refs #123` for related or partial work; use `Closes` or `Fixes` only when resolving it and intending closure. Cross-repository references such as `Refs owner/repo#123` are also supported by GitHub.
- Include an author-matching DCO sign-off as described below.

A `feat`, `fix`, `docs`, `test`, `refactor`, `perf`, or `chore` prefix is recommended. Aim for a short title, preferably within 50 characters, and use one to three brief bullets or a short paragraph for the description. Preserve proper nouns, acronyms, and code identifiers.

Example (issue number and identity are placeholders):

```text
fix: validate dispatch buffer capacity

- reject insufficient capacity before launching communication
- preserve the existing receive layout and handle contract

Refs #123
Signed-off-by: Your Name <your@email.com>
```

### Signed Commits

All contributions must include a DCO sign-off to certify that you have the right to submit the change:

```bash
git commit -s -m "Summarize your change" -m "Explain the problem, solution, and relevant limitations." -m "Refs #<issue-number>"
```

This adds `Signed-off-by: Your Name <your@email.com>`. At least one sign-off must exactly match the commit author's name and email. GitHub noreply addresses are accepted when they match the author identity.

The sign-off certifies your agreement with the Developer Certificate of Origin (DCO); it is distinct from cryptographic commit signing.

```text
Developer Certificate of Origin
Version 1.1

Copyright (C) 2004, 2006 The Linux Foundation and its contributors.

Everyone is permitted to copy and distribute verbatim copies of this
license document, but changing it is not allowed.


Developer's Certificate of Origin 1.1

By making a contribution to this project, I certify that:

(a) The contribution was created in whole or in part by me and I
    have the right to submit it under the open source license
    indicated in the file; or

(b) The contribution is based upon previous work that, to the best
    of my knowledge, is covered under an appropriate open source
    license and I have the right under that license to submit that
    work with modifications, whether created in whole or in part
    by me, under the same open source license (unless I am
    permitted to submit under a different license), as indicated
    in the file; or

(c) The contribution was provided directly to me by some other
    person who certified (a), (b) or (c) and I have not modified
    it.

(d) I understand and agree that this project and the contribution
    are public and that a record of the contribution (including all
    personal information I submit with it, including my sign-off) is
    maintained indefinitely and may be redistributed consistent with
    this project or the open source license(s) involved.
```

## Code Review and Communication

Maintainers review contributions for correctness, synchronization, memory safety, numerical behavior, performance, supported-platform coverage, and consistency with the existing APIs. Respond to questions, update tests and documentation as needed, and keep validation results current when revising a pull request.

Use GitHub Issues for reproducible bug reports and feature proposals, and pull requests for code review. Include workload parameters, environment details, logs, and a minimal reproduction where possible. Remove credentials and private infrastructure information before sharing logs or traces.

For usage and integration help, refer to [README.md](README.md#interfaces-and-examples), the examples under [tests](tests), or ask in the relevant issue or pull request.

Thank you for helping improve DeepEP-for-sail!
