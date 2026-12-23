# SLAI implementation and verification

- Verify remote branch heads and the intended release before editing. For the
  maintained v2.5 implementation, target `SLAI-v.2.5`; do not infer that `main`
  is current or mix releases. Record the base commit in audit evidence.
- Investigate unexpectedly missing source, training packages, or public APIs
  against the pinned Git tree and history. Report branch damage or missing
  source in chat before continuing work that depends on it. Distinguish an
  incomplete local snapshot, an uninitialized submodule, an optional package,
  and an actual repository defect. Preserve intentional deletions.
- Reproduce confirmed defects when practical. Keep existing safety assertions,
  public contracts, and the central Governance authority enforceable. Never
  replace real shared modules with process-wide test stubs to hide imports.
- Never add application code to this repository, and never copy, sync, restore
  or vendor it or register it as a submodule. Every application has its own
  repository (for example The-Outsider-97/SPT) and is cloned into
  `applications/<name>`, which is ignored here. Only the shared
  `applications/tools` and `applications/assets` belong to SLAI.
- Run targeted and relevant integration tests, and attempt the full suite.
  Report exact commands, failures, collection errors, skips and environmental
  limits. Continuing after collection errors is diagnostic, not a passing run.
  Do not silently exclude tests or claim that unstarted CI verified anything.
- Reuse existing agents, configuration bindings, training, logging and
  communication facilities. New models require representative held-out data
  and measured value over existing methods. Synthetic fixtures establish
  mechanics, not production quality or release readiness.
