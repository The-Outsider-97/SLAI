# LearningMemory checkpoint hardening — first implementation slice

Baseline: `SLAI-v.2.5` at `bfcda752254f5dc9111018e695426203ae16b3da`. This change is deliberately scoped to legacy replay checkpoint persistence, not system-wide Communication authorization or a replacement for SLAI's shared checkpoint manager.

## Changes

- New saves retain the existing `.pt` ZIP layout and compress only the pickle member with the standard library. Tensor storage remains uncompressed. Set `learning_memory.checkpoint_compression_level` to 0 to use the previous uncompressed format, or 1–9 to enable compression. The original staging archive is selected if compression would increase the file size.
- Stream the archive copy in bounded chunks, compare member names, uncompressed sizes and CRCs, and verify archive CRCs before publishing. Temporary files are cleaned up and the previous target is preserved if staging fails. Same-directory atomic replacement and file fsync improve crash safety; directory fsync and power-loss durability across filesystems are not established.
- Restricted Torch loading uses a scoped allowlist for Transition, NumPy reconstruction/dtypes and common containers; the automatic unrestricted pickle fallback is removed. `safe_checkpoint_load: false` is rejected. Unknown object types require a separately designed trusted migration; no original checkpoint is deleted. This is not a sandbox and does not make attacker-controlled archives safe.
- Torch is still required. The format does not yet provide incremental snapshots, historical experience archiving, retention, or bounded replay RAM. The current circular buffer can overwrite experiences. Application-specific types, other pickle protocols, and existing checkpoint manager integration need broader compatibility testing. No new dependency is introduced.

## Local component experiment

Python environment: Torch 2.10.0+cpu, NumPy 2.3.5. Three privately supplied legacy archives were compacted in temporary directories without modifying the inputs. Every decompressed ZIP member was byte-for-byte identical; all original and compacted files loaded using the restricted loader with a matching Transition namedtuple. A mixed tensor/NumPy checkpoint loaded successfully and an unsupported pickle global was rejected.

| Original bytes | Compacted bytes | Reduction |
|---:|---:|---:|
| 1,517,485 | 515,287 | 66.04% |
| 444,333 | 106,580 | 76.01% |
| 1,517,613 | 515,422 | 66.04% |

These are archive size measurements, not RAM or learning-throughput measurements. Full integration and CI have not been executed in the local environment. The supplied files are not included in the repository.

## Remaining release blockers

`BaseAgent.broadcast` still calls `SharedMemory.set` directly. The Communication facade requires host-provided identity, classification, recipient authorization and delivery; a governance-only check or arbitrary wrapper is not sufficient. A trusted composition root, protected SharedMemory access, tool/worker/delegation/export controls, and adversarial end-to-end coverage remain required. Do not claim system-wide authorization or production readiness from this checkpoint change.
