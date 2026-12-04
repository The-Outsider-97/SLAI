# STEM model artifacts

`domain_pairs/` is the default artifact root for **approved** DomainSurrogate /
DomainUncertaintyModel pairs:

```text
domain_pairs/<target_id>/<version>/{surrogate.json, uncertainty.json, pair.json}
domain_pairs/<target_id>/<version>.approval.json
domain_pairs/<target_id>/<version>.{evaluation,benchmark}.json
```

It is written only by `train_domain_models.py promote`, is git-ignored, and
ships empty. DS and DUM live in one immutable directory so that neither can be
replaced without the other. Write access to this directory is the trust
boundary: approval records are not signed.

See [`../../../training/domain_models/README.md`](../../../training/domain_models/README.md).
