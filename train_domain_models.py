"""Command-line entrypoint for SLAI's shared domain-model trainer."""


def main(argv=None):
    from src.training.domain_models.trainer import main as train
    return train(argv)


if __name__ == "__main__":
    raise SystemExit(main())
