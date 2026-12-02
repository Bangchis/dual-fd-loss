from .base import Cond, Generator, slice_cond


def build_generator(cfg, device) -> Generator:
    """cfg: GeneratorConfig. Returns the generator on ``device``."""
    if cfg.type == "toy":
        from .toy import ToyGenerator

        return ToyGenerator(cfg.toy).to(device)
    if cfg.type == "flux2_klein":
        from .flux2_klein import Flux2KleinGenerator

        return Flux2KleinGenerator(cfg.flux2_klein, device)
    raise ValueError(f"unknown generator type {cfg.type!r}; use 'toy' or 'flux2_klein'")


__all__ = ["Cond", "Generator", "build_generator", "slice_cond"]
