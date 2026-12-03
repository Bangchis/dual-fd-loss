"""Configuration schema. Every tunable value lives here and is set from YAML.

Usage:
    cfg = load_config("configs/flux2_klein.yaml", ["train.batch_size=8", "loss.type=closed_form_fd"])
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional

from omegaconf import MISSING, OmegaConf


@dataclass
class EncoderConfig:
    # "identity" (features = flattened input, for toy runs) or "timm:<model name>".
    name: str = MISSING
    pretrained: bool = True
    # Side length fed to the encoder; null = the model's own default.
    input_size: Optional[int] = None
    # Images per forward/backward pass through the encoder.
    chunk_size: int = 8


@dataclass
class ProjectionConfig:
    mode: str = "pca_whiten"  # pca_whiten | pca | none
    k: int = 256  # number of principal directions kept
    eps: float = 1e-6  # floor on eigenvalues of the real covariance


@dataclass
class DualConfig:
    critic_lr: float = 0.03
    lr_decay_steps: int = 0  # 0 = constant step size (keep constant while the generator moves)
    max_rel_step: float = 0.05  # trust region: max relative change of A per update
    # Eigenvalues of A kept in [1/c, c]; null = off. A regulariser: it bounds how hard the critic
    # stretches features, at the price of slower convergence when the generator starts far away.
    eig_clip: Optional[float] = None


@dataclass
class ClosedFormConfig:
    ema_decay: float = 0.999
    shrinkage: float = 0.0  # 0 = plain FD-loss; >0 pulls the generated covariance to the real one
    solve_every: int = 1  # recompute the transport map every n updates
    eps: float = 1e-6


@dataclass
class HigherOrderConfig:
    """Optional matching of moments of order >= 3 (see dualfd/losses/higher_order.py)."""

    enabled: bool = False
    orders: List[int] = field(default_factory=lambda: [3, 4])
    weight: float = 1.0
    num_random_directions: int = 256  # in addition to the k principal axes
    clip: float = 5.0  # projections are clamped to [-clip, clip]
    ema_decay: float = 0.99
    start_after_updates: int = 0  # let the Fréchet part work alone for this many updates
    seed: int = 0


@dataclass
class LossConfig:
    type: str = "dual_fd"  # dual_fd | closed_form_fd
    normalize: bool = False  # divide the loss by its detached value (as FD-loss does)
    normalize_eps: float = 0.01
    lagged: bool = False  # true: score the batch with statistics from before it was added
    dual: DualConfig = field(default_factory=DualConfig)
    closed_form: ClosedFormConfig = field(default_factory=ClosedFormConfig)
    higher_order: HigherOrderConfig = field(default_factory=HigherOrderConfig)


@dataclass
class ToyGeneratorConfig:
    noise_dim: int = 16
    data_dim: int = 32
    hidden_dim: int = 128
    num_layers: int = 3


@dataclass
class Flux2KleinConfig:
    model_id: str = MISSING
    height: int = 512
    width: int = 512
    num_steps: int = 1  # sampling steps of the student
    grad_through_all_steps: bool = False  # false: gradient through the last step only
    weights_dtype: str = "bf16"  # dtype of the frozen weights: bf16 | fp16 | fp32
    lora_rank: int = 64
    lora_alpha: int = 64
    lora_target_modules: List[str] = field(default_factory=list)
    gradient_checkpointing: bool = True
    max_sequence_length: int = 512  # prompt tokens
    text_encoder_device: str = "same"  # "same" as the generator, or e.g. "cpu"
    # Teacher sampling (frozen multi-step model, used to build the reference set).
    teacher_steps: int = 50
    teacher_guidance_scale: float = 4.0


@dataclass
class GeneratorConfig:
    type: str = MISSING  # toy | flux2_klein
    # Samples per forward pass in the no-grad stage / per backward pass in the grad stage.
    chunk_size: int = 4
    decode_chunk_size: int = 2
    toy: ToyGeneratorConfig = field(default_factory=ToyGeneratorConfig)
    flux2_klein: Flux2KleinConfig = field(default_factory=Flux2KleinConfig)


@dataclass
class DataConfig:
    # Text file with one prompt per line; null for unconditional generators.
    prompts_file: Optional[str] = None
    # Statistics (mu, sigma) of reference features under `encoder`, see scripts/compute_stats.py.
    reference_stats: str = MISSING
    # Reference feature file (scripts/extract_features.py). Needed for loss.higher_order and for
    # the sample-based evaluation metrics; statistics alone are not enough for those.
    reference_features: Optional[str] = None


@dataclass
class TrainConfig:
    output_dir: str = MISSING
    device: str = "auto"  # auto | cpu | cuda | cuda:0 ...
    seed: int = 0
    steps: int = 2000
    batch_size: int = 16
    # Extra samples generated without gradient each step, only to update the statistics / critic.
    stat_refresh_batch: int = 0
    # Generated samples used to initialise the statistics / critic before training.
    warm_start_samples: int = 0
    # Alternatively, initialise from a cached feature file of the student at initialisation
    # (scripts/extract_features.py --source student): no generation needed. Takes precedence.
    warm_start_features: Optional[str] = None
    warm_start_epochs: int = 1  # passes over that file (each pass = len / batch_size critic updates)
    lr: float = 1e-5
    lr_schedule: str = "constant"  # constant | cosine
    warmup_steps: int = 100
    weight_decay: float = 0.0
    betas: List[float] = field(default_factory=lambda: [0.9, 0.95])
    grad_clip: Optional[float] = 1.0
    autocast: str = "none"  # none | bf16 | fp16 (CUDA only)
    log_every: int = 10
    eval_every: int = 200
    save_every: int = 1000
    resume: Optional[str] = None


@dataclass
class EvalConfig:
    # Fixed (prompt, seed) pairs regenerated at every evaluation: image grid + colour statistics.
    num_fixed: int = 16
    # > 1: every fixed prompt is generated with this many different seeds (num_fixed must be a
    # multiple of it), which gives a within-prompt diversity number and, in the image grid, one
    # prompt per row when num_fixed = repeats^2.
    fixed_prompt_repeats: int = 1
    # Samples for Fréchet-distance estimates; 0 disables them.
    fd_samples: int = 0
    # Random directions for the sample-based metrics (sliced Wasserstein, held-out moment errors).
    num_metric_directions: int = 256
    # Optional encoder NOT used for training, with its own reference statistics.
    heldout_encoder: Optional[EncoderConfig] = None
    heldout_reference_stats: Optional[str] = None


@dataclass
class Config:
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    projection: ProjectionConfig = field(default_factory=ProjectionConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    generator: GeneratorConfig = field(default_factory=GeneratorConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)


def load_config(path: str, overrides: Optional[List[str]] = None) -> Any:
    """Schema defaults <- YAML file <- ``key=value`` overrides. Unknown keys raise."""
    cfg = OmegaConf.merge(OmegaConf.structured(Config), OmegaConf.load(path))
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    return cfg


def save_config(cfg: Any, path: str) -> None:
    OmegaConf.save(cfg, path)
