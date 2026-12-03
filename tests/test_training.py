"""End-to-end runs of the trainer and the step-0 scripts on the toy problem."""
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from dualfd.config import load_config
from dualfd.generators.toy import toy_target_samples
from dualfd.io import save_features
from dualfd.stats import moments, save_stats
from dualfd.trainer import Trainer

ROOT = Path(__file__).resolve().parents[1]
TOY_CONFIG = str(ROOT / "configs" / "toy.yaml")


def toy_cfg(tmp_path, **overrides):
    cfg = load_config(TOY_CONFIG)
    target = toy_target_samples(20_000, cfg.generator.toy.data_dim, seed=0)
    stats_path, features_path = tmp_path / "reference_stats.pt", tmp_path / "reference_features.pt"
    save_stats(stats_path, *moments(target), n=len(target), encoder="identity")
    save_features(features_path, target, "identity", "toy")
    dotlist = [
        f"data.reference_stats={stats_path}",
        f"data.reference_features={features_path}",
        f"train.output_dir={tmp_path / 'run'}",
        "train.steps=3000", "train.eval_every=3000", "train.log_every=3000", "train.save_every=3000",
        "eval.num_fixed=64", "eval.fd_samples=2048",
    ] + [f"{k}={v}" for k, v in overrides.items()]
    return OmegaConf.merge(cfg, OmegaConf.from_dotlist(dotlist))


def test_config_overrides_and_unknown_keys():
    cfg = load_config(TOY_CONFIG, ["train.batch_size=4", "loss.type=closed_form_fd"])
    assert cfg.train.batch_size == 4 and cfg.loss.type == "closed_form_fd"
    with pytest.raises(Exception):
        load_config(TOY_CONFIG, ["train.not_a_key=1"])


@pytest.mark.parametrize("loss_type", ["dual_fd", "closed_form_fd"])
def test_training_reduces_the_frechet_distance(tmp_path, loss_type):
    trainer = Trainer(toy_cfg(tmp_path, **{"loss.type": loss_type}), echo=False)
    start = trainer.evaluate()["fd/train_encoder"]
    end = trainer.fit()["fd/train_encoder"]
    assert end < 0.2 * start
    run = tmp_path / "run"
    assert (run / "config.yaml").exists() and (run / "train.jsonl").exists() and (run / "eval.jsonl").exists()
    assert (run / "checkpoints" / "step_0003000.pt").exists()


def test_resume_restores_generator_loss_and_step(tmp_path):
    cfg = toy_cfg(tmp_path, **{"train.steps": 50, "train.eval_every": 50, "train.save_every": 50})
    first = Trainer(cfg, echo=False)
    first.fit()
    checkpoint = tmp_path / "run" / "checkpoints" / "step_0000050.pt"
    resumed = Trainer(OmegaConf.merge(cfg, {"train": {"resume": str(checkpoint)}}), echo=False)
    assert resumed.step == 50
    for a, b in zip(first.generator.parameters(), resumed.generator.parameters()):
        assert torch.equal(a, b)
    assert torch.equal(first.loss.A, resumed.loss.A)


def test_stat_refresh_and_warm_start_run(tmp_path):
    cfg = toy_cfg(tmp_path, **{"train.steps": 20, "train.eval_every": 20, "train.save_every": 20,
                               "train.stat_refresh_batch": 32, "train.warm_start_samples": 128,
                               "loss.lagged": True})
    metrics = Trainer(cfg, echo=False).fit()
    assert all(v == v for v in metrics.values())  # no NaN


def test_training_with_higher_order_term_reports_sample_metrics(tmp_path):
    cfg = toy_cfg(tmp_path, **{"train.steps": 200, "train.eval_every": 200, "train.save_every": 200,
                               "loss.higher_order.enabled": True, "loss.higher_order.num_random_directions": 32})
    metrics = Trainer(cfg, echo=False).fit()
    for key in ("sample/sliced_wasserstein", "sample/moment_err_order3", "sample/moment_err_order4",
                "higher_order/tracked_err_order3"):
        assert key in metrics and metrics[key] == metrics[key]


def test_warm_start_from_cached_features_prepares_the_critic(tmp_path):
    cfg = toy_cfg(tmp_path)
    cold = Trainer(cfg, echo=False)
    student = cold._sample_features(2000)
    save_features(tmp_path / "student_init.pt", student, "identity", "student")

    warm_cfg = OmegaConf.merge(cfg, {"train": {"warm_start_features": str(tmp_path / "student_init.pt"),
                                               "warm_start_epochs": 4}})
    warm = Trainer(warm_cfg, echo=False)
    warm.warm_start()
    assert warm.loss.num_updates.item() == 4 * 2000 // cfg.train.batch_size

    def fd_after_map(trainer):
        x = trainer.loss.projector(student).double()
        return trainer.loss.working_fd_of_points(trainer.loss._targets(x))

    assert fd_after_map(warm) < 0.5 * fd_after_map(cold)  # cold critic is the identity map


def test_fixed_prompt_repeats_reports_within_prompt_diversity(tmp_path):
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("\n".join(f"prompt {i}" for i in range(40)), encoding="utf-8")
    cfg = toy_cfg(tmp_path, **{"train.steps": 5, "train.eval_every": 5, "train.save_every": 5,
                               "data.prompts_file": str(prompts), "eval.num_fixed": 64,
                               "eval.fixed_prompt_repeats": 8})
    trainer = Trainer(cfg, echo=False)
    assert trainer.measure_within_prompt
    assert "diversity/within_prompt_dist" in trainer.fit()
    with pytest.raises(ValueError):
        Trainer(OmegaConf.merge(cfg, {"eval": {"fixed_prompt_repeats": 5}}), echo=False)


def test_check_critic_script(tmp_path):
    cfg = toy_cfg(tmp_path)
    OmegaConf.save(cfg, tmp_path / "cfg.yaml")
    student = 0.3 * torch.randn(4000, cfg.generator.toy.data_dim) + 1.0
    save_features(tmp_path / "student.pt", student, "identity", "student")
    report_path = tmp_path / "report.json"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_critic.py"), "--config", str(tmp_path / "cfg.yaml"),
         "--features", str(tmp_path / "student.pt"), "--epochs", "8", "--out", str(report_path)],
        check=True, capture_output=True,
    )
    report = json.loads(report_path.read_text())
    assert report["critic_finite"]
    assert report["fd_after_dual_critic"] < 0.2 * report["fd_student"]
    assert report["fd_after_closed_form_map"] < 1e-3 * report["fd_student"]
