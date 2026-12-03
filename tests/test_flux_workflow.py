"""The documented FLUX workflow (docs/flux2_klein_4xH100.md), script by script, at toy size.

A tiny randomly initialised FLUX.2 klein pipeline -- including a text encoder and a tokenizer,
which the adapter tests do without -- is saved to disk and driven through the real scripts
with a config derived from configs/flux2_klein.yaml. This checks the plumbing only (loading
with from_pretrained, prompt encoding, sharded teacher sampling, feature files, statistics,
critic check, training with a warm start); the numbers mean nothing: the weights are random
and so are the encoders, which are re-initialised differently in every process.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

diffusers = pytest.importorskip("diffusers")
pytest.importorskip("peft")
pytest.importorskip("timm")
transformers = pytest.importorskip("transformers")
if not hasattr(diffusers, "Flux2KleinPipeline") or not hasattr(transformers, "Qwen3ForCausalLM"):
    pytest.skip("needs Flux2KleinPipeline and Qwen3ForCausalLM", allow_module_level=True)

ROOT = Path(__file__).resolve().parents[1]
SIZE, HIDDEN = 32, 8


def save_tiny_pipeline(out: Path, prompts: list) -> None:
    from diffusers import AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler, Flux2KleinPipeline, Flux2Transformer2DModel
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from transformers.models.qwen2 import tokenization_qwen2

    words = sorted({w for line in prompts for w in line.split()})
    vocab = {w: i for i, w in enumerate(["<pad>", "<unk>", "<|im_start|>", "<|im_end|>", "user", "assistant"] + words)}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer_cls = getattr(tokenization_qwen2, "Qwen2TokenizerFast", None) or tokenization_qwen2.Qwen2Tokenizer
    tokenizer = tokenizer_cls(tokenizer_object=backend, pad_token="<pad>", unk_token="<unk>", eos_token="<|im_end|>")
    tokenizer.chat_template = (
        "{% for m in messages %}<|im_start|> {{ m['role'] }} {{ m['content'] }} <|im_end|> {% endfor %}"
        "{% if add_generation_prompt %}<|im_start|> assistant {% endif %}"
    )
    text_encoder = Qwen3ForCausalLM(Qwen3Config(  # the pipeline reads hidden states 9, 18 and 27
        vocab_size=len(vocab), hidden_size=HIDDEN, intermediate_size=16, num_hidden_layers=28,
        num_attention_heads=2, num_key_value_heads=2, head_dim=4, max_position_embeddings=128, pad_token_id=0,
    ))
    transformer = Flux2Transformer2DModel(
        patch_size=1, in_channels=16, num_layers=1, num_single_layers=1, attention_head_dim=16,
        num_attention_heads=2, joint_attention_dim=3 * HIDDEN, timestep_guidance_channels=32,
        axes_dims_rope=(4, 4, 4, 4), guidance_embeds=False,
    )
    vae = AutoencoderKLFlux2(
        block_out_channels=(8, 16), down_block_types=("DownEncoderBlock2D",) * 2,
        up_block_types=("UpDecoderBlock2D",) * 2, layers_per_block=1, latent_channels=4,
        norm_num_groups=4, sample_size=SIZE,
    )
    Flux2KleinPipeline(
        scheduler=FlowMatchEulerDiscreteScheduler(), vae=vae, text_encoder=text_encoder,
        tokenizer=tokenizer, transformer=transformer,
    ).save_pretrained(out)


def run(script: str, *args) -> str:
    result = subprocess.run([sys.executable, str(ROOT / "scripts" / script), *map(str, args)],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-3000:]
    return result.stdout


def test_documented_workflow_runs_end_to_end(tmp_path):
    torch.manual_seed(0)
    prompts = [f"a {colour} {thing} number {i}" for i, (colour, thing) in enumerate(
        (c, t) for c in ("red", "blue", "old", "tiny") for t in ("cat", "house", "tree", "car", "bird", "river"))]
    (tmp_path / "prompts.txt").write_text("\n".join(prompts), encoding="utf-8")
    save_tiny_pipeline(tmp_path / "tiny_klein", prompts)

    ref, init = tmp_path / "reference", tmp_path / "student_init"
    cfg = OmegaConf.merge(OmegaConf.load(ROOT / "configs" / "flux2_klein.yaml"), {
        "generator": {"flux2_klein": {
            "model_id": str(tmp_path / "tiny_klein"), "height": SIZE, "width": SIZE, "weights_dtype": "fp32",
            "lora_rank": 4, "lora_alpha": 4, "gradient_checkpointing": False, "teacher_steps": 2,
            "max_sequence_length": 16}},
        "encoder": {"name": "timm:resnet10t", "pretrained": False, "input_size": SIZE},
        "eval": {"fd_samples": 8, "heldout_encoder": {"name": "timm:resnet18", "pretrained": False, "input_size": SIZE},
                 "heldout_reference_stats": str(ref / "stats_clip.pt")},
        "projection": {"k": 4},
        "data": {"prompts_file": str(tmp_path / "prompts.txt"), "reference_stats": str(ref / "stats_dinov2.pt"),
                 "reference_features": str(ref / "feats_dinov2.pt")},
        "train": {"device": "cpu", "autocast": "none", "batch_size": 4, "steps": 2, "eval_every": 2,
                  "save_every": 2, "log_every": 1, "output_dir": str(tmp_path / "run"),
                  "warm_start_features": str(init / "feats_dinov2.pt"), "warm_start_epochs": 2},
    })
    cfg.generator.flux2_klein.lora_target_modules = ["to_q", "to_k", "to_v", "to_out.0", "to_qkv_mlp_proj"]
    config = tmp_path / "config.yaml"
    OmegaConf.save(cfg, config)

    # step 0: teacher images in two shards, features and statistics for both encoders
    for start in (0, 8):
        run("sample_teacher.py", "--config", config, "--start", start, "--num", 8, "--out-dir", ref / "images",
            "--batch-size", 4)
    assert len(list((ref / "images").glob("*.png"))) == 16
    run("extract_features.py", "--config", config, "--source", "folder", "--images-dir", ref / "images",
        "--out", ref / "feats_dinov2.pt")
    run("extract_features.py", "--config", config, "--source", "folder", "--images-dir", ref / "images",
        "--encoder", "heldout", "--out", ref / "feats_clip.pt")
    run("compute_stats.py", "--features", ref / "feats_dinov2.pt", "--out", ref / "stats_dinov2.pt")
    run("compute_stats.py", "--features", ref / "feats_clip.pt", "--out", ref / "stats_clip.pt")
    run("extract_features.py", "--config", config, "--source", "student", "--num", 16, "--out", init / "feats_dinov2.pt")
    run("check_critic.py", "--config", config, "--features", init / "feats_dinov2.pt", "--out", init / "check.json")
    assert json.loads((init / "check.json").read_text())["critic_finite"]

    # step 1: both arms train, evaluate and checkpoint
    for name, overrides in (("dual", []), ("closed", ["loss.type=closed_form_fd"])):
        out = tmp_path / "run" / name
        run("train.py", "--config", config, f"train.output_dir={out}", "train.stat_refresh_batch=4", *overrides)
        rows = [json.loads(line) for line in (out / "eval.jsonl").read_text().splitlines()]
        assert [row["step"] for row in rows] == [0, 2]
        for key in ("fd/heldout_encoder", "fd/train_encoder", "diversity/within_prompt_dist", "color/brightness"):
            assert all(torch.isfinite(torch.tensor(row[key])) for row in rows), key
        assert (out / "samples" / "step_0000002.png").exists() and (out / "checkpoints" / "step_0000002.pt").exists()
