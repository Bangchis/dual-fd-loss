"""Sharding logic of scripts/sample_teacher.py, with a stand-in for the teacher."""
import contextlib
import importlib.util
from pathlib import Path

import torch

from dualfd.data import PromptSource
from dualfd.io import load_image

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("sample_teacher", ROOT / "scripts" / "sample_teacher.py")
sample_teacher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sample_teacher)


class FakeTeacher:
    """Returns images that depend only on the random generator it is given."""

    def __init__(self):
        self.calls = []

    def teacher_sample(self, generator, prompt):
        self.calls.append(list(prompt))
        return torch.rand(len(prompt), 3, 8, 8, generator=generator)


def make_prompts(tmp_path) -> PromptSource:
    path = tmp_path / "prompts.txt"
    path.write_text("\n".join(f"prompt {i}" for i in range(7)), encoding="utf-8")
    return PromptSource(str(path), seed=0)


def run(tmp_path, name, start, num, batch_size=4):
    teacher = FakeTeacher()
    generated = sample_teacher.sample_shard(
        teacher, make_prompts(tmp_path), start, num, batch_size, seed=3, out_dir=tmp_path / name,
        autocast=contextlib.nullcontext,
    )
    return teacher, generated


def test_shards_reproduce_a_single_run(tmp_path):
    run(tmp_path, "single", start=0, num=16)
    run(tmp_path, "sharded", start=0, num=8)
    run(tmp_path, "sharded", start=8, num=8)
    single = sorted((tmp_path / "single").glob("*.png"))
    sharded = sorted((tmp_path / "sharded").glob("*.png"))
    assert [p.name for p in single] == [f"{i:06d}.png" for i in range(16)] == [p.name for p in sharded]
    for a, b in zip(single, sharded):
        assert torch.equal(load_image(a), load_image(b))


def test_image_i_gets_prompt_i(tmp_path):
    teacher, _ = run(tmp_path, "out", start=5, num=6)
    used = [prompt for call in teacher.calls for prompt in call]
    assert used == [f"prompt {i % 7}" for i in range(5, 11)]
    listed = (tmp_path / "out" / "prompts_000005.txt").read_text(encoding="utf-8").split("\n")
    assert listed[:6] == used


def test_existing_images_are_skipped(tmp_path):
    _, first = run(tmp_path, "out", start=0, num=8)
    (tmp_path / "out" / "000005.png").unlink()  # lose one image of the second batch
    teacher, second = run(tmp_path, "out", start=0, num=8)
    assert first == 8 and second == 4  # only the incomplete batch is regenerated
    assert len(teacher.calls) == 1
    assert len(list((tmp_path / "out").glob("*.png"))) == 8
