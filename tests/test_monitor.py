import torch

from dualfd.monitor import color_stats, diversity_stats, save_image_grid, within_group_stats


def test_within_group_distance_separates_collapse_from_diversity():
    groups, size, dim = 5, 4, 8
    centres = 10 * torch.randn(groups, 1, dim)
    collapsed = centres.expand(groups, size, dim).reshape(-1, dim)  # same output for every seed
    diverse = (centres + torch.randn(groups, size, dim)).reshape(-1, dim)
    assert within_group_stats(collapsed, size)["diversity/within_prompt_dist"] < 1e-5
    assert within_group_stats(diverse, size)["diversity/within_prompt_dist"] > 1.0
    # the overall spread does not see the difference: prompts still differ from each other
    assert diversity_stats(collapsed)["diversity/mean_pairwise_dist"] > 5.0


def test_color_stats_and_grid(tmp_path):
    white, black = torch.ones(2, 3, 8, 8), torch.zeros(2, 3, 8, 8)
    assert abs(color_stats(white)["color/brightness"] - 1.0) < 1e-5
    assert color_stats(black)["color/brightness"] == 0.0
    red = torch.zeros(1, 3, 8, 8)
    red[:, 0] = 1.0
    stats = color_stats(red)
    assert stats["color/red"] == 1.0 and stats["color/green"] == 0.0 and stats["color/saturation"] == 1.0
    save_image_grid(torch.rand(5, 3, 8, 8), tmp_path / "grid.png")
    from PIL import Image

    assert Image.open(tmp_path / "grid.png").size == (24, 16)  # 3 columns x 2 rows of 8 px
