"""Use the two-stage RGB network with a noise map estimated from the input."""
import runpy

from torch import nn
from wavemux.dwt import estimate_image_sigma


def source_files(variant):
    if variant != "fastdvdnet":
        raise ValueError(variant)
    return ["models.py"]


class Center(nn.Module):
    uses_sigma = True

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, clip, sigma=None):
        if clip.ndim != 5 or clip.shape[1:3] != (5, 3):
            raise ValueError("FastDVDnet needs five RGB frames")
        if sigma is None:
            sigma = estimate_image_sigma(clip[:, 2])
        noise = sigma.to(clip).expand(-1, 1, *clip.shape[-2:])
        return self.net(clip.flatten(1, 2), noise)


def build(variant, root):
    cls = runpy.run_path(str(root / source_files(variant)[0]))["FastDVDnet"]
    return Center(cls(num_input_frames=5))
