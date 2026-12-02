# Pretrained weights

The weights are hosted on Hugging Face, not in this repository:
https://huggingface.co/mri2sff/anon-i2i-t2-to-sff

| File | Model |
|---|---|
| `unet_baseline.pth` | no augmentation |
| `unet_augmented.pth` | generic nnU-Net-style augmentation |
| `unet_init.pth` | initial (untrained) weights shared by both models; only needed to retrain them exactly (optional) |

For inference, download the two model files into this folder. Add `unet_init.pth` only if you want to retrain the models from the same initial weights:

```
weights/
├── unet_baseline.pth
├── unet_augmented.pth
└── unet_init.pth        # optional, for training only
```

Either download them manually from the "Files and versions" tab, or run this
from the repository root (requires `pip install huggingface_hub`):

```python
from huggingface_hub import hf_hub_download

for name in ["unet_baseline.pth", "unet_augmented.pth"]:  # add "unet_init.pth" for retraining
    hf_hub_download(repo_id="mri2sff/anon-i2i-t2-to-sff", filename=name, local_dir="weights")
```

See the main [README](../README.md) for usage.
