<div align="center">

# VBL

### Variation-Bounded Loss for Noise-Tolerant Learning

**Official PyTorch Implementation · AAAI 2026**

[![arXiv](https://img.shields.io/badge/arXiv-Paper-B31B1B?style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2511.12143)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)](https://opensource.org/licenses/MIT)

[Overview](#overview) · [Poster](#poster) · [Usage](#usage) · [Examples](#examples) · [Citation](#citation) · [Contact](#contact)

</div>

---

<a id="overview"></a>

## ✨ Overview

This repository provides training scripts for benchmark and real-world noisy-label learning with **Variation-Bounded Loss (VBL)**.

- **Losses:** VCE, VEL, and VSL, combined with NCE.
- **Noise types:** symmetric, asymmetric, instance-dependent, human, and real-world.
- **Datasets:** CIFAR-10, CIFAR-100, CIFAR-N, WebVision, and Clothing1M.

<!-- > [!NOTE]
> In the code, the combinations of NCE with VCE, VEL, and VSL are named `NCEandVCE`, `NCEandVEL`, and `NCEandVSL`, respectively. All three are configured for CIFAR-10 and CIFAR-100; WebVision and Clothing1M provide `VCE` and `NCEandVCE`. See [`config.py`](config.py) for dataset-specific loss settings. -->

<a id="poster"></a>

## 🖼️ Poster

![Variation-Bounded Loss poster](poster.png)

<a id="usage"></a>

## 🛠️ Usage

```bash
git clone https://github.com/cswjl/variation-bounded-loss.git && cd variation-bounded-loss
```

| Setting | Entry point | Datasets | Noise types |
| :--- | :--- | :--- | :--- |
| Benchmark | [`main.py`](main.py) | `cifar10`, `cifar100` | `symmetric`, `asymmetric`, `dependent`, `human` |
| Real-world | [`main_real_world.py`](main_real_world.py) | `webvision`, `clothing1m` | Real-world label noise |

| Argument | Description | Examples |
| :--- | :--- | :--- |
| `--dataset` | Dataset | `cifar10`, `cifar100`, `webvision`, `clothing1m` |
| `--loss` | Loss function  | `NCEandVCE`, `NCEandVEL`, `NCEandVSL`, `CE`, `GCE` |
| `--noise_type` | Noise type | `symmetric`, `asymmetric`, `dependent`, `human` |
| `--noise_rate` | Noise rate, or CIFAR-N label set with `human` | `0.8`, `worst`, `noisy100` |
| `--root` | Dataset root directory | `../data` (default) |


<details>
<summary><strong>📂 Repository structure</strong></summary>

```text
variation-bounded-loss/
├── main.py                 # Benchmark training
├── main_real_world.py      # Real-world dataset training
├── losses.py               # Loss function implementations
├── config.py               # Loss and regularization configurations
├── models.py               # Network architectures
├── utils.py                # Training and evaluation utilities
└── datasets/               # Data loaders, noise annotations, and dataset lists
```

</details>

<a id="examples"></a>

## 🚀 Examples

```bash
# CIFAR-10 · 80% symmetric noise · NCE + VCE
python3 main.py --dataset cifar10 --noise_type symmetric --noise_rate 0.8 --loss NCEandVCE

# CIFAR-10N · worst human labels · NCE + VCE
python3 main.py --dataset cifar10 --noise_type human --noise_rate worst --loss NCEandVCE

# WebVision · real-world noise · NCE + VCE
python3 main_real_world.py --dataset webvision --loss NCEandVCE
```

<a id="citation"></a>

## 🎓 Citation

If you find this work useful, please cite our [paper](https://arxiv.org/abs/2511.12143):

```bibtex
@inproceedings{wang2026variation,
  title={Variation-bounded loss for noise-tolerant learning},
  author={Wang, Jialiang and Zhou, Xiong and Liu, Xianming and Hu, Gangfeng and Zhai, Deming and Jiang, Junjun and Li, Haoliang},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={40},
  number={31},
  pages={26251--26259},
  year={2026}
}
```

<a id="contact"></a>

## 📬 Contact

Questions about the paper or code? Contact **Jialiang Wang** at [cswjl@stu.hit.edu.cn](mailto:cswjl@stu.hit.edu.cn).

---

<div align="center">

**⭐ Star us on GitHub — it motivates us a lot!**

</div>
