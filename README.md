# Stochastic Image Denoiser — Posterior Sampling with Annealed Langevin Dynamics

Score based image denoiser with Annealed Langevin dynamic, the method implemented follows the paper **[Stochastic Image Denoising by Sampling from the Posterior Distribution](https://arxiv.org/abs/2101.09552)** — B. Kawar, G. Vaksman, M. Elad (ICCV Workshops 2021), which turns a MMSE denoiser into a *score* estimator through Tweedie's formula and pluggs it into annealed Langevin dynamics to draw samples from the posterior.

Group project (team of 4) for the Statistical Machine Learning course at Sapienza University of Rome, run as a Kaggle competition.
Result: 6th place on the Kaggle leaderboard, RMSE = 0.07342



## Main implementations

- Wavelet (Biorthogonal & Symlet) and CNN MMSE denoisers used as score functions.
- Posterior sampling with annealed Langevin dynamics, with sampler hyper-parameters tuned by grid search.
- Perception–distortion trade-off verification as mentioned in the paper .

## Task and evaluation

| | |
|---|---|
| Input | 56×56 grayscale images, pixel values in [0, 1], flattened to 3136 columns |
| Data | paired noisy / clean training images + 100 noisy test images |
| Metric | per-image RMSE between denoised and clean pixels, averaged over all test images |



## Method

**Preprocessing.** Analysing the training pairs showed different noise distributions (Gaussian, Poisson and salt & pepper). We therefore applied a selective median filter, which replaces only saturated (0 or 1) pixels, to remove impulse noise before denoising.

**Wavelet score functions.** Through Tweedie's formula, any MMSE denoiser gives a score function. We tried two-level stationary wavelet denoisers:

- families: Biorthogonal (bior2.2, bior3.3) and Symlet (sym2, sym3)
- thresholding: Wiener vs. hard

| Wavelet | Thresholding | MSE | SSIM |
|---|---|---|---|
| sym2 | Wiener | **0.0072** | **0.8245** |
| bior2.2 | Wiener | 0.0073 | 0.8210 |
| sym3 | Wiener | 0.0073 | 0.8231 |
| bior3.3 | Wiener | 0.0076 | 0.8147 |
| sym2 | Hard | 0.0096 | 0.7659 |
| sym3 | Hard | 0.0098 | 0.7621 |
| bior2.2 | Hard | 0.0111 | 0.7343 |
| bior3.3 | Hard | 0.0127 | 0.7051 |


- **Wiener beats hard thresholding.** Hard thresholding sets too many coefficients to zero, which leaves the image blurry and poorly reconstructed.
- **2 vanishing moments beat 3.** The longer filters have a receptive field too wide to capture local noise patterns in 56×56 images.
- **The two families perform almost the same**, both in single-step denoising and on the leaderboard.
---
**CNN score function.** We then trained a DnCNN-style network as a learned MMSE denoiser:

- 17 conv layers with BatchNorm and ReLU, no downsampling
- **residual learning**: the network predicts the noise, and the output is `y − predicted_noise`
- MSE loss, so the network approximates the posterior mean E[x | y], which is the denoiser Tweedie's formula requires
- 32×32 patches with flip and rotation augmentation, Adam with weight decay chosen by grid search, early stopping.
- best validation MSE: **0.00478**

### Perception–distortion trade-off

- **CNN alone (posterior mean):** gives higher PSNR and SSIM but blurry images. It averages all plausible clean images, which smooths away fine detail.
- **CNN + Langevin (posterior sample):** gives sharper edges and texture. It commits to one plausible image instead of averaging, so some pixels move slightly away from the ground truth, and pixel-wise metrics like RMSE penalise that.

---

## Repository structure

```
.
├── README.md
├── denoiser.ipynb      # full pipeline: preprocessing → wavelets → CNN → Langevin → submission
├── requirements.txt
├── checkpoints/
│   └── dncnn_best.pt   # trained CNN weights + training history
└── data/               # competition CSVs (not included, see "How to run")
```

## How to run

The notebook runs picks automatically the device CUDA GPU, MPS or CPU. On a Kaggle T4 GPU a full run takes under 30 minutes, of which CNN training is about 20. The grid searches (CNN and Langevin) are left commented out because they take too long; their best results are written as comments in the code.

If `checkpoints/dncnn_best.pt` is present, the trained CNN and its training curves are loaded and training is skipped. Delete the file to retrain from scratch. 

## Reference

B. Kawar, G. Vaksman, M. Elad. *Stochastic Image Denoising by Sampling from the Posterior Distribution.* ICCV Workshops, 2021. [arXiv:2101.09552](https://arxiv.org/abs/2101.09552)
