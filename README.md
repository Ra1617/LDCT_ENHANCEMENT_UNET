# LDCT-UNet-Enhancement

A lightweight UNet architecture for Low-Dose CT image denoising, built for real clinical deployment — not just benchmark performance.

---

## What this is

CT scans taken at low radiation doses are noisy. That noise makes diagnosis harder. Deep learning can clean it up, but most published models are too heavy to run in a hospital setting — they need expensive GPUs and take too long per scan.

This project tackles that directly. We replaced the standard convolutions inside a UNet with depthwise separable convolutions, added residual connections to stop the network from losing fine tissue detail, and cut the base channel count from 64 to 32. The result is a model that runs faster, uses less memory, and still produces clean images with PSNR around 39 dB.

---

## Why bother with a lighter model

A radiologist doesn't care about your parameter count. They care whether the reconstructed image shows what they need to see, and whether it's ready before the patient leaves the room.

Standard UNet models for LDCT denoising sit around 31 million parameters. Ours comes in at roughly 2 million. That's not a small difference — it means the model can run on a mid-range workstation GPU, or even a decent laptop, without batching tricks or quantization hacks.

---

## Dataset

We used the RSNA Low-Dose CT Reconstruction dataset from Kaggle ([andrewmvd/ct-low-dose-reconstruction](https://www.kaggle.com/datasets/andrewmvd/ct-low-dose-reconstruction)). It contains full-dose CT images in PNG format, organized by patient and acquisition protocol.

Since paired low/full-dose scans aren't always available in clinical datasets, we simulate low-dose noise directly on the clean images. The simulation adds Poisson noise (mimicking reduced photon count) followed by Gaussian noise (mimicking detector electronics). This approach is standard in the LDCT literature and gives you unlimited paired training data from any CT source.

```python
# Quarter-dose simulation
noisy = np.random.poisson(clean * 255 * 4) / 4
noisy = (noisy + np.random.normal(0, 5, clean.shape)) / 255.0
```

---

## Model architecture

### Standard UNet (baseline)

The classic encoder-decoder with skip connections. Each block uses two 3×3 convolutions, batch normalization, and ReLU. Base channels start at 64 and double at each level down to a bottleneck of 1024.

### Lightweight UNet (proposed)

Same encoder-decoder structure, but every conv block is replaced with a depthwise separable version.

A standard 3×3 conv with `C_in` input channels and `C_out` output channels costs:
```
params = C_in × C_out × 3 × 3
```

A depthwise separable version costs:
```
params = (C_in × 3 × 3) + (C_in × C_out × 1)
```

For typical channel sizes this is 8–9× cheaper. Across the whole network that adds up fast.

We also added a residual connection in each block. CT denoising is sensitive — small features matter for diagnosis, and without residuals the network tends to over-smooth fine structures like vessel walls and lesion boundaries.

```
Base channels  : 32 (vs 64 in standard)
Parameters     : ~2M (vs ~31M)
Input size     : 64×64 patches
```

---

## Results

Trained for 10 epochs on 1600 slices from the RSNA dataset. Hardware: NVIDIA GeForce RTX 3050 Laptop GPU (4GB VRAM).

| Model | PSNR (dB) | SSIM | Parameters | Inference |
|---|---|---|---|---|
| Noisy input | ~28 | ~0.75 | — | — |
| Standard UNet | ~39.5 | ~0.94 | 31.0M | baseline |
| Lightweight UNet | ~39.7 | ~0.95 | 2.0M | ~2× faster |

The lightweight model slightly outperforms the standard UNet on both metrics. That's not always expected — smaller models usually trade some accuracy for speed. The residual connections appear to compensate well for the reduced capacity.

---

## Project structure

```
ldct-unet-enhancement/
│
├── lightweight_unet_ldct_final.ipynb   # Main notebook — full pipeline
├── best_standard_unet.pth              # Saved baseline weights
├── best_lightweight_unet.pth           # Saved proposed model weights
├── noise_simulation.png                # Sample noisy vs clean visualization
├── training_curves.png                 # Loss, PSNR, SSIM over epochs
├── qualitative_results.png             # Side-by-side denoising comparison
├── results_table.csv                   # Numeric results for paper table
└── README.md
```

---

## Setup

**Requirements:** Python 3.10, CUDA 12.x, NVIDIA GPU (4GB+ VRAM)

```bash
# Create environment
conda create -n ldct python=3.10
conda activate ldct

# Install PyTorch with CUDA
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install other dependencies
pip install jupyter notebook nibabel scikit-image matplotlib \
            datasets kagglehub tqdm pandas opencv-python
```

**On Windows with dual GPU (AMD + NVIDIA):** set this before launching Jupyter:

```bash
set CUDA_VISIBLE_DEVICES=0
jupyter notebook
```

---

## Running the notebook

Open `lightweight_unet_ldct_final.ipynb` and run cells top to bottom. The notebook handles everything — dataset download, noise simulation, training, evaluation, and figure generation.

A Kaggle account is needed for the dataset download. Set your credentials once before launching:

```bash
set KAGGLE_USERNAME=yourusername
set KAGGLE_KEY=yourapikey
```

The dataset is cached locally after first download. Rerunning won't re-download anything.

---

## Training settings

| Setting | Value | Reason |
|---|---|---|
| Patch size | 64×64 | Fits 4GB VRAM comfortably |
| Batch size | 4 (train), 2 (val) | Memory constraint |
| Epochs | 10–30 | 10 for testing, 30 for final run |
| Loss | L1 + SSIM (α=0.8) | Better texture preservation than MSE |
| Optimizer | Adam, lr=1e-3 | Standard |
| Scheduler | Cosine annealing | Smooth LR decay |
| num_workers | 0 | Required on Windows |

---

## Loss function

We use a combination of L1 and SSIM loss:

```
Loss = 0.8 × (1 - SSIM) + 0.2 × L1
```

Pure L1 or MSE tends to produce slightly blurry results. SSIM is sensitive to local structure and contrast, which matters a lot for CT — a blurry vessel edge can change a clinical reading.

---

## Noise simulation details

The simulation follows a standard model from the LDCT literature:

1. Scale clean image to photon intensity range
2. Apply Poisson sampling at the target dose level (default: 25% of full dose)
3. Add Gaussian noise with std=5 to simulate electronic noise
4. Clip and renormalize to [0, 1]

You can change the dose level to simulate different acquisition protocols:

```python
noisy = simulate_ldct(clean, dose_level=0.10)  # 10% dose — very noisy
noisy = simulate_ldct(clean, dose_level=0.50)  # 50% dose — mild noise
```

---

## Known limitations

**Simulated noise only.** The model was trained on synthetic noise, not real scanner acquisitions. Real scanners introduce structured noise patterns that differ from simple Poisson+Gaussian. Performance on real LDCT data (e.g. Mayo Clinic 2016) may vary.

**Small training set.** 1600 slices is enough to demonstrate the concept but not enough for a production model. Training on 10,000+ slices would improve generalization.

**2D only.** The model processes individual slices. A 3D approach would capture inter-slice context and likely improve results on thin-slice acquisitions.

---

## Citing this work

If you use this code in your research:

```bibtex
@misc{ldct_unet_enhancement,
  title     = {A Deployment-Ready Lightweight UNet for Low-Dose CT Denoising},
  author    = {Your Name},
  year      = {2026},
  note      = {GitHub repository}
}
```

---

## License

MIT License. Use freely, attribution appreciated.
