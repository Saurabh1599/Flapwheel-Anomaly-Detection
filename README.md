# Flap Wheel Anomaly Detection

This repository contains a Convolutional Autoencoder (CAE) based anomaly detection system for flap wheels. The system is designed to inspect flap wheels during production or maintenance and automatically flag structural defects or wear using unsupervised learning.

## Approach

The anomaly detection pipeline consists of two main stages: **Smart Cropping** and **Autoencoder Reconstruction**.

### 1. Smart Cropping Logic
Before feeding images to the model, the background is removed and the flap wheel is isolated using a custom computer vision pipeline (available in `src/cropping_logic.ipynb`):
- **Training Images:** We use a robust logic that extracts the flap wheel using per-image best-thresholding, performs left-shaft trimming, and enforces a uniform canvas (e.g., 500x1500 for 50x10 wheels).
- **Validation Images:** We use an adapted pipeline that accounts for validation-specific variations (including anomalous wheels) while preserving the balanced margins and uniform framing required by the model.

### 2. Anomaly Detection via Autoencoder

An **Autoencoder** is a type of neural network that learns to compress input data into a lower-dimensional latent representation (encoding) and then reconstruct it back to its original form (decoding). 

<img src="./Images/Convolutional_autoencoder.jpg" alt="Autoencoder Architecture" width="800"/>

We train a Convolutional Autoencoder (CAE) exclusively on images of **healthy (Neuzustand) flap wheels**. 
- By only seeing healthy wheels during training, the autoencoder learns how to successfully compress and reconstruct flawless examples.
- When an anomalous flap wheel is fed into the network, the model struggles to reconstruct the unfamiliar defects (e.g., tears, excessive wear, missing flaps).
- We calculate a **Hybrid Reconstruction Error** using Structural Similarity Index (SSIM) and Mean Squared Error (MSE).
- A threshold is defined based on the maximum error seen on a validation set of healthy images. Any image with a reconstruction error exceeding this threshold is flagged as an anomaly.

## Results: Original vs. Reconstruction

*(The model accurately reconstructs healthy wheels but leaves artifacts or blurs around anomalies, causing a high error spike.)*

**50x10 Flap Wheel Reconstruction:**
<br>
<img src="./Images/50x10_recon_output.png" alt="50x10 Reconstruction" width="600"/>

**50x20 Flap Wheel Reconstruction:**
<br>
<img src="./Images/50x20_recon_output.png" alt="50x20 Reconstruction" width="600"/>

### Validation Performance

To evaluate the model, it was tested on a dataset of images containing anomalies. Below is a sample from the validation results showing images flagged as either anomalous or normal based on the reconstruction error threshold. 

*Note: Ideally, all validation images in this specific batch should have been flagged as anomalous, but the model incorrectly predicted some as normal. This indicates that while the autoencoder successfully identifies major structural defects, it is not yet perfectly sensitive to subtle anomalies and may require further fine-tuning.*

<img src="./Images/Validation_result.png" alt="Validation Results" width="800"/>

## Repository Structure

- `Images/`
  - Contains sample datasets of raw and cropped images, validation anomalies, and README graphics.
- `Models/`
  - `*.pth`: PyTorch model weights for the trained autoencoders.
- `src/`
  - `CAE_50x10_K80.ipynb` & `CAE_50x20_K80.ipynb`: Training notebooks for the two different flap wheel sizes.
  - `CAE_50x10_K80_validation.ipynb` & `CAE_50x20_K80_validation.ipynb`: Validation and inference notebooks that compute the anomaly scores.
  - `cropping_logic.ipynb`: OpenCV-based data preprocessing and smart cropping pipeline.

## Dataset Setup for Local Testing

The entire training and validation dataset is intentionally excluded from the repository due to its large size. However, we provide a small sample dataset in the `Images/` folder (containing raw, cropped, and anomalous validation images) to allow you to easily test the pipeline and autoencoder without downloading the full dataset.
