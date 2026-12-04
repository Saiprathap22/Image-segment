# Four-Class Semantic Segmentation (person, car, chair, clock)

MSc Data Science – Research Methods in Data Science, Vision Individual Project
Author: Thammishetti Venkat Sai Prathap

Semantic segmentation of **person, car, chair and clock** (plus background) on a 700-image subset of
ADE20K and COCO. The notebook covers data decoding, exploratory data analysis, a stratified split,
nine controlled training experiments, two zero-shot pretrained baselines, a three-seed robustness
check, and a qualitative test on ten Gemini-generated images.

## Main results (test set, foreground mIoU over the four classes)

| Model | mIoU |
|---|---|
| B0 – U-Net, ResNet-34 encoder (reference) | 0.353 |
| E7b – SegFormer-B2, cross-entropy (best trained model) | 0.442 |
| E7b over 3 seeds | 0.437 ± 0.006 (vs B0 0.362 ± 0.008) |
| Zero-shot SegFormer-B2 (ADE20K) | 0.576 |

Full results, figures and discussion are in the report.

## Files

- `RMDS_4class_segmentation.ipynb` – the notebook, with all outputs from the run used in the report
- `Segmentation_Report.pdf` – the report

## How to run

1. Open the notebook in Google Colab (**File → Upload notebook**).
2. Put the dataset zip (`RMDS_segmentation_dataset_semA_2026.zip`) anywhere in your Google Drive.
3. Optional: put the Gemini test images (files named `01_…` to `10_…`) in a folder or zip called
   `gemini_images` in Google Drive.
4. **Runtime → Change runtime type → GPU** (T4 or better), then **Runtime → Run all**.
   A full run takes about 3 hours on a T4. Outputs are saved to `MyDrive/rmds_outputs`;
   with `RETRAIN = False`, models already saved there are reloaded instead of retrained.

## Data

The dataset was provided by the University of Hertfordshire for this module and is a subset of
ADE20K (Zhou et al., 2017) and COCO (Lin et al., 2014). It is **not included** in this repository.
