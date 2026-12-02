# Qadam wound model

A small on-device model that outlines an open wound in a phone photo, so that Qadam can measure the wound's area every week without the photo leaving the phone. It is used only for **wound measurement and tracking**. It does not screen feet, diagnose infection or ischaemia, or make referral decisions; those come from Qadam's IWGDF rule engine and a clinician.

| | |
|---|---|
| File | `wound_int8.onnx` (int8, 4.6 MB) |
| Architecture | U-Net, MobileNetV2 encoder (ImageNet-pretrained), 4.2 M parameters. Stage 1: 18 epochs on all sources; average of epochs 12–17; stage 2: 6 epochs fine-tuned on foot-ulcer sources only |
| Input | `input`: float32 `[1, 3, 384, 384]`, RGB, letterboxed on black, ImageNet mean/std normalised |
| Output | `logits`: float32 `[1, 1, 384, 384]`; wound where logit > 0 |
| Runtime | onnxruntime-web 1.31 (WebAssembly, 1 thread) |

## Results on data the model never saw

Measured once, after the model was chosen. Choices of checkpoint, input size and threshold were made on a separate internal check set drawn from the training data.

| Test set | Images | Dice (dataset) | Dice (per image) | Precision | Recall |
|---|---|---|---|---|---|
| FUSeg 2021 validation set (foot ulcers; same clinic as training, unseen photos) | 200 | **0.878** | 0.814 | 0.861 | 0.896 |
| Medetec foot ulcers (different source, never trained on) | 160 | **0.816** | 0.807 | 0.933 | 0.726 |
| AZH healthy skin and background (held out) | 40 | 2 of 40 images had any false wound over 1% of the frame; mean false area 0.103% | | | |

All rows use the shipped int8 file at 384 px, threshold 0.5. Native int8 inference takes about 0.05 s per photo on one desktop CPU thread, and about 0.5 s in a desktop browser (WebAssembly, one thread).

Dice = 2 × overlap ÷ (predicted area + true area). "Dataset" Dice pools all pixels, which is how the FUSeg challenge reports it. "Per image" averages each photo's score and is stricter when wounds are small. The best published FUSeg entries reach about 0.89 dataset Dice with much larger models.

## Training data

| Source | Images used | Licence / terms |
|---|---|---|
| FUSeg 2021 training set (Wang et al., UW–Milwaukee and AZH Wound Center) | 706 | Shared publicly for research; no formal licence |
| AZH wound patches (same group) | 545 | Shared publicly for research; no formal licence |
| WSNet "Wound-Seg" (Oota et al., WACV 2023) | 2379 | CC BY-NC 4.0 |
| AZH healthy skin and background patches | 160 | Shared publicly for research; no formal licence |

**Leakage control:** before training, every training image was compared with every test image, first by perceptual hash and then by ORB feature matching. 7 FUSeg, 512 AZH and 79 WSNet images were removed because they overlapped or could not be checked. AZH patches are crops of the same clinic's photos, and many turned out to be crops of FUSeg test photos.

**Augmentation:** random crops and scales, flips, rotations, hue, saturation and brightness jitter, darker and browner skin-tone shifts, gamma, blur, noise and JPEG compression. Most source photos are of lighter-skinned patients in the United States.

## Licence and permitted use

Because part of the training data is CC BY-NC and the rest has no formal licence, these weights are released for **research and non-commercial evaluation only**. Commercial use needs permission from the dataset owners, or retraining on data you hold the rights to.

## Limits

- Not yet validated on Pakistani patients, phone cameras or lighting. The planned Qadam pilot will measure this against clinician tracings.
- The area in cm² depends on the user tapping the two ends of a bank card's long edge (85.6 mm) lying flat next to the wound, with the photo taken straight on.
- It outlines the open wound only. It does not grade tissue (slough, granulation or necrosis) or depth.
- It is a measurement aid, not a medical device.

## Reproduce

`prep.py` (manifest and hash de-duplication) → `leak.py` (feature-match leakage check) → `cache.py` / `cache512.py` → `train.py` → `bnfix.py` (after averaging epochs 12–17) → `finetune.py` → `evaluate.py` → `export.py 384`.

## Citations

- Wang C. et al. FUSeg: The Foot Ulcer Segmentation Challenge. arXiv:2201.00414 (2022).
- Wang C. et al. Fully automatic wound segmentation with deep convolutional neural networks. Scientific Reports 10:21897 (2020).
- Oota S.R. et al. WSNet: Towards an Effective Method for Wound Image Segmentation. WACV 2023.
- Anisuzzaman D.M. et al. Multi-modal wound classification using wound image and location by deep neural network. Scientific Reports 12:20057 (2022).
