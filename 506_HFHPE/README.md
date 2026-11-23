# 506_HFHPE: High-Angle Robust Fast Head Pose Estimation

![GitHub](./assets/mit.svg) [![DOI](./assets/zenodo.23252206.svg)](https://doi.org/10.5281/zenodo.23252205) [![Ask DeepWiki](./assets/badge.svg)](https://deepwiki.com/PINTO0309/High-Angle_Robust_Fast_Head_Pose_Estimation)

A training, distillation and ONNX deployment pipeline for **one-pass yaw / pitch / roll head-pose estimation that stays robust at extreme head poses and under heavy occlusion while remaining light enough for CPU inference**.

- **Head pose on whole-head crops.** HFHPE runs on head boxes produced by an object detector. The whole head is localized stably regardless of its orientation, so the pipeline keeps estimating through profiles, strong back-tilt, the back of the head, and heavy occlusion.
- **Full-surround output.** Yaw covers the full 0–360° circle (including the back of the head), pitch covers −120…+120° (beyond +90° = back-tilt), and roll covers the full 360° of in-plane rotation. Every angle is regressed as a biternion (unit `cos/sin`) with a von Mises concentration κ as a per-angle confidence.
- **One-pass integrated graph.** A tiny roll branch estimates the in-plane rotation, the crop is derotated inside the ONNX graph (GridSample), and the yaw/pitch body then runs on the upright crop — one input, one run, six trigonometric outputs plus three confidences.
- The teacher is a DINOv3 ViT-L/16 (320×320); the students are a ViT-T/16, a PP-HGNetV2-B0 based CNN and a from-scratch MBConv CNN (all 64×64 input). Students are trained by online distillation from the teacher and exported to verified ONNX graphs.
- **Avoiding License Contamination Through the Use of Non-Commercial Data.** Train the model without using any data restricted to non-commercial use. This is to avoid wasting time on pointless debates regarding whether the generated model is non-commercial. As a trade-off for that advantage, it is not possible to make a precise performance comparison with all previous paper implementations benchmarked using datasets such as 300W-LP, AFLW200-3D, BIWI, and CMU-Panoptic. It should be noted that for the 300W-LP, AFLW200-3D, BIWI, and CMU-Panoptic datasets, benchmark figures derived from existing implementations do not accurately reflect real-world performance due to significant deficiencies in head pose distribution, real-world head occlusion, and background context diversity.
- Training data for yaw/pitch is **synthetic by gpt-image-2, plus 1,681 of the author's own self-portraits** (the SynthYawPitchPose dataset: 51,194 synthetic whole-head crops, 18.7k of them with large accessories such as masks, sunglasses and hats, every label reviewed by eye and 35.6k labels corrected by hand; plus 1,681 self-portrait crops, sources `synthetic_real_001` / `synthetic_real_002`, labeled with the teacher's pseudo-labels and corrected by hand where needed); the roll branch additionally adapts to real photographs whose roll ground truth is generated mechanically by rotation — no external pose label is ever used as a training target.
- **Roll is decoupled from yaw/pitch, by design.** Synthesizing a head at a prescribed yaw and pitch while keeping the composition intact is not difficult once the right generation conditions are met, but roll is hard to express, and a roll twist skews the directions along which yaw and pitch are estimated. Only yaw and pitch are therefore prescribed strictly: every yaw/pitch image is generated upright (roll assumed to be 0°), and roll is learned on its own from upright crops rotated in-plane by a known angle, which makes the roll ground truth exact.
- **[November 20, 2026] Joint yaw / pitch / roll models.** A second model family regresses yaw, pitch and roll from one backbone in a single pass, without the roll branch and the in-graph derotation (`hfhpe_vitt_ypr_kappa_*.onnx`, `hfhpe_dinov3_ypr_*.onnx`; section 1). Roll still covers the full 360° and the ONNX I/O contract is unchanged, so the demo accepts them as a drop-in (`-pm`). The two-stage models remain available.
- **[November 21, 2026] PP-HGNetV2 joint model.** The joint family gains a CNN member, `hfhpe_hgnetv2_ypr_kappa_*.onnx` (PP-HGNetV2-B0 at 128×128, 1.9M params, 1.3 ms on the CPU, 0.26 ms as a TensorRT FP16 engine). It is far less accurate than the ViT-T joint models on yaw / pitch (section 1 has the numbers); the TensorRT FP16 verification is in the same section.
- **Occlusion diversity is generated, not only erased.** On top of the strictly prescribed yaw and pitch, the dataset emphasizes the diversity of head occlusion by accessories that are likely to occur in the real world. It contains a large number of pose–accessory combinations that hardly exist in public datasets, so that occlusion robustness does not rest solely on simplistic, unrealistic preprocessing such as Random Erasing or Cutout.

> [!NOTE]
> Approximately 24 ms of the inference time is spent on object detection by DEIMv2. The head detection model does not need to be DEIMv2; a lightweight object detection model such as YOLO is sufficient.

- CUDA12.8 + RTX3070 + DEIMv2-S + HFHPE-ViTT 64x64 + webcam realtime

  https://github.com/user-attachments/assets/145bd7ce-e9a9-4e54-b5dc-90e9bc217bb1

- 3D model tests

  https://github.com/user-attachments/assets/e2a9048a-f64d-49d0-8929-2dbe6e3f392d

- Comparison of behavior with implementations from previous papers.

  |6DRepNet360<br>Contains non-commercial data contamination|HFHPE<br>No non-commercial data contamination|
  |:-:|:-:|
  |<img width="360" height="270" alt="image" src="https://github.com/user-attachments/assets/2f2ce544-6424-43fe-8a66-0d1e3337168e" />|<img width="360" height="270" alt="image" src="https://github.com/user-attachments/assets/c0094d29-4d6d-4fdf-ac05-00cd8d8ba62d" />|

- ELP-USB500W05G-BL170 (Fisheye). Tested under brutal conditions: worst-case exposure, intense backlight, and a head size of around 20x20 pixels.
  - ELP cameras have very poor automatic exposure adjustment; consequently, if there are areas with high light levels in the scene, areas with low light levels become extremely dark.
  - The color quality isn't as good as that of the cheap USB camera I bought for $10 five years ago; the image has an overall yellowish tint.

  https://www.amazon.co.jp/dp/B01DEWOOUM

  https://github.com/user-attachments/assets/297b3d26-586a-4162-b722-e306480f143f

- ELP-USB500W05G-BL170 (Fisheye) + Tested in an ultra-low-lux environment. Under such adverse conditions, there are too few cues for yaw, causing the system to fail.

  <img width="640" height="480" alt="HFHPE ONNX demo_screenshot_10 10 2026" src="https://github.com/user-attachments/assets/6f0458e8-7e95-4ccd-b987-bb51f2d71eb6" />

- VGA USB cam + Exposure time: 205 ms. The test was conducted with all lights turned off, except for the display. Ambient light from the room's windows was completely blocked out using blackout curtains.

  https://github.com/user-attachments/assets/4982db26-7159-47f6-bdc2-2a93336ba703

- **[October 23, 2026]** Tested with improvements to estimation stability under strong backlighting and in even darker environments. The room is completely dark, with the only light coming from the display of the PC I am using for work. At the 00:12 mark in the video, all the lights in the room are turned off.

  https://github.com/user-attachments/assets/44dbddbb-1222-4608-8471-ee2c35ea4e72

  |Actual brightness|Exposure time: 205 ms|
  |:-:|:-:|
  |<img width="640" height="480" alt="mpv-shot0005" src="https://github.com/user-attachments/assets/bca402d9-da2a-4021-bab8-92191098876c" />|<img width="640" height="480" alt="mpv-shot0006" src="https://github.com/user-attachments/assets/17bac940-66db-4b82-bd9a-7082c2d85cb9" />|

- Samples of the lower and upper limits of illuminance during learning

  <img width="640" alt="sheet" src="https://github.com/user-attachments/assets/684efbed-1bd1-4288-88b6-f3e2d7ed3b9e" />

- **[October 17, 2026]** As shown in the figure below, we manually assigned ground-truth labels to approximately 1,000 low-light images of heads and performed fine-tuning for low-light conditions.

  <img width="640" alt="image" src="https://github.com/user-attachments/assets/4dbae4b8-d1bc-48dd-9e15-0007b838af98" />

- DEIMv2-S score threshold>=0.35 + ViTT 128x128 - Illuminance variation test. CAMERA: JETAKu c33 VGA

  <img width="3272" height="3268" alt="brightness_extended_5x5" src="https://github.com/user-attachments/assets/c59f6e95-6ac9-4ab9-813e-6056fe148e62" />

- DEIMv2-S score threshold>=0.35 + DINOv3 320x320 - Testing using a thermal camera. CAMERA: HIKMICRO Pocket2
  - **[October 18, 2026]**
    - The thermal camera footage shown in the figure below was added to the training data, and fine-tuning was performed.
    - RGB texture information that could serve as a clue—such as the eyes, nose, or mouth—has been completely lost.

    <img width="865" height="900" alt="image" src="https://github.com/user-attachments/assets/d97b609a-d2de-487c-811d-621344ffbaaf" />

    https://github.com/user-attachments/assets/bec52857-7f8e-4aa7-be9d-f4c4f1772ff0

- DEIMv2-X score threshold>=0.25 + DINOv3 320x320 - Testing simultaneous recognition in multi-person videos. 640x360

  https://github.com/user-attachments/assets/38bbe79c-f2ad-4652-b3d0-f49ca08331f2

  https://github.com/user-attachments/assets/f71151a6-b2e6-4687-9a11-ee9d25240046

  https://github.com/user-attachments/assets/1cd52805-002a-4cc3-9c00-048721d60595

  https://github.com/user-attachments/assets/15f9333a-6d9b-4f79-82ee-5d4fed681555

  https://github.com/user-attachments/assets/840ef2fe-0183-468f-8b01-f8b5dbf5d254

  https://github.com/user-attachments/assets/b91602f6-0d25-4d5c-b303-3fe483c30fc9

## 1. Results at a glance

Validation MAAE (mean absolute angular error, degrees, lower is better) of the current generation (all four bodies retrained). Params and GMACs are counted on the exported ONNX graphs (`scripts/count_macs_onnx.py`; GFLOPs = 2 × GMACs). CPU ms = average latency of the batch-1 graph on an i9-10900K with onnxruntime 1.22 CPU EP, measured with [sit4onnx](https://github.com/PINTO0309/sit4onnx).

The weights and ONNX/TFLite files can be downloaded from the [weights](https://github.com/PINTO0309/High-Angle_Robust_Fast_Head_Pose_Estimation/releases/tag/weights) tag in the releases.

This is a benchmark based on the SynthYawPitchPose dataset; it does not utilize any data—such as 300W-LP, AFLW200-3D, BIWI, or CMU-Panoptic—that is of extremely low quality.

**Yaw / pitch body alone** (`<run>_kappa_*.onnx`, `hfhpe_dinov3_yawpitch_*.onnx` for the teacher; no roll, input assumed upright):

| Body | Backbone | Input | Params<br>(M) | GMACs<br>GFLOPs | CPU<br>(ms) | MAAE<br>yaw | <br>pitch |
|---|---|--:|--:|--:|--:|--:|--:|
| dinov3-320 | ViT-L/16 | 320x320 | 304.2 | 130.7<br>261.4 | 352 | 0.25 | 0.21 |
| [vitt-128](https://github.com/PINTO0309/High-Angle_Robust_Fast_Head_Pose_Estimation/releases/download/weights/vitt_distill_128_yp_unified_v12.tar.gz) | ViT-T/16 | 128x128 | 5.6 | 0.374<br>0.748 | 3.3 | 0.53 | 0.49 |
| [vitt-064](https://github.com/PINTO0309/High-Angle_Robust_Fast_Head_Pose_Estimation/releases/download/weights/vitt_distill_064_yp_unified_v12.tar.gz) | ViT-T/16 | 64x64 | 5.6 | 0.094<br>0.188 | 1.8 | 0.76 | 0.67 |
| [hgnetv2-128](https://github.com/PINTO0309/High-Angle_Robust_Fast_Head_Pose_Estimation/releases/download/weights/hgnetv2_distill_128_yp_unified_v12.tar.gz) | PP-HGNetV2-B0 | 128x128 | 1.9 | 0.156<br>0.312 | 1.4 | 1.83 | 1.71 |
| [hgnetv2-064](https://github.com/PINTO0309/High-Angle_Robust_Fast_Head_Pose_Estimation/releases/download/weights/hgnetv2_distill_064_yp_unified_v12.tar.gz) | PP-HGNetV2-B0 | 64x64 | 1.9 | 0.039<br>0.078 | 0.7 | 2.34 | 2.02 |
| [yawnet-128](https://github.com/PINTO0309/High-Angle_Robust_Fast_Head_Pose_Estimation/releases/download/weights/yawnet_distill_128_yp_unified_v12.tar.gz) | MBConv | 128x128 | 0.76 | 0.050<br>0.101 | 1.1 | 5.22 | 7.54 |
| [yawnet-064](https://github.com/PINTO0309/High-Angle_Robust_Fast_Head_Pose_Estimation/releases/download/weights/yawnet_distill_064_yp_unified_v12.tar.gz) | MBConv | 64x64 | 0.76 | 0.013<br>0.026 | 0.7 | 5.55 | 7.55 |

**Integrated one-pass HFHPE** (`hfhpe_*.onnx` = roll branch + in-graph derotation + the body above; the roll branch adds 0.77M params):

| Model | Backbone | Input | Params<br>(M) | GMACs<br>GFLOPs | CPU<br>(ms) | MAAE<br>yaw | <br>pitch | <br>roll |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| hfhpe_dinov3 | ViT-L/16 | 320x320 | 305.1 | 130.7<br>261.5 | 354 | 0.25 | 0.21 | [2.83](https://github.com/PINTO0309/High-Angle_Robust_Fast_Head_Pose_Estimation/releases/download/weights/hfhpe_roll_128_unified_kd_vitl_canvas4_w100.tar.gz) |
| [hfhpe_vitt](https://github.com/PINTO0309/High-Angle_Robust_Fast_Head_Pose_Estimation/releases/download/weights/vitt_distill_128_yp_unified_v12.tar.gz) | ViT-T/16 | 128x128 | 6.4 | 0.425<br>0.849 | 4.9 | 0.53 | 0.49 | [2.83](https://github.com/PINTO0309/High-Angle_Robust_Fast_Head_Pose_Estimation/releases/download/weights/hfhpe_roll_128_unified_kd_vitl_canvas4_w100.tar.gz) |
| [hfhpe_vitt](https://github.com/PINTO0309/High-Angle_Robust_Fast_Head_Pose_Estimation/releases/download/weights/vitt_distill_064_yp_unified_v12.tar.gz) | ViT-T/16 | 64x64 | 6.4 | 0.107<br>0.214 | 2.5 | 0.76 | 0.67 | [3.28](https://github.com/PINTO0309/High-Angle_Robust_Fast_Head_Pose_Estimation/releases/download/weights/hfhpe_roll_064_unified_kd_vitl_canvas4_w100.tar.gz) |
| [hfhpe_hgnetv2](https://github.com/PINTO0309/High-Angle_Robust_Fast_Head_Pose_Estimation/releases/download/weights/hgnetv2_distill_128_yp_unified_v12.tar.gz) | PP-HGNetV2-B0 | 128x128 | 2.6 | 0.207<br>0.413 | 3.2 | 1.83 | 1.71 | [2.83](https://github.com/PINTO0309/High-Angle_Robust_Fast_Head_Pose_Estimation/releases/download/weights/hfhpe_roll_128_unified_kd_vitl_canvas4_w100.tar.gz) |
| [hfhpe_hgnetv2](https://github.com/PINTO0309/High-Angle_Robust_Fast_Head_Pose_Estimation/releases/download/weights/hgnetv2_distill_064_yp_unified_v12.tar.gz) | PP-HGNetV2-B0 | 64x64 | 2.6 | 0.052<br>0.104 | 1.4 | 2.34 | 2.02 | [3.28](https://github.com/PINTO0309/High-Angle_Robust_Fast_Head_Pose_Estimation/releases/download/weights/hfhpe_roll_064_unified_kd_vitl_canvas4_w100.tar.gz) |
| [hfhpe_yawnet](https://github.com/PINTO0309/High-Angle_Robust_Fast_Head_Pose_Estimation/releases/download/weights/yawnet_distill_128_yp_unified_v12.tar.gz) | MBConv | 128x128 | 1.6 | 0.101<br>0.202 | 2.6 | 5.22 | 7.54 | [2.83](https://github.com/PINTO0309/High-Angle_Robust_Fast_Head_Pose_Estimation/releases/download/weights/hfhpe_roll_128_unified_kd_vitl_canvas4_w100.tar.gz) |
| [hfhpe_yawnet](https://github.com/PINTO0309/High-Angle_Robust_Fast_Head_Pose_Estimation/releases/download/weights/yawnet_distill_064_yp_unified_v12.tar.gz) | MBConv | 64x64 | 1.5 | 0.026<br>0.051 | 1.4 | 5.55 | 7.55 | [3.28](https://github.com/PINTO0309/High-Angle_Robust_Fast_Head_Pose_Estimation/releases/download/weights/hfhpe_roll_064_unified_kd_vitl_canvas4_w100.tar.gz) |

**Joint yaw / pitch / roll body** (`hfhpe_vitt_ypr_kappa_*.onnx`, `hfhpe_hgnetv2_ypr_kappa_*.onnx`, `hfhpe_dinov3_ypr_*.onnx`: one backbone regresses all three angles, so there is no roll branch and no in-graph derotation; the head outputs the same `cos_sin` (N,6) / `kappa` (N,3) as the integrated graphs). The three MAAE columns are measured on the upright validation crops; the last column is the same validation set rotated in-plane by θ ~ U[0°, 360°) on the 1.8× canvases (the roll ground truth is the applied θ), i.e. the full-circle protocol the models are trained for:

| Model | Backbone | Input | Params<br>(M) | GMACs<br>GFLOPs | CPU<br>(ms) | MAAE<br>yaw | <br>pitch | <br>roll | full-circle rotation<br>yaw / pitch / roll |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| hfhpe_dinov3_ypr | ViT-L/16 | 320x320 | 304.2 | 130.7<br>261.4 | 344 | 0.43 | 0.40 | 0.60 | 0.46 / 0.42 / 0.57 |
| [hfhpe_vitt_ypr](https://github.com/PINTO0309/High-Angle_Robust_Fast_Head_Pose_Estimation/releases/download/weights/vitt_distill_128_ypr_unified_v19_r180_lr2e4.tar.gz) | ViT-T/16 | 128x128 | 5.6 | 0.374<br>0.748 | 3.8 | 1.65 | 1.70 | 1.56 | 1.65 / 1.62 / 2.01 |
| [hfhpe_vitt_ypr](https://github.com/PINTO0309/High-Angle_Robust_Fast_Head_Pose_Estimation/releases/download/weights/vitt_distill_064_ypr_unified_v19_r180_lr2e4.tar.gz) | ViT-T/16 | 64x64 | 5.6 | 0.094<br>0.188 | 1.8 | 2.18 | 2.20 | 1.84 | 2.11 / 2.09 / 2.36 |
| [hfhpe_hgnetv2_ypr](https://github.com/PINTO0309/High-Angle_Robust_Fast_Head_Pose_Estimation/releases/download/weights/hgnetv2_distill_128_ypr_unified_v19_r180_lr2e4.tar.gz) | PP-HGNetV2-B0 | 128x128 | 1.9 | 0.156<br>0.312 | 1.3 | 5.67 | 7.00 | 2.81 | 6.01 / 7.55 / 3.58 |

Compared with the two-stage rows above, the joint ViT-T models trade about 1° of yaw / pitch on the upright set for a roll that is estimated by the same backbone (1.6–1.8° upright, 2.0–2.4° over the full circle instead of 2.8–3.3° for the roll branch) and for a graph without GridSample. The error is flat over the applied rotation: by |θ| band (0–15 / 15–30 / 30–45 / 45–60 / 60–90 / 90–135 / 135–180°) the 128 px student scores yaw 1.58 / 1.59 / 1.77 / 1.47 / 1.71 / 1.60 / 1.72 and pitch 1.66 / 1.56 / 1.49 / 1.60 / 1.65 / 1.62 / 1.65, the 64 px student yaw 2.15 / 1.97 / 2.23 / 1.95 / 2.19 / 2.12 / 2.09 and pitch 2.05 / 2.07 / 2.20 / 2.11 / 2.02 / 2.11 / 2.09; the roll MAAE per 30° bin of θ stays within 1.92–2.17° (128 px) and 2.11–2.54° (64 px). The PP-HGNetV2 joint model pays a much higher price for the joint head: 5.67 / 7.00° yaw / pitch on the upright set against 1.83 / 1.71° for the two-stage hfhpe_hgnetv2 at the same resolution, while its roll (2.81° upright, 3.58° over the full circle; 3.29–3.91° per 30° bin of θ) is on par with the roll branch (2.83°); its error is equally flat over the rotation (yaw 5.42 / 5.64 / 5.95 / 5.87 / 6.04 / 6.16 / 6.23 and pitch 7.37 / 7.27 / 7.03 / 6.72 / 7.49 / 7.92 / 7.81 by the same |θ| bands). It is the choice only when a GridSample-free CNN graph at 0.26 ms matters more than the accuracy. The |yaw| and pitch bins of the upright set (`scripts/eval_pose_bins.py`, same bins as the body-only tables below):

| Model | \|yaw\|<br>0–30 | <br>30–60 | <br>60–90 | <br>90–120 | <br>120–150 | <br>150–180 |
|---|--:|--:|--:|--:|--:|--:|
| dinov3-320-ypr | 0.43 / 0.44 | 0.39 / 0.34 | 0.43 / 0.39 | 0.39 / 0.38 | 0.49 / 0.44 | 0.43 / 0.38 |
| vitt-128-ypr | 1.69 / 1.81 | 1.39 / 1.34 | 1.61 / 1.61 | 1.40 / 1.51 | 1.96 / 1.95 | 1.60 / 1.66 |
| vitt-064-ypr | 2.05 / 2.24 | 1.79 / 1.64 | 2.11 / 2.12 | 1.80 / 1.97 | 2.57 / 2.55 | 2.19 / 2.05 |
| hgnetv2-128-ypr | 3.80 / 6.70 | 6.63 / 6.39 | 5.54 / 6.62 | 5.57 / 6.55 | 6.44 / 7.83 | 6.22 / 7.41 |

| Model | pitch<br>−120..−90 | <br>−90..−60 | <br>−60..−30 | <br>−30..0 | <br>0..30 | <br>30..60 | <br>60..90 | <br>90..120 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| dinov3-320-ypr | 0.39 / 0.60 | 0.47 / 0.46 | 0.43 / 0.38 | 0.42 / 0.37 | 0.43 / 0.39 | 0.45 / 0.45 | 0.43 / 0.47 | 0.47 / 0.69 |
| vitt-128-ypr | 1.52 / 2.13 | 1.77 / 1.64 | 1.59 / 1.56 | 1.60 / 1.66 | 1.71 / 1.72 | 1.69 / 1.79 | 1.84 / 2.27 | 1.49 / 2.31 |
| vitt-064-ypr | 1.86 / 2.87 | 2.12 / 1.99 | 2.11 / 1.96 | 2.12 / 2.19 | 2.22 / 2.20 | 2.18 / 2.30 | 2.07 / 2.87 | 1.85 / 2.82 |
| hgnetv2-128-ypr | 6.27 / 8.61 | 7.12 / 8.19 | 6.19 / 7.15 | 5.38 / 6.72 | 5.52 / 6.20 | 5.47 / 7.82 | 4.59 / 10.49 | 3.45 / 7.81 |

**TensorRT FP16.** The released joint graphs are exported for FP16 deployment: a factor of 1/64 is folded into the `cos`/`sin` rows of the last head layer so that the unit-vector normalization (`ReduceL2`) no longer saturates in FP16, and for `hfhpe_dinov3_ypr` the residual stream of the ViT-L backbone is scaled by 1/64 as well (every `LayerNormalization` epsilon by 1/64²), because the backbone's register tokens carry activations of about 1.9e5, three times the FP16 range, which turns a plain FP16 engine into NaN. Both folds leave the FP32 outputs unchanged (onnxruntime difference 0). Verified with TensorRT 10.14.1 on an RTX 3070 against onnxruntime FP32: no non-finite outputs, maximum angle difference 0.26° (128 px), 0.33° (64 px) and 0.11° (320 px); batch-1 latency 0.42 / 0.39 / 6.4 ms (FP32: 0.63 / 0.55 / 21.4 ms). The PP-HGNetV2 joint graph carries the same head fold although its head output stays inside the FP16 range on the validation crops (sum of squares at most 9.6e3 against the 3.3e4 limit, so the fold only adds margin; the FP16 engine built from the unfolded graph gives identical numbers): no non-finite outputs, maximum angle difference 0.44° (yaw 0.33° / pitch 0.44° / roll 0.36°, mean 0.05–0.06°), batch-1 latency 0.26 ms (FP32: 0.39 ms); the N-batch graph builds with a dynamic profile (1 / 8 / 32) and runs 8 heads in 0.33 ms.

**Accuracy by pose bin (body-only graphs, validation set).** MAAE in degrees, each cell is `yaw / pitch`; the bins are the ground-truth |yaw| (frontal 0° to the back of the head 180°, left and right folded together) and the ground-truth pitch. The last row is the number of validation crops per bin (`scripts/eval_pose_bins.py`).

| Model | \|yaw\|<br>0–30 | <br>30–60 | <br>60–90 | <br>90–120 | <br>120–150 | <br>150–180 |
|---|--:|--:|--:|--:|--:|--:|
| dinov3-320 | 0.23 / 0.25 | 0.26 / 0.19 | 0.25 / 0.20 | 0.23 / 0.20 | 0.29 / 0.23 | 0.25 / 0.21 |
| vitt-128 | 0.53 / 0.54 | 0.53 / 0.44 | 0.57 / 0.45 | 0.44 / 0.44 | 0.56 / 0.54 | 0.50 / 0.47 |
| vitt-064 | 0.77 / 0.73 | 0.77 / 0.60 | 0.76 / 0.61 | 0.65 / 0.61 | 0.83 / 0.75 | 0.73 / 0.66 |
| hgnetv2-128 | 2.07 / 1.94 | 1.74 / 1.61 | 1.65 / 1.74 | 1.52 / 1.51 | 2.02 / 1.78 | 1.93 / 1.62 |
| hgnetv2-064 | 2.39 / 2.22 | 2.22 / 1.74 | 2.16 / 2.03 | 2.03 / 1.79 | 2.56 / 2.16 | 2.58 / 2.00 |
| yawnet-128 | 3.31 / 7.39 | 6.43 / 8.32 | 5.15 / 7.16 | 5.31 / 7.04 | 5.88 / 7.86 | 5.39 / 7.88 |
| yawnet-064 | 3.74 / 7.24 | 6.55 / 8.11 | 5.39 / 7.42 | 5.42 / 6.96 | 6.23 / 7.92 | 6.16 / 7.78 |
| n | 789 | 434 | 1036 | 909 | 1349 | 630 |

| Model | pitch<br>−120..−90 | <br>−90..−60 | <br>−60..−30 | <br>−30..0 | <br>0..30 | <br>30..60 | <br>60..90 | <br>90..120 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| dinov3-320 | 0.21 / 0.32 | 0.28 / 0.25 | 0.25 / 0.20 | 0.25 / 0.19 | 0.25 / 0.21 | 0.25 / 0.25 | 0.26 / 0.29 | 0.21 / 0.33 |
| vitt-128 | 0.53 / 0.69 | 0.57 / 0.54 | 0.57 / 0.48 | 0.50 / 0.46 | 0.51 / 0.50 | 0.55 / 0.49 | 0.49 / 0.53 | 0.47 / 0.54 |
| vitt-064 | 0.82 / 0.95 | 0.86 / 0.70 | 0.74 / 0.65 | 0.73 / 0.66 | 0.77 / 0.68 | 0.77 / 0.63 | 0.66 / 0.85 | 0.71 / 0.83 |
| hgnetv2-128 | 2.08 / 2.18 | 1.90 / 1.60 | 1.84 / 1.59 | 1.79 / 1.72 | 1.82 / 1.72 | 1.72 / 1.74 | 2.35 / 2.35 | 2.16 / 2.25 |
| hgnetv2-064 | 2.44 / 2.66 | 2.51 / 2.08 | 2.38 / 1.96 | 2.24 / 2.03 | 2.32 / 1.90 | 2.35 / 2.20 | 2.61 / 2.39 | 2.48 / 2.47 |
| yawnet-128 | 3.21 / 9.36 | 5.36 / 8.30 | 5.39 / 8.13 | 5.13 / 7.21 | 5.32 / 6.38 | 5.33 / 9.36 | 4.76 / 9.90 | 3.45 / 7.98 |
| yawnet-064 | 4.92 / 10.37 | 6.01 / 8.21 | 5.65 / 8.17 | 5.52 / 7.13 | 5.53 / 6.31 | 5.52 / 9.65 | 4.98 / 9.92 | 4.19 / 8.48 |
| n | 36 | 456 | 889 | 1566 | 1471 | 537 | 129 | 63 |

Observations: the ViT-based bodies are flat across the full yaw circle (side and back views cost nothing extra), and their pitch error grows only at the extreme bins beyond ±90°, which hold few samples. The MBConv student is clearly weaker outside the frontal bin for yaw and above 30° / below −30° for pitch, i.e. it is the capacity, not the pose coverage of the data, that limits the smallest model.

**Style shift (body-only graphs, validation set, n=5,147):** The degradation set of HRFFA's Table 7, applied in crop pixels after the resize to the model input: mblur9 / mblur21 = linear motion blur of 9 / 21 px at 30°, warm / cool = channel gains (B,G,R = 0.8,1.0,1.2 and 1.2,1.0,0.8), gamma 0.6 / 1.6, gray, jpeg30 = JPEG quality 30. Because the degradations are applied at the input resolution their strength depends on it (a 21 px blur on a 64 px input corresponds to about 105 px at 320), so the 64 px rows are not comparable with the 128 / 320 px rows. In parentheses: change against clean (`scripts/eval_style_shift.py`).

Yaw MAAE (degrees):

| Model | clean | mblur9 | mblur21 | warm | cool | gamma0.6 | gamma1.6 | gray | jpeg30 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| dinov3-320 | 0.25 | 0.26 (+4.1%) | 0.35 (+38.5%) | 0.29 (+14.3%) | 0.29 (+14.3%) | 0.26 (+3.0%) | 0.26 (+2.3%) | 0.28 (+10.0%) | 0.27 (+6.0%) |
| vitt-128 | 0.53 | 0.60 (+14.7%) | 4.75 (+803.8%) | 0.78 (+48.8%) | 0.84 (+60.5%) | 0.61 (+16.1%) | 0.61 (+15.2%) | 0.62 (+17.5%) | 0.61 (+16.1%) |
| vitt-064 | 0.76 | 2.06 (+172.3%) | 26.12 (+3348.2%) | 1.12 (+47.2%) | 1.25 (+64.5%) | 0.89 (+17.1%) | 0.88 (+16.8%) | 0.93 (+22.5%) | 1.14 (+50.2%) |
| hgnetv2-128 | 1.83 | 2.70 (+47.6%) | 10.08 (+450.7%) | 2.57 (+40.4%) | 3.03 (+65.5%) | 2.12 (+15.8%) | 2.03 (+10.8%) | 2.34 (+27.7%) | 2.31 (+25.9%) |
| hgnetv2-064 | 2.34 | 5.73 (+145.4%) | 36.63 (+1468.5%) | 3.11 (+33.4%) | 3.64 (+55.9%) | 2.63 (+12.6%) | 2.57 (+9.9%) | 2.94 (+26.0%) | 3.51 (+50.3%) |
| yawnet-128 | 5.22 | 5.58 (+6.8%) | 14.83 (+183.8%) | 5.33 (+2.1%) | 5.64 (+8.0%) | 5.28 (+1.1%) | 5.29 (+1.2%) | 5.52 (+5.7%) | 5.44 (+4.1%) |
| yawnet-064 | 5.55 | 6.86 (+23.6%) | 47.70 (+759.1%) | 5.72 (+3.0%) | 6.05 (+8.9%) | 5.67 (+2.2%) | 5.63 (+1.5%) | 5.97 (+7.6%) | 6.13 (+10.5%) |

Pitch MAAE (degrees):

| Model | clean | mblur9 | mblur21 | warm | cool | gamma0.6 | gamma1.6 | gray | jpeg30 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| dinov3-320 | 0.21 | 0.22 (+3.6%) | 0.29 (+33.9%) | 0.25 (+18.8%) | 0.26 (+19.8%) | 0.22 (+3.1%) | 0.22 (+2.2%) | 0.24 (+11.6%) | 0.23 (+6.5%) |
| vitt-128 | 0.49 | 0.55 (+13.7%) | 4.38 (+797.4%) | 0.77 (+58.9%) | 0.84 (+71.8%) | 0.56 (+15.6%) | 0.57 (+16.1%) | 0.60 (+22.5%) | 0.56 (+15.3%) |
| vitt-064 | 0.67 | 1.95 (+190.5%) | 21.45 (+3097.6%) | 1.11 (+65.0%) | 1.22 (+81.6%) | 0.79 (+17.8%) | 0.79 (+18.1%) | 0.85 (+26.8%) | 0.99 (+47.2%) |
| hgnetv2-128 | 1.71 | 2.63 (+53.2%) | 9.77 (+470.0%) | 2.77 (+61.7%) | 3.41 (+99.3%) | 2.05 (+19.4%) | 1.94 (+13.0%) | 2.28 (+33.0%) | 2.24 (+31.0%) |
| hgnetv2-064 | 2.02 | 5.18 (+156.2%) | 26.53 (+1212.6%) | 3.22 (+59.2%) | 3.70 (+82.9%) | 2.34 (+15.9%) | 2.23 (+10.5%) | 2.54 (+25.9%) | 3.11 (+53.8%) |
| yawnet-128 | 7.54 | 7.64 (+1.2%) | 14.31 (+89.7%) | 7.75 (+2.8%) | 7.91 (+4.8%) | 7.59 (+0.6%) | 7.55 (+0.1%) | 7.63 (+1.2%) | 7.63 (+1.1%) |
| yawnet-064 | 7.55 | 8.31 (+10.2%) | 36.14 (+378.9%) | 7.80 (+3.4%) | 8.07 (+6.9%) | 7.60 (+0.7%) | 7.61 (+0.8%) | 7.73 (+2.4%) | 7.81 (+3.6%) |

Observations: motion blur is the main weakness; on a 64 px input the 21 px blur spans a third of the crop, hence the extreme rows (as noted above, the degradations are applied in input pixels, so the 64 px rows are not comparable with the 128 / 320 px rows). The color-temperature shifts (warm / cool) cost the ViT-T and PP-HGNetV2 students 35–100 %, while the MBConv student moves by only a few percent; models with small absolute errors naturally show larger relative changes. Gamma, grayscale and JPEG recompression are comparatively mild for every model.

**How to read these numbers (important):** the models are trained with `--unified` (train + validation merged on purpose), so the yaw/pitch values above measure how well each model fits the training distribution and **must not be compared with published benchmark results**. They are selection metrics, useful for comparing the rows against each other. The yaw/pitch columns are the same in both tables because the roll branch does not change the body; the integrated table adds the roll estimate, the derotation and their cost. The roll column is the roll branch — a YawNet w1.0 (0.77M) distilled online from a DINOv3 ViT-L/16 roll teacher trained at 320×320, run at 64×64 for the 64 px students and at 128×128 for hfhpe_dinov3 and the 128 px hfhpe_vitt / hfhpe_hgnetv2 / hfhpe_yawnet — evaluated on **wedge-free canvas rotations** of the validation crops, an honest protocol in which the four corners are filled with real context pixels instead of border replication. The joint rows above are measured under the same convention: upright crops for the three MAAE columns, and canvas rotations over the full circle for the last column.

## 2. Features

- **SynthYawPitchPose dataset tooling**: JSONL label format (`data/yawpitchpose/{train,val}.jsonl` + 320px whole-head crops) covering seven synthetic generation sources, full-surround yaw, pitch −120…+120°, and large-accessory occlusion (masks, sunglasses, hats). Includes the audit tooling used to review every label by eye and correct 35.6k of them (mirror fixes, high-pitch frontal audit, per-cell visual sheets).
- **Angle regression that cannot wrap around**: every angle is a biternion (unit `cos/sin`) trained with a von Mises NLL; a κ head per angle outputs the concentration = confidence. No discontinuity at 0/360° and no gimbal handling in the loss.
  <img width="795" height="601" alt="image" src="https://github.com/user-attachments/assets/b10c16e4-df40-4300-81c6-92388a49f39c" />
- **Online teacher → student distillation** (`scripts/distill_yawnet.py`): the teacher (DINOv3 ViT-L/16 @320) is run on the fly on the same crops as the student (KD 0.7 / GT 0.3), with WSD learning-rate schedule, EMA, inverse-frequency yaw balancing and warm-start (`--init-student`) between generations.
- **Roll branch with label-free real-image adaptation** (`scripts/train_hfhpe_roll.py`): roll GT is the exact synthetic rotation θ applied at load time, so any upright crop is a training sample. Real photographs are re-cropped with the same DEIMv2 detector as deployment and mixed in via `--extra-data` — their pose labels are never used as targets. This removed the catastrophic ~180° roll failures on real photos. Supports ViT-T (`--arch vitt`) and DINOv3 ViT-L/16 (`--arch vitl`, 320 px) roll teachers, online KD (`--teacher`; with a higher-resolution teacher the student receives an area-downscaled copy of the same augmented view) and warm-start (`--init-student`). The deployed branch is a YawNet w1.0 distilled from the ViT-L teacher.
- **Wedge-free canvas rotation** (`scripts/build_roll_canvas_synth.py` + the `canvas` field of `roll_dataset.py`): rotating a square crop normally leaves border-replication wedges in the corners whose orientation leaks the applied angle (a shortcut the model learns to read). The canvas build stores a 1.8× context canvas around the identical crop contract; at train time the central contract region is rotated onto the full output while the corners are filled from the real surrounding ring. θ=0 reproduces the deployed crop exactly, so the runtime contract is unchanged.
- **Joint yaw / pitch / roll head** (`*_ypr_*` models): one backbone with a 9-output head (three biternions + three κ) regresses all angles at once, so the graph has neither a roll branch nor a GridSample derotation. The training crops are the SynthYawPitchPose canvases rotated in-plane by θ ~ U[0°, 360°) at load time (the roll ground truth is the applied θ, exact by construction, so every upright crop is a roll sample); with probability 0.7 the background outside a person mask is rotated by an independent angle, so the roll cannot be read from the orientation of the background. The teacher is a DINOv3 ViT-L/16 @320 with the same head, the students are distilled online from it (KD 0.7 / GT 0.3, WSD, EMA). The 128 px ViT-T was first trained with the rotation limited to ±90° (600 epochs) and then fine-tuned over the full circle (300 epochs); the 64 px ViT-T was warm-started from it. The 128 px PP-HGNetV2 joint model followed the same two steps (±90° first, then 410 epochs over the full circle warm-started from the ±90° run). The training options of the joint head are not part of this repository yet; the exported graphs are.
- **One-pass HFHPE composition** (`scripts/export_hfhpe.py`): roll estimate → GridSample derotation → normalization conversion → yaw/pitch body, fused into a single ONNX graph.
- **κ-gated derotation (optional)** (`--roll-gate sigmoid|relu`): when the roll confidence κ_roll falls below a threshold τ, the in-graph derotation is blended toward the identity rotation, preventing a wrong large-angle derotation from corrupting the yaw/pitch body. Built from Sub/Mul/Sigmoid/Relu/Clip/Sqrt only — no Where/Greater/Cast — for edge-runtime compatibility. The `cos_sin` / `kappa` outputs always stay the raw estimates.
- **Verified ONNX export** (`scripts/export_onnx.py`): onnxslim → onnxsim → graph canonicalization → torch/onnxruntime parity → fixed batch-1 → N-batch conversion with batch 1/2/3 agreement checks → machine audit → I/O-contract metadata injection (readable in Netron).
- **Preview instruments**: 3×3 validation preview sheets (yaw ring + pitch dial) and 3-axis overlay previews for the integrated ONNX model.

## 3. Models and the ONNX I/O contract

| | Teacher dinov3-320 | Student vitt-064 | Student hgnetv2-064 | Student yawnet-064 |
|---|---|---|---|---|
| Backbone | DINOv3 ViT-L/16 (weights not vendored) | ViT-T/16 (own implementation, initialized from `ckpts/vitt_distill.pt`) | PP-HGNetV2-B0, final stage stride-1 (own implementation, initialized from `ckpts/PPHGNetV2_B0_stage1.pth`) | MBConv CNN (own implementation, from scratch) |
| Head | 6 outputs: yaw/pitch biternion + κ each | same | same | same |
| Input normalization | ImageNet mean/std | center05 `x/127.5 − 1` | center05 | center05 |
| Roll branch | YawNet w1.0, 0.77M params, center05, distilled from a DINOv3 ViT-L/16 roll teacher (320×320); run at 128×128 for hfhpe_dinov3 and the 128 px vitt / hgnetv2 / yawnet, and at 64×64 for the 64 px students (the body input is resized to the roll size inside the graph) | | | |

Integrated HFHPE ONNX (`hfhpe_*.onnx`; the yaw/pitch-only exports `*_1x3xSxS.onnx` / `*_kappa_*.onnx` omit the roll fields). The `hfhpe_*_rollgate_*.onnx` variants embed the κ-gated derotation (sigmoid gate; τ=20 for the three students, τ=95 for hfhpe_dinov3 and the 128 px hfhpe_vitt / hfhpe_hgnetv2 / hfhpe_yawnet: with the 128×128 roll branch κ_roll saturates on almost every real image, so any non-saturated value signals an unreliable roll estimate) with the exact same I/O contract; the gate settings are also recorded in the ONNX metadata (`roll_gate`):

```
# RGB, center05 normalization x/127.5 - 1 (also for the dinov3 variant:
# the ImageNet conversion happens inside the graph). S = 64 (students) / 320 (dinov3)
input   images   float32 [N, 3, S, S]
# unit-vector pairs; angle_deg = degrees(atan2(sin, cos))
output  cos_sin  float32 [N, 6]   # [cos_yaw, sin_yaw, cos_pitch, sin_pitch, cos_roll, sin_roll]
# von Mises concentration = confidence per angle (~1e-3 ... 100)
output  kappa    float32 [N, 3]   # [kappa_yaw, kappa_pitch, kappa_roll]
```

The joint graphs (`hfhpe_vitt_ypr_kappa_*.onnx` at S = 64 / 128, `hfhpe_hgnetv2_ypr_kappa_*.onnx` at S = 128, `hfhpe_dinov3_ypr_*.onnx` at S = 320) use exactly the same I/O contract. They estimate roll directly instead of derotating, so the input is the detected crop as is, whatever its in-plane rotation. `hfhpe_dinov3_ypr_*` expects ImageNet-normalized input like the dinov3 yaw/pitch-only graph (the demo reads the normalization from the ONNX metadata); the ViT-T and PP-HGNetV2 joint graphs use center05.

Angle convention (also written into every ONNX file as metadata):

- **yaw**: 0° = facing the camera, +90° = turned to the viewer's left, 180° = back of the head, 270° = viewer's right (mod 360).
- **pitch**: positive = looking up, negative = seen from above; range about −120…+120°, values beyond +90° describe the back-tilt band.
- **roll**: positive = image counter-clockwise (top of the head moves toward the viewer's left), full 360°.

Crop contract (identical in training, evaluation and deployment): DEIMv2-Wholebody49 head box (class 7; score ≥ 0.30 when building the training and evaluation crops, ≥ 0.70 by default in the demo) → expand each side by 5% → square of the longer side → resize to S×S. At the image border the dataset and evaluation builds clamp the square inside the image; the demo instead keeps the head centered and fills the missing area by replicating the border pixels (`--crop_border shift` restores the clamping), because an off-center head lets a neighbor's head take the crop center in crowded frames. Two files are written per export: fixed batch-1 `*_1x3xSxS.onnx` and `*_Nx3xSxS.onnx` with a symbolic batch axis, verified to agree at batch 1/2/3.

## 4. Setup

Prerequisites: Linux, Python 3.13 (pinned in `.python-version`), [uv](https://docs.astral.sh/uv/), and an NVIDIA GPU (torch built for CUDA 12.8; an 8 GB GPU is enough for inference and export, full training targets a 96 GB class GPU). Dependencies are pinned with `==` in `pyproject.toml` and locked in `uv.lock`.

```bash
git clone https://github.com/PINTO0309/High-Angle_Robust_Fast_Head_Pose_Estimation.git
cd High-Angle_Robust_Fast_Head_Pose_Estimation
uv sync --frozen                                   # default: onnxruntime-gpu 1.22.0 (the validated toolchain)
uv sync --frozen --no-group ort --group tensorrt   # alternative: onnxruntime-gpu 1.26.0 (TensorRT EP, BF16)
# NOTE: a plain `uv run` re-syncs the DEFAULT groups; keep the same group flags on `uv run`
# or use `uv run --no-sync` after the manual sync.
```

### 4.1 Weights (`ckpts/`, `models/` — none of them are bundled)

| File | Purpose | Source / license |
|---|---|---|
| `ckpts/dinov3_vitl16_pretrain_lvd1689m-*.pth` | Teacher backbone | Distributed by Meta's [DINOv3](https://github.com/facebookresearch/dinov3) (DINOv3 License, no redistribution) |
| `ckpts/vitt_distill.pt` | Initial weights of the ViT-T/16 student | ImageNet-pretrained weights distributed with DEIMv2 (Apache-2.0) |
| `ckpts/PPHGNetV2_B0_stage1.pth` | Initial backbone weights of the CNN student | ImageNet-pretrained weights distributed with DEIMv2 (Apache-2.0) |
| `models/deimv2_wholebody49_boxes_only.onnx` | Head detection for dataset building, the crop contract and evaluation | [DEIMv2-Wholebody49](https://github.com/PINTO0309/PINTO_model_zoo/tree/main/488_DEIMv2-Wholebody49) (Apache-2.0) |
| `models/deimv2_dinov3_s_wholebody49_boxes_only.onnx`, `models/deimv2_hgnetv2_n_wholebody49_boxes_only.onnx` | Demo detectors (default: `dinov3_s`); TensorRT-repaired graphs, see section 6.1 | as above |
| `models/deimv2_wholebody49_boxes_only_mixed_fp16.onnx`, `models/deimv2_dinov3_s_wholebody49_boxes_only_mixed_fp16.onnx` | Mixed-precision copies of the two graphs above for the native TensorRT path (`--detector_device tensorrt_native`) and `trtexec --stronglyTyped`; section 6.1 | as above |

### 4.2 Data (`data/`, not bundled)

- `data/yawpitchpose/` — the SynthYawPitchPose dataset: `labels_fixed.jsonl` / `train.jsonl` / `val.jsonl` plus 320px whole-head crops under `images/`. Seven synthetic generation sources plus 1,681 self-portrait crops of the author (`synthetic_real_001` / `synthetic_real_002`, teacher pseudo-labels corrected by hand). Distributed separately under the `PINTO-CC-BY-4.0-License-Version-1.0` (see section 8); not bundled with this repository.
- Roll-adaptation crops (optional, `--extra-data` of the roll training): any directory of upright whole-head crops with a `manifest.jsonl` (`{"image": "images/<name>.jpg", ...}` per line). Real photo collections can be converted with the preprocessing tooling in `scripts/`; their pose labels are never used as training targets.

## 5. Training, evaluation and export

### 5.1 Scripts

```bash
# Teacher (DINOv3 ViT-L/16 @320, yaw+pitch, WSD, EMA; ~7 h / 90 epochs on a 96 GB GPU)
uv run python scripts/train_teacher_dinov3.py \
--vram 96 --variant vitl16 --size 320 \
--pitch-head --unified \
--lr-schedule wsd --epochs 90 --decay-epochs 10 \
--ema-decay 0.999 --grad-clip 1.0 \
--data data/yawpitchpose --tag teacher

# Students (online distillation from the teacher; --init-student warm-starts from a previous run)
## ViT-T @64
uv run python scripts/distill_yawnet.py \
--teacher runs/dinov3_vitl16_320_yp_unified_teacher \
--student-arch vitt --student-size 64 --pitch-head --unified \
--vram 96 --lr-schedule wsd --epochs 75 --decay-epochs 20 --ema-decay 0.999 \
--data data/yawpitchpose --tag v1
## ViT-T @128 (warm-started from the 64 px student; pairs with the 128 px roll branch)
# two cycles: 150/100 from the 64 px student, then the same command again with
# --epochs 300 and --init-student runs/vitt_distill_128_yp_unified_v1 (the first cycle)
uv run python scripts/distill_yawnet.py \
--teacher runs/dinov3_vitl16_320_yp_unified_teacher \
--init-student runs/vitt_distill_064_yp_unified_v9 \
--student-arch vitt --student-size 128 --pitch-head --unified \
--vram 96 --lr 2e-4 --lr-backbone 2e-5 --grad-clip 1.0 \
--lr-schedule wsd --epochs 150 --decay-epochs 100 --ema-decay 0.999 \
--data data/yawpitchpose --tag v1
## PP-HGNetV2-B0 CNN @64
uv run python scripts/distill_yawnet.py \
--teacher runs/dinov3_vitl16_320_yp_unified_teacher \
--student-arch hgnetv2 --student-size 64 --pitch-head --unified \
--vram 96 --lr 2e-4 --lr-backbone 2e-5 --grad-clip 1.0 \
--lr-schedule wsd --epochs 400 --decay-epochs 100 --ema-decay 0.999 \
--data data/yawpitchpose --tag v1
## PP-HGNetV2-B0 CNN @128 (warm-started from the 64 px student; pairs with the 128 px roll branch)
uv run python scripts/distill_yawnet.py \
--teacher runs/dinov3_vitl16_320_yp_unified_teacher \
--init-student runs/hgnetv2_distill_064_yp_unified_v9 \
--student-arch hgnetv2 --student-size 128 --pitch-head --unified \
--vram 96 --lr 2e-4 --lr-backbone 2e-5 --grad-clip 1.0 \
--lr-schedule wsd --epochs 400 --decay-epochs 100 --ema-decay 0.999 \
--data data/yawpitchpose --tag v1
## MBConv CNN @64 (from scratch)
uv run python scripts/distill_yawnet.py \
--teacher runs/dinov3_vitl16_320_yp_unified_teacher \
--student-arch yawnet --student-size 64 --pitch-head --unified \
--vram 96 --lr-schedule wsd --epochs 285 --decay-epochs 20 --ema-decay 0.999 \
--data data/yawpitchpose --tag v1
## MBConv CNN @128 (warm-started from the 64 px student; pairs with the 128 px roll branch)
uv run python scripts/distill_yawnet.py \
--teacher runs/dinov3_vitl16_320_yp_unified_teacher \
--init-student runs/yawnet_distill_064_yp_unified_v9 \
--student-arch yawnet --student-size 128 --pitch-head --unified \
--vram 96 --lr-schedule wsd --epochs 150 --decay-epochs 100 --ema-decay 0.999 \
--data data/yawpitchpose --tag v1

# Roll branch, step 0: build the wedge-free 1.8x canvas dataset from the
# SynthYawPitchPose sources (theta=0 reproduces the deployed crop exactly)
uv run python scripts/build_roll_canvas_synth.py

# Roll branch, step 1: DINOv3 ViT-L/16 roll teacher at 320 px (roll GT = the
# synthetic rotation applied at load time; --extra-data mixes in the
# label-free real-image crops of section 4.2). --vram 8 fits an 8 GB GPU
# (last 8 blocks fine-tuned, micro-batch 8 x accumulation 8)
uv run python scripts/train_hfhpe_roll.py \
--arch vitl --size 320 --lr 2e-4 \
--unified --vram 96 \
--lr-schedule wsd --epochs 90 --decay-epochs 10 \
--ema-decay 0.999 --grad-clip 1.0 \
--data data/roll_canvas_synth \
--extra-data data/real_upright_crops \
--tag canvas

# Roll branch, step 2: deployed student (YawNet w1.0, 0.77M, 64 px) distilled
# online from the ViT-L teacher (alpha*KD + beta*GT). The augmented view is
# rendered once at the teacher resolution and area-downscaled for the student
uv run python scripts/train_hfhpe_roll.py \
--width 1.0 \
--teacher runs/hfhpe_roll_vitl_320_unified_canvas \
--unified --vram 96 \
--lr-schedule wsd --epochs 300 --decay-epochs 100 \
--ema-decay 0.999 --grad-clip 1.0 \
--data data/roll_canvas_synth \
--extra-data data/real_upright_crops \
--tag kd_vitl_canvas_w100

# Roll branch, step 3 (hfhpe_dinov3 only): the same student at 128 px, warm-started
# from the 64 px one; the 320 px body input is downscaled to 128 px inside the graph
uv run python scripts/train_hfhpe_roll.py \
--width 1.0 --size 128 \
--teacher runs/hfhpe_roll_vitl_320_unified_canvas \
--init-student runs/hfhpe_roll_064_unified_kd_vitl_canvas_w100 \
--unified --vram 96 \
--lr-schedule wsd --epochs 200 --decay-epochs 100 \
--ema-decay 0.999 --grad-clip 1.0 \
--data data/roll_canvas_synth \
--extra-data data/real_upright_crops \
--tag kd_vitl_canvas_w100

# ONNX: yaw/pitch body (fixed batch-1 + N-batch, parity/audit/metadata included)
uv run python scripts/export_onnx.py --ckpt runs/vitt_distill_064_yp_unified_v9

uv run python scripts/export_onnx.py --ckpt runs/vitt_distill_064_yp_unified_v9 \
--with-kappa \
--nbatch-atol 1e-3

# ONNX: integrated one-pass HFHPE (roll + derotation + body in one graph)
uv run python scripts/export_hfhpe.py \
--roll-ckpt runs/hfhpe_roll_064_unified_kd_vitl_canvas_w100 \
--body-ckpt runs/vitt_distill_064_yp_unified_v9 \
--kappa-tol 1e-2 \
--nbatch-atol 1e-3

# ONNX: same, with the kappa-gated derotation baked in (stem gains _rollgate)
uv run python scripts/export_hfhpe.py \
--roll-ckpt runs/hfhpe_roll_064_unified_kd_vitl_canvas_w100 \
--body-ckpt runs/vitt_distill_064_yp_unified_v9 \
--roll-gate sigmoid --roll-gate-tau 20 \
--kappa-tol 1e-2 \
--nbatch-atol 1e-3

# hfhpe_dinov3: 320 px body + 128 px roll branch, gate at the κ saturation level
uv run python scripts/export_hfhpe.py \
--roll-ckpt runs/hfhpe_roll_128_unified_kd_vitl_canvas_w100 \
--body-ckpt runs/dinov3_vitl16_320_yp_unified_teacher \
--roll-gate sigmoid --roll-gate-tau 95 \
--kappa-tol 1e-2 \
--nbatch-atol 1e-3
# the 128 px vitt / hgnetv2 / yawnet are exported the same way (--body-ckpt runs/<arch>_distill_128_yp_unified_v9)
# with the 128 px roll branch and --roll-gate-tau 95

# Validation preview sheets (3x3; deterministic per --set)
uv run python scripts/render_preview.py \
--ckpt runs/dinov3_vitl16_320_yp_unified_teacher --data data/yawpitchpose --set 1

# 3-axis overlay preview of the integrated ONNX (X=red right cheek, Y=green chin, Z=blue nose)
uv run python scripts/render_hfhpe_preview.py \
--onnx runs/vitt_distill_064_yp_unified_v9/hfhpe_vitt_1x3x64x64.onnx --set 1

# 3-axis sheet of nine roll-canvas crops rotated by known angles (roll GT = the rotation),
# then the teacher's CLS attention overlaid on the same nine cells
uv run python scripts/render_hfhpe_axes_sheet.py \
--onnx runs/vitt_distill_064_yp_unified/hfhpe_vitt_1x3x64x64.onnx
uv run python scripts/render_hfhpe_axes_heatmap.py \
--sheet-json runs/vitt_distill_064_yp_unified/hfhpe_axes_sheet_roll_canvas_synth.json \
--ckpt runs/dinov3_vitl16_320_yp_unified_teacher
```

Training logs are written to `runs/<run>/train_log.jsonl` (validation metrics per epoch); the best checkpoint is `runs/<run>/best_<val>.pt` and the resume checkpoint is `last.pt` (`--resume`).

Both checkpoints also store the full argument list (dataset roots, teacher / initial-weight paths, hyperparameters) and, for distilled students, the teacher's path and metrics. Before sharing a checkpoint, run `scripts/sanitize_checkpoint.py runs/<run>` to write a copy under `runs/public/<run>/` that keeps only the weights and the keys the loaders need; `export_onnx.py --ckpt runs/public/<run>` then produces identically named ONNX files.

### 5.2 Training-time augmentation

All augmentation is applied on the fly in the datasets (`scripts/yaw_dataset.py`, `scripts/roll_dataset.py`) with the functions of `scripts/augment.py`; validation uses none of it (a plain INTER_LINEAR resize, or a fixed rotation for the roll branch). The training scripts keep the defaults below.

**Yaw / pitch bodies (teacher and distilled students).** All geometric terms are composed into one 3×3 projective matrix and the crop is warped exactly once (INTER_LINEAR, replicated border), following the single-warp design of HRFFA. The input is the 5 % margin square head crop.

| Augmentation | Probability | Range | Label update |
|---|---|---|---|
| Horizontal flip | 0.5 | — | yaw → −yaw (exact), pitch unchanged |
| Scale | always | 0.85–1.10 | none |
| Translation | always | ±5 % of the side (x and y) | none |
| Small in-plane roll | 0.3 | ±8° | none (small-angle approximation) |
| Camera-rotation homography (azimuth ψ and elevation φ together) | 0.3 | ψ ±10°, φ ±12°, focal ratio 1.2 | yaw += 0.166·ψ (measured coefficient), pitch += −0.166·φ (provisional, mirrored from the yaw measurement) |

The degradations below leave the labels unchanged and run in this order after the warp:

| Augmentation | Probability | Details |
|---|---|---|
| Low-resolution jitter | 0.35 | downscale to a random side of 20 px … original, then upscale back (surveillance-camera look) |
| Brightness / contrast / gamma | 0.8 | gain 0.6–1.4, offset ±25, gamma 0.7–1.4 |
| Grayscale | 0.2 | — |
| Gaussian noise | 0.3 | σ 3–12 |
| Gaussian blur | 0.3 | kernel 3 or 5 |
| JPEG recompression | 0.3 | quality 35–84 |
| Motion blur | 0.2 | length 1–6 % of the side, uniform direction |
| Random erasing | 0.25 | 1–2 rectangles of 10–28 % of the side, filled with noise or the mean color (synthetic occlusion) |

During distillation the whole chain is applied once at the teacher resolution (320 px); the student sees an INTER_LINEAR downscale of that same view, so teacher and student differ only in resolution and the label updates are shared.

**Roll branch.** The in-plane rotation θ ~ U[0°, 360°) is the ground truth itself. It is composed with a horizontal flip (p = 0.5, applied before the rotation), a scale of 0.85–1.10 and a translation of ±5 % into a single affine warp; on the 1.8× canvases the central 1/1.8 is cut out after the rotation, so the corners are real pixels rather than replicated borders. The same degradations as above follow (low-resolution jitter 0.35, photometric chain, motion blur 0.2, random erasing 0.25). The camera-rotation homography and the small roll are not used here. When distilling from the ViT-L roll teacher the view is rendered at the teacher resolution and area-downscaled for the student.

The pitch coefficient of the camera elevation (−0.166) is a mirrored assumption from the measured yaw coefficient and is marked as provisional in the code.

## 6. ONNX demo

Camera input (`-v 0`) requests MJPEG (`MJPG`) at 640×480, matching `simpcamcap`,
and prints the negotiated capture format at startup. Some UVC cameras support VGA
only in MJPEG; leaving the format unspecified can select a YUYV mode that produces
`VIDEOIO(V4L2): select() timeout`. A failed camera read is reported as an error;
video files still stop normally at the end of the stream.

Two-stage inference demo (adapted from the [HRFFA](https://github.com/PINTO0309/High-Angle_Robust_Fast_FaceAlignment) demo; no face alignment or YawNet stage): DEIMv2-Wholebody49 head detection → integrated HFHPE ONNX on every head crop. It draws the head boxes, a 3-axis pose overlay per head (X = red right cheek, Y = green chin, Z = blue nose), the per-head yaw/pitch/roll text, and a top-right yaw ring for the largest head (0 = facing the camera, 90 = viewer's left).

```bash
# images
uv run python demo/demo_hfhpe_onnx.py \
-i images_dir \
-o output_dir

# video file / camera 0
uv run python demo/demo_hfhpe_onnx.py \
-v input.mp4 \
-o output_dir

uv run python demo/demo_hfhpe_onnx.py \
-v 0 \
-o output_dir

uv run python demo/demo_hfhpe_onnx.py \
-pm models/hfhpe_vitt_1x3x64x64.onnx \
-v 0 \
-o output_dir \
--head_score_threshold 0.35

# CUDA detector (default) + TensorRT pose EP (engine cache under models/trt_cache)
uv run --no-group ort --group tensorrt python demo/demo_hfhpe_onnx.py \
-v 0 \
-o output_dir \
-d tensorrt \
--head_score_threshold 0.35

# select both EPs explicitly
uv run --no-group ort --group tensorrt python demo/demo_hfhpe_onnx.py \
-v 0 \
-o output_dir \
--detector_device cuda \
--pose_device tensorrt

# native TensorRT for the detector (TensorRT builder + runtime, no onnxruntime): a mixed-precision
# detector graph is built STRONGLY_TYPED, cached under models/trt_cache/native_trt-*/ and reused
uv run python demo/demo_hfhpe_onnx.py \
-v 0 \
-o output_dir \
-dm models/deimv2_wholebody49_boxes_only_mixed_fp16.onnx \
--detector_device tensorrt_native

# ready-built detector engine (e.g. from trtexec --stronglyTyped); -dm names the graph it was built from
uv run python demo/demo_hfhpe_onnx.py \
-v 0 \
-o output_dir \
-dm models/deimv2_wholebody49_boxes_only.onnx \
--detector_engine models/trt_cache/wb49_mixed.engine

# CPU for both stages
uv run python demo/demo_hfhpe_onnx.py \
-v 0 \
-o output_dir \
--detector_device cpu \
--pose_device cpu

# draw bounding boxes for all non-attribute classes (pose estimation remains head-only)
uv run python demo/demo_hfhpe_onnx.py \
-v 0 \
-o output_dir \
--detect_all_classes \
--head_score_threshold 0.35

# swap the pose model
uv run python demo/demo_hfhpe_onnx.py \
-pm models/hfhpe_hgnetv2_Nx3x64x64.onnx \
-v 0 \
-o output_dir

# joint yaw/pitch/roll graph (one backbone, no roll branch, no in-graph derotation; N-batch);
# models/hfhpe_hgnetv2_ypr_kappa_Nx3x128x128.onnx is the CNN member of the same family
uv run python demo/demo_hfhpe_onnx.py \
-pm models/hfhpe_vitt_ypr_kappa_Nx3x128x128.onnx \
-v 0 \
-o output_dir

# N-batch graph of the default model (all heads of a frame in one pass)
uv run python demo/demo_hfhpe_onnx.py \
-pm models/hfhpe_vitt_rollgate_Nx3x64x64.onnx \
-v 0 \
-o output_dir

# without the kappa gate (same I/O; always derotates by the estimated roll)
uv run python demo/demo_hfhpe_onnx.py \
-pm models/hfhpe_vitt_Nx3x64x64.onnx \
-v 0 \
-o output_dir

# kappa-weighted temporal smoothing of the per-head angles (video / camera only)
uv run python demo/demo_hfhpe_onnx.py \
-v input.mp4 \
-o output_dir \
--kappa_smooth_tau 0.2 \
--kappa_smooth_ref 50
```

Defaults: detector `models/deimv2_dinov3_s_wholebody49_boxes_only.onnx`, pose `models/hfhpe_vitt_rollgate_1x3x64x64.onnx` (the κ-gated ViT-T model, fixed batch-1 graph: heads are processed one by one; N-batch graphs are also accepted and run all heads of a frame in one pass). The crop contract of section 3 (5% per-side expansion, long-side square, resize to S×S) is applied to every head with score ≥ 0.70 (`--head_score_threshold`); where the square leaves the frame, the head stays centered and the outside is filled with replicated border pixels (`--crop_border shift` reverts to shifting the square inside the frame). Input normalization is detected per model: the pose model from its ONNX metadata (center05, or ImageNet for the dinov3 yaw/pitch-only graph), the detector from its graph (ImageNet mean/std for DINOv3-based detectors, plain /255 for HGNetV2-based ones; `--detector_norm div255|imagenet` overrides it — the training crops were built with `div255`). Keys on video / camera input: ESC = quit, `b` = head boxes, `a` = 3-axis overlay, `t` = angle text, `r` = yaw ring. `--save_raw_predictions` writes one JSON per image / frame (bbox, score, yaw/pitch/roll, κ); `--yaw_smooth_tau 0.15` smooths the ring display with a circular EMA (display only). `--kappa_smooth_tau 0.2` smooths the yaw/pitch/roll of every head over time (video / camera input): heads are tracked across frames by box IoU (≥ 0.3, kept for `--kappa_smooth_max_gap` frames without a detection) and each angle is a circular EMA whose gain is scaled by the model's confidence, α · min(1, κ / `--kappa_smooth_ref`) with α = 1 − exp(−Δt/τ) and Δt the video frame interval, so a low-κ estimate (small head, occlusion, blur) barely moves the pose while a confident one follows with time constant τ. It changes the drawn angles and the JSON; the unsmoothed values are kept as `yaw_deg_raw` / `pitch_deg_raw` / `roll_deg_raw`. On a crowded street clip (heads mostly 15–30 px) it cut frame-to-frame yaw jumps above 15° from 22% to 1% of tracked heads, at the cost of a lag on heads whose κ stays low. For camera input the recording (`output.mp4`) is kept in real time: a webcam in low light extends its exposure and delivers far fewer frames per second than its nominal rate (5 to 15 fps instead of 30 on the test camera), so frames are repeated or skipped by wall-clock time instead of being written one per captured frame, which would play back fast-forwarded; the measured camera frame rate is printed at the end.

The detector graph is pruned at load time to the nodes that feed `label_xyxy_score`. The `*_boxes_only.onnx` files still carry the instance-mask branch of the graphs they were derived from (only the `masks` output was removed); its `Einsum` runs over the top-K rows of class 0 (body) and receives zero-size tensors on frames without any such row, e.g. extremely dark frames, which crashes onnxruntime (CUDA EP: `CUBLAS_STATUS_INVALID_VALUE` at `/postprocessor/Einsum`, CPU EP: segmentation fault). The pruned graph produces identical `label_xyxy_score` values and runs about 5% faster.

Execution providers are selected independently with `--detector_device` (default: `cuda`) and `--pose_device` (default: CUDA if available, otherwise CPU). Both accept `cpu`, `cuda`, `cuda:0` or `tensorrt`. The existing `-d` / `--device` flags are aliases for `--pose_device` and now affect only the pose estimator; use `--detector_device tensorrt --pose_device tensorrt` for TensorRT on both stages, or `--detector_device cpu --pose_device cpu` for CPU on both. TensorRT falls back to CUDA (when available), then CPU; CUDA falls back to CPU for unsupported operations. `--inference_type` and `--trt_cache_dir` apply to whichever stages use TensorRT. `--inference_type fp32` keeps the TensorRT EP engine in FP32 (TF32, no FP16 flag).

**Native TensorRT for the detector.** `--detector_device tensorrt_native` runs the detector with the TensorRT builder and runtime directly instead of the onnxruntime TensorRT EP. The engine is built from the `-dm` graph and cached under `--trt_cache_dir` (`native_trt-<TensorRT version>_sm<cc>/<graph>_<mode>_<hash>.engine`; an engine runs only on the TensorRT version and GPU that built it), or a ready-built engine is loaded with `--detector_engine` (`-dm` then still names the graph it was built from, which decides the input normalization). A graph that carries explicit FP16 types (the `*_mixed_fp16.onnx` detector exports) is built STRONGLY_TYPED, i.e. with the per-tensor types as written; a plain graph follows `--inference_type` (`fp32`, `fp16`, `bf16`; `auto` means fp16 on this path, `int8` is not supported). This is the only way to keep selected layers in FP32 inside an FP16 engine: the onnxruntime TensorRT EP accepts neither layer precision constraints nor strongly typed networks, and a mixed-precision graph passed to the EP is *worse* than the plain one because its casts are dropped. The path needs the TensorRT Python bindings of the libnvinfer version the EP already loads (bindings only, e.g. `uv pip install --index-url https://pypi.nvidia.com --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match 'tensorrt-cu12-bindings==10.14.1.*'` for TensorRT 10.14.1); when the import fails, the demo prints the version to install. Device buffers are torch CUDA tensors; the detector runs one frame per call, so dynamic-batch graphs are built with a 1/1/1 profile. On an RTX 3070 the first run builds the engine in about 1–3 minutes (2 minutes for the mixed `deimv2_wholebody49` graph); later runs load it from the cache. Checked on 24 frames of the test clips against the CUDA EP (head boxes, IoU ≥ 0.5): 99.1% agreement for the strongly typed mixed engine, 99.6% for FP32 engines (native or EP), 98.6% for the HGNetV2-N FP16 engine.

`--detect_all_classes` draws bounding boxes for non-attribute detector classes with a score at or above `--head_score_threshold`, except face (16), eyes (17), nose (18), mouth (19) and ears (20), whose boxes are hidden to keep the head-pose axes clear. Age (1–2), gender (3–4), head direction (8–15) and left/right subclasses (23–24, 27–28, 30–31, 33–34, 37–38, 40–41, 43–44, 46–47) are also omitted because they share their parent class's box in the [Wholebody49 annotation definition](https://github.com/PINTO0309/PINTO_model_zoo/tree/main/488_DEIMv2-Wholebody49#2-annotation). Head (7) boxes remain visible and keep their green color; other classes use a fixed palette of bright colors selected by class ID, with a black outline for visibility on light backgrounds. Pose estimation, angle overlays, the yaw ring and saved pose JSON still use only head detections (class 7). `--disable_bbox` and the `b` key hide/show all bounding boxes in this mode. Without the flag, only head boxes are drawn.

### 6.1 Detector precision: the measured options

The demo does not pick a precision for you. Every path below was measured the same way, so that the trade-off between agreement with FP32 and latency can be decided per deployment.

- **Setup.** RTX 3070, TensorRT 10.14.1 (10.16.1 reproduces every row within 0.6 pt), onnxruntime-gpu 1.22.0 (1.32.0 gives the same numbers within 0.2 pt on both the CUDA and the TensorRT EP), 40 frames sampled from the test clips at the 640×640 detector input.
- **Reference.** The same graph run by onnxruntime on the CPU in FP32.
- **Agreement.** Detection level: a detection counts as matched when the reference holds a detection of the same class with IoU ≥ 0.5; both sides are cut at score 0.35. Each cell gives two numbers, all 49 classes / head class (7) only. The head number is the one that matters for the pose stage (the demo keeps heads at score ≥ 0.70 by default).
- **What a mismatch is.** In every row below the box coordinates agree within 0.06 px, so a mismatch is a score crossing the 0.35 threshold, not a box that moved: 97.5% means that 2.5% of the detections near the threshold appear or disappear and nothing else changes. No configuration in the tables produces non-finite values.
- **Latency.** Batch 1 on the RTX 3070. TensorRT rows: engine execution time (median of `trtexec --loadEngine`). CUDA EP rows: median of onnxruntime `session.run`, which includes the host ↔ device copies, so it is not directly comparable with the engine times.
- **Flags.** `--inference_type` is written out in every row because its default `auto` means FP16 with the default onnxruntime group and BF16 with the `tensorrt` group (onnxruntime-gpu 1.26); BF16 was not part of this comparison.

`deimv2_dinov3_s_wholebody49_boxes_only.onnx` (default detector, DINOv3-S/16 backbone):

| Path | Demo flags | Agreement all / head | ms |
|---|---|---|--:|
| CUDA EP, FP32 (default) | none | 99.6% / 99.8% | 19.2 |
| TensorRT EP, FP32 | `--detector_device tensorrt --inference_type fp32` | 99.4% / 99.6% | 13.7 |
| TensorRT EP, FP16 | `--detector_device tensorrt --inference_type fp16` | 97.4% / 99.1% | 4.0 |
| native TensorRT, FP32 | `--detector_device tensorrt_native --inference_type fp32` | 100% / 100% | 13.7 |
| native TensorRT, FP16 | `--detector_device tensorrt_native --inference_type fp16` | 97.5% / 98.9% | 4.0 |
| native TensorRT, mixed graph (decoder + post-processing FP32, the rest FP16), strongly typed | `-dm models/deimv2_dinov3_s_wholebody49_boxes_only_mixed_fp16.onnx --detector_device tensorrt_native` | 98.1% / 99.1% | 7.4 |

`deimv2_wholebody49_boxes_only.onnx` (DINOv3-S/16 backbone, 1240 queries, dynamic batch; the detector used for dataset building and evaluation):

| Path | Demo flags (all with `-dm models/deimv2_wholebody49_boxes_only.onnx`) | Agreement all / head | ms |
|---|---|---|--:|
| CUDA EP, FP32 | none | 99.6% / 99.9% | 45.2 |
| TensorRT EP, FP32 | `--detector_device tensorrt --inference_type fp32` | 99.4% / 100% | 34.7 |
| TensorRT EP, FP16 | `--detector_device tensorrt --inference_type fp16` | **77.3% / 90.8%**, not usable | 9.2 |
| native TensorRT, FP32 | `--detector_device tensorrt_native --inference_type fp32` | 100% / 100% | 34.7 |
| native TensorRT, FP16 (plain graph) | `--detector_device tensorrt_native --inference_type fp16` | **77.4% / 91.0%**, not usable | 9.2 |
| native TensorRT, mixed graph (backbone block 0 FP32, the rest FP16), strongly typed | `-dm models/deimv2_wholebody49_boxes_only_mixed_fp16.onnx --detector_device tensorrt_native` | 98.5% / 99.6% | 10.5 |

The FP16 collapse of this graph has one cause: the attention logits of the first DINOv3 block reach 1.5e5 (an attention sink), beyond the FP16 range of 65504. Keeping the decoder in FP32 does not help (77.6%); keeping block 0 in FP32 recovers 98.5% at FP16 speed. A fully FP16 engine of this graph reaches 95.4% only with TensorRT 11 (below).

`deimv2_hgnetv2_n_wholebody49_boxes_only.onnx` (HGNetV2-N CNN backbone, the lightest):

| Path | Demo flags (all with `-dm models/deimv2_hgnetv2_n_wholebody49_boxes_only.onnx`) | Agreement all / head | ms |
|---|---|---|--:|
| CUDA EP, FP32 | none | 99.6% / 99.8% | 8.5 |
| TensorRT EP, FP32 | `--detector_device tensorrt --inference_type fp32` | 99.6% / 99.8% | 5.3 |
| TensorRT EP, FP16 | `--detector_device tensorrt --inference_type fp16` | 97.8% / 98.4% | 2.1 |
| native TensorRT, FP32 | `--detector_device tensorrt_native --inference_type fp32` | 100% / 100% | 5.3 |
| native TensorRT, FP16 | `--detector_device tensorrt_native --inference_type fp16` | 97.7% / 98.4% | 2.1 |

No mixed graph is shipped for this detector: a decoder kept in FP32 measured 98.2% / 98.6% at 4.3 ms, +0.5 pt for twice the FP16 time, so the choice is FP16 or FP32.

**Reading the tables.**

- Agreement first: the CUDA EP (default) or TensorRT in FP32, with any detector. Native TensorRT FP32 reproduces the reference exactly; the TensorRT EP computes FP32 as TF32, hence 99.4–99.6%.
- Latency first: `hgnetv2_n` in FP16 (2.1 ms, head 98.4%) or the default `dinov3_s` in FP16 (4.0 ms, head 99.1%), both through the TensorRT EP with nothing extra to install.
- `wholebody49` runs in FP16 only through its mixed graph on the native path (10.5 ms, head 99.6%); the plain graph in FP16 is not usable on any TensorRT 10 path.
- The `*_mixed_fp16.onnx` graphs are for the native path and `trtexec --stronglyTyped` only. Passed to the onnxruntime TensorRT EP, their casts are dropped and they score below the plain graph (63% for `wholebody49`).

The same engines can be built without the demo and loaded with `--detector_engine`. Do not cap `--memPoolSize`: with a 4 GiB workspace cap the builds of this graph fail with `Could not find any implementation for node {ForeignNode[...]}`.

```bash
# TensorRT 10.14.1; the shape flags are needed for the dynamic-batch wholebody49 graph only
SH='--minShapes=images:1x3x640x640 --optShapes=images:1x3x640x640 --maxShapes=images:1x3x640x640'

# mixed graph, strongly typed (98.5% / 99.6%, 10.5 ms)
trtexec --onnx=models/deimv2_wholebody49_boxes_only_mixed_fp16.onnx --stronglyTyped $SH --saveEngine=wb49_mixed.engine

# same effect from the plain graph: pin the four block-0 attention nodes to FP32 (98.1% / 99.6%, 10.0 ms)
N4='/model/backbone/blocks.0/attn/Mul_8:fp32,/model/backbone/blocks.0/attn/Mul_9:fp32,/model/backbone/blocks.0/attn/MatMul:fp32,/model/backbone/blocks.0/attn/Softmax:fp32'
trtexec --onnx=models/deimv2_wholebody49_boxes_only.onnx --fp16 --precisionConstraints=obey \
--layerPrecisions="$N4" --layerOutputTypes="$N4" $SH --saveEngine=wb49_fp16_pin.engine

uv run python demo/demo_hfhpe_onnx.py \
-v 0 \
-o output_dir \
-dm models/deimv2_wholebody49_boxes_only.onnx \
--detector_engine wb49_mixed.engine
```

**Mixed-precision graphs through onnxruntime (measured, not wired into the demo).** The TensorRT EP of onnxruntime-gpu 1.22–1.32 is weakly typed: it links TensorRT 10, ignores the per-tensor types of a mixed graph and offers no layer-precision control, so through it `wholebody49` is FP32-only. onnxruntime-gpu 1.32.0 changes nothing here; it needs Python ≥ 3.11 and is a CUDA 13 build (it ran on the CUDA 12 driver 580 of the test machine with the pip CUDA 13.5 runtime and reproduced the 1.22 numbers). Two routes do honor the types. Both were measured with the same frames and reference; ms is the onnxruntime `session.run` median at batch 1:

| Route | Install | `wholebody49` mixed (block 0 FP32) | `dinov3_s` mixed (decoder FP32) | `hgnetv2_n` all FP16 | Notes |
|---|---|---|---|---|---|
| onnxruntime 1.32.0 + plugin TensorRT EP ([onnxruntime-ep-tensorrt](https://github.com/onnxruntime/onnxruntime-ep-tensorrt)) built against TensorRT 11.5 | source build (done in a CUDA 13.5 container; TensorRT 11 ships for CUDA 12 / 13 and Python 3.11–3.14) | 98.4% / 99.6%, 10.5 ms | 97.9% / 98.9%, 7.8 ms | 97.8% / 97.9%, 2.7 ms | TensorRT 11 is strongly typed only, so FP16 needs a typed graph (a fully FP16 typed `wholebody49` reaches 95.4%). The Python package looks for `onnxruntime_ep_tensorrt.so` while the Linux build produces `libonnxruntime_ep_tensorrt.so`; copy it under the expected name |
| onnxruntime 1.27.0 (CPU package) + TensorRT RTX EP 0.4.0 (`onnxruntime-ep-nv-tensorrt-rtx-cu12`, TensorRT-RTX 1.6.1) | pip only; Ampere or newer | 98.3% / 99.9%, 11.3 ms | 98.1% / 98.7%, 7.2 ms | 97.8% / 97.2%, 2.2 ms | Pairs with the CPU onnxruntime package, so no CUDA EP in the same process. FP32 graphs 99.0–99.3% |
| onnxruntime 1.30.0 + TensorRT RTX EP 0.5.0 (TensorRT-RTX 1.7.1) | pip only | **1.4%** | **52.7%** | **0.0%** | Regression: every graph that carries FP16 types collapses (13 of 14 configurations; boxes and scores both wrong, no non-finite values), FP32 graphs are fine (99.0–99.4%). Pin 0.4.0 |

The native path of the demo reaches the same agreement and the same latency band with the TensorRT 10 that the TensorRT EP already loads, which is why neither route is wired into the demo. Keeping only the LayerNorm layers in FP32 was also measured on all three stacks and changes nothing (TensorRT computes them in FP32 internally).

The three detector graphs in `models/` are TensorRT-repaired versions of the DEIMv2-Wholebody49 exports: the originals share one reshaped value tensor between the `GridSample` layers of the deformable decoder, and TensorRT's Reshape+GridSample fusion corrupts it, which already breaks FP32 engines (86–97% agreement, 65–87% on the head class through the EP). Each `GridSample` now reads its own copy; under onnxruntime the repaired graphs produce exactly the original outputs (difference 0), so dataset building and evaluation are unaffected.

## 7. Repository layout

```
scripts/
  # models
  dinov3_yaw.py vitt_yaw.py hgnetv2_yaw.py pphgnetv2.py yawnet.py hfhpe.py
  # data pipeline
  build_yawpose_dataset.py build_yawpitchpose_dataset.py yaw_dataset.py
  build_roll_canvas_synth.py roll_dataset.py augment.py
  # training / distillation
  train_teacher_dinov3.py distill_yawnet.py train_yawnet.py train_hfhpe_roll.py
  ema.py vram_presets.py
  # export (onnxslim/onnxsim -> parity -> N-batch -> audit -> metadata)
  export_onnx.py export_hfhpe.py add_onnx_metadata.py count_macs_onnx.py
  sanitize_checkpoint.py       distribution copy of a checkpoint without the training-environment details
  # evaluation / previews
  eval_*.py (eval_style_shift.py / eval_pose_bins.py: the style-shift and pose-bin tables)
  val_preview.py render_preview.py render_hfhpe_preview.py
  render_roll_preview.py render_hfhpe_roll_preview.py plot_*.py
  render_hfhpe_axes_sheet.py render_hfhpe_axes_heatmap.py   3-axis sheet of nine rotated crops and the teacher's CLS attention on the same cells
  # label auditing (mirror fixes, screening, verification)
  fix_*.py screen_*.py verify_*.py check_mirror_fix.py relabel_rear_teacher.py
demo/
  demo_hfhpe_onnx.py           two-stage ONNX demo (head detection -> yaw/pitch/roll)
ckpts/ models/ data/ runs/   weights, detector, datasets and training outputs (not tracked by git)
```

## 8. Technical Articles and Datasets

- The dataset is available under the `PINTO-CC-BY-4.0-License-Version-1.0` at the end of the article below. Please note that this is a paid article.
  - The `PINTO-CC-BY-4.0-License-Version-1.0` has substantially the same legal effect as the `CC-BY-4.0`.
     |Yaw,Pitch|Roll|
    |:-:|:-:|
    |<img width="672" height="720" alt="val_preview_best" src="https://github.com/user-attachments/assets/947c747d-1792-4c64-9ac3-b594b9f20aa5" />|<img width="640" height="640" alt="preview_rotcrop" src="https://github.com/user-attachments/assets/39adf5f2-9f06-4cc8-b7a5-bc58a8a106ff" />|
    <img width="900" alt="image" src="https://github.com/user-attachments/assets/6d7ae16f-953a-4e77-b4c3-4215a9ad23fe" />
- Because the weights of the teacher model are extremely powerful, they are made available for download via a link in the article below, under the MIT License.
- [506_HFHPE - Design of a Lightweight and Fast 6D Head Pose Estimation Model](https://note.com/pinto0309/n/n5be2ff7ec873?sub_rt=share_pw)
- Technical explanation via video (Japanese audio, with subtitles.)

  [![HFHPE Demo](https://github.com/user-attachments/assets/a0262aab-ec68-4a3d-aa54-b53cd96dcc7a)](https://youtu.be/ICwa_ed6vIM)

- Technical explanation via video (English audio)

  [![HFHPE Demo](https://github.com/user-attachments/assets/c1507f17-803c-4fd4-a34b-f1a8cb807b2d)](https://youtu.be/HAuE1da14vk)

## 9. License

- Code: [MIT License](LICENSE) (Copyright (c) 2026 Katsuya Hyodo).
- Weights: DINOv3 (Meta, DINOv3 License), vitt_distill and PP-HGNetV2 (DEIMv2, Apache-2.0) are neither bundled nor redistributed. Check the derived-work terms of these sources before distributing trained HFHPE weights or ONNX files.
- Datasets: PINTO-CC-BY-4.0-License-Version-1.0. The `PINTO-CC-BY-4.0-License-Version-1.0` has substantially the same legal effect as the `CC-BY-4.0`.

## 10. Citation and acknowledgements

### 10.1 Citing this repository

```bibtex
@software{hyodo2026hfhpe,
  author = {Katsuya Hyodo},
  title  = {{HFHPE}: High-Angle Robust Fast Head Pose Estimation},
  url    = {https://github.com/PINTO0309/High-Angle_Robust_Fast_Head_Pose_Estimation},
  year   = {2026},
  month  = {10},
  doi    = {10.5281/zenodo.23252206},
}
```

### 10.2 Backbones, pretrained weights and tools

**DINOv3** — teacher backbone (ViT-L/16); weights distributed under the DINOv3 License. Paper: https://arxiv.org/abs/2508.10104 · Code: https://github.com/facebookresearch/dinov3

```bibtex
@misc{simeoni2025dinov3,
  title         = {{DINOv3}},
  author        = {Sim{\'e}oni, Oriane and Vo, Huy V. and Seitzer, Maximilian and Baldassarre, Federico and Oquab, Maxime and Jose, Cijo and Khalidov, Vasil and Szafraniec, Marc and Yi, Seungeun and Ramamonjisoa, Micha{\"e}l and Massa, Francisco and Haziza, Daniel and Wehrstedt, Luca and Wang, Jianyuan and Darcet, Timoth{\'e}e and Moutakanni, Th{\'e}o and Sentana, Leonel and Roberts, Claire and Vedaldi, Andrea and Tolan, Jamie and Brandt, John and Couprie, Camille and Mairal, Julien and J{\'e}gou, Herv{\'e} and Labatut, Patrick and Bojanowski, Piotr},
  year          = {2025},
  eprint        = {2508.10104},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2508.10104}
}
```

**DEIMv2** — source of the ImageNet-pretrained PP-HGNetV2-B0 and ViT-T weights used by the students (Apache-2.0). Paper: https://arxiv.org/abs/2509.20787 · Code: https://github.com/Intellindust-AI-Lab/DEIMv2

```bibtex
@article{huang2025deimv2,
  title   = {Real-Time Object Detection Meets {DINOv3}},
  author  = {Huang, Shihua and Hou, Yongjie and Liu, Longfei and Yu, Xuanlong and Shen, Xi},
  journal = {arXiv preprint arXiv:2509.20787},
  year    = {2025},
  url     = {https://arxiv.org/abs/2509.20787}
}
```

**DEIMv2-Wholebody49** — whole-head detection for dataset building, the crop contract and the evaluation harness (Apache-2.0). https://github.com/PINTO0309/PINTO_model_zoo/tree/main/488_DEIMv2-Wholebody49

```bibtex
@software{DEIMv2-Wholebody49,
  author = {Katsuya Hyodo},
  title  = {Unified multi-task model for detection, pose estimation, and instance segmentation. 49 classes.},
  url    = {https://github.com/PINTO0309/PINTO_model_zoo/tree/main/488_DEIMv2-Wholebody49},
  year   = {2026},
  month  = {05},
  doi    = {10.5281/zenodo.10229410}
}
```

**6DRepNet360** — reference head-pose model used by the dataset audit tooling, not by the deployed graphs (code MIT; weights not bundled). The yaw convention of SynthYawPitchPose (0° = facing the camera, +90° = viewer's left) follows its output convention, and its ONNX export (`models/sixdrepnet360_1x3x224x224_full.onnx`, PINTO_model_zoo #423) was used to check the sign of the synthetic yaw labels (`verify_labels_sixd.py`, `fix_labels.py`) and to measure the camera-yaw augmentation coefficient (`verify_cam_yaw_sign.py`). Paper: https://doi.org/10.1109/TIP.2024.3378180 · Code: https://github.com/thohemp/6DRepNet360 · ONNX: https://github.com/PINTO0309/PINTO_model_zoo/tree/main/423_6DRepNet360

```bibtex
@article{hempel2024toward,
  author  = {Hempel, Thorsten and Abdelrahman, Ahmed A. and Al-Hamadi, Ayoub},
  title   = {Toward Robust and Unconstrained Full Range of Rotation Head Pose Estimation},
  journal = {IEEE Transactions on Image Processing},
  year    = {2024},
  volume  = {33},
  pages   = {2377--2387},
  doi     = {10.1109/TIP.2024.3378180}
}
```

**HRFFA** — the author's whole-head face-alignment project (MIT). HFHPE reuses its single-warp geometric augmentation design (`augment.py`), its export procedure (simplify → parity → N-batch → audit) and its two-stage ONNX demo as the base of `demo/demo_hfhpe_onnx.py`; the HRFFA ViT-L 68-landmark model (`hrffa_vitl_ibug68`) also served as a second reference for the sign of large-yaw labels during dataset auditing (`study_landmark_yaw.py`, `fix_labels.py`). Code: https://github.com/PINTO0309/High-Angle_Robust_Fast_FaceAlignment

```bibtex
@software{hyodo2026hrffa,
  author    = {Katsuya Hyodo},
  title     = {HRFFA: High-Angle Robust Fast FaceAlignment},
  month     = {aug},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.22161811},
  url       = {https://doi.org/10.5281/zenodo.22161811},
}
```

**6924 by JIEtech** (ubivox 3d scanning technology)

- https://sketchfab.com/3d-models/6924-2d5f7957342f45ff8dd245ec34825410
- CC BY 4.0
- https://creativecommons.org/licenses/by/4.0/.
- Changes: scaled/aligned, textures resized where needed, lit and rendered, camera orbit and image roll, H.264 encoding.

### 10.3 Methods referenced (reimplemented from the papers; no code was copied)

**BiternionNet** — the biternion output representation (unit `cos/sin` regression) and the von Mises loss used for every angle. The architectures are our own. Paper: https://lucasb.eyer.be/academic/biternions/biternions_gcpr15.pdf · Original implementation (MIT): https://github.com/lucasb-eyer/BiternionNet

```bibtex
@inproceedings{beyer2015biternion,
  title     = {Biternion Nets: Continuous Head Pose Regression from Discrete Training Labels},
  author    = {Beyer, Lucas and Hermans, Alexander and Leibe, Bastian},
  booktitle = {German Conference on Pattern Recognition (GCPR)},
  year      = {2015},
  url       = {https://lucasb.eyer.be/academic/biternions/biternions_gcpr15.pdf}
}
```

### 10.4 Acknowledgements

- Meta AI for DINOv3 and the DEIMv2 authors for the ViT-T and PP-HGNetV2 weights (originally from PaddlePaddle's PaddleClas / PaddleDetection).
- The SynthYawPitchPose generation pools were produced with image-generation APIs; the dataset is distributed separately under the `PINTO-CC-BY-4.0-License-Version-1.0` (see section 8).
- The ONNX post-processing know-how (batch-axis preservation, N-batch derivation, parity-first verification) builds on the author's PersonViT export pipeline and the [PINTO_model_zoo](https://github.com/PINTO0309/PINTO_model_zoo) conventions.

