# Small Object Detection Using YOLOv8: Baseline vs Fine-Tuned

AI375 Computer Vision, Assignment 2.
Author: YOUR NAME, YOUR ROLL NUMBER
GitHub repository: PASTE YOUR REPOSITORY LINK HERE

## Objective

Compare the pretrained YOLOv8s model (baseline) with the same architecture fine-tuned on VisDrone, to test whether fine-tuning improves the detection of small objects in aerial images.

## Dataset

VisDrone2019-DET (Kaggle: `banuprasadb/visdrone-dataset`). Ten classes: pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor.

| Split | Images |
|---|---|
| Train | 6,471 |
| Validation | 548 |
| Test | 1,610 |

The full dataset was used with no subsampling. The test split is never used for training or model selection.

## Preprocessing

- Images are linked into a working folder, one folder per split.
- Annotations are converted to YOLO format (class, x center, y center, width, height, all normalised).
- VisDrone ignored regions and the "others" category are dropped.
- Training uses the validation split for monitoring, and `best.pt` is chosen on validation fitness.

## Training configuration

| Setting | Value |
|---|---|
| Model | yolov8s.pt (COCO pretrained) |
| Epochs | 30 |
| Batch size | 16 |
| Image size | 640 |
| Optimizer | SGD (momentum 0.937) |
| Initial learning rate | 0.01 |
| Random seed | 0 |

The complete settings used by Ultralytics are saved in `finetune/args.yaml`. Loss and validation curves are in `loss_curves.png` and `finetune/results.csv`.

## Evaluation protocol

- Both models use the same architecture, image size (640) and exactly the same 1,610 test images.
- The baseline predicts COCO classes, so six COCO classes are mapped to VisDrone classes: person to pedestrian, bicycle to bicycle, car to car, motorcycle to motor, bus to bus, truck to truck. The comparison on these six shared classes is the fair one. The fine-tuned model is also reported on all ten classes.
- mAP uses a confidence threshold of 0.001 and NMS IoU of 0.7. Precision, recall, small-object recall and false positives use a confidence threshold of 0.25.
- Small objects are ground truth boxes with an area below 32 x 32 pixels in the original image.
- Crowded images are the top 25 percent of test images by number of objects.
- The same custom evaluator is applied to both models. As a reference, the Ultralytics validator gives the fine-tuned model mAP@0.5 of 0.314 and mAP@0.5:0.95 of 0.181 on all ten classes.

## Results

Shared six classes, 1,610 test images:

| Model | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Small-object recall | False positives per image |
|---|---|---|---|---|---|---|
| Baseline | 0.465 | 0.071 | 0.094 | 0.054 | 0.034 | 2.80 |
| Fine-tuned | 0.561 | 0.366 | 0.344 | 0.211 | 0.320 | 9.90 |
| Fine-tuned, all 10 classes | 0.515 | 0.300 | 0.276 | 0.168 | 0.281 | 11.64 |

Inference time on a Tesla T4: baseline 22.6 ms (44.3 FPS), fine-tuned 11.2 ms (89.5 FPS). Both models share the same architecture, so the difference is mostly due to warm-up and post-processing and is not a benefit of fine-tuning.

Crowded versus not crowded (shared classes, fine-tuned): mAP@0.5 is 0.327 on crowded images and 0.361 on the rest.

Detailed tables: `comparison_table.csv`, `per_class_ap50.csv`, `crowded_vs_not_crowded.csv`, `sample_confidence.csv`, `results.json`.

## Figures

- `sample_detections.png`: five test images with ground truth, baseline and fine-tuned detections.
- `confidence_comparison.png`: mean confidence of true positives per sample image.
- `performance_comparison.png`: baseline versus fine-tuned metrics and per-class AP@0.5.
- `loss_curves.png`: training and validation box, class and DFL losses.

## Demo video

`demo_detection.mp4` (15 to 20 seconds) shows the fine-tuned model running on a video stream with bounding boxes, class labels, confidence scores and the FPS on screen. It is produced by `demo_video.py`.

Source of the video: DESCRIBE THE VIDEO, NAME THE CREATOR AND WEBSITE, AND GIVE THE LINK AND LICENSE.

## Repository contents

| File | Purpose |
|---|---|
| `yolov8_visdrone_assignment2.ipynb` | Full pipeline with outputs kept |
| `yolov8_visdrone_assignment2.py` | Same pipeline as a script |
| `demo_video.py` | Real-time demo on a webcam or video |
| `best.pt` | Best fine-tuned weights |
| `finetune/args.yaml`, `finetune/results.csv` | Training configuration and per-epoch metrics |
| `README.md` | This file |

## Environment

- Platform: Kaggle notebook, Tesla T4 GPU
- Python 3.13, PyTorch 2.11 (CUDA 13), Ultralytics 8.4.245, OpenCV 4.14, NumPy, pandas, matplotlib

Required libraries: `ultralytics`, `kagglehub`, `opencv-python`, `matplotlib`, `pandas`, `torch`.

## How to reproduce

1. Open a Kaggle notebook with a GPU and add the VisDrone dataset as input, or allow internet so it downloads automatically.
2. Run `yolov8_visdrone_assignment2.py` (or the notebook) from top to bottom. Seed is fixed to 0.
3. The script trains the model, evaluates both models on the same test images and writes all tables, figures and `best.pt` to `visdrone_yolov8/`.
4. For the demo: `pip install ultralytics opencv-python`, place `best.pt` next to `demo_video.py`, then run `python demo_video.py` for a webcam or `python demo_video.py your_video.mp4` for a video file.

## Limitations

- Bicycle detection stays weak (AP@0.5 about 0.05), as do tricycle and awning-tricycle.
- Recall is lower on crowded scenes than on sparse ones.
- Images are resized to 640 pixels, which shrinks tiny objects. A larger image size would likely help but was not tested.
- The fine-tuned model produces more false positives per image than the baseline, although its precision is higher.
- Results come from a single training run with one seed.
