# Vechile Pedestrian Detection

## Description
This project applies YOLOv11n for real-time detection of pedestrians, cars, and motorcycles in road scene images.  
The model is trained on a dataset extracted from traffic videos to simulate real-world driving conditions.  
The goal is to achieve accurate multi-class object detection for intelligent transportation applications.

### Detection Demo

![Demo](street0408/results/demo.gif)

## Datasets
- The image data is extracted from road videos by sampling one frame per second.
- Image size: 1920 x 1080 
- Classes: `pedestrian`, `motorcycle`, `car`
- Training set: 226 images  
- Validation set: 64 images
- Test set: 33 images

The dataset is stored in the `street0408` directory with the following structure:
```
street0408/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
```

## Model
After comparing different v11 models, **YOLv11n** performs the best.

### Performance
| Model    | Dataset | Precision | Recall | mAP50 | mAP75 | mAP50-95 |
|----------|---------|-----------|--------|-------|-------|----------|
| YOLOv11n | val     | 89.8%     | 88.3%  | 91.1% | 80.4% | 65.7%    |
| YOLOv11n | test    | 86.5%     | 86.6%  | 89.5% | 71.3% | 65.7%    |

### Metrics Explanation

- **Precision (86.5%)**  
  Among all predicted nodules, 86.5% are true positives (i.e., correctly detected nodules), while the remaining are false positives.  
  This indicates the model has a relatively low false positive rate.

- **Recall (86.6%)**  
  The model successfully detects 86.6% of all actual nodules.  
  The remaining 17.5% are missed detections (false negatives).

- **mAP50 (89.5%)**  
  Mean Average Precision at IoU = 0.5.  
  Indicates strong detection performance when moderate localization accuracy is acceptable.

- **mAP75 (71.3%)**  
  Mean Average Precision at IoU = 0.75.  
  Reflects stricter localization performance, showing that precise bounding box alignment is more challenging.

- **mAP50-95 (65.7%)**  
  Averaged mAP across IoU thresholds from 0.5 to 0.95.  
  Provides a comprehensive evaluation of both detection and localization performance.


<p align="center">
  <img src="runs/detect/val4/R_curve.png" width="45%">
  <img src="runs/detect/val4/P_curve.png" width="45%">
</p>

<p align="center">
  <img src="runs/detect/val4/F1_curve.png" width="45%">
  <img src="runs/detect/val4/PR_curve.png" width="45%">
</p>



## Training Configuration

The model is trained with the following hyperparameters:

### Training Settings
- **epochs = 100**  
  The model is trained for 100 epochs to ensure sufficient convergence.

- **imgsz = 1000**  
  High-resolution input is used to improve detection performance for small and distant pedestrians.

- **batch = -1**  
  Automatically selects the maximum batch size supported by the GPU.

---

### Optimization
- **optimizer**: Default YOLO optimizer (SGD/AdamW depending on implementation)

- **lr0 = 0.00848**  
  Initial learning rate for training.

- **lrf = 0.01076**  
  Final learning rate factor for learning rate decay schedule.

- **cache = "ram"**  
  Loads dataset into memory to accelerate training speed.

- **workers = 2**  
  Number of data loading workers.

---

### Loss Function Weights
- **box = 6.20017**  
  Emphasizes bounding box regression accuracy for better localization.

- **cls = 0.40717**  
  Lower classification loss weight, suitable for stable multi-class pedestrian detection.

- **dfl = 1.65649**  
  Distribution Focal Loss weight to improve bounding box precision.

---