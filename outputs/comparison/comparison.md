# Density estimation vs detection - 150 held-out real images

ShanghaiTech B / Mall / FDST / Beijing-BRT, mean ground-truth count 41.0, frames resized to 640 px, one CPU.

| method | MAE | RMSE | NAE | bias | predicted mean | ms/frame | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| ours - density (fusion_tuned) | 9.39 | 15.43 | 0.229 | +2.7 | 43.7 | 93.8 | 10.7 |
| ours - density (fusion_rf) | 12.27 | 19.49 | 0.299 | +4.9 | 45.8 | 118.7 | 8.4 |
| YOLOv8n (ONNX, cv2.dnn) | 23.81 | 43.13 | 0.581 | -23.5 | 17.5 | 59.6 | 16.8 |
| Haar face cascade | 40.13 | 54.85 | 0.979 | -40.1 | 0.9 | 45.8 | 21.9 |
| HOG+SVM pedestrian detector | 37.27 | 52.92 | 0.909 | -37.3 | 3.7 | 48.6 | 20.6 |

## Where each method wins

| ground-truth count | n | mean truth | ours MAE | YOLOv8n MAE | winner |
|---|---:|---:|---:|---:|---|
| 1-15 | 25 | 10.3 | 6.30 | 3.44 | yolo |
| 15-30 | 50 | 22.5 | 6.31 | 7.56 | ours |
| 30-60 | 49 | 37.6 | 7.02 | 14.33 | ours |
| 60+ | 26 | 112.3 | 22.75 | 92.54 | ours |
