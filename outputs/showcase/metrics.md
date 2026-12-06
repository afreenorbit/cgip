Computed from `per_image.csv`: 150 images, mean true count 41.0.

| Method | MAE | MSE | RMSE | NAE | Bias | Mean predicted | Corr |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ours - density (tuned) | 9.39 | 238.0 | 15.43 | 0.229 | +2.7 | 43.7 | 0.92 |
| Ours - density (all cues) | 12.27 | 380.0 | 19.49 | 0.299 | +4.9 | 45.8 | 0.87 |
| YOLOv8n | 23.81 | 1860.0 | 43.13 | 0.581 | -23.5 | 17.5 | 0.31 |
| HOG + SVM | 37.27 | 2800.9 | 52.92 | 0.909 | -37.3 | 3.7 | 0.09 |
| Haar face cascade | 40.13 | 3008.7 | 54.85 | 0.979 | -40.1 | 0.9 | 0.26 |
