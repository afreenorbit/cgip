# Benchmark - real pool (ShanghaiTech B / Mall / FDST / Beijing-BRT)

```
{
  "python": "3.11.15",
  "platform": "Windows-10-10.0.26200-SP0",
  "cpu": "AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD",
  "sklearn_used": true,
  "forest_trees": 80,
  "max_train_rows": 250000,
  "work_width": 640,
  "dataset": "real pool (data/real)",
  "n_train": 600,
  "n_test": 150,
  "test_mean_count": 40.98,
  "seconds": 2218.8
}
```

## Baselines

| method | MAE | MSE | RMSE | NAE | regions | ms/frame | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| ours (adaptive, all cues) | 11.77 | 366.7 | 19.15 | 0.287 | 240.8 | 132.1 | 7.6 |
| fixed grid 4x4 | 8.37 | 216.4 | 14.71 | 0.204 | 16.0 | 85.8 | 11.6 |
| fixed grid 8x8 | 10.10 | 295.5 | 17.19 | 0.247 | 64.0 | 111.3 | 9.0 |
| fixed grid 16x16 | 12.74 | 403.2 | 20.08 | 0.311 | 256.0 | 129.4 | 7.7 |
| cue: edges only | 13.82 | 553.4 | 23.52 | 0.337 | 240.8 | 96.8 | 10.3 |
| cue: foreground only | 13.77 | 546.4 | 23.38 | 0.336 | 240.8 | 108.1 | 9.2 |
| cue: texture+fractal only | 11.17 | 332.4 | 18.23 | 0.273 | 240.8 | 124.7 | 8.0 |
| HOG+SVM pedestrian detector | 37.27 | 2800.9 | 52.92 | 0.909 | 0.0 | 62.8 | 15.9 |

## Ablations

| method | MAE | MSE | RMSE | NAE | regions | ms/frame | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| full | 11.77 | 366.7 | 19.15 | 0.287 | 240.8 | 121.7 | 8.2 |
| no perspective | 10.70 | 306.6 | 17.51 | 0.261 | 244.0 | 143.4 | 7.0 |
| no fractal | 11.86 | 369.1 | 19.21 | 0.289 | 240.8 | 112.6 | 8.9 |
| no texture | 13.73 | 539.3 | 23.22 | 0.335 | 240.8 | 123.8 | 8.1 |
| no face cue | 11.82 | 369.7 | 19.23 | 0.288 | 240.8 | 125.8 | 7.9 |
| no foreground | 11.13 | 330.9 | 18.19 | 0.272 | 240.8 | 125.9 | 7.9 |
| no colour | 12.91 | 406.9 | 20.17 | 0.315 | 240.8 | 142.3 | 7.0 |
| split thr 0.2 | 13.03 | 438.0 | 20.93 | 0.318 | 430.3 | 169.6 | 5.9 |
| split thr 0.35 | 11.77 | 366.7 | 19.15 | 0.287 | 240.8 | 122.8 | 8.1 |
| split thr 0.6 | 9.28 | 246.7 | 15.71 | 0.226 | 77.1 | 107.8 | 9.3 |
| max depth 4 | 11.78 | 381.3 | 19.53 | 0.287 | 100.9 | 118.0 | 8.5 |
| max depth 5 | 11.77 | 366.7 | 19.15 | 0.287 | 240.8 | 147.2 | 6.8 |
| max depth 7 | 11.77 | 366.7 | 19.15 | 0.287 | 240.8 | 144.3 | 6.9 |

