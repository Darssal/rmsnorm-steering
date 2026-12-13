# Layer checks

The 16 primary settings yielded 0 local declines and 1 plane-energy passes. There were 0 declines and 14 passes across all 48 settings. The models and layers reuse 256 distinct test documents.

| Model | Task | Block | Probe AUROC | Angle (degrees) | Passes / 128 | Max. energy | Min. threshold | Decrease | Dip | Peak | Increase |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| smol | sst | 7 | 0.695 | 81.94 | 0 | 0.0445 | 0.2459 | 0 | 0 | 128 | 0 |
| smol | sst | 15 | 0.808 | 77.36 | 0 | 0.0666 | 0.3592 | 0 | 0 | 127 | 1 |
| smol | sst | 22 | 0.839 | 79.21 | 0 | 0.0302 | 0.3155 | 0 | 0 | 0 | 128 |
| smol | sst | 29 | 0.810 | 79.82 | 0 | 0.0166 | 0.3005 | 0 | 0 | 2 | 126 |
| smol | news | 7 | 0.867 | 84.85 | 1 | 0.1664 | 0.1648 | 0 | 0 | 122 | 6 |
| smol | news | 15 | 0.924 | 81.99 | 0 | 0.0620 | 0.2445 | 0 | 0 | 128 | 0 |
| smol | news | 22 | 0.910 | 76.61 | 0 | 0.0732 | 0.3760 | 0 | 0 | 128 | 0 |
| smol | news | 29 | 0.856 | 74.58 | 0 | 0.0138 | 0.4200 | 0 | 0 | 119 | 9 |
| qwen | sst | 6 | 0.716 | 82.42 | 0 | 0.0234 | 0.2332 | 0 | 0 | 105 | 23 |
| qwen | sst | 12 | 0.946 | 76.74 | 0 | 0.0069 | 0.3732 | 0 | 0 | 0 | 128 |
| qwen | sst | 18 | 0.941 | 79.36 | 0 | 0.0847 | 0.3118 | 0 | 0 | 127 | 1 |
| qwen | sst | 23 | 0.936 | 85.81 | 0 | 0.0329 | 0.1361 | 0 | 0 | 0 | 128 |
| qwen | news | 6 | 0.916 | 76.97 | 0 | 0.0111 | 0.3680 | 0 | 0 | 127 | 1 |
| qwen | news | 12 | 0.942 | 79.00 | 0 | 0.0098 | 0.3204 | 0 | 0 | 128 | 0 |
| qwen | news | 18 | 0.945 | 76.66 | 0 | 0.0827 | 0.3751 | 0 | 0 | 128 | 0 |
| qwen | news | 23 | 0.970 | 83.85 | 0 | 0.0759 | 0.1935 | 0 | 0 | 128 | 0 |
