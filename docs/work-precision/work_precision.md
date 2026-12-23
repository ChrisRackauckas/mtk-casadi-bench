**N = 20**, flight time [s] at a largest position error of

| variant | error at tol 1e-6 [m] | 1e-02 | 1e-03 | 1e-04 | 1e-05 | 1e-06 |
|---|---:|---:|---:|---:|---:|---:|
| CasADi (C kernels) | 5.6e-05 | 0.00494 | 0.00679 | 0.0102 | 0.0157 | 0.0258 |
| Julia kernel, FBDF, block LU | 5.7e-05 | 0.00378 | 0.00388 | 0.00426 | 0.00592 | 0.00838 |
| CasADi from Julia, FBDF, block LU | 5.7e-05 | 0.00382 | 0.00394 | 0.00452 | 0.00637 | 0.00966 |
| Array kernel in MTK wrapper, DNordsieckBDF, block LU | 6.2e-04 | 0.00419 | 0.00482 | 0.00568 | 0.0066 | 0.00932 |

**N = 80**, flight time [s] at a largest position error of

| variant | error at tol 1e-6 [m] | 1e-02 | 1e-03 | 1e-04 | 1e-05 | 1e-06 |
|---|---:|---:|---:|---:|---:|---:|
| CasADi (C kernels) | 1.7e-04 | 0.0197 | 0.0288 | 0.0468 | 0.0781 | 0.122 |
| Julia kernel, FBDF, block LU | 1.4e-03 | 0.0131 | 0.0173 | 0.0252 | 0.0428 | 0.0716 |
| CasADi from Julia, FBDF, block LU | 1.4e-03 | 0.0134 | 0.0184 | 0.0288 | 0.0473 | 0.078 |
| Array kernel in MTK wrapper, DNordsieckBDF, block LU | 2.5e-03 | 0.0201 | 0.0261 | 0.0254 | 0.0362 | 0.0761 |

**N = 320**, flight time [s] at a largest position error of

| variant | error at tol 1e-6 [m] | 1e-02 | 1e-03 | 1e-04 | 1e-05 | 1e-06 |
|---|---:|---:|---:|---:|---:|---:|
| CasADi (C kernels) | 1.3e-05 | 0.0357 | 0.0458 | 0.0695 | 0.125 | 0.223 |
| Julia kernel, FBDF, block LU | 1.2e-04 | 0.0508 | 0.0385 | 0.0612 | 0.101 | 0.181 |
| CasADi from Julia, FBDF, block LU | 1.2e-04 | 0.0518 | 0.0401 | 0.0664 | 0.116 | 0.2 |
| Array kernel in MTK wrapper, DNordsieckBDF, block LU | 1.2e-04 | 0.063 | 0.0675 | 0.0665 | 0.0905 | 0.135 |

**N = 1280**, flight time [s] at a largest position error of

| variant | error at tol 1e-6 [m] | 1e-02 | 1e-03 | 1e-04 | 1e-05 | 1e-06 |
|---|---:|---:|---:|---:|---:|---:|
| CasADi (C kernels) | 7.7e-06 | 0.132 | 0.19 | 0.268 | 0.428 | 0.766 |
| Julia kernel, FBDF, block LU | 1.6e-04 | 0.208 | 0.181 | 0.306 | 0.508 | 0.831 |
| CasADi from Julia, FBDF, block LU | 1.6e-04 | 0.216 | 0.193 | 0.343 | 0.575 | 0.904 |
| Array kernel in MTK wrapper, DNordsieckBDF, block LU | 9.8e-05 | 0.179 | 0.213 | 0.26 | 0.407 | 0.542 |

**N = 2560**, flight time [s] at a largest position error of

| variant | error at tol 1e-6 [m] | 1e-02 | 1e-03 | 1e-04 | 1e-05 | 1e-06 |
|---|---:|---:|---:|---:|---:|---:|
| CasADi (C kernels) | 1.1e-05 | 0.264 | 0.387 | 0.537 | 0.859 | 1.56 |
| Julia kernel, FBDF, block LU | 1.9e-04 | 0.414 | 0.369 | 0.861 | 1.13 | 1.87 |
| CasADi from Julia, FBDF, block LU | 1.8e-04 | 0.438 | 0.4 | 0.702 | 1.3 | 1.85 |
| Array kernel in MTK wrapper, DNordsieckBDF, block LU | 2.1e-04 | 0.361 | 0.437 | 0.548 | 0.736 | 1.19 |
