# Track->CoCoNet (preCC) vs CoCoNet->Track (postCC), Step6 results

All lower = better. Source: eval_4way_summary.json (eval_normalize align2gt=True).

## ALL 6 (frame-weighted)
| metric | baseline | preCC | postCC | preCC-base | postCC-base | better |
|---|---|---|---|---|---|---|
| rot err (deg) | 37.07 | 38.70 | 37.87 | +1.63 | +0.79 | postCC |
| transl err (cm) | 9.49 | 9.42 | 10.80 | -0.07 | +1.31 | preCC |
| CD obj (cm) | 10.99 | 11.58 | 12.55 | +0.59 | +1.55 | preCC |
| CD hum (cm) | 6.65 | 7.73 | 8.11 | +1.08 | +1.46 | preCC |
| CD comb (cm) | 8.30 | 9.00 | 9.47 | +0.69 | +1.17 | preCC |
| acc_ot (mm) | 11.83 | 9.29 | 8.53 | -2.53 | -3.30 | postCC |
| jitter_ot (mm) | 16.35 | 11.59 | 9.95 | -4.76 | -6.40 | postCC |
| acc_or (deg) | 24.84 | 19.67 | 17.30 | -5.17 | -7.54 | postCC |
| jitter_or (deg) | 41.03 | 31.57 | 27.73 | -9.46 | -13.30 | postCC |

## Date03_Sub03_chairblack_lift
| metric | baseline | preCC | postCC | preCC-base | postCC-base | better |
|---|---|---|---|---|---|---|
| rot err (deg) | 7.49 | 5.02 | 4.68 | -2.47 | -2.81 | postCC |
| transl err (cm) | 11.36 | 7.71 | 9.83 | -3.65 | -1.53 | preCC |
| CD obj (cm) | 13.06 | 10.44 | 11.91 | -2.63 | -1.16 | preCC |
| CD hum (cm) | 7.04 | 6.26 | 7.88 | -0.77 | +0.84 | preCC |
| CD comb (cm) | 9.62 | 8.06 | 9.54 | -1.57 | -0.09 | preCC |
| acc_ot (mm) | 4.37 | 3.44 | 3.49 | -0.93 | -0.88 | preCC |
| jitter_ot (mm) | 4.51 | 2.61 | 2.47 | -1.90 | -2.04 | postCC |
| acc_or (deg) | 6.25 | 2.72 | 2.87 | -3.54 | -3.38 | preCC |
| jitter_or (deg) | 9.15 | 2.70 | 3.17 | -6.46 | -5.98 | preCC |

## Date03_Sub04_chairwood_lift
| metric | baseline | preCC | postCC | preCC-base | postCC-base | better |
|---|---|---|---|---|---|---|
| rot err (deg) | 15.27 | 18.29 | 12.34 | +3.02 | -2.93 | postCC |
| transl err (cm) | 8.68 | 9.56 | 8.90 | +0.89 | +0.22 | postCC |
| CD obj (cm) | 7.31 | 9.87 | 8.06 | +2.55 | +0.75 | postCC |
| CD hum (cm) | 5.36 | 6.29 | 5.75 | +0.93 | +0.39 | postCC |
| CD comb (cm) | 5.81 | 7.31 | 6.33 | +1.50 | +0.53 | postCC |
| acc_ot (mm) | 6.74 | 5.78 | 5.21 | -0.96 | -1.53 | postCC |
| jitter_ot (mm) | 8.09 | 6.27 | 4.70 | -1.82 | -3.39 | postCC |
| acc_or (deg) | 11.29 | 7.50 | 5.65 | -3.80 | -5.64 | postCC |
| jitter_or (deg) | 17.27 | 10.24 | 7.34 | -7.03 | -9.93 | postCC |

## Date03_Sub03_tablesquare_lift
| metric | baseline | preCC | postCC | preCC-base | postCC-base | better |
|---|---|---|---|---|---|---|
| rot err (deg) | 8.19 | 11.99 | 13.15 | +3.80 | +4.96 | preCC |
| transl err (cm) | 7.06 | 8.23 | 11.38 | +1.17 | +4.32 | preCC |
| CD obj (cm) | 11.21 | 12.12 | 15.42 | +0.91 | +4.21 | preCC |
| CD hum (cm) | 7.47 | 9.50 | 12.68 | +2.04 | +5.21 | preCC |
| CD comb (cm) | 8.81 | 9.96 | 12.75 | +1.15 | +3.94 | preCC |
| acc_ot (mm) | 8.25 | 4.61 | 4.15 | -3.64 | -4.10 | postCC |
| jitter_ot (mm) | 11.63 | 4.55 | 3.45 | -7.08 | -8.17 | postCC |
| acc_or (deg) | 10.17 | 3.43 | 2.02 | -6.74 | -8.15 | postCC |
| jitter_or (deg) | 16.04 | 4.35 | 2.30 | -11.69 | -13.74 | postCC |

## Date03_Sub04_monitor_move
| metric | baseline | preCC | postCC | preCC-base | postCC-base | better |
|---|---|---|---|---|---|---|
| rot err (deg) | 43.85 | 47.83 | 48.69 | +3.98 | +4.84 | preCC |
| transl err (cm) | 11.93 | 13.02 | 15.24 | +1.09 | +3.31 | preCC |
| CD obj (cm) | 11.61 | 13.01 | 14.34 | +1.40 | +2.73 | preCC |
| CD hum (cm) | 7.14 | 7.34 | 10.06 | +0.20 | +2.92 | preCC |
| CD comb (cm) | 8.47 | 9.11 | 10.65 | +0.64 | +2.18 | preCC |
| acc_ot (mm) | 17.41 | 15.10 | 12.54 | -2.32 | -4.87 | postCC |
| jitter_ot (mm) | 21.56 | 17.85 | 12.59 | -3.71 | -8.96 | postCC |
| acc_or (deg) | 22.28 | 18.56 | 15.25 | -3.72 | -7.02 | postCC |
| jitter_or (deg) | 32.71 | 25.78 | 20.59 | -6.93 | -12.12 | postCC |

## Date03_Sub05_suitcase
| metric | baseline | preCC | postCC | preCC-base | postCC-base | better |
|---|---|---|---|---|---|---|
| rot err (deg) | 104.03 | 104.50 | 104.08 | +0.47 | +0.05 | postCC |
| transl err (cm) | 9.69 | 10.48 | 10.63 | +0.80 | +0.94 | preCC |
| CD obj (cm) | 11.24 | 11.93 | 11.81 | +0.69 | +0.57 | postCC |
| CD hum (cm) | 7.22 | 8.79 | 6.97 | +1.57 | -0.25 | postCC |
| CD comb (cm) | 8.85 | 9.83 | 8.97 | +0.98 | +0.13 | postCC |
| acc_ot (mm) | 24.70 | 18.38 | 17.16 | -6.32 | -7.54 | postCC |
| jitter_ot (mm) | 40.51 | 28.75 | 26.92 | -11.76 | -13.59 | postCC |
| acc_or (deg) | 37.43 | 28.17 | 26.31 | -9.26 | -11.13 | postCC |
| jitter_or (deg) | 62.16 | 45.44 | 42.72 | -16.72 | -19.43 | postCC |

## Date03_Sub05_yogamat
| metric | baseline | preCC | postCC | preCC-base | postCC-base | better |
|---|---|---|---|---|---|---|
| rot err (deg) | 19.70 | 21.11 | 20.61 | +1.40 | +0.90 | postCC |
| transl err (cm) | 8.17 | 7.12 | 8.88 | -1.04 | +0.72 | preCC |
| CD obj (cm) | 11.42 | 12.01 | 13.99 | +0.59 | +2.57 | preCC |
| CD hum (cm) | 5.49 | 7.84 | 5.73 | +2.35 | +0.24 | postCC |
| CD comb (cm) | 8.05 | 9.42 | 8.76 | +1.37 | +0.71 | postCC |
| acc_ot (mm) | 4.88 | 5.20 | 5.51 | +0.32 | +0.63 | preCC |
| jitter_ot (mm) | 3.20 | 3.39 | 3.53 | +0.19 | +0.32 | preCC |
| acc_or (deg) | 57.09 | 54.59 | 48.46 | -2.50 | -8.63 | postCC |
| jitter_or (deg) | 101.31 | 95.93 | 84.91 | -5.38 | -16.40 | postCC |
