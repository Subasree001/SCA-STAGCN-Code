# Dataset Preparation

SCA-STAGCN is evaluated on four publicly available traffic benchmarks:

| Dataset   | # Nodes | # Time steps | Interval | Source                                                                     |
| --------- | ------- | ------------ | -------- | -------------------------------------------------------------------------- |
| PEMS03    | 358     | 26 208       | 5 min    | Caltrans PeMS, distributed by ASTGCN/STSGCN                                |
| PEMS04    | 307     | 16 992       | 5 min    | Caltrans PeMS, distributed by ASTGCN/STSGCN                                |
| PEMS07    | 883     | 28 224       | 5 min    | Caltrans PeMS, distributed by STSGCN                                       |
| PEMS-BAY  | 325     | 52 116       | 5 min    | California Bay Area sensors, distributed by DCRNN                          |

All four datasets are released under their respective project licenses; we do **not**
re-host them here. Please obtain the original files from the official sources below
and place the resulting `.npz` files inside this `datasets/` folder.

## Expected file layout

```
SCA-STAGCN/
└── datasets/
    ├── PEMS03.npz
    ├── PEMS04.npz       (or pems04.npz)
    ├── PEMS07.npz
    └── PEMS-BAY.npz     (or metr_la.npz - same loader interface)
```

Each `.npz` file is expected to contain a single key `data` with shape
`(T, N, F)`, where:
- `T` is the number of timesteps,
- `N` is the number of nodes (sensors), and
- `F` is the number of recorded features (use the first channel = traffic flow).

## Download sources

### PEMS03, PEMS04, PEMS07
The pre-processed PEMS03/04/07 `.npz` files used in our experiments follow the
convention introduced by ASTGCN/STSGCN. You can obtain them from any of the
following community-maintained mirrors:

- **ASTGCN repository:** https://github.com/Davidham3/ASTGCN  → `data/PEMSDxx/PEMSDxx.npz`
- **STSGCN repository:** https://github.com/Davidham3/STSGCN  → `data/PEMS0x/PEMS0x.npz`

After download, copy the `.npz` files into `datasets/` and rename them to
`PEMS03.npz`, `PEMS04.npz`, `PEMS07.npz` if the original capitalization differs.

### PEMS-BAY
PEMS-BAY is shipped with the DCRNN release:

- **DCRNN repository:** https://github.com/liyaguang/DCRNN
- Download instructions: https://github.com/liyaguang/DCRNN/tree/master/data

Convert the original `.h5` file to a `.npz` with a single key `data` of shape
`(T, N, F)`. A minimal conversion snippet is given below.

```python
import h5py
import numpy as np

with h5py.File("pems-bay.h5", "r") as f:
    # DCRNN's file layout: f['speed']['block0_values'] has the traffic speeds.
    speed = f["speed"]["block0_values"][:]   # [T, N]

speed = speed[..., np.newaxis].astype(np.float32)   # [T, N, 1]
np.savez_compressed("datasets/PEMS-BAY.npz", data=speed)
```

(METR-LA is structurally identical; the loader will also accept `metr_la.npz`.)

## Verifying the data

After placing the files, you can sanity-check them with:

```bash
python -c "from data_loader import load_dataset; \
           A, X, m, s = load_dataset('pems04'); \
           print('PEMS04:', X.shape, 'mean', float(m), 'std', float(s))"
```

You should see something like `PEMS04: (307, 1, 16992) mean ... std ...`.
