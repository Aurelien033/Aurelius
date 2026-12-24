# Dec 24 Kaggle Marin-Mochi, Rescue Winner & Frontier Results

## kaggle_mochi_sconv3_latent_moe_20261224.json (peak_mem_gb=2.482)
```json
{
  "job_id": "kaggle_mochi_sconv3_latent_moe_20261224",
  "status": "ok",
  "arms": {
    "base_moe": {
      "val_L256": 5.30434,
      "dataset": "train_0013.bin",
      "val_L512": 5.09805,
      "tok_per_s": 20328.4
    },
    "mochi_sconv3_k4": {
      "val_L256": 5.21909,
      "dataset": "train_0013.bin",
      "val_L512": 5.01449,
      "tok_per_s": 19320.7
    },
    "mochi_latent_quantile_moe": {
      "val_L256": 5.39366,
      "dataset": "train_0013.bin",
      "val_L512": 5.21121,
      "tok_per_s": 21043.8
    },
    "mochi_sconv3_latent_bihyper_lcmhc": {
      "val_L256": 5.25484,
      "dataset": "train_0013.bin",
      "val_L512": 5.10175,
      "tok_per_s": 27834.2
    }
  },
  "peak_mem_gb": 2.482
}
```

## kaggle_mochi_hybrid_nope_partialrope_20261224.json (peak_mem_gb=1.058)
```json
{
  "job_id": "kaggle_mochi_hybrid_nope_partialrope_20261224",
  "status": "ok",
  "arms": {
    "rope_base": {
      "val_L256": 5.15657,
      "dataset": "train_0013.bin",
      "val_L512": 4.91355,
      "val_L1024": 4.91367,
      "val_L2048": 4.90746,
      "tok_per_s": 63162.4
    },
    "mochi_partial_rope_swa": {
      "val_L256": 5.15886,
      "dataset": "train_0013.bin",
      "val_L512": 4.95188,
      "val_L1024": 4.9314,
      "val_L2048": 4.892,
      "tok_per_s": 68097.7
    },
    "mochi_3to1_nope_logscale": {
      "val_L256": 5.13664,
      "dataset": "train_0013.bin",
      "val_L512": 4.93136,
      "val_L1024": 4.91869,
      "val_L2048": 4.88153,
      "tok_per_s": 67699.4
    },
    "mochi_full_attn_xsa_qk166": {
      "val_L256": 5.08081,
      "dataset": "train_0013.bin",
      "val_L512": 4.8947,
      "val_L1024": 4.88906,
      "val_L2048": 4.87208,
      "tok_per_s": 61090.9
    }
  },
  "peak_mem_gb": 1.058
}
```

## kaggle_mochi_emb_rmsnorm_hyperball_head_20261224.json (peak_mem_gb=1.543)
```json
{
  "job_id": "kaggle_mochi_emb_rmsnorm_hyperball_head_20261224",
  "status": "ok",
  "arms": {
    "base_gqa": {
      "val_L256": 4.18127,
      "dataset": "train_0025.bin",
      "val_L512": 3.84176,
      "tok_per_s": 81188.3
    },
    "emb_rmsnorm": {
      "val_L256": 4.17848,
      "dataset": "train_0025.bin",
      "val_L512": 3.83994,
      "tok_per_s": 97803.9
    },
    "hyperball_lm_head": {
      "val_L256": 4.00127,
      "dataset": "train_0025.bin",
      "val_L512": 3.7181,
      "tok_per_s": 83253.5
    },
    "mochi_full_norm_qk166": {
      "val_L256": 3.99157,
      "dataset": "train_0025.bin",
      "val_L512": 3.71536,
      "tok_per_s": 83041.0
    }
  },
  "peak_mem_gb": 1.543
}
```

## kaggle_winner_bihyper_lcmhc_orthoh16_20261224.json (peak_mem_gb=2.649)
```json
{
  "job_id": "kaggle_winner_bihyper_lcmhc_orthoh16_20261224",
  "status": "ok",
  "arms": {
    "base_gdn_moe": {
      "val_L256": 4.503,
      "dataset": "train_0025.bin",
      "val_L512": 3.91399,
      "tok_per_s": 11544.3
    },
    "bihyper_lcmhc": {
      "val_L256": 4.46536,
      "dataset": "train_0025.bin",
      "val_L512": 3.90673,
      "tok_per_s": 19918.1
    },
    "orthoh16_gdn": {
      "val_L256": 4.27718,
      "dataset": "train_0025.bin",
      "val_L512": 3.69302,
      "tok_per_s": 11972.1
    },
    "bihyper_lcmhc_orthoh16_sconv3": {
      "val_L256": 4.32522,
      "dataset": "train_0025.bin",
      "val_L512": 3.70607,
      "tok_per_s": 17479.0
    }
  },
  "peak_mem_gb": 2.649
}
```

## kaggle_winner_phantom_k2_xsa_mochi_20261224.json (peak_mem_gb=1.442)
```json
{
  "job_id": "kaggle_winner_phantom_k2_xsa_mochi_20261224",
  "status": "ok",
  "arms": {
    "full_k2": {
      "val_L256": 5.21071,
      "dataset": "train_0013.bin",
      "val_L512_p1": 5.09788,
      "val_L512": 4.99841,
      "val_L512_p4": 5.05818,
      "val_L512_p6": 5.18311,
      "tok_per_s": 57686.5
    },
    "phantom_k2": {
      "val_L256": 5.39088,
      "dataset": "train_0013.bin",
      "val_L512_p1": 5.36254,
      "val_L512": 5.16732,
      "val_L512_p4": 5.30474,
      "val_L512_p6": 5.54001,
      "tok_per_s": 78978.9
    },
    "phantom_k2_xsa_qk166": {
      "val_L256": 5.426,
      "dataset": "train_0013.bin",
      "val_L512_p1": 5.4088,
      "val_L512": 5.23045,
      "val_L512_p4": 5.34671,
      "val_L512_p6": 5.53627,
      "tok_per_s": 69798.0
    },
    "phantom_k2_xsa_qk166_v0": {
      "val_L256": 5.4074,
      "dataset": "train_0013.bin",
      "val_L512_p1": 5.38104,
      "val_L512": 5.22155,
      "val_L512_p4": 5.3048,
      "val_L512_p6": 5.43895,
      "tok_per_s": 65102.3
    }
  },
  "peak_mem_gb": 1.442
}
```

## kaggle_winner_diloco_h400_hyperball_swa_20261224.json (peak_mem_gb=1.274)
```json
{
  "job_id": "kaggle_winner_diloco_h400_hyperball_swa_20261224",
  "status": "ok",
  "elapsed_s": 28.9,
  "arms": {
    "single_branch": {
      "val_L256": 4.94028,
      "dataset": "train_0013.bin"
    },
    "linear_swa": {
      "val_L256": 4.86577,
      "dataset": "train_0013.bin"
    },
    "mochi_hyperball_swa": {
      "val_L256": 4.86566,
      "dataset": "train_0013.bin"
    },
    "diloco_h400_snr_sparseloco20": {
      "val_L256": 5.83206,
      "cos": 0.9197,
      "eta_snr": 0.9581,
      "dataset": "train_0013.bin"
    }
  },
  "peak_mem_gb": 1.274
}
```

## kaggle_mamba3_trapezoidal_mimo_gdn_20261224.json (peak_mem_gb=1.572)
```json
{
  "job_id": "kaggle_mamba3_trapezoidal_mimo_gdn_20261224",
  "status": "ok",
  "arms": {
    "chunk_gdn": {
      "val_L256": 4.28708,
      "dataset": "train_0025.bin",
      "val_L512": 3.73226,
      "tok_per_s": 29510.9
    },
    "gdn_trapezoidal": {
      "val_L256": 4.50111,
      "dataset": "train_0025.bin",
      "val_L512": 3.84416,
      "tok_per_s": 30053.5
    },
    "gdn_mimo_r4": {
      "val_L256": 4.29162,
      "dataset": "train_0025.bin",
      "val_L512": 3.72909,
      "tok_per_s": 31558.8
    },
    "gdn_mamba3_kda_plus": {
      "val_L256": 4.23989,
      "dataset": "train_0025.bin",
      "val_L512": 3.63175,
      "tok_per_s": 29285.3
    }
  },
  "peak_mem_gb": 1.572
}
```

## kaggle_opd_branch_drgrpo_gspo_chain_20261224.json (peak_mem_gb=1.03)
```json
{
  "job_id": "kaggle_opd_branch_drgrpo_gspo_chain_20261224",
  "status": "ok",
  "arms": {
    "sft_base": {
      "val_L256": 4.96434,
      "elapsed_s": 5.8,
      "dataset": "train_0025.bin"
    },
    "joint_opd_rl": {
      "val_L256": 6.99225,
      "elapsed_s": 4.4,
      "dataset": "train_0025.bin"
    },
    "seq_opd_then_drgrpo": {
      "val_L256": 4.94587,
      "elapsed_s": 4.4,
      "dataset": "train_0025.bin"
    },
    "seq_opdvr_then_gspo": {
      "val_L256": 4.9664,
      "elapsed_s": 4.5,
      "dataset": "train_0025.bin"
    }
  },
  "peak_mem_gb": 1.03
}
```
