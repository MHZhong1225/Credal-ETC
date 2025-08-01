# Credal-ETC

This repository contains the code for the paper:
<br>
***Conformal Trustworthy Encrypted Traffic Classification***
<br>

---
## 📑 Contents
| Section | Description |
| :------ | :---------- |
| [1&nbsp;·&nbsp;Overview](#1-overview) | What problem we solve and how |
| [2&nbsp;·&nbsp;Quick Start](#2-quick-start) | One-command demo |
| [3&nbsp;·&nbsp;Dataset & Pre-processing](#3-dataset--pre-processing) | From raw **PCAP** to train/val/test CSVs |
| [4&nbsp;·&nbsp;Plausibility-Vector Generation](#4-plausibility-vector-generation) | Plausibility-Vector construction with LLM agents |
| [5&nbsp;·&nbsp;Fine-tuned Checkpoints](#5-fine-tuned-checkpoints) | Ready-to-use models |
| [6&nbsp;·&nbsp;Dependencies](#6-dependencies) | Exact software versions |
---
## Overview

<p align="center">
  <img src="Credal-ETC.png" height="209" alt="Credal-ETC pipeline"/>
</p>

---
## 2. Quick Start
```bash
# 1 Create the conda environment
conda env create -f environment.yml
conda activate credal-etc

# 2 Download & unzip the dataset
 # follow the manual links below

# 3 End-to-end demo: fine-tuning with CP calibration
python fine-tune.py \
  --data_path ./data/ISCXVPN/1000 \
  --alpha_cp 0.05   --delta_ihds 0.05 \
  --calib 0.9       --eval
```
---
## 3. Dataset & Pre-processing

| Step   | Script                            | Summary                                                      |
| ------ | --------------------------------- | ------------------------------------------------------------ |
| **a.** | `data/packet/pcap2json.py`        | Extract per-packet meta-data from *.pcap*.                   |
| **b.** | `data/packet/concat.py`           | Merge statistical features with meta-data.                   |
| **c.** | *(optional)* `data/packet/mfr.py` | Build **MFR matrices** (needed for YaTC).                    |
| **d.** | `data_process.py`                 | Split flows into `train/val/test` for arbitrary *n-shot* settings. |
---
### Available Corpora

| Dataset       | Link                                      |
| ------------- | ----------------------------------------- |
| ISCX-VPN 2016 | https://www.unb.ca/cic/datasets/vpn.html  |
| ISCX-Tor 2016 | https://www.unb.ca/cic/datasets/tor.html  |
| USTC-TFC 2016 | https://github.com/davidyslu/USTC-TFC2016 |

Unzip under `./data/`, e.g.:

```
data/
└─ ISCXVPN/
   └─ 1000/           # one split produced by data_process.py
      ├─ train.csv
      ├─ val.csv
      ├─ test.csv
      └─ soft_labels.csv
```

------

## 4. Plausibility-Vector Generation

```bash
python main.py \
  --pcap_dir ./data/packet \
  --output   ./data/ISCXVPN/soft_labels.csv
```

`main.py` spawns multiple LLM agents, aggregates their votes and writes the resulting soft labels *per flow*.

---
## 5. The Fine-tuned Model
```
Path: ./modelpth/ISCXVPN/checkpoint-best_model_ihds.pth
```
---
## 6. Dependencies

All exact versions are fixed in **`environment.yml`**.

------
