# RAHMT: Response-Anchored Hypergraph Network for Anticancer Drug Synergy Prediction

RAHMT is a multi-task deep learning framework for predicting the Bliss synergy score of
anticancer drug combinations. It combines a **single-drug response prior** (a learned
anchor on the response of each constituent drug in each cell line) with two complementary
graph views of the data: a **heterogeneous molecular graph** built from BRICS fragments
and pharmacophore annotations of each drug, and a **synergy hypergraph** whose
drug-drug-cell hyperedges are constructed from the observed synergy labels of the training
fold. The synergy score and the single-drug response index (RI) are learned jointly, so the
model can extrapolate to unseen cell lines and unseen drug combinations where synergy
labels are scarce.

![RAHMT overview](RAHMT_Overview.png)

*Overview of RAHMT. Two branches encode drug and cell-line factors: a heterogeneous
molecular graph / expression branch and a synergy-hypergraph branch. The two views are
combined by learnable per-modality gates. A pair decoder produces the synergy score from
the two drug factors, the cell-line factor and the predicted single-drug responses; a
shared single-drug head predicts RI and supplies the response anchor.*

## Repository layout

```
RAHMT/
├── RAHMT_Overview.png          framework overview figure
├── Main_CV_reg.py              regression training over the three CV protocols
├── Main_CV_classify.py         classification variant (Bliss > 10)
├── Model_Train_Set.py          per-fold training: chunked accumulation, early stopping
├── Model_Train_Set_classify.py classification training
├── RAHMT.py                    model: HeteroDrugEncoder, CellEncoder, HyperEncoder,
│                               ConcatDecoder, SingleDrugHead
├── utils.py                    fold splits, metrics, chunking, argument parser
├── utils_classify.py           classification metrics and argument parser
└── DATA/
    ├── Get_data.py             dataset construction (tensors, masks, hypergraph inputs)
    ├── Get_data_classify.py    binarised labels (Bliss > 10)
    ├── drug_util.py            molecular heterogeneous graph (atoms, BRICS pharmacophore
    │                           fragments, bonds, reactions)
    ├── similarity.py           Gaussian kernel similarity
    ├── ONEIL/                  synergy_information.csv, cell_expression.csv, drug_information.csv
    ├── ALMANAC/                synergy_information.csv, cell_expression.csv, drug_information.csv
    ├── single_drug_response_DrugComb.csv     drug, cell_line, RI
    ├── single_drug_information_DrugComb.csv  drug, smiles
    └── cell_expression_DrugComb.csv          cell_line, genes
```

## Environment

Tested with Python 3.9, PyTorch 2.2.1 (CUDA 11.8) on a single GPU.

| Package | Version |
|---|---|
| torch | 2.2.1+cu118 |
| torch-geometric | 2.2.0 |
| deepchem | 2.8.0 |
| rdkit | 2024.09.6 |
| tensorly | 0.9.0 |
| numpy | 1.23.5 |
| pandas | 2.2.3 |
| scikit-learn | 1.6.1 |

```bash
conda create -n rahmt python=3.9 -y
conda activate rahmt
pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cu118
pip install torch-geometric==2.2.0 deepchem==2.8.0 rdkit==2024.09.6 tensorly==0.9.0 \
            numpy==1.23.5 pandas==2.2.3 scikit-learn==1.6.1
```

Optional environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `HYPERSYNER_DEVICE` | `cuda` | device used for training and inference (e.g. `cuda:0`, `cpu`) |
| `HYPERSYNER_CHUNK` | `524288` | number of samples per forward/backward chunk; lower it on small GPUs |

## Data

`ONEIL` (O'Neil et al.) and `ALMANAC` (Holbeck et al.) are the two large drug-combination
screens distributed with DrugComb. Each dataset directory holds:

| File | Columns | Usage |
|---|---|---|
| `synergy_information.csv` | `drug_row, drug_col, cell_line_name, synergy_bliss` | synergy labels (symmetric drug pairs) |
| `cell_expression.csv` | `cell_line` + gene columns | baseline gene expression of the cell lines |
| `drug_information.csv` | `drug, smiles` | SMILES of the drugs in the dataset |

Shared files in `DATA/`:

| File | Columns | Usage |
|---|---|---|
| `single_drug_response_DrugComb.csv` | `drug, cell_line, RI` | single-drug response index, the auxiliary/anchoring label |
| `single_drug_information_DrugComb.csv` | `drug, smiles` | SMILES for drugs that appear only in the single-drug table |
| `cell_expression_DrugComb.csv` | `cell_line` + gene columns | expression table covering all cell lines used by both datasets |

Preprocessing performed when the dataset object is built (`DATA/Get_data.py`):

- drug pairs are treated as unordered (symmetric);
- only the top-1000 high-variance genes of each dataset are kept for the expression input;
- synergy labels are used as-is for regression; for classification
  (`DATA/Get_data_classify.py`) they are binarised at `Bliss > 10`;
- the single-drug response table is aligned to the drug and cell-line vocabularies of each
  dataset, and a binary `single_drug_mask` marks the observed (drug, cell) entries.

After binarisation at `Bliss > 10` the positive rate is about 9 % (ONEIL) and about 4 %
(ALMANAC). The exact counts are printed when the dataset object is built, e.g.
`[Labels] synergy >10: positives 3116/33814 (9.22%)  (single-drug RI labels remain continuous)`.

## Quick start

```bash
# 1) regression (3 CV protocols x 5 folds x 2 datasets, smoothed-L1 loss)
python Main_CV_reg.py

# 2) classification (Bliss > 10, BCE loss)
python Main_CV_classify.py
```

Notes:

- Datasets and CV protocols are set at the top of the `__main__` block in `Main_CV_reg.py`
  and `Main_CV_classify.py` (`data_set_names = ['ONEIL', 'ALMANAC']`,
  `CV_LIST = ['CV_cell_line', 'CV_triplet', 'CV_drug_combination']`). Comment out a dataset
  to run only one.
- Runs are resumable: a result file that already exists and is non-empty is skipped.
- The first run per dataset builds a cache (`DATA/<dataset>/MultiSyn_ghw_data_cache.pt`
  for regression, `ghw_data_classify_cache.pt` for classification).

## Outputs

The two training entry points write one file per (protocol, dataset):

```
Result/RAHMT/
└── result_<CV>/<dataset>.txt         5-fold mean RMSE / R2 / r and single-drug RMSE / R2 / r

Result_classify/RAHMT/
└── result_<CV>/<dataset>.txt         5-fold mean AUPR / AUC / F1 and single-drug metrics
```

where `<CV>` is one of `CV_cell_line`, `CV_triplet`, `CV_drug_combination` and `<dataset>`
is `ONEIL` or `ALMANAC`.

## Method summary

| Component | Class | Role |
|---|---|---|
| drug branch | `HeteroDrugEncoder` | heterogeneous molecular graph per drug: atom nodes, bond nodes, BRICS fragment nodes with pharmacophore features, reaction nodes; produces a `factor_dim`-dimensional drug factor |
| cell-line branch | `CellEncoder` | MLP over the expression profile (top-1000 genes) |
| hypergraph branch | `HyperEncoder` | two hypergraph convolution layers over drug-drug-cell hyperedges (one hyperedge per training sample with Bliss >= 10) |
| fusion | `RAHMT.forward` | learnable gates `s_drug = sigmoid(b_drug)`, `s_cell = sigmoid(b_cell)`; `factor = (1 - s) * hyper + s * bio` per modality |
| single-drug head | `SingleDrugHead` | MLP on `[drug factor, cell factor]` predicting RI; loss is L1 |
| pair decoder | `ConcatDecoder` | MLP over `[drug_a, drug_b, cell, single_condition]` (3F + 2 inputs) with BatchNorm, LeakyReLU and dropout |

Training objective:

```
loss = SmoothL1_beta(synergy, prediction) + alpha * L1(RI, prediction_RI),  beta = 10
```

where `beta = 10` matches the strong-synergy threshold `Bliss >= 10`. The single-drug head
is shared by the auxiliary task and the response anchor: the pair decoder receives
`[s_hat_A + s_hat_B, |s_hat_A - s_hat_B|]`, with `s_hat` the predicted (not the ground-truth)
single-drug responses, so no label leaks into the synergy task.

Decoder width: `dec_dim = dec_scale * N`, where `N` is the number of drugs with observed
synergy labels and `dec_scale = 10`; the second decoder layer is fixed to `dec_dim // 2`.

## Evaluation protocols

| Protocol | Held out | Number of folds |
|---|---|---|
| `CV_cell_line` | cell lines | 5 |
| `CV_triplet` | symmetric drug-pair / cell-line triplets | 5 |
| `CV_drug_combination` | drug combinations | 5 |

For early stopping, the training part of every fold is further split once into
train / validation (90/10 of the cells for `CV_cell_line`, 80/20 of the pairs for
`CV_drug_combination`, 80/20 of the triplets for `CV_triplet`); the validation split is
used only to monitor Pearson r and never enters training or the reported test metrics.

## Hyperparameters

The values used in the paper are pinned in the `__main__` block of `Main_CV_reg.py` and
`Main_CV_classify.py`; the remaining settings are the defaults of `utils.parse()`:

| Argument | Value | Meaning |
|---|---|---|
| `--factor_dim` | 100 | factor dimension F of both branches, fusion width and decoder input `3F + 2` |
| `--dec_scale` | 10 | decoder width = `dec_scale * N` (second layer `dec_dim // 2`) |
| `--alpha` | 1.0 | weight of the single-drug auxiliary loss |
| `--nlayer` | 2 | number of hypergraph convolution layers |
| `--lr` | 1e-3 | Adam learning rate |
| `--weight_decay` | 1e-5 | Adam weight decay |
| `--maxiters` | 3000 | maximum number of training epochs |
| `--patience` | 500 | early-stopping patience on validation Pearson r |
| `--chunk` | 524288 | samples per chunk (memory only, does not change the result) |
| seed | 0 | fixed in `Main_CV_reg.py` / `Main_CV_classify.py` |

## Citation

If you use this code, please cite the corresponding paper:

```bibtex
@article{rahmt,
  title   = {RAHMT: Response-Anchored Hypergraph Network for Anticancer Drug Synergy Prediction},
  author  = {Ma, Yingjun and others},
  journal = {Under review},
  year    = {2026}
}
```

The entry will be updated with the journal, volume and DOI upon acceptance.

## Acknowledgements

The experiments use the public drug-combination data released with DrugComb. We thank the
DrugComb team for maintaining and sharing these resources.

## Contact

For questions or issues, please open an issue on GitHub or contact the corresponding
author.
