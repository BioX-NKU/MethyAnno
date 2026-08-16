[![PyPI](https://img.shields.io/pypi/v/scMethyAnno.svg)](https://pypi.org/project/scMethyAnno)

# **MethyAnno: An Interpretable Automated Annotation Method Leveraging Multi-scale Information and Metric Learning Framework for scDNAm Data**

![MethyAnno](./MethyAnno.png)

## Introduction
**MethyAnno** is an interpretable deep metric learning framework designed for accurate cell type annotation of single-cell DNA methylation (**scDNAm**) data. By integrating multi-scale methylation information with a metric learning-based classification strategy, MethyAnno provides robust annotation performance across datasets and cell type compositions.

In addition to closed-set cell type annotation, MethyAnno supports **generalized category discovery (GCD)** in open-set scenarios. It identifies potential novel cell types by combining novelty scoring with density-based clustering, which enables automatic estimation of the number of novel cell populations. MethyAnno also provides model interpretation by identifying **cell-type-specific epigenetic signatures**, helping users connect annotation results with biologically meaningful genomic regions.

## Installation

It is recommended to create a new environment for MethyAnno:

```bash
conda create -n MethyAnno python==3.10
conda activate MethyAnno
```

MethyAnno is available on PyPI and can be installed using:

```bash
pip install scMethyAnno
```

This process typically takes approximately 5 to 10 minutes, depending on the user's computational environment and internet connection.

## Quick Start

The main function `scMethyAnno.MethyAnno_train_test` provides a unified interface for cell type annotation, novel cell type identification, and model interpretation. Model hyperparameters and output options are managed through `MethyAnnoConfig`.

```python
from scMethyAnno import MethyAnno_train_test, MethyAnnoConfig
```

We also provide complete training and testing script examples covering the full MethyAnno analysis pipeline. These scripts can be used to reproduce the experimental results reported in our study or to apply MethyAnno to user-defined datasets.

- Full pipeline script repository: https://github.com/BioX-NKU/MethyAnno/tree/main/Script
- Example dataset download link: https://drive.google.com/drive/folders/18JimosbDpEcngRoXC1yFRqW5G2zqJsin?usp=share_link

### 1. Data

The input scDNAm data should be provided as **AnnData** objects. Please ensure that the column containing cell type labels and the feature names corresponding to genomic regions are consistent between the training and testing datasets.

### 2. Model

#### Configuration

MethyAnno uses `MethyAnnoConfig` to manage model hyperparameters, output paths, and optional analysis settings.

```python
config = MethyAnnoConfig(
    output_dir="./MethyAnno_results",
    is_calculate_metric=True,
    is_discover_novel_type=False,
    is_interpret_model=False
)
```

| Configuration | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `seed` | `int` | `123` | Random seed for reproducibility. |
| `subspace_dim` | `int` | `8` | Dimension of each class-specific prototype subspace. |
| `hidden_dim` | `int` | `256` | Hidden dimension of the neural network. |
| `dropout_rate` | `float` | `0.6` | Dropout rate used in the model. |
| `batch_size` | `int` | `64` | Batch size for model training and inference. |
| `epochs` | `int` | `70` | Number of training epochs. |
| `lr` | `float` | `0.001` | Learning rate. |
| `weight_decay` | `float` | `0.0001` | Weight decay used by the optimizer. |
| `gamma` | `float` | `0.95` | Decay factor of the exponential learning rate scheduler. |
| `alpha` | `float` | `1.0` | Initial weight used in the subspace loss. |
| `prototype_temperature` | `float` | `0.5` | Temperature parameter for prototype-level contrastive learning. |
| `sup_temperature` | `float` | `0.8` | Temperature parameter for supervised contrastive learning. |
| `lambda_proto_contra` | `float` | `0.1` | Weight of the prototype contrastive loss. |
| `lambda_ortho` | `float` | `0.1` | Weight of the orthogonality regularization loss. |
| `lambda_sup_contra` | `float` | `0.8` | Weight of the supervised contrastive loss. |
| `is_calculate_metric` | `bool` | `False` | Whether to calculate classification metrics, including Accuracy, Kappa, and Macro-F1. |
| `is_discover_novel_type` | `bool` | `False` | Whether to perform novel cell type discovery. |
| `is_interpret_model` | `bool` | `False` | Whether to extract cell-type-specific features for model interpretation. |
| `output_dir` | `str` | `None` | Directory where prediction results, model files, and other outputs will be saved. |
| `bin_foldname` | `list` | `[None, '10X']` | Feature representations used by the two input branches. |

#### Cell type annotation

First, create a `MethyAnnoConfig` object and specify the output directory. Other parameters can be kept as default unless users want to customize the model settings.

```python
import torch
from scMethyAnno import MethyAnno_train_test, MethyAnnoConfig

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

config = MethyAnnoConfig(
    output_dir="./MethyAnno_results",
    is_calculate_metric=True,
    is_discover_novel_type=False,
    is_interpret_model=False
)

MethyAnno_train_test(
    adata_train=train_adata,
    adata_test=test_adata,
    target_colname="cell_type",
    device=device,
    config=config
)
```

| Parameter | Type | Description |
| :--- | :--- | :--- |
| `adata_train` | `anndata.AnnData` | The training `AnnData` object. It must contain the column specified by `target_colname` to serve as cell type labels. |
| `adata_test` | `anndata.AnnData` | The testing `AnnData` object. |
| `target_colname` | `str` | The name of the column containing cell type labels, such as `'cell_type'`. |
| `device` | `torch.device` | The device used for model training and inference. |
| `config` | `MethyAnnoConfig` | Configuration object containing model hyperparameters, output path, and optional analysis settings. `config.output_dir` must be specified before running MethyAnno. |

After execution, MethyAnno will save the output files to `config.output_dir`. Depending on the selected options, this folder may contain annotation results, evaluation reports, the trained model, novel cell type discovery results, and cell-type-specific feature files.

| Output file | Description |
| :--- | :--- |
| `pre_result.csv` | Cell type annotation results generated by MethyAnno. |
| `report.csv` | Classification performance report generated when `config.is_calculate_metric=True`. |
| `model.pth` | Saved model file containing the trained model weights, label encoder, and target label column name. |
| `novel_umap.pdf` | UMAP visualization of novel cell type discovery results, generated when `config.is_discover_novel_type=True`. |
| `novel_res.csv` | Novel cell type discovery results generated when `config.is_discover_novel_type=True`. |
| `features/*.bed` | Cell-type-specific genomic features generated when `config.is_interpret_model=True`. |


#### Identify novel cell type

To enable novel cell type discovery, set `is_discover_novel_type=True` in `MethyAnnoConfig`.

```python
import torch
from scMethyAnno import MethyAnno_train_test, MethyAnnoConfig

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

config = MethyAnnoConfig(
    output_dir="./MethyAnno_results",
    is_discover_novel_type=True
)

MethyAnno_train_test(
    adata_train=train_adata,
    adata_test=test_adata,
    target_colname="cell_type",
    device=device,
    config=config
)
```

Once `is_discover_novel_type` is set to `True`, MethyAnno will perform novel cell type discovery on the test set. Cells predicted as novel populations will be labeled as `Novel type`, and the results will be saved in `novel_res.csv`.

#### Explain the model

To enable model interpretation, set `is_interpret_model=True` in `MethyAnnoConfig`.

```python
import torch
from scMethyAnno import MethyAnno_train_test, MethyAnnoConfig

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

config = MethyAnnoConfig(
    output_dir="./MethyAnno_results",
    is_interpret_model=True
)

MethyAnno_train_test(
    adata_train=train_adata,
    adata_test=test_adata,
    target_colname="cell_type",
    device=device,
    config=config
)
```

Once `is_interpret_model` is set to `True`, MethyAnno will iterate through all cell types in the training set, identify cell-type-specific features, and save the selected genomic regions in BED format. The feature files are saved in the `config.output_dir/features/` folder.

