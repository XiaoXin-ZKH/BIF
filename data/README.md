# Data provenance

The data used by this project was downloaded from third-party public sources. It is not created, owned, or redistributed by this repository.

Before using the data, please review the original source's license, terms of use, and citation requirements, and cite the original dataset or publication as required. This repository only provides code for processing locally obtained data.

## Expected layout

Place the downloaded raw data and its split file in the following layout before preprocessing:

```text
data/
└── rdkit_folder/
    ├── qm9/
    │   ├── split0.npy
    │   └── *.pickle
    └── drugs/
        ├── split0.npy
        └── *.pickle
```

Generate locally processed files with:

```bash
python scripts/prepare_data.py --dataset qm9 --mode train --max_confs 10
python scripts/prepare_data.py --dataset drugs --mode train --max_confs 20
```

The resulting `data/processed_qm9/` and `data/processed_drugs/` directories are local artifacts and are intentionally excluded from version control.


## Dataset


The datasets used in this project are inherited from the preprocessed benchmarks established by MCF(https://github.com/apple/ml-mcf)

To download processed data:
```
mkdir data
wget https://docs-assets.developer.apple.com/ml-research/datasets/mcf/qm9_new/processed_qm9.tar.gz -P data/ # GEOM-QM9
wget https://docs-assets.developer.apple.com/ml-research/datasets/mcf/drugs_new/processed_drugs.tar.gz -P data/ # GEOM-DRUGS
wget https://docs-assets.developer.apple.com/ml-research/datasets/mcf/drugs_new/processed_drugs_test_1000.tar.gz -P data/ # GEOM-DRUGS test set
wget https://docs-assets.developer.apple.com/ml-research/datasets/mcf/xl_new/processed_xl.tar.gz -P data/ # GEOM-XL 
tar -xvzf data/processed_qm9.tar.gz -C data/
tar -xvzf data/processed_drugs.tar.gz -C data/
tar -xvzf data/processed_drugs_test_1000.tar.gz -C data/processed_drugs/
tar -xvzf data/processed_xl.tar.gz -C data/
```

If you want to process your own datasets locally, please refer to `process_data.py`. 

### References
If you use these preprocessed datasets, please cite the original benchmark paper:

@inproceedings{wang2024swallowing,
    title={Swallowing the Bitter Pill: Simplified Scalable Conformer Generation},
    author={Wang, Yuyang and Elhag, Ahmed A. and Jaitly, Navdeep and Susskind, Joshua M. and Bautista, Miguel {\'A}ngel},
    year={2024},
    booktitle={Forty-first International Conference on Machine Learning},
}