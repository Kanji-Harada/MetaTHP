# main dataset

`main/train.csv` contains 976 peptides (488 THP / 488 non-THP), and `main/test.csv` contains 326 (163 / 163). Columns are `seq,label`; THP = 1, non-THP = 0. Sequences are unpadded and 4–31 residues long.

`dataset/cross_val/{1..5}/cv_train_*.csv` and `cv_val_*.csv` contain the fixed five-fold partitions. Every training sequence appears in one validation fold. A copy of Test is at `dataset/independent_test/THP/main_independent_test.csv` for the stacking reference lookup. The sequence order, labels and fold assignments are preserved.

Dataset references: THPep (Shoombuatong et al., 2019, doi:10.1016/j.compbiolchem.2019.05.008) and SCMTHP (Charoenkwan et al., 2022, doi:10.3390/pharmaceutics14010122). Source: https://pmlabstack.pythonanywhere.com/dataset_SCMTHP. File checksums are in `dataset_metadata.json` and the release manifest.
