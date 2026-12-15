# Pair the cell embeddings with disease labels and supply batches to Keras.

import numpy as np
import anndata as ad

class Dataset:
    def __init__(self, anndata_path, emb_path, backed_r=True, split=(0.8, 0.1, 0.1), seed=4):

        # Fix the donor permutation so the same input produces the same split.
        np.random.seed(seed)

        if backed_r:
            self.adata = ad.read_h5ad(anndata_path, backed='r')
        else:
            self.adata = ad.read_h5ad(anndata_path)

        # The embedding file has one row per cell in the original H5AD order.
        self.embeddings = np.load(emb_path)

        assert self.adata.shape[0] == self.embeddings.shape[0] == self.adata.n_obs

        include = np.array([
            'Alzheimer' in item or 'normal' == item for item in list(self.adata.obs['disease'])
        ])

        # Apply the same mask to the metadata and the features to keep them paired.
        self.adata = self.adata[include]
        self.embeddings = self.embeddings[include]

        assert self.adata.shape[0] == self.embeddings.shape[0] == self.adata.n_obs

        # A diagnosis containing Alzheimer is class 1. Normal is class 0.
        self.is_alzheimer = np.array([
            'Alzheimer' in item for item in list(self.adata.obs['disease'])
        ]).astype(np.uint8)

        # Split donors first so every cell from a donor stays in a single split.
        donor_ids = self.adata.obs['donor_id'].to_numpy()
        unique_donors = np.random.permutation(np.unique(donor_ids))

        split_points = np.round(
            np.cumsum(split)[:-1] * len(unique_donors)
        ).astype(int)

        donor_groups = np.split(unique_donors, split_points)

        self.split_indices = {
            name: np.flatnonzero(np.isin(donor_ids, donors))
            for name, donors in zip(('train', 'dev', 'test'), donor_groups)
        }

        # Predicting Alzheimer for every cell yields accuracy equal to the class-1 fraction.
        self.base_accuracy_train = np.mean(self.is_alzheimer[self.split_indices['train']])
        print(f'Base rate train accuracy is {self.base_accuracy_train:.4f}')

        self.base_accuracy_dev = np.mean(self.is_alzheimer[self.split_indices['dev']])
        print(f'Base rate dev accuracy is   {self.base_accuracy_dev:.4f}')

    def data_generator_cls(self, batch_size, split, n_features):
        this_indices = self.split_indices[split]

        # Draw batches with replacement. Keras sets the number of batches per epoch.
        while True:
            select = np.random.randint(0, len(this_indices), batch_size)
            select = this_indices[select]

            # Use the same cell indices for the feature matrix and the label vector.
            x = self.embeddings[select, :n_features]
            y = self.is_alzheimer[select]

            yield x, y


if __name__ == '__main__':
    from pathlib import Path
    import numpy as np

    ROOT_DIR = Path('/workspace/data2/students/skalmi')
    H5AD_FILE = ROOT_DIR / 'ece85f2f-a73a-439a-8d83-f07cb763ea54.h5ad'
    EMB_FILE = ROOT_DIR / 'embeddings.npy'

    ds = Dataset(
        H5AD_FILE,
        EMB_FILE
    )

    dg = ds.data_generator_cls(32, 'train', 64)

    next(dg)
    next(dg)
    next(dg)
