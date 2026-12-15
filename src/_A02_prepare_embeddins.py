# Step 2. Turn each cell's gene expression profile into a feature vector.
# Use the scUNVEIL Python package here or https://tools.cds.zcu.cz/scunveil/ to
# generate embeddings from the same H5AD file.

import anndata as ad
from scunveil import scUnveil
from pathlib import Path
import numpy as np

ROOT_DIR = Path('/workspace/data2/students/skalmi')
SRC_FILE = ROOT_DIR / 'ece85f2f-a73a-439a-8d83-f07cb763ea54.h5ad'

BATCH_SIZE = 1024

# Backed mode keeps the expression matrix on disk while the model reads batches.
adata = ad.read_h5ad(SRC_FILE, backed='r')

scu_model = scUnveil()
result = scu_model.process_anndata(adata, batch_size=BATCH_SIZE)

embeddings = result.get_embeddings(n_features=2048)

# The training notebook expects row i to represent cell i in SRC_FILE.
# Keep the full cell order here. Dataset applies the disease filter later.
# Re-running this script replaces embeddings.npy.
np.save(ROOT_DIR / 'embeddings.npy', embeddings)
