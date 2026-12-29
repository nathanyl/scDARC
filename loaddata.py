import scanpy as  sc
import h5py
import numpy as np
import anndata as ad

data_mat = h5py.File('D:\\2024-xzj\\AttentionAE-sc-main\\Data\\Klein\\Klein.h5')
x = np.array(data_mat['X'])
#x = np.transpose(x)
y = np.array(data_mat['Y'])
adata = sc.AnnData(x)
adata.obs['Group'] = y
# adata.obs['gene_id']= z
adata
print(x)
print(y)