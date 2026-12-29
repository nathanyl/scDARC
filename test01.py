import scanpy as sc
import anndata
import numpy as np
import h5py
import pandas as pd
import torch
from torch.autograd import Variable

# 假设你已经有了一个scRNA-seq的H5文件
data_mat = h5py.File('D:\\2024-xzj\\AttentionAE-sc-main\\Data\\Romanov\\Romanov.h5')
x = np.array(data_mat['X'])
y = np.array(data_mat['Y'])
dfy = pd.DataFrame(y)
dfy.to_csv("D:/2024-xzj/AttentionAE-sc-main/true_label/Romanov.csv")

def mask_generator(p_m, x):
    """Generate mask vector.

  Args:
    - p_m: corruption probability
    - x: feature matrix

  Returns:
    - mask: binary mask matrix
  """
    mask = np.random.binomial(1, p_m, x.shape)
    # mask = x
    return mask

def pretext_generator(m, x):
    """Generate corrupted samples.

  Args:
    m: mask matrix
    x: feature matrix

  Returns:
    m_new: final mask matrix after corruption
    x_tilde: corrupted feature matrix
  """

    # Parameters
    no, dim = x.shape
    # Randomly (and column-wise) shuffle data
    x_bar = np.zeros([no, dim])
    for i in range(dim):
        idx = np.random.permutation(no)
        x_bar[:, i] = x[idx, i]

    # Corrupt samples
    x_tilde = x * (1 - m) + x_bar * m
    # Define new mask matrix
    m_new = 1 * (x != x_tilde)

    return m_new, x_tilde

x_batch = x
m = mask_generator(p_m=0.7, x=x_batch)
m2 = mask_generator(0.7, x_batch)
# 传入当前批次的数据 x_batch 来生成掩码
# m,m2都是掩码
mask, mask_x = pretext_generator(m, x_batch)
mask2, mask_x2 = pretext_generator(m2, x_batch)
# 根据掩码 m 和 m2 以及数据 x_batch 生成新的掩码 mask 和 mask_x
# 以及 mask2 和 mask_x2
# 首先将NumPy数组转换为PyTorch Tensor
X_tensor = torch.from_numpy(mask_x)

# 然后转换为浮点类型
X_tensor = X_tensor.float()

x = X_tensor