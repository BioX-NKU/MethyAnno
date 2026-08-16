import os
import sys
import anndata as ad
import torch

# 获取当前脚本的绝对路径
current_dir = os.path.dirname(os.path.abspath(__file__))
# 获取父目录（模型定义脚本）的路径
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from config import MethyAnnoConfig
from main import *

my_config = MethyAnnoConfig()
my_config.output_dir = './novel_type_identification_output/'
my_config.is_calculate_metric = True
my_config.is_discover_novel_type = True

device = torch.device('cuda:2' if torch.cuda.is_available() else 'cpu')

train_data_path = 'GSE168693.h5ad'
test_data_path = 'GSE168734.h5ad'

train_adata = ad.read_h5ad(train_data_path)
test_adata = ad.read_h5ad(test_data_path)

# 模拟L6-CT为新类型
test_new_type_list =['L6-CT']
target_colname = 'MajorType'
device = torch.device('cuda:3' if torch.cuda.is_available() else 'cpu')
train_adata_use = train_adata[~train_adata.obs[target_colname].isin(test_new_type_list)].copy()
test_adata.obs['is_novel'] = (test_adata.obs[target_colname].isin(test_new_type_list))


MethyAnno_train_test(
    adata_train = train_adata_use,
    adata_test = test_adata,
    target_colname = 'MajorType',
    device = device,
    config = my_config)