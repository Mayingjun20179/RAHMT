import os
import re

import deepchem as dc
import numpy as np
import pandas as pd
import torch
import torch.utils.data as Data
import tensorly as tl
from rdkit import Chem
from rdkit import rdBase

from DATA.drug_util import get_MACCS
from DATA.drug_util import build_hetero_batch, load_smiles_list

from DATA.similarity import get_Gauss_Similarity

tl.set_backend('pytorch')
rdBase.DisableLog('rdApp.warning')

TOP_VARIANCE_GENES = 1000


def normalize_key(value):
    value = '' if pd.isna(value) else str(value).strip().upper()
    return re.sub(r'[^A-Z0-9]+', '', value)


def select_high_variance_genes(cell_data, gene_columns, n_genes=TOP_VARIANCE_GENES):
    if not gene_columns:
        return []

    values = cell_data[gene_columns].to_numpy(dtype=np.float32)
    variances = np.var(values, axis=0)
    n_genes = min(n_genes, len(gene_columns))


    top_indices = np.argsort(-variances, kind='stable')[:n_genes]
    return [gene_columns[index] for index in np.sort(top_indices)]


class GetData(object):
    def __init__(self, root, device='cuda'):
        super().__init__()
        data = self.getData(root)
        synergy_tensor, synergy_mask, drug_smiles_fea, cline_fea, drug_set, cline_set, single_drug_response, single_drug_mask = data
        drug_sim_matrix, cline_sim_matrix = get_sim_mat(drug_smiles_fea, cline_fea)
        self.synergy_tensor = synergy_tensor.to(device)
        self.synergy_mask = synergy_mask.to(device)


        self.drug_set = {
            'hetero': build_hetero_batch(load_smiles_list(root),
                                         device=device, verbose=True),
        }
        self.cline_set = {'x': list(cline_set)[0][0].to(device)}
        self.drug_smiles_fea = torch.tensor(drug_smiles_fea, dtype=torch.float32).to(device)
        self.cline_fea = cline_fea.to(device)
        self.drug_sim_matrix = drug_sim_matrix.to(device)
        self.cline_sim_matrix = cline_sim_matrix.to(device)
        self.single_drug_response = single_drug_response.to(device)
        self.single_drug_mask = single_drug_mask.to(device)
        self.n_d = drug_smiles_fea.shape[0]
        self.n_c = cline_fea.shape[0]
        self.single_drug_observed_count = int(self.single_drug_mask.sum().item())

    def getData(self, root):
        root = os.path.abspath(root)
        data_root = os.path.dirname(root)

        drug_inf = pd.read_csv(os.path.join(root, 'drug_information.csv'))
        single_drug_inf_path = os.path.join(data_root, 'single_drug_information_DrugComb.csv')
        if os.path.exists(single_drug_inf_path):
            single_drug_inf = pd.read_csv(single_drug_inf_path)
            drug_inf = pd.concat([drug_inf, single_drug_inf], ignore_index=True)

        drug_inf = drug_inf.dropna(subset=['drug', 'smiles']).copy()
        drug_inf['_drug_key'] = drug_inf['drug'].map(normalize_key)
        drug_inf = (
            drug_inf[drug_inf['_drug_key'] != '']
            .drop_duplicates('_drug_key')
            .drop(columns='_drug_key')
            .reset_index(drop=True)
        )
        drug_inf['drug'] = drug_inf['drug'].astype(str)
        n_d = len(drug_inf)
        drug_smiles_fea = np.array([get_MACCS(smiles) for smiles in drug_inf['smiles']], dtype=np.float32)


        drug_set = None


        d_map = {name: index for index, name in enumerate(drug_inf['drug'])}
        drug_key_map = {normalize_key(name): index for name, index in d_map.items()}

        cell_data = pd.read_csv(os.path.join(root, 'cell_expression.csv'))
        gene_columns = [column for column in cell_data.columns if column not in {
            'cell_line', 'tissue_name', 'COSMIC_CELL_NAME', 'COSMIC-ID'
        }]
        cell_data = cell_data.dropna(subset=['cell_line']).drop_duplicates('cell_line').reset_index(drop=True)
        cell_data[gene_columns] = cell_data[gene_columns].apply(pd.to_numeric, errors='coerce').fillna(0.0)
        gene_columns = select_high_variance_genes(cell_data, gene_columns)


        single_cell_expression_path = os.path.join(data_root, 'cell_expression_DrugComb.csv')
        if os.path.exists(single_cell_expression_path):
            single_cell_header = pd.read_csv(single_cell_expression_path, nrows=0).columns
            usecols = ['cell_line'] + [
                gene for gene in gene_columns if gene in single_cell_header
            ]
            single_cell_data = pd.read_csv(
                single_cell_expression_path,
                usecols=usecols,
            )
            single_cell_data = single_cell_data.reindex(
                columns=['cell_line'] + gene_columns,
                fill_value=0.0,
            )
            single_cell_data = single_cell_data.dropna(
                subset=['cell_line']
            ).drop_duplicates('cell_line')
            single_cell_data[gene_columns] = (
                single_cell_data[gene_columns]
                .apply(pd.to_numeric, errors='coerce')
                .fillna(0.0)
            )

            cell_data = pd.concat(
                [cell_data[['cell_line'] + gene_columns], single_cell_data],
                ignore_index=True,
            )
            cell_data['_cell_key'] = cell_data['cell_line'].map(normalize_key)
            cell_data = (
                cell_data[cell_data['_cell_key'] != '']
                .drop_duplicates('_cell_key')
                .drop(columns='_cell_key')
                .reset_index(drop=True)
            )

        n_c = len(cell_data)
        c_map = {name: index for index, name in enumerate(cell_data['cell_line'])}
        cell_key_map = {normalize_key(name): index for name, index in c_map.items()}
        cline_fea = torch.tensor(cell_data[gene_columns].to_numpy(dtype=np.float32))
        cline_set = Data.DataLoader(
            dataset=Data.TensorDataset(cline_fea),
            batch_size=n_c,
            shuffle=False,
        )


        syn = pd.read_csv(os.path.join(root, 'synergy_information.csv'),
                          low_memory=False,
                          usecols=['drug_row', 'drug_col', 'cell_line_name', 'synergy_bliss'])
        syn['synergy_bliss'] = pd.to_numeric(syn['synergy_bliss'], errors='coerce')
        syn = syn.dropna(subset=['drug_row', 'drug_col', 'cell_line_name', 'synergy_bliss'])


        syn['drug_row_key'] = syn['drug_row'].map(normalize_key)
        syn['drug_col_key'] = syn['drug_col'].map(normalize_key)
        syn['cell_line_key'] = syn['cell_line_name'].map(normalize_key)
        syn = syn[
            syn['drug_row_key'].isin(drug_key_map)
            & syn['drug_col_key'].isin(drug_key_map)
            & syn['cell_line_key'].isin(cell_key_map)
        ]


        agg = (syn.groupby(['drug_row_key', 'drug_col_key', 'cell_line_key'], sort=True)
                  ['synergy_bliss'].agg(['min', 'max', 'mean']).reset_index())
        agg[['drug_row_key', 'drug_col_key']] = agg[['drug_row_key', 'drug_col_key']].replace(drug_key_map)
        agg['cell_line_key'] = agg['cell_line_key'].replace(cell_key_map)

        arr = agg.to_numpy()
        i_a, i_b, i_c = arr[:, :3].astype('int64').T
        v_min = arr[:, 3].astype('float32')
        v_max = arr[:, 4].astype('float32')
        v_mean = arr[:, 5].astype('float32')


        keep = i_a != i_b
        i_a, i_b, i_c = i_a[keep], i_b[keep], i_c[keep]
        v_mean = v_mean[keep]


        i_lo = np.minimum(i_a, i_b).astype('int64')
        i_hi = np.maximum(i_a, i_b).astype('int64')
        mirror_key = (i_lo * n_d + i_hi) * n_c + i_c.astype('int64')

        pair = pd.DataFrame({'k': mirror_key, 'lo': i_lo, 'hi': i_hi,
                             'c': i_c.astype('int64'), 'v': v_mean})
        pair = (pair.groupby('k', sort=True, as_index=False)
                    .agg(lo=('lo', 'first'), hi=('hi', 'first'),
                         c=('c', 'first'), v=('v', 'mean')))

        i_a = pair['lo'].to_numpy(dtype='int64')
        i_b = pair['hi'].to_numpy(dtype='int64')
        i_c = pair['c'].to_numpy(dtype='int64')
        v_mean = pair['v'].to_numpy(dtype='float32')


        idx = np.stack([i_a, i_b, i_c], axis=1)
        idx = np.concatenate([idx, idx[:, [1, 0, 2]]], axis=0)
        vals = np.concatenate([v_mean, v_mean], axis=0)

        idx_t = torch.as_tensor(idx, dtype=torch.long)
        val_t = torch.as_tensor(vals, dtype=torch.float32)

        synergy_tensor = torch.zeros([n_d, n_d, n_c])
        synergy_mask = torch.zeros([n_d, n_d, n_c])
        synergy_tensor[idx_t[:, 0], idx_t[:, 1], idx_t[:, 2]] = val_t
        synergy_mask[idx_t[:, 0], idx_t[:, 1], idx_t[:, 2]] = 1


        single_drug_response, single_drug_mask = self.get_single_drug_data(
            data_root, drug_key_map, cell_key_map, n_d, n_c
        )
        return synergy_tensor, synergy_mask, drug_smiles_fea, cline_fea, drug_set, cline_set, single_drug_response, single_drug_mask

    @staticmethod
    def get_single_drug_data(data_root, drug_key_map, cell_key_map, n_d, n_c):
        single_file = os.path.join(data_root, 'single_drug_response_DrugComb.csv')
        response = torch.zeros((n_d, n_c), dtype=torch.float32)
        mask = torch.zeros((n_d, n_c), dtype=torch.float32)
        if not os.path.exists(single_file):
            return response, mask

        single_load = pd.read_csv(single_file)
        single_load.columns = [str(column).lower() for column in single_load.columns]
        single_load['ri'] = pd.to_numeric(single_load['ri'], errors='coerce')
        for row in single_load.dropna(subset=['drug', 'cell_line', 'ri']).itertuples():
            drug_index = drug_key_map.get(normalize_key(row.drug))
            cell_index = cell_key_map.get(normalize_key(row.cell_line))
            if drug_index is None or cell_index is None:
                continue
            response[drug_index, cell_index] = float(row.ri)
            mask[drug_index, cell_index] = 1.0

        observed = mask > 0
        if torch.any(observed):
            values = response[observed]
            response[observed] = (values - values.mean()) / values.std(unbiased=False).clamp_min(1e-6)
        return response, mask


def get_sim_mat(drug_fea, cline_fea):
    drug_sim_matrix = np.array(get_Gauss_Similarity(drug_fea))
    cline_sim_matrix = np.array(get_Gauss_Similarity(cline_fea))
    return torch.from_numpy(drug_sim_matrix).float(), torch.from_numpy(cline_sim_matrix).float()
