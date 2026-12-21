import os
import random

import numpy as np
import torch


DEFAULT_CHUNK_SIZE = 524288


def get_chunk_size(value=None, default=DEFAULT_CHUNK_SIZE):
    if value is None:
        value = os.environ.get('HYPERSYNER_CHUNK', default)
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def iter_sample_chunks(num_samples, chunk_size):
    if chunk_size is None or chunk_size <= 0 or num_samples <= chunk_size:
        whole = [(0, num_samples)]
        return whole
    bounds = [(start, min(start + chunk_size, num_samples))
              for start in range(0, num_samples, chunk_size)]
    return bounds


def reset(module):
    def _reset(item):
        if hasattr(item, 'reset_parameters'):
            item.reset_parameters()

    if module is None:
        return
    if hasattr(module, 'children') and len(list(module.children())) > 0:
        for item in module.children():
            _reset(item)
    else:
        _reset(module)


def set_seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def regression_metric_gpu(ytrue, ypred):
    ytrue = ytrue.detach().float().reshape(-1)
    ypred = ypred.detach().float().reshape(-1)
    error = ytrue - ypred
    rmse = torch.sqrt(torch.mean(error.pow(2)))
    ss_res = torch.sum(error.pow(2))
    ss_tot = torch.sum((ytrue - ytrue.mean()).pow(2))
    r2 = 1.0 - ss_res / (ss_tot + 1e-8)
    yt = ytrue - ytrue.mean()
    yp = ypred - ypred.mean()
    denominator = torch.sqrt(
        torch.sum(yt.pow(2)) * torch.sum(yp.pow(2))
    )
    pearson = torch.where(
        denominator > 1e-8,
        torch.sum(yt * yp) / denominator,
        torch.zeros_like(denominator)
    )
    return rmse, r2, pearson


def construct_hyper(train_indices, train_labels):
    synergy_train = torch.cat([train_indices, train_labels.unsqueeze(1)], dim=1)


    pos_edge = synergy_train[synergy_train[:, 3] >= 10]
    edge_data = pos_edge[:, 0:3]
    synergy_edge = edge_data.reshape(1, -1)
    index_num = torch.arange(edge_data.shape[0], device=edge_data.device).unsqueeze(-1)
    synergy_num = index_num.repeat(1, 3).reshape(1, -1)
    return torch.cat((synergy_edge, synergy_num), dim=0).long()


def build_single_drug_train_mask(GHW_data, test_index, cv_name):
    return GHW_data.single_drug_mask.clone()


def split_data_triplet_symmetric(test_index_tensor, GHW_data):
    device = GHW_data.synergy_mask.device
    train_mask = GHW_data.synergy_mask.clone()
    train_tensor = GHW_data.synergy_tensor.clone()
    train_tensor[test_index_tensor] = 0
    train_mask[test_index_tensor] = 0

    index_all = torch.where(train_mask == 1)
    label_all = train_tensor[index_all]
    index_all = torch.stack(index_all, dim=1)

    drug_low = torch.minimum(index_all[:, 0], index_all[:, 1])
    drug_high = torch.maximum(index_all[:, 0], index_all[:, 1])
    group_key = (drug_low * GHW_data.n_d + drug_high) * GHW_data.n_c
    group_key = group_key + index_all[:, 2]
    _, group_ids = torch.unique(group_key, sorted=True, return_inverse=True)

    group_num = int(group_ids.max().item()) + 1
    if group_num < 2:
        raise ValueError('Symmetric triplet validation requires at least two drug pair-cell groups.')

    torch.manual_seed(42)
    group_perm = torch.randperm(group_num, device=device)
    train_group_num = max(1, min(int(0.8 * group_num), group_num - 1))
    train_groups = group_perm[:train_group_num]
    val_groups = group_perm[train_group_num:]

    train_select = torch.isin(group_ids, train_groups)
    val_select = torch.isin(group_ids, val_groups)

    train_indices = index_all[train_select]
    train_labels = label_all[train_select]
    val_indices = index_all[val_select]
    val_labels = label_all[val_select]

    train_indices[:, 2] = train_indices[:, 2] + GHW_data.n_d
    val_indices[:, 2] = val_indices[:, 2] + GHW_data.n_d
    return train_indices, train_labels, val_indices, val_labels, train_tensor


def split_data_cell(test_index_tensor, GHW_data):
    device = GHW_data.synergy_mask.device

    train_mask = GHW_data.synergy_mask.clone()
    train_tensor = GHW_data.synergy_tensor.clone()
    train_tensor[test_index_tensor] = 0
    train_mask[test_index_tensor] = 0

    index_train_all = torch.where(train_mask == 1)
    label_train_all = train_tensor[index_train_all]
    index_train = torch.stack(index_train_all, dim=1)
    index_train[:, 2] = index_train[:, 2] + GHW_data.n_d

    index_train_cell = index_train_all[2].unique()
    num_cells = index_train_cell.shape[0]
    train_split = int(0.9 * num_cells)
    torch.manual_seed(1)
    perm = torch.randperm(num_cells, device=device)
    train_cell = index_train_cell[perm[:train_split]]
    val_cell = index_train_cell[perm[train_split:]]

    train_mask_index = torch.isin(index_train_all[2], train_cell)
    train_indices = index_train[train_mask_index, :]
    train_labels = label_train_all[train_mask_index]

    val_mask_index = torch.isin(index_train_all[2], val_cell)
    val_indices = index_train[val_mask_index, :]
    val_labels = label_train_all[val_mask_index]
    return train_indices, train_labels, val_indices, val_labels, train_tensor


def split_data_drug_combination(test_index_tensor, GHW_data):
    device = GHW_data.synergy_mask.device

    train_mask = GHW_data.synergy_mask.clone()
    train_tensor = GHW_data.synergy_tensor.clone()
    train_tensor[test_index_tensor] = 0
    train_mask[test_index_tensor] = 0

    index_train_all = torch.where(train_mask == 1)
    label_train_all = train_tensor[index_train_all]
    index_train = torch.stack(index_train_all, dim=1)
    index_train[:, 2] = index_train[:, 2] + GHW_data.n_d


    pair_mask = train_mask.sum(dim=2) > 0
    pair_mask = torch.triu(pair_mask, diagonal=1)
    pair_positions = torch.where(pair_mask)
    num_pairs = pair_positions[0].numel()
    if num_pairs < 2:
        raise ValueError(
            "Drug-combination validation requires at least two available "
            "drug pairs after removing the outer test fold."
        )
    train_split = int(0.8 * num_pairs)
    train_split = max(1, min(train_split, num_pairs - 1))

    torch.manual_seed(1)
    perm = torch.randperm(num_pairs, device=device)
    train_pair_ids = perm[:train_split]
    val_pair_ids = perm[train_split:]

    pair_id = torch.full_like(pair_mask, -1, dtype=torch.long)
    pair_id[pair_positions] = torch.arange(num_pairs, device=device)
    pair_id[pair_positions[1], pair_positions[0]] = pair_id[pair_positions]

    sample_pair_ids = pair_id[index_train_all[0], index_train_all[1]]
    train_mask_index = torch.isin(sample_pair_ids, train_pair_ids)
    train_indices = index_train[train_mask_index, :]
    train_labels = label_train_all[train_mask_index]

    val_mask_index = torch.isin(sample_pair_ids, val_pair_ids)
    val_indices = index_train[val_mask_index, :]
    val_labels = label_train_all[val_mask_index]

    if torch.any(train_mask_index & val_mask_index):
        raise RuntimeError(
            "Drug-pair leakage detected between inner train and validation sets."
        )
    if train_indices.shape[0] == 0 or val_indices.shape[0] == 0:
        raise ValueError(
            "Both inner train and validation sets must contain samples."
        )

    return train_indices, train_labels, val_indices, val_labels, train_tensor


def parse():
    import argparse
    p = argparse.ArgumentParser("FIST: ", formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    p.add_argument('--factor_dim', type=int, default=100,
                   help='factor dimension F: output width of both branches, fusion width, decoder input 3F+2, single-drug head input 2F')

    p.add_argument('--dec_scale', type=float, default=10,
                   help='decoder width = dec_scale x number of synergetic drugs (must be > 0)')

    p.add_argument('--alpha', type=float, default=1.0,
                   help='single-drug auxiliary loss weight (chosen by single-variable scan: 0.5->1.0, CV_cell_line R2 +0.040)')


    p.add_argument('--maxiters', type=int, default=3000, help='max iterations')
    p.add_argument('--nlayer', type=int, default=2, help='The number of layers of HGCN')
    p.add_argument('--lr', type=float, default=0.001, help='learning rate')
    p.add_argument('--weight_decay', type=float, default=1e-5,
                   help='weight_decay (chosen by single-variable scan: 1e-4->1e-5, best on all three protocols)')
    p.add_argument('--chunk', type=int, default=DEFAULT_CHUNK_SIZE,
                   help='chunk size for training/inference, <=0 disables chunking')

    p.add_argument('--patience', type=int, default=500,
                   help='early-stopping patience: stop when validation Pearson r has not improved for this many epochs, <=0 disables')

    return p.parse_args()
