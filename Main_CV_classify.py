import gc
import os
import warnings

import numpy as np
import pandas as pd
import torch

from DATA.Get_data_classify import GetData
from Model_Train_Set_classify import model_train
from utils_classify import (classification_metric_gpu, get_chunk_size,
                            iter_sample_chunks, regression_metric_gpu,
                            set_seed_all)

warnings.filterwarnings('ignore')


METRIC_COLUMNS = ['aupr', 'auc', 'f1', 'single_rmse', 'single_r2', 'single_r']
PRED_COLUMNS = ['pre_label', 'tru_label', 'CV_label']


class Experiments(object):

    def __init__(self, GHW_data, model_name='RAHMT'):
        super().__init__()
        self.GHW_data = GHW_data
        self.model = model_name
        self.n_d = GHW_data.n_d
        self.n_c = GHW_data.n_c
        self.chunk_size = None


    def _predict_model(self, model, drug_set, cline_set, synergy_graph,
                       test_indices):
        chunk_size = get_chunk_size(self.chunk_size)
        single_resp = self.GHW_data.single_drug_response
        single_mask = self.GHW_data.single_drug_mask
        single = None
        parts = []
        with torch.no_grad():
            for start, end in iter_sample_chunks(int(test_indices.shape[0]),
                                                 chunk_size):
                out = model(drug_set, cline_set, synergy_graph,
                            test_indices[start:end], single_resp, single_mask)
                parts.append(out[0])
                if single is None and len(out) > 3:
                    single = out[3]
        pred = torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]
        return pred, single

    @staticmethod
    def _single_metric(single):
        if single is None or len(single) < 3:
            return [np.nan, np.nan, np.nan]
        _, s_pred, s_targ = single[0], single[1], single[2]
        if s_pred is None or s_targ is None or s_targ.numel() < 2:
            return [np.nan, np.nan, np.nan]
        rmse, r2, r = regression_metric_gpu(s_targ, s_pred)
        return [rmse.item(), r2.item(), r.item()]

    def _train_and_score(self, args, cv_name, test_index, fold=None):
        model, drug_set, cline_set, synergy_graph = model_train(
            args, self.GHW_data, args.alpha, test_index, cv_name)


        _sc = model.bio_scale.detach().float().cpu().view(-1)
        scale_row = {'fold': fold,
                     'drug_scale': float(_sc[0]), 'cell_scale': float(_sc[1]),
                     's_drug': float(torch.sigmoid(_sc[0])),
                     's_cell': float(torch.sigmoid(_sc[1]))}
        print('[Fusion weights] fold %s: s_drug=%.4f s_cell=%.4f'
              % (fold, scale_row['s_drug'], scale_row['s_cell']), flush=True)

        test_label = self.GHW_data.synergy_tensor[test_index]
        test_indices = torch.stack(test_index, dim=1)
        test_indices[:, 2] = test_indices[:, 2] + self.n_d

        pre_score, single = self._predict_model(
            model, drug_set, cline_set, synergy_graph, test_indices)

        aupr_t, auc_t, f1_t = classification_metric_gpu(
            test_label.to(pre_score.device), pre_score)
        aupr, auc, f1 = aupr_t.item(), auc_t.item(), f1_t.item()
        single_metric = self._single_metric(single)

        print('AUPR: %s, AUC: %s, F1: %s' % (aupr, auc, f1), flush=True)
        print(f'Single-drug RI reconstruction - RMSE: {single_metric[0]}, '
              f'R2: {single_metric[1]}, r: {single_metric[2]}', flush=True)


        self._last_pre = pre_score.detach().cpu().numpy()
        self._last_tru = test_label.detach().cpu().numpy()

        del model, pre_score, test_indices, test_label
        gc.collect()
        torch.cuda.empty_cache()
        return [aupr, auc, f1] + single_metric, scale_row

    @staticmethod
    def _mean_frame(result_all):
        return pd.DataFrame([np.array(result_all).mean(axis=0)],
                            columns=METRIC_COLUMNS)

    @staticmethod
    def _fold_frame(pre_np, tru_np, k):
        return pd.DataFrame({
            'pre_label': pre_np,
            'tru_label': tru_np,
            'CV_label': np.full(len(pre_np), k + 1, dtype=int),
        })


    def CV_triplet_1(self, args):
        args.model_name = self.model
        self.chunk_size = getattr(args, 'chunk', None)
        k_folds = 5

        positive_indices = torch.where(self.GHW_data.synergy_mask == 1)
        all_indices = torch.stack(positive_indices, dim=1)
        drug_low = torch.minimum(all_indices[:, 0], all_indices[:, 1])
        drug_high = torch.maximum(all_indices[:, 0], all_indices[:, 1])
        group_key = (drug_low * self.n_d + drug_high) * self.n_c + all_indices[:, 2]
        _, group_ids = torch.unique(group_key, sorted=True, return_inverse=True)

        group_num = int(group_ids.max().item()) + 1
        if group_num < k_folds:
            raise ValueError(f'CV_triplet_1 requires at least {k_folds} drug pair-cell groups, '
                             f'got {group_num}.')

        group_perm = torch.randperm(group_num, device=args.device)
        fold_size = group_num // k_folds
        result_all = []
        pre_tru_score = pd.DataFrame(columns=PRED_COLUMNS)

        scale_all = pd.DataFrame(columns=['fold', 'drug_scale', 'cell_scale',
                                          's_drug', 's_cell'])

        for k in range(k_folds):
            g = (group_perm[k * fold_size:(k + 1) * fold_size]
                 if k != k_folds - 1 else group_perm[k * fold_size:])
            test_mask = torch.isin(group_ids, g)
            test_index = tuple(index[test_mask] for index in positive_indices)

            _metric, _scale = self._train_and_score(
                args, 'CV_triplet_1', test_index, k + 1)
            result_all.append(_metric)
            scale_all = pd.concat([scale_all, pd.DataFrame([_scale])],
                                  ignore_index=True)
            pre_tru_score = pd.concat(
                [pre_tru_score,
                 self._fold_frame(self._last_pre, self._last_tru, k)],
                ignore_index=True)
            print(np.array(result_all).mean(axis=0), flush=True)

        return self._mean_frame(result_all), pre_tru_score, scale_all


    def CV_cell(self, args):
        args.model_name = self.model
        self.chunk_size = getattr(args, 'chunk', None)
        k_folds = 5

        positive_indices = torch.where(self.GHW_data.synergy_mask == 1)
        synergy_cells = positive_indices[2].unique(sorted=True)
        if synergy_cells.numel() < k_folds:
            raise ValueError(f'Number of cells with observed synergy is {synergy_cells.numel()}, '
                             f'fewer than the {k_folds} folds required for CV.')

        perm = synergy_cells[torch.randperm(synergy_cells.numel(),
                                            device=args.device)]
        per_fold = synergy_cells.numel() // k_folds
        result_all = []
        pre_tru_score = pd.DataFrame(columns=PRED_COLUMNS)

        scale_all = pd.DataFrame(columns=['fold', 'drug_scale', 'cell_scale',
                                          's_drug', 's_cell'])

        for k in range(k_folds):
            test_cell = (perm[k * per_fold:(k + 1) * per_fold]
                         if k != k_folds - 1 else perm[k * per_fold:])
            test_mask = torch.isin(positive_indices[2], test_cell)
            test_index = tuple(ind[test_mask] for ind in positive_indices)

            _metric, _scale = self._train_and_score(
                args, 'CV_cell', test_index, k + 1)
            result_all.append(_metric)
            scale_all = pd.concat([scale_all, pd.DataFrame([_scale])],
                                  ignore_index=True)
            pre_tru_score = pd.concat(
                [pre_tru_score,
                 self._fold_frame(self._last_pre, self._last_tru, k)],
                ignore_index=True)
            print(np.array(result_all).mean(axis=0), flush=True)

        return self._mean_frame(result_all), pre_tru_score, scale_all


    def CV_drug_combination(self, args):
        args.model_name = self.model
        self.chunk_size = getattr(args, 'chunk', None)
        k_folds = 5
        positive_indices = torch.where(self.GHW_data.synergy_mask == 1)

        pair_mask = self.GHW_data.synergy_mask.sum(dim=2) > 0
        pair_mask = torch.triu(pair_mask, diagonal=1)
        pair_positions = torch.where(pair_mask)
        pair_num = pair_positions[0].numel()
        if pair_num < k_folds:
            raise ValueError(f'Number of drug combinations with observed synergy is {pair_num}, '
                             f'fewer than the {k_folds} folds required for CV.')

        pair_perm = torch.randperm(pair_num, device=args.device)
        fold_size = pair_num // k_folds

        pair_id = torch.full_like(pair_mask, -1, dtype=torch.long)
        pair_id[pair_positions] = torch.arange(pair_num, device=pair_mask.device)
        pair_id[pair_positions[1], pair_positions[0]] = pair_id[pair_positions]
        result_all = []
        pre_tru_score = pd.DataFrame(columns=PRED_COLUMNS)

        scale_all = pd.DataFrame(columns=['fold', 'drug_scale', 'cell_scale',
                                          's_drug', 's_cell'])

        for k in range(k_folds):
            fold_ids = (pair_perm[k * fold_size:(k + 1) * fold_size]
                        if k != k_folds - 1 else pair_perm[k * fold_size:])
            test_mask = pair_id[positive_indices[0], positive_indices[1]]
            test_mask = torch.isin(test_mask, fold_ids)
            test_index = tuple(index[test_mask] for index in positive_indices)

            _metric, _scale = self._train_and_score(
                args, 'CV_drug_combination', test_index, k + 1)
            result_all.append(_metric)
            scale_all = pd.concat([scale_all, pd.DataFrame([_scale])],
                                  ignore_index=True)
            pre_tru_score = pd.concat(
                [pre_tru_score,
                 self._fold_frame(self._last_pre, self._last_tru, k)],
                ignore_index=True)
            print(np.array(result_all).mean(axis=0), flush=True)

        return self._mean_frame(result_all), pre_tru_score, scale_all


def load_or_build_ghw(root_d):
    cache_path = os.path.join(root_d, 'ghw_data_classify_cache.pt')
    if os.path.exists(cache_path):
        try:
            data = torch.load(cache_path, map_location=args.device, weights_only=False)
            print(f'[Cache] hit {cache_path}', flush=True)
            return data
        except Exception as exc:
            print(f'[Cache] load failed, rebuilding: {exc}', flush=True)
    data = GetData(root_d, device=args.device)
    torch.save(data, cache_path)
    print(f'[Cache] written {cache_path}', flush=True)
    return data


if __name__ == '__main__':
    args = parse_args = None
    from utils_classify import parse
    args = parse()
    args.device = os.environ.get('HYPERSYNER_DEVICE', 'cuda')

    seed = 0
    model_name = 'RAHMT'
    root = './DATA'
    data_set_names = ['ONEIL', 'ALMANAC']
    CV_LIST = ['CV_cell', 'CV_triplet_1', 'CV_drug_combination']
    OUT_ROOT = './Result_classify'


    args.factor_dim = 100
    args.dec_scale = 10
    args.alpha = 1.0

    print('=' * 78)
    print('RAHMT (classification) run configuration')
    print(f'  Datasets : {", ".join(data_set_names)}')
    print(f'  CV       : {", ".join(CV_LIST)}')
    print(f'  Metrics  : AUPR / AUC / F1 + single-drug RMSE / R2 / r')
    print(f'  Loss     : synergy BCEWithLogits + alpha x single-drug regression loss')
    print(f'  Hyper    : factor_dim={args.factor_dim}  '
          f'dec_dim={args.dec_scale:g} x synergetic drugs  alpha={args.alpha}  '
          f'maxiters={args.maxiters}  patience={args.patience}  chunk={args.chunk}')
    print(f'  Output   : {OUT_ROOT}/{model_name}/')
    print('=' * 78, flush=True)

    for data_set_name in data_set_names:
        root_d = os.path.join(root, data_set_name)
        save_dir = os.path.join(OUT_ROOT, model_name)

        todo = []
        for cv in CV_LIST:
            fp = os.path.join(save_dir, f'result_{cv}', data_set_name + '.txt')
            if not (os.path.exists(fp) and os.path.getsize(fp) > 0):
                todo.append(cv)
        if not todo:
            print(f'[SKIP] {data_set_name}: all three CV protocols already have results', flush=True)
            continue

        GHW_data = load_or_build_ghw(root_d)

        for cv in todo:
            set_seed_all(seed)
            experiment = Experiments(GHW_data, model_name=model_name)
            result_CV, pre_tru_score, scale_all = getattr(experiment, cv)(args)

            save_path = os.path.join(save_dir, f'result_{cv}')
            os.makedirs(save_path, exist_ok=True)
            result_CV.to_csv(os.path.join(save_path, data_set_name + '.txt'),
                             sep='\t', index=False)
            print(result_CV, flush=True)

            pred_path = os.path.join(save_dir, f'pre_tru_{cv}')
            os.makedirs(pred_path, exist_ok=True)
            pre_tru_score.to_csv(os.path.join(pred_path, data_set_name + '.txt'),
                                 sep='\t', index=False)
            print(f'  [Predictions] saved {pred_path}/{data_set_name}.txt '
                  f'({len(pre_tru_score):,} rows)', flush=True)


            scale_path = os.path.join(save_dir, f'bio_scale_{cv}')
            os.makedirs(scale_path, exist_ok=True)

            scale_all.to_csv(os.path.join(scale_path, data_set_name + '.txt'),
                             sep='\t', index=False)
            print(f'  [Fusion weights] saved {scale_path}/{data_set_name}.txt')
            print(scale_all.to_string(index=False), flush=True)

            del experiment
            gc.collect()
            torch.cuda.empty_cache()

        del GHW_data
        gc.collect()
        torch.cuda.empty_cache()
