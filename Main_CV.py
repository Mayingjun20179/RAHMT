import numpy as np
import torch


import contextlib as _contextlib
import io as _io
import os
with _contextlib.redirect_stderr(_io.StringIO()):
    from DATA.Get_data import GetData
from utils import regression_metric_gpu
from utils import parse,set_seed_all,get_chunk_size,iter_sample_chunks
import gc
import os
import time
import pandas as pd
from Model_Train_Set import model_train
import warnings
import logging
warnings.filterwarnings('ignore')

logging.getLogger('deepchem').setLevel(logging.ERROR)


class Experiments(object):
    def __init__(self, GHW_data, model_name='HyperGraphSynergy', **kwargs):
        super().__init__()
        self.GHW_data = GHW_data
        self.model = model_name
        self.parameters = kwargs
        self.seed = 1
        self.n_d = GHW_data.n_d
        self.n_c = GHW_data.n_c

        self.chunk_size = None

    def _predict_model(self, model, drug_set, cline_set, synergy_graph, test_indices):
        chunk_size = get_chunk_size(getattr(self, 'chunk_size', None))
        bounds = iter_sample_chunks(int(test_indices.shape[0]), chunk_size)

        pred_parts = []
        single = None
        with torch.no_grad():
            for start, end in bounds:
                outputs = model(drug_set, cline_set, synergy_graph,
                                test_indices[start:end],
                                model.single_drug_response, model.single_drug_mask)
                pred_parts.append(outputs[0])

                single = outputs[3]

        pre_score = (torch.cat(pred_parts, dim=0)
                     if len(pred_parts) > 1 else pred_parts[0])
        return pre_score, single

    @staticmethod
    def _single_reconstruction_metric(single):
        _, prediction, target = single
        rmse, r2, pearson = regression_metric_gpu(target, prediction)
        return [rmse.item(), r2.item(), pearson.item()]

    def CV_triplet_1(self, args):
        args.model_name = self.model
        self.chunk_size = getattr(args, 'chunk', None)
        k_folds = 5

        positive_indices = torch.where(self.GHW_data.synergy_mask == 1)
        all_indices = torch.stack(positive_indices, dim=1)
        drug_low = torch.minimum(all_indices[:, 0], all_indices[:, 1])
        drug_high = torch.maximum(all_indices[:, 0], all_indices[:, 1])
        group_key = (drug_low * self.n_d + drug_high) * self.n_c
        group_key = group_key + all_indices[:, 2]
        _, group_ids = torch.unique(group_key, sorted=True, return_inverse=True)

        group_num = int(group_ids.max().item()) + 1
        if group_num < k_folds:
            raise ValueError(f'CV_triplet_1 requires at least {k_folds} drug pair-cell groups, got {group_num}.')

        group_perm = torch.randperm(group_num, device=args.device)
        fold_size = group_num // k_folds
        result_all = []
        single_result_all = []
        pre_tru_score = pd.DataFrame(columns=['pre_label', 'tru_label', 'CV_label'])

        scale_all = pd.DataFrame(columns=['fold', 'drug_scale', 'cell_scale',
                                          's_drug', 's_cell'])

        for k in range(k_folds):
            if k != k_folds - 1:
                fold_groups = group_perm[k * fold_size:(k + 1) * fold_size]
            else:
                fold_groups = group_perm[k * fold_size:]

            test_mask = torch.isin(group_ids, fold_groups)
            test_index = tuple(index[test_mask] for index in positive_indices)

            model, drug_set, cline_set, synergy_graph = model_train(args, self.GHW_data, args.alpha, test_index, 'CV_triplet_1')

            _sc = model.bio_scale.detach().float().cpu().view(-1)
            scale_all = pd.concat([scale_all, pd.DataFrame({
                'fold': [k + 1],
                'drug_scale': [float(_sc[0])],
                'cell_scale': [float(_sc[1])],
                's_drug': [float(torch.sigmoid(_sc[0]))],
                's_cell': [float(torch.sigmoid(_sc[1]))],
            })], ignore_index=True)

            test_label = self.GHW_data.synergy_tensor[test_index]
            test_indices = torch.stack(test_index, dim=1)
            test_indices[:, 2] = test_indices[:, 2] + self.n_d
            pre_score, single = self._predict_model(model, drug_set, cline_set, synergy_graph, test_indices)
            single_metric = self._single_reconstruction_metric(single)
            single_result_all.append(single_metric)

            rmse_t, r2_t, r_t = regression_metric_gpu(test_label, pre_score)
            rmse, r2, r = rmse_t.item(), r2_t.item(), r_t.item()

            print(f'RMSE: {rmse}, R2: {r2}, r: {r}')
            print(f'Single-drug RI reconstruction - RMSE: {single_metric[0]}, R2: {single_metric[1]}, r: {single_metric[2]}')

            result_all.append([rmse, r2, r])
            result_mean = np.array(result_all).mean(axis=0)


            pre_tru_score = pd.concat([pre_tru_score, pd.DataFrame({
                'pre_label': pre_score.detach().cpu().numpy(),
                'tru_label': test_label.detach().cpu().numpy(),
                'CV_label': np.full(test_label.shape[0], k + 1, dtype=int),
            })], ignore_index=True)


            del model, drug_set, cline_set, synergy_graph, pre_score
            del test_label, test_indices
            gc.collect()
            torch.cuda.empty_cache()

        single_result_mean = np.nanmean(np.array(single_result_all), axis=0)
        result_CV = pd.DataFrame([np.concatenate([result_mean, single_result_mean])], columns=['rmse', 'r2', 'r', 'single_rmse', 'single_r2', 'single_r'])
        return result_CV, pre_tru_score, scale_all

    def CV_cell(self, args):
        args.model_name = self.model
        self.chunk_size = getattr(args, 'chunk', None)


        k_folds = 5
        positive_indices = torch.where(self.GHW_data.synergy_mask == 1)
        synergy_cells = positive_indices[2].unique(sorted=True)
        if synergy_cells.numel() < k_folds:
            raise ValueError(f'Number of cells with observed synergy is {synergy_cells.numel()}, fewer than the {k_folds} folds required for CV.')


        perm = synergy_cells[torch.randperm(synergy_cells.numel(), device=args.device)]
        sample_cell_per_fold = synergy_cells.numel() // k_folds

        result_all = []
        single_result_all = []
        pre_tru_score = pd.DataFrame(columns=['pre_label', 'tru_label', 'CV_label'])

        scale_all = pd.DataFrame(columns=['fold', 'drug_scale', 'cell_scale',
                                          's_drug', 's_cell'])

        for k in range(k_folds):
            if k != k_folds - 1:

                test_cell = perm[k * sample_cell_per_fold: (k + 1) * sample_cell_per_fold]
            else:
                test_cell = perm[k * sample_cell_per_fold:]

            test_mask = torch.isin(positive_indices[2], test_cell)
            test_index = tuple(ind[test_mask] for ind in positive_indices)


            model, drug_set, cline_set, synergy_graph = model_train(args, self.GHW_data, args.alpha,
                                                                    test_index, 'CV_cell')

            _sc = model.bio_scale.detach().float().cpu().view(-1)
            scale_all = pd.concat([scale_all, pd.DataFrame({
                'fold': [k + 1],
                'drug_scale': [float(_sc[0])],
                'cell_scale': [float(_sc[1])],
                's_drug': [float(torch.sigmoid(_sc[0]))],
                's_cell': [float(torch.sigmoid(_sc[1]))],
            })], ignore_index=True)
            test_label = self.GHW_data.synergy_tensor[test_index]
            test_indices = torch.stack(test_index, dim=1)
            test_indices[:, 2] = test_indices[:, 2] + self.n_d
            pre_score, single = self._predict_model(model, drug_set, cline_set, synergy_graph, test_indices)
            single_metric = self._single_reconstruction_metric(single)
            single_result_all.append(single_metric)

            rmse_t, r2_t, r_t = regression_metric_gpu(
                test_label,
                pre_score
            )
            rmse, r2, r = rmse_t.item(), r2_t.item(), r_t.item()

            print(f'RMSE: {rmse}, R2: {r2}, r: {r}')
            print(f'Single-drug RI reconstruction - RMSE: {single_metric[0]}, R2: {single_metric[1]}, r: {single_metric[2]}')
            result_all.append([rmse, r2, r])
            result_mean = np.array(result_all).mean(axis=0)


            pre_tru_score = pd.concat([pre_tru_score, pd.DataFrame({
                'pre_label': pre_score.detach().cpu().numpy(),
                'tru_label': test_label.detach().cpu().numpy(),
                'CV_label': np.full(test_label.shape[0], k + 1, dtype=int),
            })], ignore_index=True)


            del model, drug_set, cline_set, synergy_graph, pre_score
            del test_label, test_indices
            gc.collect()
            torch.cuda.empty_cache()

        single_result_mean = np.nanmean(np.array(single_result_all), axis=0)
        result_CV = pd.DataFrame([np.concatenate([result_mean, single_result_mean])], columns=['rmse', 'r2', 'r', 'single_rmse', 'single_r2', 'single_r'])
        return result_CV, pre_tru_score, scale_all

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
            raise ValueError(f'Number of drug combinations with observed synergy is {pair_num}, fewer than the {k_folds} folds required for CV.')
        pair_perm = torch.randperm(pair_num, device=args.device)
        fold_size = pair_num // k_folds


        pair_id = torch.full_like(pair_mask, -1, dtype=torch.long)
        pair_id[pair_positions] = torch.arange(pair_num, device=pair_mask.device)
        pair_id[pair_positions[1], pair_positions[0]] = pair_id[pair_positions]
        result_all = []
        single_result_all = []
        pre_tru_score = pd.DataFrame(columns=['pre_label', 'tru_label', 'CV_label'])

        scale_all = pd.DataFrame(columns=['fold', 'drug_scale', 'cell_scale',
                                          's_drug', 's_cell'])

        for k in range(k_folds):
            if k != k_folds - 1:
                fold_ids = pair_perm[k * fold_size:(k + 1) * fold_size]
            else:
                fold_ids = pair_perm[k * fold_size:]


            test_mask = pair_id[positive_indices[0], positive_indices[1]]
            test_mask = torch.isin(test_mask, fold_ids)
            test_index = tuple(index[test_mask] for index in positive_indices)

            model, drug_set, cline_set, synergy_graph = model_train(args, self.GHW_data, args.alpha, test_index, 'CV_drug_combination')

            _sc = model.bio_scale.detach().float().cpu().view(-1)
            scale_all = pd.concat([scale_all, pd.DataFrame({
                'fold': [k + 1],
                'drug_scale': [float(_sc[0])],
                'cell_scale': [float(_sc[1])],
                's_drug': [float(torch.sigmoid(_sc[0]))],
                's_cell': [float(torch.sigmoid(_sc[1]))],
            })], ignore_index=True)

            test_label = self.GHW_data.synergy_tensor[test_index]
            test_indices = torch.stack(test_index, dim=1)
            test_indices[:, 2] = test_indices[:, 2] + self.n_d
            pre_score, single = self._predict_model(model, drug_set, cline_set, synergy_graph, test_indices)
            single_metric = self._single_reconstruction_metric(single)
            single_result_all.append(single_metric)

            rmse_t, r2_t, r_t = regression_metric_gpu(
                test_label,
                pre_score
            )
            rmse, r2, r = rmse_t.item(), r2_t.item(), r_t.item()

            print(f'RMSE: {rmse}, R2: {r2}, r: {r}')
            print(f'Single-drug RI reconstruction - RMSE: {single_metric[0]}, R2: {single_metric[1]}, r: {single_metric[2]}')

            result_all.append([rmse, r2, r])
            result_mean = np.array(result_all).mean(axis=0)


            pre_tru_score = pd.concat([pre_tru_score, pd.DataFrame({
                'pre_label': pre_score.detach().cpu().numpy(),
                'tru_label': test_label.detach().cpu().numpy(),
                'CV_label': np.full(test_label.shape[0], k + 1, dtype=int),
            })], ignore_index=True)


            del model, drug_set, cline_set, synergy_graph, pre_score
            del test_label, test_indices
            gc.collect()
            torch.cuda.empty_cache()

        single_result_mean = np.nanmean(np.array(single_result_all), axis=0)
        result_CV = pd.DataFrame([np.concatenate([result_mean, single_result_mean])], columns=['rmse', 'r2', 'r', 'single_rmse', 'single_r2', 'single_r'])
        return result_CV, pre_tru_score, scale_all


def load_or_build_ghw(root_d):
    cache_path = os.path.join(root_d, 'MultiSyn_ghw_data_cache.pt')
    if os.path.exists(cache_path):
        try:
            data = torch.load(cache_path, map_location=args.device)
            return data
        except Exception as exc:

            print(f'[WARN] Cache unavailable, rebuilding: {exc}', flush=True)

    data = GetData(root_d, device=args.device)
    torch.save(data, cache_path)
    print(f'[CACHE] Saved {cache_path}', flush=True)
    return data


if __name__ == '__main__':


    args = parse()
    args.device = os.environ.get('HYPERSYNER_DEVICE', 'cuda')

    args.factor_dim = 100
    args.dec_scale = 10
    args.alpha = 1.0
    seed = 0

    model_name = 'RAHMT'
    root = './DATA'
    data_set_names = ['ONEIL', 'ALMANAC']
    CV_LIST = [
        'CV_cell',
        'CV_triplet_1',
        'CV_drug_combination']

    print(f'[Model] factor_dim={args.factor_dim}  '
          f'dec_dim={args.dec_scale:g} x synergetic drugs  alpha={args.alpha}  '
          f'drug encoder=frag (BRICS pharmacophore)  single-drug condition=2-d', flush=True)
    print('[Loss] main task SmoothL1(beta=10) + alpha x single-drug MAE', flush=True)

    for data_set_name in data_set_names:
        root_d = os.path.join(root, data_set_name)
        save_dir = os.path.join('./Result', model_name)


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
            if not os.path.exists(save_path):
                os.makedirs(save_path)
            result_CV.to_csv(os.path.join(save_path, data_set_name + '.txt'),
                             sep='\t', index=False)
            print(result_CV)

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
