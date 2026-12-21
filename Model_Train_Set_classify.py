import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False

from importlib import import_module

from utils_classify import (
    build_single_drug_train_mask,
    classification_metric_gpu,
    construct_hyper_classify,
    get_chunk_size,
    iter_sample_chunks,
    split_data_cell,
    split_data_drug_combination,
    split_data_triplet_symmetric,
)


HATT = import_module('RAHMT').HATT


class TrainingContext:

    def __init__(self, args, GHW_data, synergy_graph, index_train, label_train,
                 index_validation, label_validation, alpha,
                 single_drug_mask=None):
        self.args = args
        self.device = args.device
        self.synergy_graph = synergy_graph.to(args.device)
        self.index_train = index_train.to(args.device)
        self.label_train = label_train.to(args.device)
        self.index_validation = index_validation.to(args.device)
        self.label_validation = label_validation.to(args.device)
        self.alpha = alpha
        self.drug_set = GHW_data.drug_set
        self.cline_set = GHW_data.cline_set
        self.single_drug_response = getattr(
            GHW_data, 'single_drug_response', None)
        self.single_drug_mask = single_drug_mask
        self.drug_num = GHW_data.n_d
        self.cell_num = GHW_data.n_c


        args.dim_drug = 1
        args.dim_cline = GHW_data.cline_set['x'].shape[1]

        self.model = HATT(args).to(self.device)

        self.model.single_drug_response = self.single_drug_response
        self.model.single_drug_mask = self.single_drug_mask


        self.main_loss_fn = torch.nn.BCEWithLogitsLoss()
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay
        )


def train(ctx, need_metric=True):
    ctx.model.train()
    loss_train = torch.zeros((), device=ctx.device)
    index, label = ctx.index_train, ctx.label_train
    total_num = max(int(index.shape[0]), 1)
    bounds = iter_sample_chunks(index.shape[0],
                                get_chunk_size(getattr(ctx.args, 'chunk', None)))

    ctx.optimizer.zero_grad(set_to_none=True)

    pred_parts = []
    for block_id, (start, end) in enumerate(bounds):
        chunk_index = index[start:end]
        chunk_label = label[start:end]

        outputs = ctx.model(
            ctx.drug_set, ctx.cline_set, ctx.synergy_graph, chunk_index,
            ctx.single_drug_response, ctx.single_drug_mask)
        pred = outputs[0]

        single_loss = outputs[3][0]


        loss = ctx.main_loss_fn(pred, chunk_label) * (
            chunk_index.shape[0] / total_num)


        if block_id == 0:
            loss = loss + ctx.alpha * single_loss

        loss.backward()
        loss_train = loss_train + loss.detach()
        if need_metric:
            pred_parts.append(pred.detach())

    ctx.optimizer.step()
    ctx.optimizer.zero_grad(set_to_none=True)

    avg_loss = (loss_train / len(ctx.drug_set)).item()

    if not need_metric or not pred_parts:
        return None, avg_loss

    pred = torch.cat(pred_parts, dim=0) if len(pred_parts) > 1 else pred_parts[0]
    with torch.no_grad():
        aupr, auc, f1 = classification_metric_gpu(label, pred)

    return [aupr, auc, f1], avg_loss


def test(ctx):
    ctx.model.eval()
    total_loss = torch.zeros((), device=ctx.device)
    index, label = ctx.index_validation, ctx.label_validation
    total_num = max(int(index.shape[0]), 1)
    bounds = iter_sample_chunks(index.shape[0],
                                get_chunk_size(getattr(ctx.args, 'chunk', None)))

    pred_parts = []
    with torch.no_grad():
        for block_id, (start, end) in enumerate(bounds):
            chunk_index = index[start:end]
            chunk_label = label[start:end]

            outputs = ctx.model(
                ctx.drug_set, ctx.cline_set, ctx.synergy_graph, chunk_index,
                ctx.single_drug_response, ctx.single_drug_mask)
            pred = outputs[0]
            single_loss = outputs[3][0]

            loss = ctx.main_loss_fn(pred, chunk_label) * (
                chunk_index.shape[0] / total_num)
            if block_id == 0:
                loss = loss + ctx.alpha * single_loss
            total_loss = total_loss + loss.detach()
            pred_parts.append(pred)

    pred = torch.cat(pred_parts, dim=0) if len(pred_parts) > 1 else pred_parts[0]
    avg_loss = (total_loss / len(ctx.drug_set)).item()
    aupr, auc, f1 = classification_metric_gpu(label, pred)

    return [aupr, auc, f1], avg_loss, pred


def model_train(args, GHW_data, alpha, test_index, cv_name):

    if cv_name == 'CV_drug_combination':
        index_train, label_train, index_validation, label_validation, _ = \
            split_data_drug_combination(test_index, GHW_data)
    elif cv_name == 'CV_cell_line':
        index_train, label_train, index_validation, label_validation, _ = \
            split_data_cell(test_index, GHW_data)
    elif cv_name == 'CV_triplet':
        index_train, label_train, index_validation, label_validation, _ = \
            split_data_triplet_symmetric(test_index, GHW_data)
    else:
        raise ValueError(f'Unsupported CV type: {cv_name}')

    args.drug_num, args.cell_num = GHW_data.n_d, GHW_data.n_c

    if float(getattr(args, 'dec_scale', 0) or 0) <= 0:
        raise ValueError(
            f'dec_scale must be > 0, got {getattr(args, "dec_scale", None)}')
    _pos = torch.where(GHW_data.synergy_mask == 1)
    _n_used = int(torch.unique(torch.cat([_pos[0], _pos[1]])).numel())
    args.dec_dim = int(round(float(args.dec_scale) * _n_used))
    print(f'[dec_dim] {args.dec_scale:g} x {_n_used} synergetic drugs '
          f'= {args.dec_dim} (second layer {args.dec_dim // 2})', flush=True)

    args.dim_drug_fea = 1
    args.dim_cell_fea = GHW_data.cline_set['x'].shape[1]


    synergy_graph = construct_hyper_classify(index_train, label_train).to(args.device)


    single_drug_mask = build_single_drug_train_mask(
        GHW_data, test_index, cv_name)

    ctx = TrainingContext(args, GHW_data, synergy_graph, index_train, label_train,
                          index_validation, label_validation, alpha,
                          single_drug_mask=single_drug_mask)

    best_metric = [float('-inf')] * 3
    best_epoch = 0
    best_state = None

    patience = int(getattr(args, 'patience', 300))
    stale = 0
    epochs_run = 0

    print('Start training...')
    print(f'Device: {ctx.device}')
    print(f'Train size: {len(index_train)}')
    print(f'Val size: {len(index_validation)}')
    print(f'[EarlyStop] patience = {patience}'
          f'{" (disabled, run all maxiters)" if patience <= 0 else " (stop when no improvement)"}')
    print(f'[Loss] synergy BCEWithLogits + alpha x single-drug regression loss, alpha={alpha}')
    print('-' * 80)

    for epoch in range(args.maxiters):
        epochs_run = epoch + 1
        _need = (epoch % 100 == 0)
        train_metric, train_loss = train(ctx, need_metric=_need)
        val_metric, val_loss, _ = test(ctx)

        if epoch % 100 == 0:
            print(f'Epoch: {epoch:05d}')
            _tm = (train_metric if train_metric is not None
                   else [float('nan')] * 3)
            print(f'  Train - Loss: {train_loss:.6f} AUPR: {_tm[0]:.6f}, '
                  f'AUC: {_tm[1]:.6f}, F1: {_tm[2]:.6f}')
            print(f'  Val   - Loss: {val_loss:.6f}, AUPR: {val_metric[0]:.6f}, '
                  f'AUC: {val_metric[1]:.6f}, F1: {val_metric[2]:.6f}')
            print('-' * 80, flush=True)


        aupr = float(val_metric[0])
        score = aupr if aupr == aupr else -float(val_loss)
        prev = float(best_metric[0])
        improved = (prev != prev) or (score > prev)
        if improved:
            best_metric = [float(v) for v in val_metric]
            best_epoch = epoch
            stale = 0
            best_state = {
                name: value.detach().clone()
                for name, value in ctx.model.state_dict().items()
            }
        else:
            stale += 1
            if patience > 0 and stale >= patience:
                print('-' * 80)
                print(f'[EarlyStop] validation AUPR has not improved for {stale} epochs; '
                      f'stopping early at epoch {epoch:05d}, '
                      f'best epoch {best_epoch:05d} (AUPR={best_metric[0]:.6f}).')
                break

    print('=' * 80)
    print(f'Training finished: ran {epochs_run}/{args.maxiters} epochs. Best validation result:')
    print(f'Epoch: {best_epoch:05d}, AUPR: {best_metric[0]:.6f}, '
          f'AUC: {best_metric[1]:.6f}, F1: {best_metric[2]:.6f}')
    print('=' * 80)
    if best_state is not None:
        ctx.model.load_state_dict(best_state)

    return ctx.model, ctx.drug_set, ctx.cline_set, synergy_graph
