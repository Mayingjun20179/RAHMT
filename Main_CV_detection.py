import argparse
import os
import sys
import types

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)

METHOD = 'RAHMT'
DATA_ROOT = './DATA'
DATA_SETS = ['ONEIL', 'ALMANAC']
CVS = ['CV_cell', 'CV_triplet_1', 'CV_drug_combination']
MT_ARITY = 4
PR_ARITY = {'reg': 2, 'cls': 2}
SEED = 0
DEVICE = None

_LOAD_MOD = [None]


class _Any(object):
    def __call__(self, *a, **k):
        return _Any()

    def __getattr__(self, name):
        return _Any()


def _model_train(*a, **k):
    return tuple(_Any() for _ in range(MT_ARITY))


def _install_fake_model_modules():
    for name in ('Model_Train_Set', 'Model_Train_Set_classify'):
        fake = types.ModuleType(name)
        fake.model_train = _model_train
        fake.predict_pair = lambda *a, **k: (None, None)

        def _ga(nm):
            return _Any()
        fake.__getattr__ = _ga
        sys.modules[name] = fake


def _patch(mod, pr_arity):
    def _predict(self_, *a, **k):
        idx = a[-1] if a else None
        n = int(idx.shape[0]) if hasattr(idx, 'shape') else 0
        z = torch.zeros(n, dtype=torch.float32)
        if pr_arity <= 1:
            return z
        return (z,) + (None,) * (pr_arity - 1)

    mod.Experiments._predict_model = _predict

    def _zero3(*a, **k):
        return (torch.tensor(0.0), torch.tensor(0.0), torch.tensor(0.0))

    for nm in ('regression_metric_gpu', 'classification_metric_gpu'):
        if hasattr(mod, nm):
            setattr(mod, nm, _zero3)
    for nm in ('_single_reconstruction_metric', '_single_metric'):
        if hasattr(mod.Experiments, nm):
            setattr(mod.Experiments, nm,
                    staticmethod(lambda *a, **k: [0.0, 0.0, 0.0]))


def _load_data(root_d):
    mod = _LOAD_MOD[0]
    for fn in ('load_or_build_ghw', 'load_or_build'):
        if hasattr(mod, fn):
            return getattr(mod, fn)(root_d)
    from importlib import import_module
    for pkg in ('DATA',):
        try:
            m = import_module(pkg + '.Get_data')
            return m.GetData(root_d)
        except Exception:
            continue
    raise RuntimeError('No data loading entry found')


class _ArgsProxy(object):

    def __init__(self, ns):
        object.__setattr__(self, '_ns', ns)

    def __getattr__(self, k):
        ns = object.__getattribute__(self, '_ns')
        if hasattr(ns, k):
            return getattr(ns, k)
        if k in ('device',):
            return 'cpu'
        if k in ('model_name',):
            return METHOD
        return 0

    def __setattr__(self, k, v):
        setattr(object.__getattribute__(self, '_ns'), k, v)


def _main_literal_overrides(mod):
    import ast
    import inspect
    try:
        src = inspect.getsource(mod)
    except Exception:
        return {}
    out = {}
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            t = node.targets[0]
            if (isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name)
                    and t.value.id == 'args'):
                try:
                    out[t.attr] = ast.literal_eval(node.value)
                except Exception:
                    pass
    return out


def _make_args(mod):
    for fn in ('parse', 'parse_classify'):
        if hasattr(mod, fn):
            return getattr(mod, fn)()
    for pkg in ('utils_classify', 'utils'):
        try:
            m = __import__(pkg)
        except Exception:
            continue
        for fn in ('parse_classify', 'parse'):
            if hasattr(m, fn):
                return getattr(m, fn)()
    raise RuntimeError('Argument parser not found (parse / parse_classify)')


def run(mode):
    name = 'Main_CV' if mode == 'reg' else 'Main_CV_classify'
    out_root = ('Result_detection' if mode == 'reg'
                else 'Result_classify_detection')
    _install_fake_model_modules()
    sys.modules.pop(name, None)
    mod = __import__(name)
    _LOAD_MOD[0] = mod
    _patch(mod, PR_ARITY[mode])


    _argv = sys.argv[:]
    sys.argv = [sys.argv[0]]
    try:
        args = _make_args(mod)
    finally:
        sys.argv = _argv
    for _k, _v in _main_literal_overrides(mod).items():
        setattr(args, _k, _v)
    args.device = DEVICE or os.environ.get('HYPERSYNER_DEVICE', 'cuda')
    args = _ArgsProxy(args)

    setattr(mod, 'args', args)

    print('=' * 74)
    print('%s fold-split detection (%s)  data root: %s' % (METHOD, name, DATA_ROOT))
    print('=' * 74, flush=True)

    for ds in DATA_SETS:
        data = _load_data(os.path.join(DATA_ROOT, ds))
        print('[%s] data ready  mask=%d' % (ds, int(data.synergy_mask.sum())),
              flush=True)
        for cv in CVS:
            if hasattr(mod, 'set_seed_all'):
                mod.set_seed_all(SEED)
            exp = mod.Experiments(data, model_name=METHOD)
            res, pre = getattr(exp, cv)(args)
            if pre is None or len(pre) == 0:
                print('  [SKIP] %s %s' % (cv, ds), flush=True)
                continue
            pre = pre.copy()
            pre['pre_label'] = 0.0
            out_dir = os.path.join(out_root, 'pre_tru_%s' % cv)
            os.makedirs(out_dir, exist_ok=True)
            rel = os.path.join(out_root, 'pre_tru_%s' % cv, ds + '.txt')
            pre.to_csv(rel, sep='\t', index=False)
            print('  [Write] %-46s %s rows' % (rel, format(len(pre), ',')),
                  flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=METHOD + ' fold-split detection')
    ap.add_argument('--mode', choices=['reg', 'cls'], default=None)
    ap.add_argument('--device', default=None,
                    help='device to use; defaults to HYPERSYNER_DEVICE / cuda')
    ap.add_argument('--datasets', default=None,
                    help='comma-separated datasets, e.g. ONEIL,ALMANAC; default all')
    _a = ap.parse_args()
    if _a.device:
        globals()['DEVICE'] = _a.device
    if _a.datasets:
        DATA_SETS[:] = [x.strip().upper() for x in _a.datasets.split(',')]
    for _m in ([_a.mode] if _a.mode else ['reg', 'cls']):
        run(_m)
