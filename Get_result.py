import os

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

HERE = os.path.dirname(os.path.abspath(__file__))
REG_DIR = os.path.join(HERE, 'Result')
CLS_DIR = os.path.join(HERE, 'Result_classify')
OUT_PATH = os.path.join(HERE, 'All_result.xlsx')

CV_ORDER = ['CV_cell', 'CV_triplet_1', 'CV_drug_combination']
CV_TITLES = {
    'CV_cell': 'CV_cell (held-out cell lines)',
    'CV_triplet_1': 'CV_triplet_1 (held-out drug pair-cell groups)',
    'CV_drug_combination': 'CV_drug_combination (held-out drug combinations)',
}
DATASET_ORDER = ['ONEIL', 'ALMANAC']


REG_SYNERGY = [('rmse', 'RMSE', True), ('r2', 'R²', False), ('r', 'r', False)]
CLS_SYNERGY = [('aupr', 'AUPR', False), ('auc', 'AUC', False)]
SINGLE_METRICS = [('single_rmse', 'RMSE', True),
                  ('single_r2', 'R²', False),
                  ('single_r', 'r', False)]

SCALE_COLUMNS = ['fold', 'drug_scale', 'cell_scale', 's_drug', 's_cell']


THIN = Side(style='thin', color='B7C4D6')
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
FILL_HEAD = PatternFill('solid', fgColor='D9E2F3')
FILL_WIN = PatternFill('solid', fgColor='FFF2CC')
CENTER = Alignment(horizontal='center', vertical='center', wrap_text=True)
LEFT = Alignment(horizontal='left', vertical='center', wrap_text=True)
NUM_FMT = '0.0000'


def read_result(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as fh:
        lines = [ln for ln in fh.read().strip().split('\n') if ln.strip()]
    if len(lines) < 2:
        return None
    header = [h.strip() for h in lines[0].split('\t')]
    values = [v.strip() for v in lines[1].split('\t')]
    out = {}
    for name, value in zip(header, values):
        try:
            out[name] = float(value)
        except ValueError:
            pass
    return out or None


def read_scale(path):
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, sep='\t')
    if df.empty:
        return None
    for col in SCALE_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    return df[SCALE_COLUMNS]


def _scan(root, want_scale):
    table = {}
    if not os.path.isdir(root):
        return table
    prefix = 'bio_scale_' if want_scale else 'result_'
    for method in sorted(os.listdir(root)):
        mdir = os.path.join(root, method)
        if not os.path.isdir(mdir):
            continue
        for sub in sorted(os.listdir(mdir)):
            if not sub.startswith(prefix):
                continue
            sdir = os.path.join(mdir, sub)
            if not os.path.isdir(sdir):
                continue
            cv = sub[len(prefix):]
            for name in sorted(os.listdir(sdir)):
                if not name.endswith('.txt'):
                    continue
                dataset = name[:-4]
                path = os.path.join(sdir, name)
                obj = read_scale(path) if want_scale else read_result(path)
                if obj is not None:
                    table[(method, cv, dataset)] = obj
    return table


def scan_all():
    reg = _scan(REG_DIR, want_scale=False)
    cls = _scan(CLS_DIR, want_scale=False)
    reg_scale = _scan(REG_DIR, want_scale=True)
    cls_scale = _scan(CLS_DIR, want_scale=True)
    if not (reg or cls or reg_scale or cls_scale):
        raise SystemExit('No result files found under Result / Result_classify')
    return reg, cls, reg_scale, cls_scale


def ordered(present, preferred):
    head = [x for x in preferred if x in present]
    return head + sorted(present - set(head))


def _sort_key(item):
    method, cv, dataset = item
    return (DATASET_ORDER.index(dataset) if dataset in DATASET_ORDER else 9,
            CV_ORDER.index(cv) if cv in CV_ORDER else 9,
            method)


def write_metric_sheet(wb, title, table, synergy, f1_key=None):
    ws = wb.create_sheet(title=title)
    metrics = list(synergy)
    if f1_key:
        metrics.append((f1_key, 'F1', False))
    columns = (['Dataset', 'CV', 'Method']
               + ['Synergy ' + m[1] for m in metrics]
               + ['Single-drug ' + m[1] for m in SINGLE_METRICS])
    keys = [m[0] for m in metrics] + [m[0] for m in SINGLE_METRICS]
    lower = [m[2] for m in metrics] + [m[2] for m in SINGLE_METRICS]

    for j, name in enumerate(columns, start=1):
        c = ws.cell(row=1, column=j, value=name)
        c.font = Font(bold=True, size=10)
        c.fill = FILL_HEAD
        c.alignment = CENTER
        c.border = BORDER

    items = sorted(table.keys(), key=_sort_key)
    row = 2
    col_values = {}
    for key in items:
        method, cv, dataset = key
        values = table[key]
        ws.cell(row=row, column=1, value=dataset).alignment = CENTER
        ws.cell(row=row, column=2, value=CV_TITLES.get(cv, cv)).alignment = CENTER
        ws.cell(row=row, column=3, value=method).alignment = LEFT
        for j, k in enumerate(keys):
            v = values.get(k)
            cell = ws.cell(row=row, column=4 + j,
                           value=None if v is None else round(float(v), 4))
            cell.number_format = NUM_FMT
            cell.alignment = CENTER
            if v is not None:
                col_values.setdefault((dataset, cv, 4 + j), []).append(
                    (float(v), row))
        for j in range(1, 4 + len(keys)):
            ws.cell(row=row, column=j).border = BORDER
            if ws.cell(row=row, column=j).font.size is None:
                ws.cell(row=row, column=j).font = Font(size=10)
        row += 1


    for (_ds, _cv, j), pairs in col_values.items():
        if len(pairs) < 2:
            continue
        is_lower = lower[j - 4]
        best = min(p[0] for p in pairs) if is_lower else max(p[0] for p in pairs)
        for v, r in pairs:
            if abs(v - best) <= 1e-12:
                cell = ws.cell(row=r, column=j)
                cell.font = Font(bold=True, size=10)
                cell.fill = FILL_WIN

    widths = [10, 34, 24] + [10] * len(keys)
    for j, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(j)].width = w
    ws.freeze_panes = 'D2'
    return ws


def write_scale_sheets(wb, reg_scale, cls_scale):

    ws_d = wb.create_sheet(title='Fusion Weights Detail')
    detail_cols = ['Dataset', 'CV', 'Method', 'fold',
                   'drug_scale', 'cell_scale', 's_drug', 's_cell']
    for j, name in enumerate(detail_cols, start=1):
        c = ws_d.cell(row=1, column=j, value=name)
        c.font = Font(bold=True, size=10)
        c.fill = FILL_HEAD
        c.alignment = CENTER
        c.border = BORDER

    row = 2
    for key in sorted(reg_scale.keys(), key=_sort_key):
        method, cv, dataset = key
        df = reg_scale[key]
        for _, rec in df.iterrows():
            ws_d.cell(row=row, column=1, value=dataset).alignment = CENTER
            ws_d.cell(row=row, column=2,
                      value=CV_TITLES.get(cv, cv)).alignment = CENTER
            ws_d.cell(row=row, column=3, value=method).alignment = LEFT
            for j, col in enumerate(SCALE_COLUMNS, start=4):
                v = rec[col]
                cell = ws_d.cell(row=row, column=j,
                                 value=None if pd.isna(v) else round(float(v), 4))
                cell.number_format = NUM_FMT
                cell.alignment = CENTER
            for j in range(1, len(detail_cols) + 1):
                ws_d.cell(row=row, column=j).border = BORDER
                if ws_d.cell(row=row, column=j).font.size is None:
                    ws_d.cell(row=row, column=j).font = Font(size=10)
            row += 1
    for j, w in enumerate([10, 34, 24, 7, 12, 12, 10, 10], start=1):
        ws_d.column_dimensions[get_column_letter(j)].width = w
    ws_d.freeze_panes = 'D2'


    ws = wb.create_sheet(title='Fusion Weights')
    head = ['Task', 'Dataset', 'CV', 'Method', 'Folds',
            's_drug mean', 's_drug std', 's_cell mean', 's_cell std',
            's_drug per fold', 's_cell per fold']
    for j, name in enumerate(head, start=1):
        c = ws.cell(row=1, column=j, value=name)
        c.font = Font(bold=True, size=10)
        c.fill = FILL_HEAD
        c.alignment = CENTER
        c.border = BORDER

    row = 2
    for task, table in (('Regression', reg_scale), ('Classification', cls_scale)):
        for key in sorted(table.keys(), key=_sort_key):
            method, cv, dataset = key
            df = table[key]
            sd = df['s_drug'].dropna().to_numpy(dtype=float)
            sc = df['s_cell'].dropna().to_numpy(dtype=float)
            std_sd = float(np.std(sd, ddof=1)) if sd.size > 1 else float('nan')
            std_sc = float(np.std(sc, ddof=1)) if sc.size > 1 else float('nan')
            vals = [task, dataset, CV_TITLES.get(cv, cv), method, int(len(df)),
                    round(float(sd.mean()), 4) if sd.size else None,
                    None if std_sd != std_sd else round(std_sd, 4),
                    round(float(sc.mean()), 4) if sc.size else None,
                    None if std_sc != std_sc else round(std_sc, 4),
                    ' / '.join('%.4f' % v for v in sd),
                    ' / '.join('%.4f' % v for v in sc)]
            for j, v in enumerate(vals, start=1):
                cell = ws.cell(row=row, column=j, value=v)
                cell.font = Font(size=10)
                cell.border = BORDER
                cell.alignment = LEFT if j in (3, 10, 11) else CENTER
                if isinstance(v, float):
                    cell.number_format = NUM_FMT
            row += 1

    for j, w in enumerate([8, 10, 34, 24, 7, 12, 13, 12, 13, 40, 40], start=1):
        ws.column_dimensions[get_column_letter(j)].width = w
    ws.freeze_panes = 'A2'


def main():
    reg, cls, reg_scale, cls_scale = scan_all()
    wb = Workbook()
    wb.remove(wb.active)

    if reg:
        f1_not_used = True
        write_metric_sheet(wb, 'Regression', reg, REG_SYNERGY)
    if cls:
        has_best = any('best_F1' in v for v in cls.values())
        write_metric_sheet(wb, 'Classification', cls, CLS_SYNERGY,
                           f1_key='best_F1' if has_best else 'f1')
    if reg_scale or cls_scale:
        write_scale_sheets(wb, reg_scale, cls_scale)

    if not wb.sheetnames:
        raise SystemExit('Nothing to write: both Result and Result_classify are empty')
    wb.save(OUT_PATH)

    print('Wrote: %s' % OUT_PATH)
    print('  sheets: %s' % ', '.join(wb.sheetnames))
    print('  Regression entries: %d, classification entries: %d' % (len(reg), len(cls)))
    print('  Weight entries: regression %d / classification %d (5 folds each)'
          % (len(reg_scale), len(cls_scale)))


    for name, table, metrics in (
            ('Regression', reg, [m[0] for m in REG_SYNERGY]),
            ('Classification', cls, [m[0] for m in CLS_SYNERGY])):
        if not table:
            continue
        print('\n[%s]' % name)
        print('  %-8s %-22s %-24s %s' % ('Dataset', 'CV', 'Method',
                                         '  '.join('%-9s' % m for m in metrics)))
        for key in sorted(table.keys(), key=_sort_key):
            method, cv, dataset = key
            vals = table[key]
            print('  %-8s %-22s %-24s %s'
                  % (dataset, cv, method,
                     '  '.join('%-9.4f' % vals.get(m, float('nan')) for m in metrics)))
    for name, table in (('Regression', reg_scale), ('Classification', cls_scale)):
        if not table:
            continue
        print('\n[Fusion weights - %s]' % name)
        for key in sorted(table.keys(), key=_sort_key):
            method, cv, dataset = key
            df = table[key]
            print('  %-8s %-22s s_drug=%.4f±%.4f  s_cell=%.4f±%.4f'
                  % (dataset, cv,
                     df['s_drug'].mean(), df['s_drug'].std(ddof=1),
                     df['s_cell'].mean(), df['s_cell'].std(ddof=1)))


if __name__ == '__main__':
    main()
