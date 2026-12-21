import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

STEPS = [
    ('Main_CV.py', 'reg', 'Regression (Result/): RMSE / R² / r'),
    ('Main_CV_classify.py', 'cls', 'Classification (Result_classify/): AUPR / AUC / F1'),
]


def main():
    ap = argparse.ArgumentParser(description='RAHMT one-click runner')
    ap.add_argument('--only', choices=['reg', 'cls'], default=None,
                    help='run only one of the scripts')
    ap.add_argument('--dry-run', action='store_true',
                    help='print the commands without executing them')
    args = ap.parse_args()

    todo = [s for s in STEPS if args.only is None or s[1] == args.only]

    print('=' * 78)
    print('RAHMT one-click runner')
    print('  Working dir : %s' % HERE)
    print('  Python      : %s' % sys.executable)
    print('  Plan        : %s' % ' -> '.join(s[0] for s in todo))
    print('=' * 78, flush=True)

    t_all = time.time()
    for idx, (script, _key, desc) in enumerate(todo, 1):
        path = os.path.join(HERE, script)
        print('\n' + '-' * 78)
        print('[%d/%d] %s   %s' % (idx, len(todo), script, desc))
        print('-' * 78, flush=True)

        if not os.path.exists(path):
            print('[SKIP] Script not found: %s' % path, flush=True)
            continue

        cmd = [sys.executable, path]
        print('$ %s' % ' '.join(cmd), flush=True)
        if args.dry_run:
            print('[dry-run] not executed', flush=True)
            continue

        t0 = time.time()
        ret = subprocess.run(cmd, cwd=HERE)
        cost = time.time() - t0
        print('-' * 78)
        print('[DONE] %s  exit code=%d  elapsed %.1f min'
              % (script, ret.returncode, cost / 60), flush=True)

        if ret.returncode != 0:
            print('[ABORT] %s failed; remaining scripts will not run.' % script, flush=True)
            print('Total elapsed %.1f min' % ((time.time() - t_all) / 60))
            sys.exit(ret.returncode)

    print('\n' + '=' * 78)
    print('All finished, total elapsed %.1f min' % ((time.time() - t_all) / 60))
    print('Results: %s' % os.path.join(HERE, 'Result'))
    print('          %s' % os.path.join(HERE, 'Result_classify'))
    print('=' * 78)


if __name__ == '__main__':
    main()
