"""Copy the per-epoch logs of every finished run into results/logs/ so they can be committed.

  python tools/export_logs.py                 # zero-shot/checkpoints -> results/logs
  python tools/summarize_zsl.py --root results/logs   # rebuild the results table from them

Only log_train.txt and arguments.json are copied (no model weights), plus train_progress.txt
(training loss and accuracy per epoch, taken from the console log in logs/), and only for runs that
summarize_zsl.py would count: a config named in configs_zsl.json that logged all its epochs.
The folder layout is kept (<dataset>/<arch>/<config>/run_<n>/), so the summarizer reads
results/logs exactly as it reads zero-shot/checkpoints.
"""
import argparse
import glob
import json
import os
import re
import shutil

from summarize_zsl import parse


TQDM = re.compile(r'train: 100%.*?(emb_loss=[0-9.e-]+, loss=[0-9.e-]+, top1=[0-9.]+)')


def train_progress(path):
    """The last tqdm postfix of each training epoch in a run's console log (logs/<cfg>-seed<k>.out)."""
    text = open(path, encoding='utf8', errors='replace').read().replace('\r', '\n')
    out, last = [], None
    for line in text.split('\n'):
        m = TQDM.search(line)
        if m:
            last = m.group(1).replace(',', '')
        elif 'REPL epoch=' in line and last:
            out.append(last)
            last = None
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', default='zero-shot/checkpoints')
    ap.add_argument('--dst', default='results/logs')
    ap.add_argument('--configs-file', default='configs_zsl.json')
    ap.add_argument('--stdout-dir', default='logs', help='console logs written by run_zsl.py')
    args = ap.parse_args()
    with open(args.configs_file) as f:
        known = {k for k in json.load(f) if not k.startswith('_')}

    n = skipped = 0
    for log in sorted(glob.glob(os.path.join(args.src, '*', '*', '*', 'run_*', 'log_train.txt'))):
        run_dir = os.path.dirname(log)
        with open(os.path.join(run_dir, 'arguments.json')) as f:
            a = dict(json.load(f))
        rows = parse(log)
        if a['config_name'] not in known or len(rows) < a['epochs']:
            skipped += 1
            continue
        out = os.path.join(args.dst, os.path.relpath(run_dir, args.src))
        os.makedirs(out, exist_ok=True)
        for name in ('log_train.txt', 'arguments.json'):
            shutil.copyfile(os.path.join(run_dir, name), os.path.join(out, name))
        stdout = os.path.join(args.stdout_dir, f"{a['config_name']}-seed{a.get('seed', 0)}.out")
        if os.path.exists(stdout):
            progress = train_progress(stdout)
            if len(progress) == a['epochs'] and parse(stdout) == rows:  # console log is this run's
                with open(os.path.join(out, 'train_progress.txt'), 'w', encoding='utf8') as f:
                    f.write('# end-of-epoch training averages (classification + beta * embedding loss,\n'
                            '# embedding loss, running top-1 on the seen training classes)\n')
                    f.writelines(f'epoch={e} {p}\n' for e, p in enumerate(progress))
        n += 1
    print(f'exported {n} finished runs to {args.dst}; skipped {skipped} unfinished or ad-hoc runs')


if __name__ == '__main__':
    main()
