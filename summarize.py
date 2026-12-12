"""Summarize saved learning curves and independent test results."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

THRESHOLDS = (50, 80, 90, 95, 99, 100)


def summarize(root: Path, output: Path):
    runs = []
    groups = defaultdict(list)
    fig, ax = plt.subplots(figsize=(10, 6))
    for path in sorted(root.glob('*/learning.csv')):
        with path.open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        x = np.array([int(row['episodes']) for row in rows])
        y = np.array([float(row['win_rate']) for row in rows])
        if len(x) == 0 or np.any(np.diff(x) <= 0):
            raise ValueError(f'Invalid learning curve: {path}')
        config = json.loads((path.parent / 'config.json').read_text())
        entry = {'run': path.parent.name, 'config': config['config'],
                 'seed': config['seed']}
        for threshold in THRESHOLDS:
            hit = x[y >= threshold / 100]
            entry[f'T{threshold}'] = int(hit[0]) if len(hit) else None
        entry['AUC_normalized'] = (float(np.sum(np.diff(x) * (y[:-1] + y[1:]) / 2) / (x[-1] - x[0]))
                                   if len(x) > 1 else None)
        entry['test'] = json.loads((path.parent / 'test.json').read_text())
        runs.append(entry)
        groups[config['config']].append((entry, x, y))
        ax.plot(x, y * 100, label=path.parent.name)
    if not runs:
        raise SystemExit(f'No runs found in {root}')
    output.mkdir(parents=True, exist_ok=True)
    ax.set(xlabel='Training episodes', ylabel='Validation win rate (%)', ylim=(0, 102))
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / 'learning_curves.png', dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 5))
    aggregate = {}
    for name, items in groups.items():
        entries = [item[0] for item in items]
        tests = [e['test'] for e in entries]
        rates = [t['win_rate'] for t in tests]
        stats = {'runs': len(entries), 'wins': sum(t['wins'] for t in tests),
                 'test_games': sum(t['n'] for t in tests), 'mean_win_rate': mean(rates),
                 'sd_win_rate': stdev(rates) if len(rates) > 1 else None}
        for key in ('demo', 'energy', 'talk', 'rest', 'move', 'francesco', 'valeria', 'shared_steps'):
            stats[f'mean_{key}'] = mean(t[key] for t in tests)
        for key in ('loss_crowd', 'loss_energy', 'loss_demo'):
            stats[key] = sum(t[key] for t in tests)
        auc = [e['AUC_normalized'] for e in entries if e['AUC_normalized'] is not None]
        stats['mean_AUC_normalized'] = mean(auc) if auc else None
        for threshold in THRESHOLDS:
            key = f'T{threshold}'
            hits = [e[key] for e in entries if e[key] is not None]
            stats[key] = {'mean': mean(hits) if hits else None, 'reached': len(hits), 'total': len(entries)}
        aggregate[name] = stats
        # Interpolate only inside the shared observation interval.
        start = max(x[0] for _, x, _ in items)
        end = min(x[-1] for _, x, _ in items)
        if end > start:
            grid = np.linspace(start, end, 201)
            curves = np.array([np.interp(grid, x, y) for _, x, y in items]) * 100
            line, = ax.plot(grid, curves.mean(axis=0), label=name)
            if len(items) > 1:
                ax.fill_between(grid, curves.mean(axis=0)-curves.std(axis=0, ddof=1),
                                curves.mean(axis=0)+curves.std(axis=0, ddof=1),
                                color=line.get_color(), alpha=.15)
    ax.set(xlabel='Training episodes', ylabel='Validation win rate (%)', ylim=(0, 102))
    if ax.lines:
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / 'mean_learning_curves.png', dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    names = list(aggregate)
    positions = np.arange(len(names))
    ax.bar(positions-.18, [aggregate[n]['mean_talk'] for n in names], .36, label='Talk')
    ax.bar(positions+.18, [aggregate[n]['mean_rest'] for n in names], .36, label='Rest')
    ax.set(xticks=positions, xticklabels=names, ylabel='Mean count per test game')
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / 'cooperative_behavior.png', dpi=180)
    plt.close(fig)
    result = {'runs': runs, 'by_config': aggregate}
    (output / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', default='results')
    parser.add_argument('--out', default='analysis_results')
    args = parser.parse_args()
    result = summarize(Path(args.results), Path(args.out))
    print(json.dumps(result['by_config'], indent=2))


if __name__ == '__main__':
    main()
