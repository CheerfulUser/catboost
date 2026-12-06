#!/usr/bin/env python3
"""
Train a multiclass model with high-cardinality categorical features and record the model,
its predictions, wall time and peak resident memory, or compare two such recordings.

    compare_ctr_storage.py train --out DIR [--rows N --classes K --cat-features C --cardinality V
                                            --iterations I --depth D --threads T --used-ram-limit X]
    compare_ctr_storage.py compare DIR_A DIR_B

Two builds of CatBoost that differ only in how online CTR columns are stored must produce
identical predictions for the same data and parameters; `compare` checks that bit for bit.
"""

import argparse
import json
import os
import resource
import sys
import time

import numpy as np
import pandas as pd


def make_data(rows, classes, cat_features, cardinality, numeric_features, seed):
    rng = np.random.default_rng(seed)
    data = {}
    codes = []
    for i in range(cat_features):
        # skewed frequencies so that leaves differ in size, as in real categorical data
        probabilities = 1.0 / np.arange(1, cardinality + 1)
        probabilities /= probabilities.sum()
        code = rng.choice(cardinality, size=rows, p=probabilities)
        codes.append(code)
        data['cat%d' % i] = np.char.add('v', code.astype(str))
    for i in range(numeric_features):
        data['num%d' % i] = rng.normal(size=rows).astype(np.float32)
    frame = pd.DataFrame(data)
    # the label depends on the first two categorical features, so that their CTRs carry signal
    signal = codes[0] * 7 + (codes[1] if cat_features > 1 else 0) * 3
    noise = rng.integers(0, classes, size=rows)
    label = (signal + noise) % classes
    return frame, label


def peak_rss_bytes():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == 'darwin':
        return int(rss)
    return int(rss) * 1024


def train(args):
    from catboost import CatBoostClassifier, Pool

    cat_names = ['cat%d' % i for i in range(args.cat_features)]
    learn_x, learn_y = make_data(args.rows, args.classes, args.cat_features, args.cardinality, args.numeric_features, seed=1)
    test_x, test_y = make_data(args.rows // 10, args.classes, args.cat_features, args.cardinality, args.numeric_features, seed=2)
    learn_pool = Pool(learn_x, learn_y, cat_features=cat_names)
    test_pool = Pool(test_x, test_y, cat_features=cat_names)

    params = dict(
        loss_function='MultiClass',
        iterations=args.iterations,
        depth=args.depth,
        learning_rate=0.1,
        random_seed=0,
        thread_count=args.threads,
        boosting_type='Plain',
        allow_writing_files=False,
        verbose=max(1, args.iterations // 10),
    )
    if args.used_ram_limit:
        params['used_ram_limit'] = args.used_ram_limit
    if args.max_ctr_complexity is not None:
        params['max_ctr_complexity'] = args.max_ctr_complexity
    if args.extra_params:
        params.update(json.loads(args.extra_params))

    rss_before = peak_rss_bytes()
    started = time.time()
    model = CatBoostClassifier(**params)
    model.fit(learn_pool, eval_set=test_pool)
    elapsed = time.time() - started

    os.makedirs(args.out, exist_ok=True)
    model.save_model(os.path.join(args.out, 'model.cbm'))
    learn_raw = model.predict(learn_x.iloc[:5000], prediction_type='RawFormulaVal')
    test_raw = model.predict(test_x, prediction_type='RawFormulaVal')
    np.save(os.path.join(args.out, 'learn_raw.npy'), learn_raw)
    np.save(os.path.join(args.out, 'test_raw.npy'), test_raw)
    info = dict(
        rows=args.rows,
        classes=args.classes,
        cat_features=args.cat_features,
        cardinality=args.cardinality,
        params=params,
        tree_count=model.tree_count_,
        train_seconds=elapsed,
        peak_rss_gb=peak_rss_bytes() / 2 ** 30,
        rss_before_train_gb=rss_before / 2 ** 30,
    )
    with open(os.path.join(args.out, 'info.json'), 'w') as out:
        json.dump(info, out, indent=2)
    print(json.dumps(info, indent=2))


def compare(args):
    from catboost import CatBoost

    identical = True
    for name in ['learn_raw.npy', 'test_raw.npy']:
        a = np.load(os.path.join(args.dir_a, name))
        b = np.load(os.path.join(args.dir_b, name))
        same = a.shape == b.shape and np.array_equal(a, b)
        identical &= same
        max_diff = float(np.max(np.abs(a - b))) if a.shape == b.shape else float('nan')
        print('%s: %s (max abs diff %.3g)' % (name, 'identical' if same else 'DIFFERENT', max_diff))

    model_a = CatBoost().load_model(os.path.join(args.dir_a, 'model.cbm'))
    model_b = CatBoost().load_model(os.path.join(args.dir_b, 'model.cbm'))
    leaves_same = np.array_equal(model_a.get_leaf_values(), model_b.get_leaf_values())
    trees_same = model_a.tree_count_ == model_b.tree_count_
    identical &= leaves_same and trees_same
    print('tree count: %d vs %d, leaf values %s' % (
        model_a.tree_count_, model_b.tree_count_, 'identical' if leaves_same else 'DIFFERENT'))

    for label, directory in [('A', args.dir_a), ('B', args.dir_b)]:
        with open(os.path.join(directory, 'info.json')) as src:
            info = json.load(src)
        print('%s: %.1f s, peak RSS %.2f GB (%s)' % (label, info['train_seconds'], info['peak_rss_gb'], directory))
    print('RESULT:', 'IDENTICAL' if identical else 'DIFFERENT')
    return 0 if identical else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)

    train_parser = sub.add_parser('train')
    train_parser.add_argument('--out', required=True)
    train_parser.add_argument('--rows', type=int, default=100000)
    train_parser.add_argument('--classes', type=int, default=50)
    train_parser.add_argument('--cat-features', type=int, default=4)
    train_parser.add_argument('--numeric-features', type=int, default=4)
    train_parser.add_argument('--cardinality', type=int, default=300)
    train_parser.add_argument('--iterations', type=int, default=30)
    train_parser.add_argument('--depth', type=int, default=6)
    train_parser.add_argument('--threads', type=int, default=16)
    train_parser.add_argument('--used-ram-limit', default=None)
    train_parser.add_argument('--max-ctr-complexity', type=int, default=None)
    train_parser.add_argument('--extra-params', default=None, help='JSON with further CatBoost parameters')
    train_parser.set_defaults(func=train)

    compare_parser = sub.add_parser('compare')
    compare_parser.add_argument('dir_a')
    compare_parser.add_argument('dir_b')
    compare_parser.set_defaults(func=compare)

    args = parser.parse_args()
    sys.exit(args.func(args) or 0)


if __name__ == '__main__':
    main()
