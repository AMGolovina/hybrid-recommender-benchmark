"""Сравнение коллаборативных и контентных рекомендаций."""

import argparse
import json
from pathlib import Path
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix, issparse
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from huggingface_hub import hf_hub_download

SEED = 42
TOP_K = 10
SUBSAMPLE = 'up0.001_ip0.001'
VK_REVISION = '084a18386e149a454dd6dbe0123478e75c6b09ce'
ML_REVISION = 'dc3700d1f4cb1b926f10e96f8a15a70d47861008'
ALPHAS = (0.25, 0.5, 0.7, 0.9)
COLUMNS = ['user_id', 'item_id', 'timespent', 'like', 'dislike', 'share',
           'bookmark', 'click_on_author', 'open_comments']


def download_data(data_dir, dataset, weeks):
    if dataset == 'vk':
        base = f'subsamples/{SUBSAMPLE}'
        paths = [f'{base}/train/week_{i:02}.parquet' for i in range(weeks)]
        paths += [f'{base}/validation/week_25.parquet', f'{base}/test/week_26.parquet',
                  'metadata/items_metadata.parquet', 'metadata/item_embeddings.npz']
        for path in paths:
            if not (data_dir / path).is_file():
                print('Downloading', path, flush=True)
                hf_hub_download('deepvk/VK-LSVD', repo_type='dataset', revision=VK_REVISION,
                                filename=path, local_dir=data_dir)
    else:
        import urllib.request
        folder = data_dir / 'ml1m'
        folder.mkdir(parents=True, exist_ok=True)
        base = f'https://raw.githubusercontent.com/giuspillo/urecjpq/{ML_REVISION}/MMRec/data/ml1m'
        for name in ('ml1m.inter', 'img_feat.npy', 'text_feat.npy'):
            path = folder / name
            if not path.is_file():
                print('Downloading', name, flush=True)
                temporary = path.with_suffix(path.suffix + '.part')
                urllib.request.urlretrieve(f'{base}/{name}', temporary)
                temporary.replace(path)


# Implicit target из первоначального проекта, с исключением явных дизлайков.
def add_target(df):
    target = (df.timespent / 255 + 2 * df.like + 1.5 * df.share +
              1.5 * df.bookmark + df.click_on_author + 0.5 * df.open_comments)
    return df[['user_id', 'item_id']].assign(target=target.where(~df.dislike, 0).astype('float32'))


def load_interactions(data_dir, dataset, weeks):
    if dataset == 'vk':
        base = data_dir / 'subsamples' / SUBSAMPLE
        train = pd.concat([add_target(pd.read_parquet(base / 'train' / f'week_{i:02}.parquet',
                                                     columns=COLUMNS)) for i in range(weeks)], ignore_index=True)
        val = add_target(pd.read_parquet(base / 'validation/week_25.parquet', columns=COLUMNS))
        test = add_target(pd.read_parquet(base / 'test/week_26.parquet', columns=COLUMNS))
    else:
        df = pd.read_csv(data_dir / 'ml1m/ml1m.inter', sep='\t')
        if not set(df.x_label.unique()) <= {0, 1, 2} or not set(df.rating.unique()) <= {0, 1}:
            raise ValueError('Unexpected MovieLens split or labels')
        df = df.rename(columns={'userID': 'user_id', 'itemID': 'item_id', 'rating': 'target'})
        train, val, test = [df.loc[df.x_label == i, ['user_id', 'item_id', 'target']].copy()
                            for i in range(3)]
    return train, val, test


def prepare_matrix(train, val, test, max_users, seed):
    # Случайная воспроизводимая выборка по обучающей истории, без отбора по будущим метрикам.
    counts = train.loc[train.target > 0].groupby('user_id').size()
    eligible = np.sort(counts[counts >= 2].index.to_numpy())
    if len(eligible) < 2:
        raise ValueError('Not enough users with positive training feedback')
    users = np.sort(np.random.default_rng(seed).choice(eligible, min(max_users, len(eligible)), replace=False))
    train = train[train.user_id.isin(users)]
    val = val[val.user_id.isin(users)]
    test = test[test.user_id.isin(users)]
    items = np.sort(train.item_id.unique())
    user_idx = pd.Index(users)
    item_idx = pd.Index(items)

    def indexed(df):
        u = user_idx.get_indexer(df.user_id)
        i = item_idx.get_indexer(df.item_id)
        return u, i

    u, i = indexed(train)
    positive = train.target.to_numpy() > 0
    X = csr_matrix((train.target.to_numpy()[positive].astype('float32'), (u[positive], i[positive])),
                   shape=(len(users), len(items)))
    seen = csr_matrix((np.ones(len(u), dtype=bool), (u, i)), shape=X.shape)

    def ground_truth(df):
        u, i = indexed(df)
        good = (df.target.to_numpy() > 0) & (i >= 0)
        gt = {j: set() for j in range(len(users))}
        for user, item in zip(u[good], i[good]):
            if not seen[user, item]:
                gt[user].add(item)
        return gt, int((df.target > 0).sum()), int(good.sum())

    val_gt, val_positive, val_catalog = ground_truth(val)
    test_gt, test_positive, test_catalog = ground_truth(test)
    stats = dict(train_rows=len(train), train_positive=int(positive.sum()), users=len(users),
                 items=len(items), train_nnz=X.nnz, validation_rows=len(val), test_rows=len(test),
                 validation_positive=val_positive, test_positive=test_positive,
                 validation_catalog_positive=val_catalog, test_catalog_positive=test_catalog,
                 validation_reachable=sum(map(len, val_gt.values())), test_reachable=sum(map(len, test_gt.values())))
    return X, seen, users, items, val_gt, test_gt, stats


# Потоковое чтение матрицы из NPZ: не загружаем ~2.5 ГБ в оперативную память.
def load_embeddings(path, items):
    with zipfile.ZipFile(path) as archive:
        with archive.open('item_id.npy') as stream:
            ids = np.lib.format.read_array(stream, allow_pickle=False)
        positions = pd.Index(items).get_indexer(ids)
        selected = np.flatnonzero(positions >= 0)
        with archive.open('embedding.npy') as stream:
            version = np.lib.format.read_magic(stream)
            if version == (1, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
            elif version == (2, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
            else:
                raise ValueError(f'Unsupported NPY version: {version}')
            if fortran or shape[0] != len(ids) or len(shape) != 2:
                raise ValueError('Invalid embedding array layout')
            result = np.zeros((len(items), shape[1]), dtype='float32')
            for start in range(0, shape[0], 65536):
                stop = min(start + 65536, shape[0])
                block = np.frombuffer(stream.read((stop-start)*shape[1]*dtype.itemsize), dtype=dtype).reshape(-1, shape[1])
                left, right = np.searchsorted(selected, [start, stop])
                rows = selected[left:right]
                result[positions[rows]] = block[rows-start]
    return result


def load_features(data_dir, dataset, items):
    if dataset == 'ml1m':
        text = np.load(data_dir / 'ml1m/text_feat.npy', mmap_mode='r')[items].astype('float32')
        image = np.load(data_dir / 'ml1m/img_feat.npy', mmap_mode='r')[items].astype('float32')
        return {'text': normalize(text), 'visual': normalize(image),
                'multimodal': normalize(np.hstack([normalize(text), normalize(image)]))}
    emb = load_embeddings(data_dir / 'metadata/item_embeddings.npz', items)
    if not np.any(emb):
        raise ValueError('No VK content vectors matched item IDs')
    metadata = pq.read_table(data_dir / 'metadata/items_metadata.parquet',
                             columns=['item_id', 'author_id', 'duration'],
                             filters=[('item_id', 'in', items.tolist())]).to_pandas().set_index('item_id').reindex(items)
    authors = pd.Categorical(metadata.author_id).codes
    rows = np.flatnonzero(authors >= 0)
    author = csr_matrix((np.ones(len(rows), dtype='float32'), (rows, authors[rows])),
                        shape=(len(items), max(1, int(authors.max())+1)))
    duration = metadata.duration.to_numpy(dtype='float32')
    # Интервалы длительности роликов как отдельный структурный контентный сигнал.
    valid = np.isfinite(duration)
    bins = np.digitize(duration[valid], [5, 10, 20, 30, 45, 60, 90, 120])
    duration_emb = csr_matrix((np.ones(valid.sum(), dtype='float32'), (np.flatnonzero(valid), bins)),
                              shape=(len(items), 9))
    return {**{f'content_{dim}': normalize(emb[:, :dim]) for dim in (16, 32, 64)},
            'author': author, 'duration': duration_emb}


def limited_history(X, count, seed):
    rng = np.random.default_rng(seed)
    rows, cols, values = [], [], []
    for u in range(X.shape[0]):
        start, end = X.indptr[u:u+2]
        positions = np.arange(start, end)
        if len(positions) > count:
            positions = rng.choice(positions, count, replace=False)
        rows.extend([u]*len(positions))
        cols.extend(X.indices[positions]); values.extend(X.data[positions])
    return csr_matrix((np.asarray(values, dtype='float32'), (rows, cols)), shape=X.shape)


def as_dense(matrix):
    return matrix.toarray() if issparse(matrix) else np.asarray(matrix)


def normalize_scores(scores, seen):
    # Приводим разные шкалы CF и CB к [0,1] по доступным кандидатам пользователя.
    scores = np.asarray(scores, dtype='float32').copy()
    for u in range(scores.shape[0]):
        observed = seen.indices[seen.indptr[u]:seen.indptr[u+1]]
        row = scores[u]
        row[observed] = np.nan
        if np.isfinite(row).any():
            low, high = np.nanmin(row), np.nanmax(row)
            row[:] = (row-low)/(high-low) if high > low else 0
        else:
            row[:] = 0
        row[observed] = -np.inf
    return scores


def top_items(scores, k=TOP_K):
    valid = np.flatnonzero(np.isfinite(scores))
    if len(valid) > k:
        threshold = np.partition(scores[valid], -k)[-k]
        high = valid[scores[valid] > threshold]
        equal = valid[scores[valid] == threshold]
        valid = np.concatenate([high, equal[:k-len(high)]])
    return valid[np.lexsort((valid, -scores[valid]))]


def evaluate_model(scores, gt, users, dataset, scenario, model, split, alpha=None):
    rows = []
    discounts = 1 / np.log2(np.arange(TOP_K) + 2)
    for u, relevant in gt.items():
        if not relevant:
            continue
        rec = top_items(scores[u])
        hits = np.array([i in relevant for i in rec], dtype=bool)
        count = hits.sum()
        rows.append(dict(dataset=dataset, scenario=scenario, model=model, split=split,
                         user_id=int(users[u]), alpha=alpha, precision=count/TOP_K,
                         recall=count/len(relevant), ndcg=discounts[:len(hits)][hits].sum()/discounts[:min(len(relevant), TOP_K)].sum(),
                         hit_rate=float(count > 0), recommended_items=' '.join(map(str, rec))))
    return rows


def train_models(X, seen, features, val, test, users, dataset, scenario, seed):
    if not any(val.values()) or not any(test.values()):
        raise ValueError('No reachable evaluation positives in validation or test')
    n_users, n_items = X.shape
    pop = np.broadcast_to(np.asarray(X.sum(axis=0)), X.shape)
    Z = normalize(X, axis=0)
    # (X @ Z.T) @ Z = X @ (Z.T @ Z), без материализации item-item матрицы.
    item_cf = as_dense((X @ Z.T) @ Z)
    svd = TruncatedSVD(n_components=min(32, n_users-1, n_items-1), random_state=seed)
    user_factors = svd.fit_transform(X)
    bases = {'popularity': normalize_scores(pop, seen), 'item_cf': normalize_scores(item_cf, seen),
             'svd': normalize_scores(user_factors @ svd.components_, seen)}
    del item_cf
    results, tuning = [], []

    def evaluate(name, scores, alpha=None):
        for split, gt in [('validation', val), ('test', test)]:
            results.extend(evaluate_model(scores, gt, users, dataset, scenario, name, split, alpha))

    for name, scores in bases.items():
        evaluate(name, scores)
    feature_scores = {}
    for name, emb in features.items():
        # Профиль = взвешенное среднее нормализованных векторов взаимодействий.
        profiles = normalize(X @ emb)
        cb = normalize_scores(as_dense(profiles @ emb.T), seen)
        feature_scores[name] = cb
    if dataset == 'vk':
        feature_scores['metadata'] = (feature_scores['author'] + feature_scores['duration']) / 2
        feature_scores['all_content'] = (feature_scores['metadata'] + feature_scores['content_64']) / 2
    for name, scores in feature_scores.items():
        evaluate(f'cb_{name}', scores)
        for cf in ('item_cf', 'svd'):
            model = f'{cf}+{name}'
            best_alpha, best_value = None, -1.0
            for alpha in ALPHAS:
                blended = alpha*bases[cf]+(1-alpha)*scores
                rows = evaluate_model(blended, val, users, dataset, scenario, model, 'validation', alpha)
                value = float(np.mean([r['ndcg'] for r in rows]))
                tuning.append(dict(dataset=dataset, scenario=scenario, model=model, alpha=alpha, validation_ndcg=value))
                if value > best_value:
                    best_alpha, best_value = alpha, value
            evaluate(model, best_alpha*bases[cf]+(1-best_alpha)*scores, best_alpha)
    return results, tuning


def save_results(results, tuning, stats, output, seed):
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(results)
    metrics = ['precision', 'recall', 'ndcg', 'hit_rate']
    keys = ['dataset', 'scenario', 'model', 'split']
    summary = frame.groupby(keys, sort=False).agg(
        users=('user_id', 'size'), alpha=('alpha', 'first'), **{m:(m,'mean') for m in metrics},
        ndcg_sd=('ndcg','std')).reset_index()
    # Каталожное покрытие среди пользователей с достижимым релевантным объектом.
    coverage = frame.groupby(keys, sort=False).recommended_items.agg(lambda s: len(set(' '.join(s).split()))).reset_index(name='unique_recommended')
    summary = summary.merge(coverage, on=keys)
    summary['coverage'] = summary.unique_recommended / stats['items']
    summary['ndcg_ci95_halfwidth'] = 1.96 * summary.ndcg_sd / np.sqrt(summary.users)
    summary = summary.rename(columns={m:f'{m}@10' for m in metrics})
    summary.to_csv(output/'summary_metrics.csv', index=False)
    frame.drop(columns='recommended_items').to_csv(output/'user_level_metrics.csv', index=False)
    pd.DataFrame(tuning).to_csv(output/'alpha_tuning.csv', index=False)
    # Парные сравнения гибридов с тем же CF на одних и тех же тестовых пользователях.
    rng = np.random.default_rng(seed)
    differences = []
    for scenario, group in frame[frame.split == 'test'].groupby('scenario'):
        wide = group.pivot(index='user_id', columns='model', values='ndcg')
        for model in wide.columns:
            if '+' not in model:
                continue
            baseline = model.split('+', 1)[0]
            delta = (wide[model] - wide[baseline]).dropna().to_numpy()
            bootstrap = delta[rng.integers(0, len(delta), size=(1000, len(delta)))].mean(axis=1)
            lower, upper = np.percentile(bootstrap, [2.5, 97.5])
            differences.append(dict(scenario=scenario, model=model, baseline=baseline, users=len(delta),
                                    delta_ndcg=delta.mean(), ci95_low=lower, ci95_high=upper))
    pd.DataFrame(differences).to_csv(output/'paired_deltas.csv', index=False)
    (output/'experiment.json').write_text(json.dumps({**stats, 'seed':seed, 'k':TOP_K, 'alpha_grid':ALPHAS}, indent=2), encoding='utf-8')
    test = summary[summary.split=='test']
    for scenario, table in test.groupby('scenario'):
        table = table.sort_values('ndcg@10')
        fig, ax = plt.subplots(figsize=(9, max(5, .31*len(table))))
        ax.barh(table.model, table['ndcg@10'], color=['#4175ac' if '+' not in m else '#2a9d8f' for m in table.model])
        ax.set_xlabel('NDCG@10'); ax.set_title(f'{stats["dataset"]}: {scenario}')
        fig.tight_layout(); fig.savefig(output/f'ndcg_{scenario}.png', dpi=160); plt.close(fig)
    print(test.sort_values(['scenario','ndcg@10'], ascending=[True,False])[['scenario','model','alpha','ndcg@10','recall@10']].to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['vk','ml1m','both'], default='both')
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, default=Path('output'))
    parser.add_argument('--weeks', type=int, default=10, choices=range(1,26), metavar='1..25')
    parser.add_argument('--max-users', type=int, default=500)
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--history', type=int, default=5)
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    if args.max_users < 2 or args.history < 1:
        parser.error('max-users >= 2 and history >= 1 required')
    for dataset in ('vk','ml1m') if args.dataset=='both' else (args.dataset,):
        print('Dataset:', dataset, flush=True)
        if not args.offline:
            download_data(args.data_dir, dataset, args.weeks)
        train, val, test = load_interactions(args.data_dir, dataset, args.weeks)
        X, seen, users, items, val_gt, test_gt, stats = prepare_matrix(train,val,test,args.max_users,args.seed)
        del train, val, test
        print('Training matrix:', X.shape, 'nnz:', X.nnz, flush=True)
        features = load_features(args.data_dir,dataset,items)
        results, tuning = [], []
        for scenario, matrix in [('full',X), (f'history_{args.history}',limited_history(X,args.history,args.seed))]:
            print('Scenario:',scenario,flush=True)
            rows, alphas = train_models(matrix,seen,features,val_gt,test_gt,users,dataset,scenario,args.seed)
            results.extend(rows); tuning.extend(alphas)
        stats.update(dataset=dataset, train_weeks=args.weeks if dataset=='vk' else None,
                     limited_history=args.history, history_nnz=limited_history(X,args.history,args.seed).nnz,
                     feature_coverage={name:float(np.mean(np.asarray(emb.getnnz(axis=1)>0 if issparse(emb) else np.linalg.norm(emb,axis=1)>0))) for name,emb in features.items()},
                     source_revision=VK_REVISION if dataset=='vk' else ML_REVISION)
        save_results(results,tuning,stats,args.output/dataset,args.seed)


if __name__ == '__main__':
    main()
