import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from main import load_embeddings, normalize_scores, prepare_matrix, top_items


class RecommendationTests(unittest.TestCase):
    def test_seen_items_never_returned_when_catalog_is_small(self):
        scores = np.array([[100, 1, 2]], dtype='float32')
        seen = csr_matrix([[True, False, False]])
        actual = top_items(normalize_scores(scores, seen)[0], k=10)
        self.assertEqual(actual.tolist(), [2, 1])

    def test_ties_are_deterministic(self):
        self.assertEqual(top_items(np.ones(20), 3).tolist(), [0, 1, 2])

    def test_embedding_alignment_and_missing_item(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'emb.npz'
            np.savez_compressed(path, item_id=np.array([9, 4, 7]),
                                embedding=np.array([[1, 2], [3, 4], [5, 6]], dtype='float16'))
            actual = load_embeddings(path, np.array([4, 8, 9]))
        np.testing.assert_array_equal(actual, [[3, 4], [0, 0], [1, 2]])

    def test_ground_truth_excludes_seen_and_out_of_catalog(self):
        train = pd.DataFrame({'user_id':[1,1,2,2], 'item_id':[10,11,12,13], 'target':[1,1,1,1]})
        test = pd.DataFrame({'user_id':[1,1,1,1], 'item_id':[10,12,14,13], 'target':[1,1,1,0]})
        X, seen, users, items, val, gt, stats = prepare_matrix(train,test,test,2,42)
        self.assertEqual(gt[0], {2})
        self.assertEqual(stats['test_positive'], 3)
        self.assertEqual(stats['test_reachable'], 1)


if __name__ == '__main__':
    unittest.main()
