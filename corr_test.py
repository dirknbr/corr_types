
import unittest
import corr
import numpy as np

class TestCorrelationMetrics(unittest.TestCase):
  def test_cat_cat(self):
    x_cat = [1, 2, 3, 2]
    x_cat2 = [1, 2, 3, 3]
    self.assertGreater(corr.cramer_v(x_cat, x_cat2), .79)
    self.assertEqual(corr.cramer_v(x_cat, x_cat), 1)
    self.assertEqual(corr.cramer_v(x_cat, x_cat2), corr.cramer_v(x_cat2, x_cat)) # symmetric
    self.assertGreater(corr.theils_u(x_cat, x_cat2), .66)
    self.assertEqual(corr.theils_u(x_cat, x_cat), 1)

  def test_bin_cont(self):
    x_bin = [1, 0, 1, 0]
    x_cont = [2, 0, 2, .5]
    self.assertGreater(corr.pointbiserial(x_bin, x_cont), .98)

  def test_cat_cont(self):
    x_cat = [1, 2, 3, 2]
    x_cont = np.array([1, 2, 3, 2.1])
    self.assertGreater(corr.correlation_ratio(x_cat, x_cont), .99)

  def test_cont_cont(self):
    x_cont = np.array([1, 2, 3, 2.1])
    self.assertEqual(corr.spearman_corr(x_cont, x_cont), 1)
    self.assertEqual(corr.spearman_corr(x_cont, -x_cont), -1)

  def test_theils_u_asymmetry(self):
    x = ['a', 'a', 'b', 'b', 'c', 'c']
    y = [1, 1, 1, 1, 2, 2]
    # x predicts y perfectly
    self.assertEqual(corr.theils_u(y, x), 1.0)
    # y does not predict x perfectly
    self.assertLess(corr.theils_u(x, y), 1.0)

  def test_kruskal(self):
    np.random.seed(88)
    x = np.random.choice(['a', 'b', 'c'], 20)
    y = np.random.normal(0, 1, 20)
    h, pval = corr.get_kruskal(x, y)
    self.assertGreater(pval, .05)

  def test_get_type(self):
    self.assertEqual(corr.get_type([1, 2, 2.5]), 'continuous')
    self.assertEqual(corr.get_type([1, 0, 1]), 'binary')
    self.assertEqual(corr.get_type(['a', 'b', 'c']), 'categorical')

  def test_regress(self):
    x_cat = [1, 0, 2, 0, 1, 2, 0, 1, 0, 2, 0]
    y_bin = [1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0]
    np.random.seed(88)
    y_cont = np.array(y_bin) + np.random.uniform(0, .1, len(y_bin))
    auc = corr.regress(x_cat, y_bin)
    self.assertEqual(auc, 1)
    r2 = corr.regress(x_cat, y_cont)
    self.assertGreater(r2, .9)
    r2 = corr.regress(y_bin, y_cont)
    self.assertGreater(r2, .9)
 

if __name__ == '__main__':
  unittest.main()