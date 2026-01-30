
"""
We will generate 6 correlation metrics
for all variable type combinations (continious, binary, categorical)

"""

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from scipy.stats import pointbiserialr
from scipy.stats import entropy
from scipy.stats import spearmanr



def cramer_v(x, y):
  """Calculates Cramer's V for categorical data."""
  assert len(x) == len(y)
  assert len(set(x)) < len(x)
  assert len(set(y)) < len(y)
  cont_table = pd.crosstab(x, y)
  chi2 = chi2_contingency(cont_table)[0]
  n = len(x)
  phi2 = chi2 / n
  r, k = cont_table.shape
  return np.sqrt(phi2 / min(k - 1, r - 1))

def correlation_ratio(x_cat, y_cont):
  """Calculates the Correlation Ratio (eta) for categorical vs continuous data."""
  assert len(x_cat) == len(y_cont)
  assert len(set(x_cat)) < len(x_cat)
    
  # Calculate global mean
  f_mean = y_cont.mean()
    
  # Calculate weighted sum of squares between groups
  ss_total = ((y_cont - f_mean)**2).sum()
    
  ss_between = 0
  for category in np.unique(x_cat):
    group_data = y_cont[x_cat == category]
    ss_between += len(group_data) * ((group_data.mean() - f_mean)**2)
    
  eta_sq = ss_between / ss_total
  return np.sqrt(eta_sq)

def pointbiserial(x_bin, y_cont):
  """Calculates Point Biserial Correlation for binary vs continuous data."""
  assert len(x_bin) == len(y_cont)
  assert len(set(x_bin)) == 2
  return pointbiserialr(x_bin, y_cont)[0]

def theils_u(x, y):
  """Calculates Theil's U (Uncertainty Coefficient) for categorical data."""
  assert len(x) == len(y)
  assert len(set(x)) < len(x)
  assert len(set(y)) < len(y)

  s_xy = pd.crosstab(x, y)
  total = s_xy.sum().sum()
  
  # H(X)
  h_x = entropy(s_xy.sum(axis=1))
  
  # H(X|Y)
  h_x_y = 0
  for col in s_xy.columns:
    p_y = s_xy[col].sum() / total
    if p_y != 0:
      h_x_y += p_y * entropy(s_xy[col])
      
  if h_x == 0:
    return 0
  return (h_x - h_x_y) / h_x

def spearman_corr(x, y):
  """Calculates Spearman's Rank Correlation for continuous data."""
  assert len(x) == len(y)
  return spearmanr(x, y)[0]

