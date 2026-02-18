
"""
We will generate correlation metrics
for all variable type combinations (continious, binary, categorical)

"""

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from scipy.stats import pointbiserialr
from scipy.stats import entropy
from scipy.stats import spearmanr
from scipy.stats import kruskal
import statsmodels.formula.api as smf
import statsmodels as sm
from sklearn import metrics



def cramer_v(x, y):
  """Calculates Cramer's V for categorical data."""
  assert len(x) == len(y)
  assert get_type(x) == 'categorical'
  assert get_type(y) == 'categorical'
  cont_table = pd.crosstab(x, y)
  chi2 = chi2_contingency(cont_table)[0]
  n = len(x)
  phi2 = chi2 / n
  r, k = cont_table.shape
  return np.sqrt(phi2 / min(k - 1, r - 1))

def correlation_ratio(x_cat, y_cont):
  """Calculates the Correlation Ratio (eta) for categorical vs continuous data."""
  assert len(x_cat) == len(y_cont)
  assert get_type(x_cat) == 'categorical'
  assert get_type(y_cont) == 'continuous'
    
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
  assert get_type(x_bin) == 'binary'
  assert get_type(y_cont) == 'continuous'
  return pointbiserialr(x_bin, y_cont)[0]

def theils_u(x, y):
  """Calculates Theil's U (Uncertainty Coefficient) for categorical data."""
  assert len(x) == len(y)
  assert get_type(x) == 'categorical'
  assert get_type(y) == 'categorical'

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
  assert get_type(x) == 'continuous'
  assert get_type(y) == 'continuous'
  return spearmanr(x, y)[0]

def get_kruskal(x, y):
  """Kruskal test that median is the same for all groups."""
  assert len(x) == len(y)
  assert get_type(x) == 'categorical'
  assert get_type(y) == 'continuous'
  groups = [y[x == g] for g in np.unique(x)]
  # https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.kruskal.html
  return kruskal(*groups)  

def get_type(x):
  if not isinstance(x, pd.Series):
    x = pd.Series(x)
  
  x = x.dropna()
  unique_vals = x.unique()
  
  if len(unique_vals) == 2 and set(unique_vals) == {0, 1}:
    return 'binary'
  
  if pd.api.types.is_object_dtype(x) or pd.api.types.is_string_dtype(x) or isinstance(x.dtype, pd.CategoricalDtype):
    return 'categorical'
    
  if pd.api.types.is_numeric_dtype(x):
    is_integer = pd.api.types.is_integer_dtype(x) or np.all(np.mod(x, 1) == 0)
    if is_integer:
      n_unique = len(unique_vals)
      if n_unique < len(x) and (n_unique < 20 or n_unique < len(x) * 0.05):
        return 'categorical'
  
  return 'continuous'

def regress(x, y):
  """Calculate R2 or AUC based on regression and data types."""
  data = pd.DataFrame({'x': x, 'y': y})
  x_type = get_type(x)
  y_type = get_type(y)
  if x_type == 'categorical' and y_type == 'binary':
    model = smf.logit('y ~ C(x)', data=data).fit()
    pred = model.predict(data)
    print('auc score')
    return metrics.roc_auc_score(y, pred)
  elif x_type == 'categorical' and y_type == 'continuous':
    model = smf.ols('y ~ C(x)', data=data).fit()
    pred = model.predict(data)
    print('r2 score')
    return metrics.r2_score(y, pred)
  elif x_type == 'binary' and y_type == 'binary':
    model = smf.logit('y ~ x', data=data).fit()
    pred = model.predict(data)
    print('auc score')
    return metrics.roc_auc_score(y, pred)
  elif x_type == 'binary' and y_type == 'continuous':
    model = smf.ols('y ~ x', data=data).fit()
    pred = model.predict(data)
    print('r2 score')
    return metrics.r2_score(y, pred)
  raise NotImplementedError('for types', x_type, y_type)

 
  
