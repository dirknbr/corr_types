# Some correlation type metrics for different data types

We have 3 data types: continuous, categorical, and binary.

1. Continuous - continous: Pearson corr or Spearman
2. Binary - continuous: Point biserial, R2
3. Binary - binary: Cramer V, AUC
4. Binary - categorical: Cramer V, AUC
5. Continuous - categorical: Correlation ratio, R2, Kruskal
6. Categorical - categorical: Theil's U (asymmetric), Cramer V


```
n = 100
x_bin = np.random.binomial(1, .5, n)
x_cat = np.random.choice(['a', 'b', 'c'], n)
x_cat2 = np.random.choice(['a', 'b', 'c'], n)
x_cont = np.random.normal(0, 1, n)

print(cramer_v(x_bin, x_cat)) # bin cat
print(cramer_v(x_cat, x_cat2)) # cat cat
print(cramer_v(x_bin, x_bin)) # bin bin
print(pointbiserial(x_bin, x_cont)) # bin cont
print(correlation_ratio(x_cat, x_cont)) # cat cont
print(get_kruskal(x_cat, x_cont)) # cat cont
print(np.corrcoef(x_cont, x_cont)[0, 1]) # cont cont
print(theils_u(x_cat, x_cat2)) # cat cat (Theil's U)
print(spearman_corr(x_cont, x_cont)) # cont cont (Spearman)
print(regress(x_cat, x_cont)) # cat cont
```