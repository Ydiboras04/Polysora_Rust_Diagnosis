| model                        |   accuracy |   precision |   recall |     f1 |   FN |   FP |   TN |   TP |
|:-----------------------------|-----------:|------------:|---------:|-------:|-----:|-----:|-----:|-----:|
| Arbre Max-Minority (scratch) |     0.9875 |      1      |   0.975  | 0.9873 |    2 |    0 |   80 |   78 |
| Forêt Max-Minority (scratch) |     0.9875 |      1      |   0.975  | 0.9873 |    2 |    0 |   80 |   78 |
| Arbre scikit-learn (Gini)    |     0.9812 |      0.9873 |   0.975  | 0.9811 |    2 |    1 |   79 |   78 |
| Forêt scikit-learn (Gini)    |     0.9938 |      1      |   0.9875 | 0.9937 |    1 |    0 |   80 |   79 |