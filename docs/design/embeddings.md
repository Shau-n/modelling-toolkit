# Embeddings and attention: design choices

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../../README.md).

These notes record why this part works as it does, for people who change the code. You do not need them to use the
toolkit. The [guide](../models.md) explains the terms.

Both ideas from [Kuo and Richman
(2026)](https://variancejournal.org/article/159901-embeddings-and-attention-in-predictive-modeling) were tried and
left out, because neither improved on what the toolkit already has. An embedding gives each level of a category a few
learned numbers. Attention lets a network weigh each feature by the others in the row.

"Clearly" below means a gap in deviance on unseen rows of more than 1.96 standard errors, over 3 folds with up to
12,000 training rows unless stated. Many gaps were tested, so expect one or two to be clear by chance.

- **GLM on embeddings** (the paper's third model). It raised the GLM on workers' compensation claims, which have six
  categories of 20 to 80 levels. A stronger prior (more pull towards the average) did more. So most of the gain came
  from pulling small levels towards the average, not from the embeddings:

  | Workers' compensation | Deviance explained |
  | --- | --- |
  | `glm` | 44.6% |
  | GLM on embeddings | 46.7% |
  | `glm + tuning` | 53.2% |
  | `xgboost` | 55.2% |

  On 11 datasets it was clearly better than `glm + tuning` on none, and clearly worse on 5. It would also replace a
  relativity for each level with a number that is hard to explain.
- **XGBoost on embeddings** was clearly better on none of the 11, and clearly worse on none.
- **Embeddings inside `neural_network`,** in place of one column for each level. The first version was clearly better
  on 6 of 11 datasets, but better on 1 and worse on 3 of 15 others. Keeping them to categories with over 10 levels
  fixed the worst case, but on new splits of 15 datasets it was then better on none and worse on 2. With 27,000 to
  60,000 training rows, it was clearly better on 1 of 3 (French motor claims, 6.4% to 6.7%). TabM, another network,
  did not gain either.
- **Attention** (a small FT-Transformer, one fit) was clearly better than one fit of `neural_network` on none of 12
  datasets and worse on 1, and took 3 to 20 times as long. A slower learning rate, a single layer, and the training
  method of the [Credibility Transformer](https://arxiv.org/abs/2409.16653) did not change that on 5 datasets.
- **What could change this.** The paper's flood claims were not tested, nor was anything over 60,000 rows. The
  Credibility Transformer beats plain networks on 610,206 French policies, but its best version used a graphics
  card. On data that large, with one, attention is worth another look.
