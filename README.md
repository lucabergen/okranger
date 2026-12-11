# okranger

`okranger` fits output-kernel random forests using an explicit output feature
matrix or a precomputed output Gram matrix. It provides its own model, forest,
and prediction classes and does not depend on the `ranger` package at runtime.

## Installation

```r
remotes::install_github("lucabergen/okranger")
```

## Usage

```r
library(okranger)

x <- iris[, 1:4]
Phi <- as.matrix(x)

fit <- okranger(
  Phi = Phi,
  x = x,
  num.trees = 100,
  seed = 123
)

pred <- predict(fit, data = x)
weights <- getForestWeights(
  fit,
  training.data = x,
  new.data = x[1:5, , drop = FALSE]
)
```

Use `Phi` when output feature vectors are available. Use `K` when only the
output Gram matrix is available; in that case, use `getForestWeights()` to
obtain predictions as weights over the training observations.

The `ranger` package is listed only as a suggested dependency for tests that
compare `okranger` results against a ranger baseline.
