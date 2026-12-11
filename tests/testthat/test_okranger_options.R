test_that("predict uses the requested number of trees", {
  n <- 40
  x <- data.frame(
    signal = seq_len(n),
    noise = rep(c(0, 1), length.out = n)
  )
  Phi <- matrix(as.numeric(x$signal > n / 2), ncol = 1)
  fit <- okranger(
    Phi = Phi,
    x = x,
    num.trees = 6,
    min.node.size = 1,
    seed = 123,
    verbose = FALSE
  )

  pred_all <- predict(
    fit, data = x, predict.all = TRUE, num.trees = 3,
    seed = 123, num.threads = 1, verbose = FALSE
  )
  pred_mean <- predict(
    fit, data = x, num.trees = 3,
    seed = 123, num.threads = 1, verbose = FALSE
  )

  expect_equal(pred_all$num.trees, 3)
  expect_equal(dim(pred_all$predictions), c(nrow(x), ncol(Phi), 3L))
  expect_equal(
    apply(pred_all$predictions, c(1, 2), mean),
    pred_mean$predictions,
    tolerance = 1e-12
  )
  expect_error(
    predict(fit, data = x, num.trees = fit$num.trees + 1L, verbose = FALSE),
    "cannot exceed"
  )
})

test_that("max.depth limits terminal nodes", {
  n <- 40
  x <- data.frame(signal = seq_len(n))
  Phi <- matrix(as.numeric(x$signal > n / 2), ncol = 1)
  fit <- okranger(
    Phi = Phi,
    x = x,
    num.trees = 5,
    mtry = 1,
    min.node.size = 1,
    max.depth = 1,
    seed = 123,
    verbose = FALSE
  )

  terminal_nodes <- predict(
    fit, data = x, type = "terminalNodes", num.threads = 1,
    verbose = FALSE
  )$predictions
  leaves_per_tree <- vapply(
    seq_len(ncol(terminal_nodes)),
    function(tree) length(unique(terminal_nodes[, tree])),
    integer(1)
  )

  expect_true(all(leaves_per_tree <= 2L))
  expect_true(any(leaves_per_tree == 2L))
})

test_that("replace and sample.fraction control retained inbag counts", {
  n <- 40
  x <- data.frame(
    signal = seq_len(n),
    noise = rep(c(0, 1), length.out = n)
  )
  Phi <- matrix(as.numeric(x$signal > n / 2), ncol = 1)

  without_replacement <- okranger(
    Phi = Phi,
    x = x,
    num.trees = 4,
    min.node.size = 1,
    replace = FALSE,
    sample.fraction = 0.25,
    keep.inbag = TRUE,
    oob.error = FALSE,
    seed = 123,
    verbose = FALSE
  )
  counts_without_replacement <- without_replacement$inbag.counts

  expect_length(counts_without_replacement, without_replacement$num.trees)
  expect_true(all(lengths(counts_without_replacement) == n))
  expect_true(all(vapply(counts_without_replacement, sum, numeric(1)) == 10))
  expect_true(all(vapply(counts_without_replacement, max, numeric(1)) <= 1))

  with_replacement <- okranger(
    Phi = Phi,
    x = x,
    num.trees = 4,
    min.node.size = 1,
    replace = TRUE,
    sample.fraction = 0.25,
    keep.inbag = TRUE,
    oob.error = FALSE,
    seed = 123,
    verbose = FALSE
  )
  counts_with_replacement <- with_replacement$inbag.counts

  expect_length(counts_with_replacement, with_replacement$num.trees)
  expect_true(all(lengths(counts_with_replacement) == n))
  expect_true(all(vapply(counts_with_replacement, sum, numeric(1)) == 10))
})

test_that("split-selection options validate and accept predictor names", {
  n <- 40
  x <- data.frame(
    signal = seq_len(n),
    noise = rep(c(0, 1), length.out = n)
  )
  Phi <- matrix(as.numeric(x$signal > n / 2), ncol = 1)

  weighted_fit <- okranger(
    Phi = Phi,
    x = x,
    num.trees = 3,
    mtry = 1,
    min.node.size = 1,
    split.select.weights = c(1, 0),
    seed = 123,
    verbose = FALSE
  )
  always_fit <- okranger(
    Phi = Phi,
    x = x,
    num.trees = 3,
    mtry = 1,
    min.node.size = 1,
    always.split.variables = "signal",
    seed = 123,
    verbose = FALSE
  )

  expect_s3_class(weighted_fit, "okranger")
  expect_s3_class(always_fit, "okranger")
  expect_error(
    okranger(
      Phi = Phi, x = x, num.trees = 1,
      split.select.weights = 1, verbose = FALSE
    ),
    "split.select.weights"
  )
  expect_error(
    okranger(
      Phi = Phi, x = x, num.trees = 1,
      always.split.variables = "missing", verbose = FALSE
    ),
    "always.split.variables"
  )
})

test_that("same seed produces identical fitted forests", {
  n <- 50
  x <- data.frame(
    signal = seq_len(n),
    noise = rep(c(0, 1), length.out = n)
  )
  Phi <- matrix(as.numeric(x$signal > n / 2), ncol = 1)

  fit1 <- okranger(
    Phi = Phi, x = x, num.trees = 8, seed = 271,
    num.threads = 1, keep.inbag = TRUE, verbose = FALSE
  )
  fit2 <- okranger(
    Phi = Phi, x = x, num.trees = 8, seed = 271,
    num.threads = 1, keep.inbag = TRUE, verbose = FALSE
  )

  expect_equal(fit1$predictions, fit2$predictions)
  expect_equal(fit1$forest$split.varIDs, fit2$forest$split.varIDs)
  expect_equal(fit1$forest$split.values, fit2$forest$split.values)
  expect_equal(fit1$inbag.counts, fit2$inbag.counts)
})

test_that("split-selection settings constrain selected predictors", {
  n <- 60
  target <- as.numeric(seq_len(n) > n / 2)
  x <- data.frame(
    allowed = as.numeric(seq_len(n) > n / 2 - 5),
    excluded = target
  )
  Phi <- matrix(target, ncol = 1)

  weighted_fit <- okranger(
    Phi = Phi, x = x, num.trees = 20, mtry = 1,
    min.node.size = 1, split.select.weights = c(1, 0),
    seed = 123, verbose = FALSE
  )
  weighted_splits <- lapply(seq_len(weighted_fit$num.trees), function(tree) {
    internal <- weighted_fit$forest$child.nodeIDs[[tree]][[1]] != 0
    weighted_fit$forest$split.varIDs[[tree]][internal]
  })

  expect_true(sum(lengths(weighted_splits)) > 0)
  expect_true(all(unlist(weighted_splits) == 0L))

  x_always <- data.frame(
    signal = seq_len(n),
    noise = rep(0, n)
  )
  always_fit <- okranger(
    Phi = matrix(as.numeric(x_always$signal > n / 2), ncol = 1),
    x = x_always, num.trees = 20, mtry = 1,
    min.node.size = 1, always.split.variables = "signal",
    seed = 456, verbose = FALSE
  )
  always_splits <- lapply(seq_len(always_fit$num.trees), function(tree) {
    internal <- always_fit$forest$child.nodeIDs[[tree]][[1]] != 0
    always_fit$forest$split.varIDs[[tree]][internal]
  })

  expect_true(all(lengths(always_splits) > 0))
  expect_true(all(unlist(always_splits) == 0L))
})
