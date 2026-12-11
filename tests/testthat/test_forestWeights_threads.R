test_that("forest weights are identical across thread counts", {
  set.seed(812)
  x <- data.frame(a = runif(40), b = rnorm(40))
  phi <- cbind(x$a, x$b^2)
  fit <- okranger(Phi = phi, x = x, num.trees = 80, seed = 123,
                  keep.inbag = TRUE, write.forest = TRUE, num.threads = 1)
  new_x <- x[1:7, , drop = FALSE]

  for (args in list(list(), list(oob = TRUE), list(new.data = new_x),
                    list(new.data = new_x[1, , drop = FALSE]))) {
    serial <- do.call(getForestWeights, c(list(fit, x, num.threads = 1), args))
    for (threads in c(2, 0, 100)) {
      parallel <- do.call(getForestWeights, c(list(fit, x, num.threads = threads), args))
      expect_identical(parallel, serial)
    }
    default <- do.call(getForestWeights, c(list(fit, x), args))
    expect_identical(default, serial)
  }
})

test_that("forest weights validate thread counts", {
  for (threads in list(-1, 1.5, NA_real_, Inf, c(1, 2), "2", TRUE, NULL)) {
    expect_error(getForestWeights(NULL, NULL, num.threads = threads), "num.threads")
  }
})

test_that("parallel weight calculation preserves validation and OOB errors", {
  calculate <- getFromNamespace("forestWeightsCpp", "okranger")
  train <- matrix(c(1, 1, 2, 2, 1, 2), nrow = 3)
  counts <- matrix(c(1, 2, 1, 1, 0, 1), nrow = 3)

  serial <- calculate(train, train, counts, FALSE, 1L)
  expect_identical(calculate(train, train, counts, FALSE, 2L), serial)
  expect_identical(calculate(train, train, counts, FALSE, 0L), serial)
  expect_error(calculate(train, train, counts, TRUE, 2L), "No OOB trees")
  bad_counts <- counts
  bad_counts[1, 1] <- NA_real_
  expect_error(calculate(train, train, bad_counts, FALSE, 2L), "Inbag counts")
  bad_query <- train
  bad_query[1, 1] <- NA_real_
  expect_error(calculate(train, bad_query, counts, FALSE, 2L), "Query terminal-node")
  bad_train <- train
  bad_train[1, 1] <- -1
  expect_error(calculate(bad_train, train, counts, FALSE, 2L), "Training terminal-node")
})
