library(okranger)

context("okranger_print")

x <- iris[, 1:4]
rf <- okranger(Phi = as.matrix(x), x = x, num.trees = 5, seed = 123,
                write.forest = TRUE)
pred <- predict(rf, x)

test_that("OKR objects use their own print and str methods", {
  expect_identical(class(rf)[[1]], "okranger")
  expect_identical(class(rf$forest)[[1]], "okranger.forest")
  expect_identical(class(pred)[[1]], "okranger.prediction")
  expect_output(print(rf), "okranger model")
  expect_output(print(rf$forest), "okranger forest")
  expect_output(print(pred), "okranger prediction")
  expect_output(str(rf), "List of")
  expect_output(str(rf$forest), "List of")
})
