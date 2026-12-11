##' Print and inspect okranger objects.
##'
##' Print or inspect an okranger model, forest, or prediction.
##'
##' @param x An okranger model, forest, or prediction.
##' @param ... Further arguments passed to or from other methods.
##' @export
print.okranger <- function(x, ...) {
  cat("okranger model\n\n")
  if (!is.null(x$call)) {
    cat("Call:\n", deparse(x$call), "\n\n")
  }
  cat("Tree type:        ", x$treetype, "\n")
  cat("Number of trees:  ", x$num.trees, "\n")
  cat("Sample size:      ", x$num.samples, "\n")
  cat("Number of inputs: ", x$num.independent.variables, "\n")
  invisible(x)
}

##' @param ... Further arguments passed to or from other methods.
##' @rdname print.okranger
##' @export
print.okranger.forest <- function(x, ...) {
  cat("okranger forest\n\n")
  cat("Tree type:       ", x$treetype, "\n")
  cat("Number of trees: ", x$num.trees, "\n")
  invisible(x)
}

##' @param ... Further arguments passed to or from other methods.
##' @rdname print.okranger
##' @export
print.okranger.prediction <- function(x, ...) {
  cat("okranger prediction\n\n")
  cat("Tree type:        ", x$treetype, "\n")
  cat("Sample size:      ", x$num.samples, "\n")
  cat("Number of inputs: ", x$num.independent.variables, "\n")
  invisible(x)
}

##' @param object An okranger model or forest.
##' @param max.level Maximum nesting level shown by `str`.
##' @rdname print.okranger
##' @export
str.okranger.forest <- function(object, max.level = 2, ...) {
  class(object) <- "list"
  str(object, max.level = max.level, ...)
}

##' @rdname print.okranger
##' @export
str.okranger <- function(object, max.level = 2, ...) {
  class(object) <- "list"
  str(object, max.level = max.level, ...)
}
