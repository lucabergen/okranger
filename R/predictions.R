##' Extract output kernel predictions.
##'
##' Extract stored predictions from an okranger model or prediction object.
##'
##' @param x An okranger model or prediction.
##' @param ... Further arguments passed to or from other methods.
##' @return The stored predictions. The `as.data.frame` method returns a data
##'   frame.
##' @seealso [predict.okranger()]
##' @export
predictions <- function(x, ...) UseMethod("predictions")

##' @rdname predictions
##' @export
predictions.okranger.prediction <- function(x, ...) {
  if (is.null(x$predictions)) {
    stop("No predictions found.")
  }
  x$predictions
}

##' @rdname predictions
##' @export
predictions.okranger <- function(x, ...) {
  if (is.null(x$predictions)) {
    stop("No training predictions found.")
  }
  x$predictions
}

##' @rdname predictions
##' @export
as.data.frame.okranger.prediction <- function(x, ...) {
  as.data.frame(predictions(x), ...)
}
