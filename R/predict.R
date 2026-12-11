#' Predict from an output kernel random forest
#'
#' Predict output features or terminal-node IDs from a fitted `okranger` model.
#' Response predictions are available when the model was fitted with `Phi`;
#' for a model fitted with `K`, use `getForestWeights()` to obtain weights.
#'
#' @param object A fitted `okranger` model or saved `okranger.forest`.
#' @param data New predictor data with the same columns as used for fitting.
#' @param predict.all If `TRUE`, return feature predictions separately for each
#'   tree.
#' @param num.trees Number of trees to use.
#' @param type Either `"response"` or `"terminalNodes"`.
#' @param seed Random seed used by prediction.
#' @param num.threads Number of threads. `0` uses all available cores.
#' @param verbose If `TRUE`, print status information.
#' @param ... Reserved for future extensions.
#'
#' @return An object of class `okranger.prediction`.
#' @seealso [okranger()], [getForestWeights()]
#' @export
predict.okranger <- function(object, data = NULL, predict.all = FALSE,
                             num.trees = object$num.trees,
                             type = "response", seed = NULL,
                             num.threads = NULL, verbose = TRUE, ...) {
  if (!inherits(object, "okranger")) {
    stop("`object` must be a fitted okranger model.")
  }
  if (is.null(object$forest)) {
    stop("No saved forest. Set `write.forest = TRUE` when fitting the model.")
  }
  if (is.null(data)) {
    stop("`data` is required for prediction.")
  }

  predict(
    object = object$forest,
    data = data,
    predict.all = predict.all,
    num.trees = num.trees,
    type = type,
    seed = seed,
    num.threads = num.threads,
    verbose = verbose,
    ...
  )
}

#' @rdname predict.okranger
#' @export
predict.okranger.forest <- function(object, data, predict.all = FALSE,
                                    num.trees = object$num.trees,
                                    type = "response", seed = NULL,
                                    num.threads = NULL, verbose = TRUE, ...) {
  if (!inherits(object, "okranger.forest")) {
    stop("`object` must be an okranger forest.")
  }
  required <- c(
    "num.trees", "child.nodeIDs", "split.varIDs", "split.values",
    "independent.variable.names", "treetype", "output.representation"
  )
  if (any(vapply(required, function(name) is.null(object[[name]]), logical(1)))) {
    stop("Invalid okranger forest object.")
  }
  if (!identical(object$treetype, "Output kernel regression")) {
    stop("Unknown okranger tree type.")
  }

  type <- match.arg(type, c("response", "terminalNodes"))
  if (identical(object$output.representation, "GRAM") && type != "terminalNodes") {
    stop("Response prediction with 'K' output representation is not supported. Use getForestWeights() to obtain forest weights.")
  }
  if (!identical(object$output.representation, "FEATURES") &&
      !identical(object$output.representation, "GRAM")) {
    stop("Invalid output representation in okranger forest.")
  }
  if (!is.data.frame(data)) {
    stop("`data` must be a data.frame.")
  }
  if (!is.logical(predict.all) || length(predict.all) != 1L || is.na(predict.all)) {
    stop("`predict.all` must be TRUE or FALSE.")
  }
  num.trees <- .as_int_scalar(num.trees, "num.trees", "positive")
  if (num.trees > object$num.trees) {
    stop("`num.trees` cannot exceed the number of trees in the forest.")
  }
  if (is.null(num.threads)) {
    num.threads <- 2L
  } else {
    num.threads <- .as_int_scalar(num.threads, "num.threads", "nonnegative")
  }
  if (is.null(seed)) {
    seed <- as.integer(stats::runif(1, 0, .Machine$integer.max))
  } else {
    seed <- .as_int_scalar(seed, "seed", "nonnegative")
  }
  .is_bool_scalar(verbose, "verbose")

  variable.names <- object$independent.variable.names
  if (is.null(colnames(data)) || any(!variable.names %in% colnames(data))) {
    stop("One or more predictor variables used for fitting were not found in `data`.")
  }
  x <- data[, variable.names, drop = FALSE]
  if (any(vapply(x, is.character, logical(1)))) {
    character.columns <- vapply(x, is.character, logical(1))
    x[character.columns] <- lapply(x[character.columns], factor)
  }
  if (!is.null(object$covariate.levels) && !is.matrix(x)) {
    x <- mapply(function(column, old.levels) {
      if (is.null(old.levels)) {
        column
      } else {
        new.levels <- setdiff(levels(column), old.levels)
        factor(column, levels = c(old.levels, new.levels), exclude = NULL)
      }
    }, x, object$covariate.levels, SIMPLIFY = FALSE)
    x <- as.data.frame(x, check.names = FALSE)
    names(x) <- variable.names
  }
  x <- data.matrix(x)
  if (any(!is.finite(x))) {
    stop("`data` contains missing or non-finite predictor values.")
  }

  prediction.type <- if (type == "response") 1L else 2L
  result <- okrangerCpp(
    input_x = x,
    input_y = matrix(c(0, 0)),
    variable_names = variable.names,
    mtry = 0L,
    num_trees = num.trees,
    verbose = verbose,
    seed = seed,
    num_threads = num.threads,
    write_forest = FALSE,
    min_node_size = 0L,
    min_bucket = 0L,
    split_select_weights = list(c(0, 0)),
    use_split_select_weights = FALSE,
    always_split_variable_names = c("0", "0"),
    use_always_split_variable_names = FALSE,
    prediction_mode = TRUE,
    loaded_forest = object,
    sample_with_replacement = TRUE,
    predict_all = predict.all,
    keep_inbag = FALSE,
    sample_fraction = 1,
    prediction_type_r = prediction.type,
    oob_error = FALSE,
    max_depth = 0L,
    node_stats = FALSE,
    approx_tolerance = 0,
    output_representation = object$output.representation
  )
  if (length(result) == 0L) {
    stop("User interrupt or internal error.")
  }

  result$num.samples <- nrow(x)
  result$treetype <- object$treetype
  if (type == "terminalNodes") {
    if (is.list(result$predictions)) {
      result$predictions <- do.call(rbind, result$predictions)
    } else if (is.null(dim(result$predictions))) {
      result$predictions <- matrix(
        result$predictions,
        nrow = nrow(x),
        ncol = num.trees,
        byrow = TRUE
      )
    }
    rownames(result$predictions) <- rownames(x)
  } else {
    num.features <- object$num.output.features
    if (is.null(num.features) || num.features < 1L) {
      stop("Invalid okranger forest: output feature dimension is missing.")
    }
    output.names <- object$output.feature.names
    if (is.null(output.names)) {
      output.names <- paste0("feature", seq_len(num.features))
    }
    if (predict.all) {
      prediction.matrix <- result$predictions
      if (is.list(prediction.matrix)) {
        prediction.matrix <- do.call(rbind, prediction.matrix)
      } else {
        prediction.matrix <- matrix(
          prediction.matrix,
          nrow = nrow(x),
          ncol = num.features * num.trees,
          byrow = TRUE
        )
      }
      result$predictions <- aperm(
        array(
          as.vector(t(prediction.matrix)),
          dim = c(num.features, num.trees, nrow(x))
        ),
        c(3, 1, 2)
      )
      dimnames(result$predictions) <- list(rownames(x), output.names, NULL)
    } else {
      if (is.list(result$predictions)) {
        result$predictions <- t(do.call(rbind, result$predictions))
      } else {
        result$predictions <- matrix(
          result$predictions,
          nrow = nrow(x),
          ncol = num.features
        )
      }
      dimnames(result$predictions) <- list(rownames(x), output.names)
    }
  }
  class(result) <- "okranger.prediction"
  result
}
