Package: okranger

Type: Package

Title: Random Forests for RKHS-Valued Responses

Version: 0.1.0

Authors@R: c(
    person("Luca", "Bergen", email = "bergen@leibniz-bips.de", role = c("aut", "cre")))

Description: Implements output kernel random forests (OKRFs), which extend
    regression forests to RKHS-valued responses. Supports output representations
    based on either an explicit feature matrix or a Gram matrix. Uses an approximate
    feature representation for split selection and C++ code for computationally
    efficient training. Builds on the 'ranger' R package.

License: GPL-3

Imports: Rcpp (>= 0.11.2), Matrix

LinkingTo: Rcpp, RcppEigen

Depends: R (>= 3.1)

Suggests: ranger, testthat

Encoding: UTF-8

URL: https://github.com/lucabergen/okranger

BugReports: https://github.com/lucabergen/okranger/issues

Config/roxygen2/version: 8.1.0
