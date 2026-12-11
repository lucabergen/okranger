#include <Rcpp.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <limits>
#include <thread>
#include <unordered_map>
#include <vector>

#include "utility.h"

// [[Rcpp::export]]
Rcpp::List forestWeightsCpp(Rcpp::NumericMatrix train_leaf_ids,
    Rcpp::NumericMatrix query_leaf_ids, Rcpp::NumericMatrix inbag_counts, bool oob,
    int num_threads) {

  const R_xlen_t n_train = train_leaf_ids.nrow();
  const R_xlen_t n_query = query_leaf_ids.nrow();
  const R_xlen_t n_trees = train_leaf_ids.ncol();

  if (train_leaf_ids.ncol() != query_leaf_ids.ncol() ||
      train_leaf_ids.ncol() != inbag_counts.ncol() || inbag_counts.nrow() != n_train) {
    Rcpp::stop("Input dimensions for leaf IDs and inbag counts do not match.");
  }
  if (oob && n_query != n_train) {
    Rcpp::stop("OOB weights require the training observations as query data.");
  }
  if (n_query > std::numeric_limits<int>::max() ||
      n_train > std::numeric_limits<int>::max()) {
    Rcpp::stop("Matrix dimensions exceed the sparse-matrix index range.");
  }

  if (num_threads < 0) {
    Rcpp::stop("Number of threads must be non-negative.");
  }

  // Obtain raw pointers and validate inputs before starting worker threads.
  const double* train_ids = REAL(train_leaf_ids);
  const double* query_ids = REAL(query_leaf_ids);
  const double* counts = REAL(inbag_counts);
  for (R_xlen_t t = 0; t < n_trees; ++t) {
    for (R_xlen_t j = 0; j < n_train; ++j) {
      const double count = counts[t * n_train + j];
      if (!std::isfinite(count) || count < 0) {
        Rcpp::stop("Inbag counts must be finite and non-negative.");
      }
      const double leaf_id = train_ids[t * n_train + j];
      if (count > 0 && (!std::isfinite(leaf_id) || leaf_id < 0 ||
          std::floor(leaf_id) != leaf_id)) {
        Rcpp::stop("Training terminal-node IDs must be finite non-negative integers.");
      }
    }
    for (R_xlen_t i = 0; i < n_query; ++i) {
      const double leaf_id = query_ids[t * n_query + i];
      if (!std::isfinite(leaf_id) || leaf_id < 0 || std::floor(leaf_id) != leaf_id) {
        Rcpp::stop("Query terminal-node IDs must be finite non-negative integers.");
      }
    }
  }

  std::vector<std::unordered_map<R_xlen_t, double>> weight_totals(n_query);
  std::vector<int> trees_used(n_query, 0);

  struct Leaf {
    std::vector<R_xlen_t> train_indices;
    double count = 0;
  };

  auto compute_weights = [&](okranger::uint begin, okranger::uint end) {
    for (R_xlen_t t = 0; t < n_trees; ++t) {
      std::unordered_map<std::size_t, Leaf> train_by_leaf;
      train_by_leaf.reserve(static_cast<std::size_t>(n_train));
      for (R_xlen_t j = 0; j < n_train; ++j) {
        const double count = counts[t * n_train + j];
        if (count > 0) {
          Leaf& leaf = train_by_leaf[static_cast<std::size_t>(train_ids[t * n_train + j])];
          leaf.train_indices.push_back(j);
          leaf.count += count;
        }
      }
      for (okranger::uint i = begin; i < end; ++i) {
        if (oob && counts[t * n_train + i] > 0) {
          continue;
        }
        auto leaf = train_by_leaf.find(static_cast<std::size_t>(query_ids[t * n_query + i]));
        if (leaf == train_by_leaf.end() || leaf->second.count <= 0) {
          continue;
        }
        ++trees_used[i];
        for (R_xlen_t j : leaf->second.train_indices) {
          weight_totals[i][j] += counts[t * n_train + j] / leaf->second.count;
        }
      }
    }
  };

  if (n_query > 0) {
    unsigned int threads = num_threads == 0 ? std::thread::hardware_concurrency() :
        static_cast<unsigned int>(num_threads);
    threads = std::max(1u, std::min(threads, static_cast<unsigned int>(n_query)));
    std::vector<okranger::uint> ranges;
    okranger::equalSplit(ranges, 0, static_cast<okranger::uint>(n_query - 1), threads);

    if (threads == 1) {
      compute_weights(ranges[0], ranges[1]);
    } else {
      std::vector<std::thread> workers;
      std::vector<std::exception_ptr> errors(threads);
      workers.reserve(threads);
      try {
        for (unsigned int k = 0; k < threads; ++k) {
          workers.emplace_back([&, k]() {
            try {
              compute_weights(ranges[k], ranges[k + 1]);
            } catch (...) {
              errors[k] = std::current_exception();
            }
          });
        }
      } catch (...) {
        for (auto& worker : workers) {
          worker.join();
        }
        throw;
      }
      for (auto& worker : workers) {
        worker.join();
      }
      for (const auto& error : errors) {
        if (error) {
          std::rethrow_exception(error);
        }
      }
    }
  }

  // Give errors for queries with no contributing trees
  for (R_xlen_t i = 0; i < n_query; ++i) {
    if (trees_used[i] == 0) {
      if (oob) {
        Rcpp::stop(
          "No OOB trees are available for a training observation. "
          "Increase `num.trees` or adjust the sampling settings."
        );
      }
      Rcpp::stop(
        "No in-bag training samples found in the query's terminal leaf. "
        "Check that `training.data` and in-bag counts match the fitted forest."
      );
    }
  }

  // Store each nonzero weight as a 1-based triplet for Matrix::sparseMatrix()
  // (query row, training-sample column, and weight value)
  std::vector<int> i_index;
  std::vector<int> j_index;
  std::vector<double> x_value;

  R_xlen_t nnz = 0;
  for (R_xlen_t i = 0; i < n_query; ++i) {
    nnz += static_cast<R_xlen_t>(weight_totals[i].size());
  }
  if (nnz > static_cast<R_xlen_t>(std::numeric_limits<int>::max())) {
    Rcpp::stop("Number of non-zero weights exceeds sparse-matrix index range.");
  }

  i_index.reserve(static_cast<std::size_t>(nnz));
  j_index.reserve(static_cast<std::size_t>(nnz));
  x_value.reserve(static_cast<std::size_t>(nnz));

  for (R_xlen_t i = 0; i < n_query; ++i) {
    // Average each training samples summed weight over trees used for query i
    const double tree_scale = 1.0 / static_cast<double>(trees_used[i]);

    for (auto entry = weight_totals[i].begin();
         entry != weight_totals[i].end(); ++entry) {
      const double weight = entry->second * tree_scale;
      if (weight != 0) {
        i_index.push_back(static_cast<int>(i + 1));
        j_index.push_back(static_cast<int>(entry->first + 1));
        x_value.push_back(weight);
      }
    }
  }

  return Rcpp::List::create(
      Rcpp::_["i"] = i_index,
      Rcpp::_["j"] = j_index,
      Rcpp::_["x"] = x_value,
      Rcpp::_["trees.used"] = trees_used);
}
