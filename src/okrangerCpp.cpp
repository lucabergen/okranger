#include <RcppEigen.h>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "globals.h"
#include "Forest.h"
#include "ForestKernel.h"
#include "Data.h"
#include "DataRcpp.h"

using namespace okranger;

// [[Rcpp::depends(RcppEigen)]]
// [[Rcpp::export]]
Rcpp::List okrangerCpp(Rcpp::NumericMatrix& input_x, Rcpp::NumericMatrix& input_y,
    std::vector<std::string> variable_names, unsigned int mtry, unsigned int num_trees,
    bool verbose, unsigned int seed, unsigned int num_threads, bool write_forest,
    std::vector<unsigned int>& min_node_size, std::vector<unsigned int>& min_bucket,
    std::vector<std::vector<double>>& split_select_weights, bool use_split_select_weights,
    std::vector<std::string>& always_split_variable_names, bool use_always_split_variable_names,
    bool prediction_mode, Rcpp::List loaded_forest, bool sample_with_replacement,
    bool predict_all, bool keep_inbag, std::vector<double>& sample_fraction,
    unsigned int prediction_type_r, bool oob_error, unsigned int max_depth,
    bool node_stats, double approx_tolerance, std::string output_representation) {
  Rcpp::List result;

  try {
    OutputRepresentation representation = OUTPUT_REPRESENTATION_NONE;
    if (output_representation == "FEATURES") {
      representation = OUTPUT_REPRESENTATION_FEATURES;
    } else if (output_representation == "GRAM") {
      representation = OUTPUT_REPRESENTATION_GRAM;
    } else {
      throw std::invalid_argument("Unknown output representation.");
    }

    if (!use_split_select_weights) split_select_weights.clear();
    if (!use_always_split_variable_names) always_split_variable_names.clear();

    std::stringstream silent_output;
    std::ostream* verbose_out = &silent_output;
    if (verbose) {
      verbose_out = &Rcpp::Rcout;
    }

    const size_t num_rows = input_x.nrow();
    const size_t num_cols = input_x.ncol();
    std::unique_ptr<Data> data = std::make_unique<DataRcpp>(
        input_x, input_y, variable_names, num_rows, num_cols, false);
    std::unique_ptr<Forest> forest = std::make_unique<ForestKernel>();

    std::vector<std::string> unordered_variable_names;
    std::vector<double> case_weights;
    std::vector<std::vector<size_t>> manual_inbag;
    std::vector<double> regularization_factor;
    ImportanceMode importance_mode = IMP_NONE;
    SplitRule splitrule = KERNEL;
    PredictionType prediction_type = static_cast<PredictionType>(prediction_type_r);

    forest->initR(std::move(data), mtry, num_trees, verbose_out, seed, num_threads,
        importance_mode, min_node_size, min_bucket, split_select_weights,
        always_split_variable_names, prediction_mode, sample_with_replacement,
        unordered_variable_names, false, splitrule, case_weights, manual_inbag,
        predict_all, keep_inbag, sample_fraction, DEFAULT_ALPHA, DEFAULT_MINPROP,
        DEFAULT_POISSON_TAU, false, prediction_type, DEFAULT_NUM_RANDOM_SPLITS,
        false, max_depth, regularization_factor, false, node_stats, approx_tolerance,
        representation);

    if (prediction_mode) {
      std::vector<std::vector<std::vector<size_t>>> child_node_ids = loaded_forest["child.nodeIDs"];
      std::vector<std::vector<size_t>> split_var_ids = loaded_forest["split.varIDs"];
      std::vector<std::vector<double>> split_values = loaded_forest["split.values"];
      std::vector<std::vector<std::vector<double>>> terminal_output_means = loaded_forest["terminal.output.means"];
      std::vector<bool> is_ordered = loaded_forest["is.ordered"];

      auto& kernel_forest = dynamic_cast<ForestKernel&>(*forest);
      kernel_forest.loadForest(num_trees, child_node_ids, split_var_ids, split_values,
          terminal_output_means, is_ordered);
    }

    forest->run(false, oob_error);

    const auto& predictions = forest->getPredictions();
    if (predictions.size() == 1) {
      if (predictions[0].size() == 1) {
        result.push_back(predictions[0][0], "predictions");
      } else {
        result.push_back(predictions[0], "predictions");
      }
    } else {
      result.push_back(predictions, "predictions");
    }

    result.push_back(forest->getNumTrees(), "num.trees");
    result.push_back(forest->getNumIndependentVariables(), "num.independent.variables");
    if (!prediction_mode) {
      result.push_back(forest->getMtry(), "mtry");
      result.push_back(forest->getMinNodeSize(), "min.node.size");
      result.push_back(forest->getOverallPredictionError(), "prediction.error");
    }

    if (keep_inbag) {
      result.push_back(forest->getInbagCounts(), "inbag.counts");
    }

    const auto& kernel_forest = dynamic_cast<const ForestKernel&>(*forest);
    if (!prediction_mode) {
      result.push_back(kernel_forest.getApproximationRank(), "approximation.rank");
    }

    if (write_forest) {
      Rcpp::List forest_object;
      forest_object.push_back(forest->getNumTrees(), "num.trees");
      forest_object.push_back(forest->getChildNodeIDs(), "child.nodeIDs");
      forest_object.push_back(forest->getSplitVarIDs(), "split.varIDs");
      forest_object.push_back(forest->getSplitValues(), "split.values");
      forest_object.push_back(forest->getIsOrderedVariable(), "is.ordered");
      if (node_stats) {
        forest_object.push_back(forest->getNumSamplesNodes(), "num.samples.nodes");
        forest_object.push_back(forest->getSplitStats(), "split.stats");
      }
      forest_object.push_back(kernel_forest.getTerminalOutputMeans(), "terminal.output.means");
      result.push_back(forest_object, "forest");
    }
  } catch (const std::exception& e) {
    if (std::string(e.what()) != "User interrupt.") {
      Rcpp::Rcerr << "Error: " << e.what() << " okranger will exit now." << std::endl;
    }
    return result;
  }

  return result;
}
