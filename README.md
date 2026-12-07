# Comparing Linear Models and LSTM for Stock Return Prediction and Portfolio Selection

DATASCI 507 – Final Project | Yuzhe Zhang

## Overview
This project compares OLS, Ridge regression, and LSTM using daily data for 1,026 NASDAQ stocks from 2013 to 2017. All models use five historical features and a 20-trading-day input window to predict next-day close-to-close returns. The evaluation includes prediction errors, daily Spearman Rank IC, paired t-tests, HAC inference, and long-only portfolio backtesting with transaction costs.

## Dataset and setup
The data are from Feng et al. (2019), [Temporal Relational Stock Ranking](https://github.com/fulifeng/Temporal_Relational_Stock_Ranking). Download the source repository (Code > Download ZIP) and extract it. From its `data/` directory, copy `NASDAQ_tickers_qualify_dr-0.98_min-5_smooth.csv` and the `google_finance/` directory into this project's root directory, next to `code.ipynb`. The notebook reads the individual `NASDAQ_<ticker>_30Y.csv` files from that directory. Original data are not included in this repository; refer to the source repository for access and terms.

The chronological splits are 2013–2015 (training), 2016 (validation), and 2017 (test). Standardization is based on training data only.

## Installation
Python 3.11.4 was recorded in the notebook metadata. Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

For GPU training, install a PyTorch build compatible with your CUDA environment if necessary (https://pytorch.org/get-started/locally/). The notebook automatically selects CUDA when available and otherwise uses CPU.

## How to run
1. Prepare the data as described above.
2. Open a terminal in the project root and run `jupyter notebook`.
3. Open `code.ipynb`, select the Python environment with the dependencies installed, and run all cells in order.
4. The notebook trains the linear models, performs LSTM hyperparameter tuning, evaluates the predictions, and runs the portfolio experiments. It generates `test_predictions.csv` before the cell that loads it, and writes model checkpoints, tables and figures to disk. Running all experiments can take substantial time, especially on CPU. Small numerical differences across hardware and software environments are possible.

## Repository contents
- `code.ipynb`: complete analysis and training workflow.
- `YuzheZhang_Report.pdf`: final IEEE-format report.
- `requirements.txt`: Python dependencies.
- `lstm_tuning_results/`: saved tuning summaries, seed robustness results, checkpoints and loss curves.
- `portfolio_results/`: saved long-only backtest results, performance tables and sensitivity figures.

## Main results
On the 2017 test set, LSTM achieves a mean daily Rank IC of 0.0132, significantly exceeding Ridge but not OLS. With 50 stocks and a transaction cost of 10 basis points, cumulative net returns are 22.89% (OLS), 21.20% (Ridge), and 14.41% (LSTM). LSTM reaches 24.72% with 20 stocks. Stronger overall ranking performance does not necessarily lead to superior portfolio returns.

Portfolio rules were selected through exploratory backtesting on the test period, so portfolio results are not fully independent out-of-sample evidence. The report discusses additional limitations.

## References
- Fischer, T., and Krauss, C. (2018). Deep learning with long short-term memory networks for financial market predictions. https://doi.org/10.1016/j.ejor.2017.11.054
- Feng, F., et al. (2019). Temporal relational ranking for stock prediction. https://doi.org/10.1145/3309547
