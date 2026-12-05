from typing_extensions import Self, Callable, Any, final

import os
import polars as pl
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import minimize

from test import TEST
from input import *
from output import OUTPUT_DIRECTORY

# SENSITIVITY_B.PY --- 
#   Handles data analysis for our original economic motivation:
#       - 2021 <= DATE <= 2023


@final
class SENSITIVITY_B(OUTPUT_DIRECTORY):
    def __init__(self, 
                 housePriceIndex: TENANT__HOUSE_PRICE_INDEX, cpi: STATS_CAN__CPI, 
                 tBill: STATS_CAN__T_BILL, realReturnBond: BLACKROCK__REAL_RETURN_BOND, 
                 reit: BLACKROCK__REIT,
                 tenYearTreasury: BANK_OF_CAN__TEN_YEAR_TREASURY,
                 finSecurity: STATS_CAN_FINANCIAL_SECURITIES,
                 earnings: STATS_CAN__EARNINGS, equityReturns: COMPUSTAT__EQUITY,
                 mortgageRate: STATS_CAN__MORTGAGE_RATE,
                 test: TEST, project_directory_path: str = '.'):
        super().__init__(test, project_directory_path);
        self._output_directory_path: str = os.path.join(self._output_directory_path, type(self).__name__);
        # Either deleting all files inside of '~\_OUTPUT\<class-name>\' OR creating the '~\_OUTPUT\<class-name>\' directory.
        if os.path.exists(self._output_directory_path): [os.unlink(os.path.join(self._output_directory_path, file)) for file in os.listdir(self._output_directory_path)];
        else:                                           os.mkdir(self._output_directory_path);

        # Obtaining the DATA
        self._test.log_output(f'{type(self).__name__}: BEGIN DATA CLEANING');
        self.__data: dict[str, pl.LazyFrame] = { };
        universalFilter: list = [ lambda lazyFrame: lazyFrame.filter(pl.col('Date').is_between(pl.date(2021, 1, 1), pl.date(2023, 12, 31))) ];
        #   1. House-Price-Index
        fileFilter: dict[str, list[Callable]] = { 'House-Price-Index': universalFilter };
        self.__data.update( housePriceIndex.read_files(fileFilter = fileFilter, dataGroup = type(self).__name__) );
        #   2. CPI
        fileFilter: dict[str, list[Callable]] = { 'CPI': universalFilter };
        self.__data.update( cpi.read_files(fileFilter = fileFilter, dataGroup = type(self).__name__) );
        #   3. Risk-Free Rate
        fileFilter: dict[str, list[Callable]] = { 'T-Bill': universalFilter };
        self.__data.update( tBill.read_files(fileFilter = fileFilter, dataGroup = type(self).__name__) );
        #   4. Real Return Rate
        fileFilter: dict[str, list[Callable]] = { 'Real-Return-Bond': universalFilter };
        self.__data.update( realReturnBond.read_files(fileFilter = fileFilter, dataGroup = type(self).__name__) );
        #   5. REIT
        fileFilter: dict[str, list[Callable]] = { 'REIT-Index': universalFilter };
        self.__data.update( reit.read_files(fileFilter = fileFilter, dataGroup = type(self).__name__) );
        #   6. tenYearTreasury
        fileFilter: dict[str, list[Callable]] = { 'tenYearTreasury': universalFilter };
        self.__data.update( tenYearTreasury.read_files(fileFilter = fileFilter, dataGroup = type(self).__name__) );
         #  7. Financial Security Data
        fileFilter: dict[str, list[Callable]] = { 'financial_security': [] };
        self.__data.update( finSecurity.read_files(fileFilter = fileFilter, dataGroup = type(self).__name__) );
        #   8. Earnings
        fileFilter: dict[str, list[Callable]] = { 'Average-Weekly-Earnings': universalFilter };
        self.__data.update( earnings.read_files(fileFilter = fileFilter, dataGroup = type(self).__name__) );
        #   9. Canadian Equity Returns
        fileFilter: dict[str, list[Callable]] = { 'S&P_TSX-Composite': universalFilter };
        self.__data.update( equityReturns.read_files(fileFilter = fileFilter, dataGroup = type(self).__name__) );
        #   10. Canadian Mortgage Rate
        fileFilter: dict[str, list[Callable]] = { 'Mortgage-Rate': universalFilter };
        self.__data.update( mortgageRate.read_files(fileFilter = fileFilter, dataGroup = type(self).__name__) );

        self._test.log_output(f'{type(self).__name__}: DATA CLEANING COMPLETE!\n\n');


    def __alignData(self, data: dict[str, pl.LazyFrame]) -> dict[str, pl.LazyFrame]:
        # 1. Aligning the 'Date's in EACH of the lazyFrame columns.
        data_aligned: dict[str, pl.LazyFrame] = self._alignDates(lazyFrame_dict = data);
        # 2. Record the difference in the number of values BEFORE and AFTER aligning.
        recordDiffs: pl.LazyFrame = pl.LazyFrame(schema = {'LAZYFRAME | column': pl.String, 'numBefore': pl.Int64, 'numAfter': pl.Int64, 'numDiff': pl.Int64});
        for key in data_aligned.keys():
            diffs: dict[str, Any] = self._find_diffs(name = key, before_lazyFrame = data[key], after_lazyFrame = data_aligned[key], diffColumns = ['Date']);
            recordDiffs = pl.concat([recordDiffs, diffs['numDiffs']], how = 'vertical');
        # 3. Log the result, then set the current data to the aligned data.
        self._test.log_output(' * Impact of Date-Alignmnt: ');
        self._test.log_output(recordDiffs.sort('numBefore', descending = True));
        return data_aligned;


    def create_files(self) ->  Self:
        # FUNCTIONS FOR CREATE_FILES() ---
        def analyzeHedges():
            self._test.log_output(f'{type(self).__name__}: BEGIN Q5 - ANALYZE HEDGES!');
            #   1. Aligning REQUIRED data to a set of dates:
            data: dict[str, pl.LazyFrame] = {key: lazyFrame for key, lazyFrame in self.__data.items()
                                             if key in ['House-Price-Index', 'T-Bill', 'Real-Return-Bond', 'CPI']};
            data = self.__alignData(data);
            #   2. Performing calculations on the NEW data
            #           A. CPI Mean is calculated for ALL the OUTPUTs
            cpi_mean: float = (
                data['CPI']
                .sort('Date').select( (pl.col('CPI_Raw').pct_change()).mean() )
                .collect().item()
            );
            #       Statistics on Real-Estate Series & Inflation ---  
            housePriceInfo: pl.LazyFrame = (
                data['House-Price-Index'].join(data['CPI'], on = 'Date', how = 'inner', validate = '1:1')
                .sort('Date').with_columns(pl.col(pl.Float64).pct_change()).drop_nulls()
            );
            housePrice_corr: float = housePriceInfo.select( pl.corr(pl.col('Index'), pl.col('CPI_Raw')) ).collect().item();
            housePrice_mean: float = housePriceInfo.select( pl.col('Index').mean() ).collect().item();
            #       Statistics on T-Bill & Inflation ---  
            tBillInfo: pl.LazyFrame = (
                data['T-Bill'].join(data['CPI'], on = 'Date', how = 'inner', validate = '1:1')
                .sort('Date')
                .with_columns([ pl.col('3-Month-T-Bill-Rate').shift(1), pl.col('CPI_Raw').pct_change() ])
                .drop_nulls()
            );
            tBill_corr: float = tBillInfo.select( pl.corr(pl.col('3-Month-T-Bill-Rate'), pl.col('CPI_Raw')) ).collect().item();
            tBill_mean: float = tBillInfo.select( pl.col('3-Month-T-Bill-Rate').mean() ).collect().item();
            #       Statistics on Real-Return & Inflation ---  
            realReturnInfo: pl.LazyFrame = (
                data['Real-Return-Bond'].join(data['CPI'], on = 'Date', how = 'inner', validate = '1:1')
                .sort('Date').with_columns(pl.col(pl.Float64).pct_change()).drop_nulls()
            );
            realReturn_corr: float = realReturnInfo.select( pl.corr(pl.col('Real-Return-Bond'), pl.col('CPI_Raw')) ).collect().item();
            realReturn_mean: float = realReturnInfo.select( pl.col('Real-Return-Bond').mean() ).collect().item();
            # Output the results into _OUTPUT.txt
            self._test.log_output(f'    * INDEX VS. CPI');
            self._test.log_output(f'        - CPI Correlation: {housePrice_corr}');
            self._test.log_output(f'        - housePrice Mean: {housePrice_mean}, cpi Mean: {cpi_mean}');
            self._test.log_output('');
            self._test.log_output(f'    * T-BILL VS. CPI');
            self._test.log_output(f'        - CPI Correlation: {tBill_corr}');
            self._test.log_output(f'        - tBill Mean:      {tBill_mean}, cpi Mean: {cpi_mean}');
            self._test.log_output('');
            self._test.log_output(f'    * REAL-RETURN VS. CPI');
            self._test.log_output(f'        - CPI Correlation: {realReturn_corr}');
            self._test.log_output(f'        - realReturn Mean: {realReturn_mean}, cpi Mean: {cpi_mean}');
            self._test.log_output(f'{type(self).__name__}: COMPLETED Q5 - ANALYZE HEDGES!');
            self._test.log_output('\n\n\n\n');
        
        def analyzeAppraisalBiases():
            self._test.log_output(f'{type(self).__name__}: BEGIN Q6 - CHECK APPRAISAL BIAS!');
            #   1. Aligning REQUIRED data to a set of dates:
            data: dict[str, pl.LazyFrame] = {key: lazyFrame for key, lazyFrame in self.__data.items()
                                             if key in ['House-Price-Index', 'REIT-Index', 'T-Bill', 'S&P_TSX-Composite']};
            data = self.__alignData(data);
            #   2. Computing the autocorrelation AND volatility of BASE Index
            housePrice_autoCorr: pl.LazyFrame = (
                data['House-Price-Index']
                .sort('Date').with_columns( pl.col('Index').pct_change() ).drop_nulls()
                .select([ (pl.corr( pl.col('Index'), pl.col('Index').shift(shiftNum))).alias(f'Index - [AutoCorr: {shiftNum} Mo]') 
                          for shiftNum in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]])
                .unpivot(on = pl.col(pl.Float64), variable_name = 'Columns', value_name = 'Autocorrelation')
            );
            reit_autoCorr: pl.LazyFrame = (
                data['REIT-Index']
                .sort('Date').with_columns( pl.col('REIT').pct_change() ).drop_nulls()
                .select([ (pl.corr( pl.col('REIT'), pl.col('REIT').shift(shiftNum))).alias(f'REIT - [AutoCorr: {shiftNum} Mo]') 
                            for shiftNum in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]])
                .unpivot(on = pl.col(pl.Float64), variable_name = 'Columns', value_name = 'Autocorrelation')
            );
            autoCorr = pl.concat([housePrice_autoCorr, reit_autoCorr], how = 'vertical');
            housePrice_vol: float = data['House-Price-Index'].sort('Date').select( pl.col('Index').pct_change().std() ).collect().item();
            reit_vol:       float = data['REIT-Index'].sort('Date').select( pl.col('REIT').pct_change().std() ).collect().item();
            #       3. Computing the Sharpe Ratio and Correlation
            sharpe: pl.LazyFrame = (
                data['House-Price-Index']
                .join(data['REIT-Index'], on = 'Date', how = 'inner', validate = '1:1')
                .join(data['T-Bill'], on = 'Date', how = 'inner', validate = '1:1')
                .join(data['S&P_TSX-Composite'], on = 'Date', how = 'inner', validate = '1:1')
                .sort('Date')
                .with_columns([ 
                    pl.col('Index').pct_change(),
                    pl.col('Index_Smoothed').pct_change(),
                    pl.col('REIT').pct_change(),
                    pl.col('3-Month-T-Bill-Rate').shift(1),
                    (((pl.col('TSX-Composite') + pl.col('Dividend')) / pl.col('TSX-Composite').shift(1)) - 1).alias('TSX-Composite')
                ])
                .drop_nulls()
                .with_columns([
                    (pl.col('Index') - pl.col('3-Month-T-Bill-Rate')).alias('Index_excessReturn'),
                    (pl.col('Index_Smoothed') - pl.col('3-Month-T-Bill-Rate')).alias('IndexSmoothed_excessReturn'),
                    (pl.col('REIT') - pl.col('3-Month-T-Bill-Rate')).alias('REIT_excessReturn'),
                ])
            );
            index_sharpeRatio:         float = sharpe.select( pl.col('Index_excessReturn').mean() / pl.col('Index_excessReturn').std() ).collect().item();
            indexSmoothed_sharpeRatio: float = sharpe.select( pl.col('IndexSmoothed_excessReturn').mean() / pl.col('IndexSmoothed_excessReturn').std() ).collect().item();
            reit_sharpeRatio:          float = sharpe.select( pl.col('REIT_excessReturn').mean() / pl.col('REIT_excessReturn').std() ).collect().item();
            index_corr:         float = sharpe.select( pl.corr(pl.col('Index'), pl.col('TSX-Composite')) ).collect().item();
            indexSmoothed_corr: float = sharpe.select( pl.corr(pl.col('Index_Smoothed'), pl.col('TSX-Composite')) ).collect().item();
            reit_corr:          float = sharpe.select( pl.corr(pl.col('REIT'), pl.col('TSX-Composite')) ).collect().item();
            # Output the results into _OUTPUT.txt
            self._test.log_output(f'    * AUTOCORRELATION CALCULATIONS:');
            self._test.log_output(autoCorr);
            self._test.log_output(f'        - housePrice Vol: {housePrice_vol}, reit Vol: {reit_vol}');
            self._test.log_output('');
            self._test.log_output(f'    * SHARPE & CORRELATION:');
            self._test.log_output(f'        - Index Sharpe-Ratio:    {index_sharpeRatio}, Index Smoothed Sharpe-Ratio:    {indexSmoothed_sharpeRatio},    REIT Sharpe-Ratio:    {reit_sharpeRatio}');
            self._test.log_output(f'        - Index TSX Correlation: {index_corr}, Index Smoothed TSX Correlation: {indexSmoothed_corr}, REIT TSX Correlation: {reit_corr}');
            self._test.log_output(f'{type(self).__name__}: COMPLETED Q6 - CHECK APPRAISAL BIAS!');
            self._test.log_output('\n\n\n\n');
        
        def analyzeFactorExposures():
            self._test.log_output(f'{type(self).__name__}: BEGIN Q7 - ANALYZE FACTOR EXPOSURES!');
            #   1. Aligning REQUIRED data to a set of dates:
            data: dict[str, pl.LazyFrame] = {key: lazyFrame for key, lazyFrame in self.__data.items()
                                             if key in ['House-Price-Index', 'REIT-Index', 'T-Bill', 'S&P_TSX-Composite', 'tenYearTreasury']};
            data = self.__alignData(data);
            #   2. Regressing Index & REIT on the TSX and tenYearTreasury
            #           A. Cleaning the data
            factorExposures: pl.LazyFrame =  (
                data['House-Price-Index']
                .join(data['REIT-Index'], on = 'Date', how = 'inner', validate = '1:1')
                .join(data['T-Bill'], on = 'Date', how = 'inner', validate = '1:1')
                .join(data['S&P_TSX-Composite'], on = 'Date', how = 'inner', validate = '1:1')
                .join(data['tenYearTreasury'], on = 'Date', how = 'inner', validate = '1:1')
                .sort('Date')
                .with_columns([ 
                    pl.col('Index').pct_change(),
                    pl.col('REIT').pct_change(),
                    pl.col('3-Month-T-Bill-Rate').shift(1),
                    (((pl.col('TSX-Composite') + pl.col('Dividend')) / pl.col('TSX-Composite').shift(1)) - 1).alias('TSX-Composite'),
                    pl.col('tenYearTreasury').diff()
                ])
                .drop_nulls()
                .with_columns([
                    (pl.col('Index') - pl.col('3-Month-T-Bill-Rate')).alias('Index_excessReturn'),
                    (pl.col('REIT') - pl.col('3-Month-T-Bill-Rate')).alias('REIT_excessReturn'),
                    (pl.col('TSX-Composite') - pl.col('3-Month-T-Bill-Rate')).alias('tsxComposite_excessReturn'),
                ])
            );
            #           B. Setting up the Pandas columns to calculate the Regression Model statistics
            index:           pd.DataFrame = factorExposures.select('Index_excessReturn').collect().to_pandas();
            reit:            pd.DataFrame = factorExposures.select('REIT_excessReturn').collect().to_pandas();
            factors:         pd.DataFrame = factorExposures.select(['tsxComposite_excessReturn', 'tenYearTreasury']).collect().to_pandas();
            #           C. Compute the regression statistics
            #               - Regression A: index ~ tsx + tenYearTreasury
            model_index             = sm.OLS(index, sm.add_constant(factors)).fit(cov_type = 'HAC', cov_kwds = {'maxlags': 3}, use_t = True);
            trackError_index: float = model_index.mse_resid ** 0.5;
            infoRatio_index: float  = model_index.params['const'] / trackError_index;
            #               - Regression B: index ~ tsx + tenYearTreasury
            model_reit              = sm.OLS(reit, sm.add_constant(factors)).fit(cov_type = 'HAC',  cov_kwds = {'maxlags': 3}, use_t = True);
            trackError_reit: float  = model_reit.mse_resid ** 0.5;
            infoRatio_reit: float   = model_reit.params['const'] / trackError_reit;
            # Output the results into _OUTPUT.txt
            self._test.log_output('     * INDEX REGRESSION:');
            self._test.log_output(model_index.summary());
            self._test.log_output(f' Tracking-Error: {trackError_index}, Info-Ratio: {infoRatio_index}');
            self._test.log_output('\n');
            self._test.log_output('     * REIT REGRESSION:');
            self._test.log_output(model_reit.summary());
            self._test.log_output(f' Tracking-Error: {trackError_reit}, Info-Ratio: {infoRatio_reit}');
            self._test.log_output('\n');
            self._test.log_output(f'{type(self).__name__}: COMPLETED Q7 - ANALYZE FACTOR EXPOSURES!');
            self._test.log_output('\n\n\n\n');
        
        def analyzeEquityLifecycle():
            # 1. Calculate the TOTAL Equity PER AGE
            equityAge = (
                self.__data['financial_security']
                .filter(pl.col('Statistic') == 'Total values')
                .filter((pl.col('Asset/Debt') == 'Principal residence') | (pl.col('Asset/Debt') == 'Mortgage on principal residence'))
                .pivot(on = 'Asset/Debt', on_columns = ['Principal residence', 'Mortgage on principal residence'], 
                       index = ['Date', 'Age-Group'], values = 'Value')
                .with_columns([ pl.col('Principal residence').cast(pl.Float64), pl.col('Mortgage on principal residence').cast(pl.Float64) ])
                .with_columns( (pl.col('Principal residence') - pl.col('Mortgage on principal residence')).alias('Total_Housing-Equity') )
                .select(['Date', 'Age-Group', 'Total_Housing-Equity'])
                .sort(['Date', 'Age-Group'])
            );
            # Output the results into _OUTPUT.txt
            self._test.log_output(f'{type(self).__name__}: BEGIN Q8 - ANALYZE EQUITY LIFECYCLE!');
            self._test.log_output(equityAge);
            self._test.log_output(f'{type(self).__name__}: COMPLETED Q8 - ANALYZE EQUITY LIFECYCLE!');
            self._test.log_output('\n\n\n\n');

        def analyzeGrowth():
            self._test.log_output(f'{type(self).__name__}: BEGIN Q9 - ANALYZE GROWTH!');
            #   1. Aligning REQUIRED data to a set of dates:
            data: dict[str, pl.LazyFrame] = {key: lazyFrame for key, lazyFrame in self.__data.items()
                                                if key in ['House-Price-Index', 'Average-Weekly-Earnings', 'S&P_TSX-Composite']};
            data = self.__alignData(data);
            #   2.  Computing the correlation of house-price with Average-Weekly-Earnings and TSX-Composite,
            #           A. Cleaning the data
            growth: pl.LazyFrame =  (
                data['House-Price-Index']
                .join(data['Average-Weekly-Earnings'], on = 'Date', how = 'inner', validate = '1:1')
                .join(data['S&P_TSX-Composite'], on = 'Date', how = 'inner', validate = '1:1')
                .sort('Date')
                .with_columns([ 
                    pl.col('Index_Seasonally-Adjusted').pct_change(),
                    pl.col('Average-Weekly-Earnings').pct_change(),
                    (((pl.col('TSX-Composite') + pl.col('Dividend')) / pl.col('TSX-Composite').shift(1)) - 1).alias('TSX-Composite'),
                ]).drop_nulls()
            );
            #       B. Computing the correlation
            housePrice_weeklyEarnings_corr: float = growth.select( pl.corr('Index_Seasonally-Adjusted', 'Average-Weekly-Earnings') ).collect().item();
            housePrice_tsxComposite_corr:   float = growth.select( pl.corr('Index_Seasonally-Adjusted', 'TSX-Composite') ).collect().item();
            # Output the results into _OUTPUT.txt
            self._test.log_output(f'     * housePrice-weeklyEarnings Correlation: {housePrice_weeklyEarnings_corr}');
            self._test.log_output(f'     * housePrice-tsxComposite   Correlation: {housePrice_tsxComposite_corr}');
            self._test.log_output(f'{type(self).__name__}: COMPLETED Q9 - ANALYZE GROWTH!');
            self._test.log_output('\n\n\n\n');

        def analyzeLeverage():
            self._test.log_output(f'{type(self).__name__}: BEGIN Q9 - ANALYZE LEVERAGE!');
            ltv: float = 0.80
            #   1. Aligning REQUIRED data to a set of dates:
            data: dict[str, pl.LazyFrame] = {key: lazyFrame for key, lazyFrame in self.__data.items()
                                             if key in ['House-Price-Index', 'REIT-Index', 'T-Bill', 'Mortgage-Rate']};
            data = self.__alignData(data);
            #   2.  Computing the correlation of house-price with Average-Weekly-Earnings and TSX-Composite,
            #           A. Cleaning the data
            leverage: pl.LazyFrame = (
                data['House-Price-Index']
                .join(data['REIT-Index'], on = 'Date', how = 'inner', validate  = '1:1')
                .join(data['T-Bill'], on = 'Date', how = 'inner', validate = '1:1')
                .join(data['Mortgage-Rate'], on='Date', how = 'inner', validate = '1:1')
                .sort('Date')
                .with_columns([
                    pl.col('Index').pct_change(),           pl.col('REIT').pct_change(),
                    pl.col('3-Month-T-Bill-Rate').shift(1), pl.col('Mortgage-Rate').shift(1)
                ]).with_columns( ((pl.col('Index') - ltv * pl.col('Mortgage-Rate')) / (1 - ltv) ).alias('Index_Levered') )
                .drop_nulls()
                .with_columns([
                    (pl.col(column) - pl.col('3-Month-T-Bill-Rate')).alias(f'{column}_excessReturn')
                    for column in ['Index', 'Index_Levered', 'REIT']
                ])
            );
            #           B. Calculate mean, volatility and Sharpe ratio
            results = pl.concat([
                leverage.select([
                    pl.lit(column).alias('Asset'),
                    pl.col(column).mean().alias('Mean'),
                    pl.col(column).std().alias('Volatility'),
                    ( pl.col(f'{column}_excessReturn').mean() / pl.col(f'{column}_excessReturn').std() ).alias('Sharpe-Ratio') 
                ])
                for column in ['Index', 'Index_Levered', 'REIT']
                ], how='vertical');
            # Output the results into _OUTPUT.txt
            self._test.log_output(results);
            self._test.log_output( f'{type(self).__name__}: COMPLETED - ANALYZE LEVERAGE!');
            self._test.log_output('\n\n\n\n');

        

        # RUNNING CREATE_FILES() ---
        analyzeHedges();
        analyzeAppraisalBiases();
        analyzeFactorExposures();
        analyzeEquityLifecycle();
        analyzeGrowth();
        analyzeLeverage();
        return self;