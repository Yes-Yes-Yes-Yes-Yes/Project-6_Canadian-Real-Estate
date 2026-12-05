from abc import ABC, abstractmethod
from itertools import chain
from typing_extensions import Self, Callable

import os
import zipfile as zf
import yfinance as yf
import polars as pl

from test import TEST

# INPUT.PY --- 
#   Handles all tasks related to reading + cleaning data.



class INPUT_DIRECTORY(ABC):
    def __init__(self, test: TEST, project_directory_path: str = r'.'):
        self._test = test;
        self._globalInput_directory_path: str = os.path.join(project_directory_path, r'data');
        if not os.path.exists(self._globalInput_directory_path): os.mkdir(self._globalInput_directory_path);


    # read_files(fileFilter, dataGroup) reads ALL files from '~\data\' AND _.parquet files from '~\data\<dataGroup>\' directories and EITHER:
    #   A. Reads all _.parquet files.
    #   B. Reads ALL other fileTypes, formats the lazyFrame, applies the given filters per file, and converts the lazyFrame into a _.parquet file to be stored inside of the '~\data\<dataGroup>\' directory.
    # Then return a dictionary of lazyFrames.
    #   - The file_name MUST added inside of fileFiler to be read.
    #   - If a _.parquet file and another file share the same name, the OTHER file will NOT be read in to enable faster reading of data.
    def read_files(self, fileFilter: dict[str, list[Callable]], dataGroup: str) -> dict[str, pl.LazyFrame]:
        dataGroup_directory_path: str = os.path.join(self._globalInput_directory_path, dataGroup);
        if not os.path.exists(dataGroup_directory_path): os.mkdir(dataGroup_directory_path);

        globalEntries:    os._ScandirIterator = [entry for entry in os.scandir(self._globalInput_directory_path)
                                                 if entry.is_file()];
        dataGroupEntries: os._ScandirIterator = [entry for entry in os.scandir(dataGroup_directory_path)
                                                 if entry.is_file() and entry.name.endswith('.parquet')];
        allEntries: os._ScandirIterator = chain(globalEntries, dataGroupEntries);
        allEntries = sorted(allEntries, key = lambda entry: entry.stat().st_mtime, reverse = True);

        lazyFrame_files: dict[str, pl.LazyFrame] = {};
        for entry in allEntries:
            file_name:      str = os.path.splitext(entry.name)[0];
            file_extension: str = os.path.splitext(entry.name)[1];
            if file_name not in fileFilter.keys():  continue;
            if file_name in lazyFrame_files.keys(): continue;

            if entry.name.endswith('.parquet'):  lazyFrame_files[file_name] = pl.scan_parquet(entry.path);         continue;
            else:                                lazyFrame_files[file_name] = self._format_lazyFrame(file_name, entry.path);
            
            for filter in fileFilter[file_name]: lazyFrame_files[file_name] = lazyFrame_files[file_name].pipe(filter);
            lazyFrame_files[file_name].sink_parquet(path = os.path.join(dataGroup_directory_path, entry.name.replace(file_extension, '.parquet')));
        return lazyFrame_files;


    @abstractmethod
    # _format_lazyFrame(file_name, path) reformats the lazyFrame to correct conventions/dataTypes.
    #   - Verifies the data and if an issue is found, logs the file which caused the issue AND immediately terminates the program.
    def _format_lazyFrame(self, file_name: str, path: str) -> pl.LazyFrame: return


    # _remove_nullDupes(file_name, lazyFrame_file) removes NULL values across ALL columns, and duplicate-values selected columns from the lazyFrame.
    #   - Logs the number of NULL values removed OR dupliate-values removed.
    def _remove_nullDupes(self, file_name: str, lazyFrame_file: pl.LazyFrame, dupeBy: list[str] = ['Date']) -> pl.LazyFrame:
        # FUNCTIONS FOR REMOVE_NULLDUPES() ---
        #   * remove_nullValues() removes all rows in which there exists a NULL value in ANY column.
        def remove_nullValues() -> pl.LazyFrame:
            lazyFrame: pl.LazyFrame = lazyFrame_file.drop_nulls();
            numRemoved: int = lazyFrame_file.collect().height - lazyFrame.collect().height;
            if (numRemoved != 0): self._test.log_output(f' * {file_name}: {numRemoved} ROWS WERE REMOVED DUE TO NULL VALUES!');
            return lazyFrame;
        #   * remove_duplicateValues() removes duplicate Dates.
        def remove_duplicateValues() -> pl.LazyFrame:
            lazyFrame: pl.LazyFrame = lazyFrame_file.unique(subset = dupeBy, keep = 'first', maintain_order = True);
            numRemoved: int = lazyFrame_file.collect().height - lazyFrame.collect().height;
            if (numRemoved != 0): self._test.log_output(f' * {file_name}: {numRemoved} ROWS WERE REMOVED DUE TO DUPLICATE VALUES!');
            return lazyFrame;
        
        # RUNNING REMOVE_NULLDUPES() ---
        lazyFrame_file = remove_nullValues();
        lazyFrame_file = remove_duplicateValues();
        lazyFrame_file = lazyFrame_file.sort(dupeBy);
        return lazyFrame_file;





class TENANT__HOUSE_PRICE_INDEX(INPUT_DIRECTORY):
    def _format_lazyFrame(self, file_name: str, path: str) -> pl.LazyFrame:
        lazyFrame_file: pl.LazyFrame = pl.scan_csv(path, infer_schema = False, skip_lines = 1, has_header = True);
        lazyFrame_file = lazyFrame_file.select(~pl.selectors.contains('duplicated'));
        
        # Defining column names, dataTypes, and column-specfic requirements.
        column_dataTypes: dict[str, pl.Expr] = {
            '':                  (pl.col('').str.to_date(format = '%b-%Y').dt.month_start()).alias('Date'),
            'Index':             (pl.col('Index').cast(pl.Float64)).alias('Index'),
            'Smoothed Index':    (pl.col('Smoothed Index').cast(pl.Float64)).alias('Index_Smoothed'),
            'SA Index':          (pl.col('SA Index').cast(pl.Float64)).alias('Index_Seasonally-Adjusted'),
            'Smoothed SA Index': (pl.col('Smoothed SA Index').cast(pl.Float64)).alias('Index_Seasonally-Adjusted_Smoothed'),
            'Sales Pair Count':  (pl.col('Sales Pair Count').cast(pl.Float64)).alias('Sales-Pair-Count')

        }
        column_dataTypes = {col : column_dataTypes[col] for col in column_dataTypes.keys()
                            if col in lazyFrame_file.collect_schema().names()};
        lazyFrame_file = lazyFrame_file.select(column_dataTypes.values());
        lazyFrame_file = self._remove_nullDupes(file_name = file_name, lazyFrame_file = lazyFrame_file, dupeBy = ['Date']);        
        return lazyFrame_file;



class STATS_CAN__CPI(INPUT_DIRECTORY):
    def _format_lazyFrame(self, file_name: str, path: str) -> pl.LazyFrame:
        lazyFrame_file: pl.LazyFrame = pl.scan_csv(path, infer_schema = False, skip_lines = 11, has_header = False, null_values = ['..']);
        lazyFrame_file = lazyFrame_file.with_row_index().filter(pl.col('index') <= 1353).drop('index');
        
        # Defining column names, dataTypes, and column-specfic requirements.
        column_dataTypes: dict[str, pl.Expr] = {
            'column_1': (pl.col('column_1').str.to_date(format = '%B %Y').dt.month_start()).alias('Date'),
            'column_2': (pl.col('column_2').cast(pl.Float64)).alias('CPI_Raw')
        }
        column_dataTypes = {col : column_dataTypes[col] for col in column_dataTypes.keys()
                            if col in lazyFrame_file.collect_schema().names()};
        lazyFrame_file = lazyFrame_file.select(column_dataTypes.values());
        lazyFrame_file = self._remove_nullDupes(file_name = file_name, lazyFrame_file = lazyFrame_file, dupeBy = ['Date']);
        return lazyFrame_file;



class STATS_CAN__T_BILL(INPUT_DIRECTORY):
    def _format_lazyFrame(self, file_name: str, path: str) -> pl.LazyFrame:
        lazyFrame_file: pl.LazyFrame = pl.scan_csv(path, infer_schema = False, skip_lines = 12, has_header = False, null_values = ['-99999', '..']);
        lazyFrame_file = lazyFrame_file.with_row_index().filter(pl.col('index') <= 778).drop('index');
        
        # Defining column names, dataTypes, and column-specfic requirements.
        column_dataTypes: dict[str, pl.Expr] = {
            'column_0': (pl.col('column_0').str.to_date(format = '%B %Y').dt.month_start()).alias('Date'),
            'column_1': ((pl.col('column_1').cast(pl.Float64) / 100) / 12).alias('3-Month-T-Bill-Rate')
        }
        column_dataTypes = {col : column_dataTypes[col] for col in column_dataTypes.keys()
                            if col in lazyFrame_file.collect_schema().names()};
        lazyFrame_file = lazyFrame_file.select(column_dataTypes.values());
        lazyFrame_file = self._remove_nullDupes(file_name = file_name, lazyFrame_file = lazyFrame_file, dupeBy = ['Date']);
        return lazyFrame_file;



class BLACKROCK__REAL_RETURN_BOND(INPUT_DIRECTORY):
    def _format_lazyFrame(self, file_name: str, path: str) -> pl.LazyFrame:
        lazyFrame_file: pl.LazyFrame = pl.read_excel(path, sheet_name = 'Historical', infer_schema_length = 0, has_header = True).lazy();
        # Defining column names, dataTypes, and column-specfic requirements.
        column_dataTypes: dict[str, pl.Expr] = {
            'As Of':       (pl.col('As Of').str.to_date(format = '%b %d, %Y')).alias('Date'),
            'Index Level': (pl.col('Index Level').replace('--', None).cast(pl.Float64)).alias('Real-Return-Bond')
        }
        column_dataTypes = {col : column_dataTypes[col] for col in column_dataTypes.keys()
                            if col in lazyFrame_file.collect_schema().names()};
        lazyFrame_file = lazyFrame_file.select(column_dataTypes.values());

        # Convert the DAILY data to MONTHLY
        if all(col in lazyFrame_file.collect_schema().names() for col in ['Date', 'Real-Return-Bond']):
                # Obtain the LAST REIT Index Level at the end of EACH MONTH
                lazyFrame_file = lazyFrame_file.sort('Date').group_by_dynamic('Date', every = '1mo').agg(pl.col('Real-Return-Bond').last());
        
        lazyFrame_file = self._remove_nullDupes(file_name = file_name, lazyFrame_file = lazyFrame_file, dupeBy = ['Date']);
        return lazyFrame_file;



class BLACKROCK__REIT(INPUT_DIRECTORY):
    def _format_lazyFrame(self, file_name: str, path: str) -> pl.LazyFrame:
        lazyFrame_file: pl.LazyFrame = pl.read_excel(path, sheet_name = 'Historical', infer_schema_length = 0, has_header = True).lazy();
        # Defining column names, dataTypes, and column-specfic requirements.
        column_dataTypes: dict[str, pl.Expr] = {
            'As Of':       (pl.col('As Of').str.to_date(format = '%b %d, %Y')).alias('Date'),
            'Index Level': (pl.col('Index Level').replace('--', None).cast(pl.Float64)).alias('REIT')
        }
        column_dataTypes = {col : column_dataTypes[col] for col in column_dataTypes.keys()
                            if col in lazyFrame_file.collect_schema().names()};
        lazyFrame_file = lazyFrame_file.select(column_dataTypes.values());

        # Convert the DAILY data to MONTHLY
        if all(col in lazyFrame_file.collect_schema().names() for col in ['Date', 'REIT']):
            # Obtain the LAST REIT Index Level at the end of EACH MONTH
            lazyFrame_file = lazyFrame_file.sort('Date').group_by_dynamic('Date', every = '1mo').agg(pl.col('REIT').last());

        lazyFrame_file = self._remove_nullDupes(file_name = file_name, lazyFrame_file = lazyFrame_file, dupeBy = ['Date']);
        return lazyFrame_file;



class BANK_OF_CAN__TEN_YEAR_TREASURY(INPUT_DIRECTORY):
    def _format_lazyFrame(self, file_name: str, path: str) -> pl.LazyFrame:
        lazyFrame_file: pl.LazyFrame = pl.scan_csv(path, infer_schema = False, skip_lines = 11, has_header = True);
        # Defining column names, dataTypes, and column-specfic requirements.
        column_dataTypes: dict[str, pl.Expr] = {
            'Date':    (pl.col('Date').str.to_date(format = '%Y-%m').dt.month_start()).alias('Date'),
            'V122543': (pl.col('V122543').str.strip_chars().cast(pl.Float64) / 100).alias('tenYearTreasury')
        }
        column_dataTypes = {col : column_dataTypes[col] for col in column_dataTypes.keys()
                            if col in lazyFrame_file.collect_schema().names()};
        lazyFrame_file = lazyFrame_file.select(column_dataTypes.values());
        lazyFrame_file = self._remove_nullDupes(file_name = file_name, lazyFrame_file = lazyFrame_file, dupeBy = ['Date']);
        return lazyFrame_file;




class STATS_CAN_FINANCIAL_SECURITIES(INPUT_DIRECTORY):
    def _format_lazyFrame(self, file_name: str, path: str) -> pl.LazyFrame:
        lazyFrame_file: pl.LazyFrame = pl.scan_csv(path, infer_schema = False, has_header = True);
        # Defining column names, dataTypes, and column-specfic requirements.
        column_dataTypes: dict[str, pl.Expr] = {
            'REF_DATE':         (pl.col('REF_DATE').str.to_date(format = '%Y')).alias('Date'),
            'Age group':        (pl.col('Age group').cast(pl.String)).alias('Age-Group'),
            'Assets and debts': (pl.col('Assets and debts').cast(pl.String)).alias('Asset/Debt'),
            'VALUE':            (pl.col('VALUE').cast(pl.String)).alias('Value'),
            'Statistics':       (pl.col('Statistics').cast(pl.String)).alias('Statistic')
        }
        column_dataTypes = {col : column_dataTypes[col] for col in column_dataTypes.keys()
                            if col in lazyFrame_file.collect_schema().names()};
        lazyFrame_file = lazyFrame_file.select(column_dataTypes.values());
        lazyFrame_file = self._remove_nullDupes(file_name = file_name, lazyFrame_file = lazyFrame_file, dupeBy = ['Date', 'Age-Group', 'Asset/Debt', 'Statistic']);
        return lazyFrame_file;



class STATS_CAN__EARNINGS(INPUT_DIRECTORY):
    def _format_lazyFrame(self, file_name: str, path: str) -> pl.LazyFrame:
        lazyFrame_file: pl.LazyFrame = pl.scan_csv(path, infer_schema = False, skip_lines = 11, has_header = False);
        lazyFrame_file = lazyFrame_file.with_row_index().filter(pl.col('index') <= 308).drop('index');
        
        # Defining column names, dataTypes, and column-specfic requirements.
        column_dataTypes: dict[str, pl.Expr] = {
            'column_1': (pl.col('column_1').str.to_date(format = '%B %Y').dt.month_start()).alias('Date'),
            'column_6': (pl.col('column_6')
                         .str.replace_all(',', '')
                         .str.replace_all('[A-Z]', '')
                         .cast(pl.Float64)).alias('Average-Weekly-Earnings')
        }
        column_dataTypes = {col : column_dataTypes[col] for col in column_dataTypes.keys()
                            if col in lazyFrame_file.collect_schema().names()};
        lazyFrame_file = lazyFrame_file.select(column_dataTypes.values());
        lazyFrame_file = self._remove_nullDupes(file_name = file_name, lazyFrame_file = lazyFrame_file, dupeBy = ['Date']);
        return lazyFrame_file;



class COMPUSTAT__EQUITY(INPUT_DIRECTORY):
    def _format_lazyFrame(self, file_name: str, path: str) -> pl.LazyFrame:
        lazyFrame_file: pl.LazyFrame = pl.scan_csv(path, infer_schema = False, has_header = True);        
        # Defining column names, dataTypes, and column-specfic requirements.
        column_dataTypes: dict[str, pl.Expr] = {
            'datadate': (pl.col('datadate').str.to_date(format = '%Y-%m-%d').dt.month_start()).alias('Date'),
            'prccm':    (pl.col('prccm').cast(pl.Float64)).alias('TSX-Composite'),
            'dvpsxm':   (pl.col('dvpsxm').cast(pl.Float64)).alias('Dividend')
        }
        column_dataTypes = {col : column_dataTypes[col] for col in column_dataTypes.keys()
                            if col in lazyFrame_file.collect_schema().names()};
        lazyFrame_file = lazyFrame_file.select(column_dataTypes.values());
        lazyFrame_file = self._remove_nullDupes(file_name = file_name, lazyFrame_file = lazyFrame_file, dupeBy = ['Date']);
        return lazyFrame_file;



class STATS_CAN__MORTGAGE_RATE(INPUT_DIRECTORY):
    def _format_lazyFrame(self, file_name: str, path: str) -> pl.LazyFrame:
        lazyFrame_file: pl.LazyFrame = pl.scan_csv(path, infer_schema = False, has_header = True);        
        # Defining column names, dataTypes, and column-specfic requirements.
        column_dataTypes: dict[str, pl.Expr] = {
             'REF_DATE': (pl.col('REF_DATE').str.to_date(format = '%Y-%m')).alias('Date'),
             'VALUE':    ((1 + pl.col('VALUE').cast(pl.Float64) / 200)** (1 / 6) - 1).alias('Mortgage-Rate'),
        }
        column_dataTypes = {col : column_dataTypes[col] for col in column_dataTypes.keys()
                            if col in lazyFrame_file.collect_schema().names()};
        lazyFrame_file = lazyFrame_file.select(column_dataTypes.values());
        lazyFrame_file = self._remove_nullDupes(file_name = file_name, lazyFrame_file = lazyFrame_file, dupeBy = ['Date']);
        return lazyFrame_file;