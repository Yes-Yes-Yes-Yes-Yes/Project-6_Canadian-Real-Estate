import time

from test import TEST
from input import *
from base import BASE
from sensitivity_A import SENSITIVITY_A
from sensitivity_B import SENSITIVITY_B
from sensitivity_C import SENSITIVITY_C

# MAIN.PY ---
#   Hub where all functions are run and cursory changes are made.
#   EX: Changing the file-path parameters of an INPUT class

# The current-working-directory should START at '~\<Project-Name>\'
project_directory_relativePath: str = r'.';



def main():
    #   0. Instantiating the TEST class
    test = TEST(project_directory_path = project_directory_relativePath);

    #   1. Instantiating the INPUT classes
    housePriceIndex = TENANT__HOUSE_PRICE_INDEX(test = test, project_directory_path = project_directory_relativePath);
    cpi             = STATS_CAN__CPI(test = test, project_directory_path = project_directory_relativePath);
    tBill           = STATS_CAN__T_BILL(test = test, project_directory_path = project_directory_relativePath);
    realReturnBond  = BLACKROCK__REAL_RETURN_BOND(test = test, project_directory_path = project_directory_relativePath);
    reit            = BLACKROCK__REIT(test = test, project_directory_path = project_directory_relativePath);
    tenYearTreasury = BANK_OF_CAN__TEN_YEAR_TREASURY(test = test, project_directory_path = project_directory_relativePath);
    finSecurity     = STATS_CAN_FINANCIAL_SECURITIES(test = test, project_directory_path = project_directory_relativePath);
    earnings        = STATS_CAN__EARNINGS(test = test, project_directory_path = project_directory_relativePath);
    equityReturns   = COMPUSTAT__EQUITY(test = test, project_directory_path = project_directory_relativePath);
    mortgageRate    = STATS_CAN__MORTGAGE_RATE(test = test, project_directory_path = project_directory_relativePath);
    

    #   2. Instantiating the OUTPUT classes
    base = BASE(
        housePriceIndex = housePriceIndex, cpi = cpi, 
        tBill = tBill, realReturnBond = realReturnBond, 
        reit = reit,
        tenYearTreasury = tenYearTreasury, 
        finSecurity = finSecurity,
        earnings = earnings, equityReturns = equityReturns,
        mortgageRate = mortgageRate,
        test = test, project_directory_path = project_directory_relativePath
    );
    sensitivity_A = SENSITIVITY_A(
        housePriceIndex = housePriceIndex, cpi = cpi, 
        tBill = tBill, realReturnBond = realReturnBond, 
        reit = reit,
        tenYearTreasury = tenYearTreasury, 
        finSecurity = finSecurity,
        earnings = earnings, equityReturns = equityReturns,
        mortgageRate = mortgageRate,
        test = test, project_directory_path = project_directory_relativePath
    );
    sensitivity_B = SENSITIVITY_B(
        housePriceIndex = housePriceIndex, cpi = cpi, 
        tBill = tBill, realReturnBond = realReturnBond, 
        reit = reit,
        tenYearTreasury = tenYearTreasury, 
        finSecurity = finSecurity,
        earnings = earnings, equityReturns = equityReturns,
        mortgageRate = mortgageRate,
        test = test, project_directory_path = project_directory_relativePath
    );
    sensitivity_C = SENSITIVITY_C(
        housePriceIndex = housePriceIndex, cpi = cpi, 
        tBill = tBill, realReturnBond = realReturnBond, 
        reit = reit,
        tenYearTreasury = tenYearTreasury, 
        finSecurity = finSecurity,
        earnings = earnings, equityReturns = equityReturns,
        mortgageRate = mortgageRate,
        test = test, project_directory_path = project_directory_relativePath
    );
   
    
    #   3. Running main()...
    base.create_files();
    sensitivity_A.create_files();
    sensitivity_B.create_files();
    sensitivity_C.create_files();
    return;



if __name__ == '__main__':
    start_time: float = time.time();
    
    main();

    print('-------------------------------------------------------------');
    print(f'TOTAL RUNTIME: {round(time.time() - start_time, 5)} Seconds!');
    print('-------------------------------------------------------------');
