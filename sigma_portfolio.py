#Portfolio VaR  optimization using Dwave optimizer
#Author: Juan David Suarez


# TODO: Import any required packages here
from dimod import Binary, ConstrainedQuadraticModel, Integer,Real, quicksum
from dwave.system import LeapHybridCQMSampler
import pandas as pd
import numpy as np
from itertools import product

def define_variables(stockcodes,max_limit):
    """Define the variables to be used for the CQM.
    Args:
        stockcodes (list): List of stocks under consideration
    
    Returns:
        stocks (list): 
            List of variables named 's_{stk}' for each stock stk in stockcodes, where stk is replaced by the stock code.
    """

    # TODO: Define your list of variables and call it stocks
    ## Hint: Remember to import the required package at the top of the file for Binary variables
     # Defining and adding variables to the CQM model
    x ={s: Integer("%s" % s, lower_bound=0, upper_bound=max_limit[s]) for s in stockcodes}

    return x



def build_cqm(stocks, cqm_variables,data,fcst_rtn,cov_matrix,budget):
    cqm =ConstrainedQuadraticModel() 
    
    M=1e6
    rtn_series=(data/data.shift(1)-1).dropna()
    pnl_value=(data-data.shift(1)).dropna()
    cov_matrix=rtn_series.cov()

    T=rtn_series.shape[0]
    LastPrice=data.iloc[-1]
    
    x=cqm_variables
    y={t:Binary(f'binary_{t}') for t in range(T)}
    r_eps=Real('r_eps',lower_bound=0)

    z=budget*0.02 # VaR of 0.02 daily
    confidence_var=0.1
    risk_coeficiente=0.5

    # Defining risk expression
    sigma = 0
    for s1, s2 in product(stocks, stocks):
        coeff = cov_matrix[s1][s2] * LastPrice[s1] * LastPrice[s2]
        sigma = sigma + coeff * x[s1] * x[s2]

    # Defining the returns expression
    returns = 0
    for s in stocks:
        returns = returns + LastPrice[s] * fcst_rtn[s] * x[s]


    # Add Constraints of budget
    cqm.add_constraint(quicksum([x[s] * LastPrice[s] for s in stocks]) <= budget,label="upper_budget")
    cqm.add_constraint(quicksum([x[s] * LastPrice[s] for s in stocks]) >= 0.995 * budget,label="lower_budget")

    # VaR Constraints:
    cqm.add_constraint(-r_eps<=z,label="VaR Risk limit condition")

    # VaR is surpass?
    for idx in range(T):
        #print(x)
        #print(quicksum([pnl_value[s].iloc[idx]*x[s]+M*(1-y[idx]) for s in stocks]))
        cqm.add_constraint(r_eps-quicksum([pnl_value[s].iloc[idx]*x[s]+M*(1-y[idx]) for s in stocks])<=0, label=f'var_restriction_{idx}')
    
    # Ensure that alpha threshold is met
    cqm.add_constraint(quicksum([y[t] for t in y])>=round((1-confidence_var)*T,0),label="VaR Risk alpha condition")

    # Objective: minimize mean-variance expression
    cqm.set_objective(risk_coeficiente * sigma - returns)

    #cqm.substitute_self_loops()

    return cqm

def sample_cqm(cqm):

    # TODO: Define your sampler as LeapHybridCQMSampler
    ## Hint: Remember to import the required package at the top of the file
    sampler=LeapHybridCQMSampler()    

    # TODO: Sample the ConstrainedQuadraticModel cqm and store the result in sampleset
    sampleset=sampler.sample_cqm(cqm, time_limit=15,label='Portfolio Optimization')


    return sampleset
def process_sampleset(sampleset, stockcodes):
    """Read in sampleset returned from sample_cqm command and display solution."""

    # Find the first feasible solution
    first_run = True
    feasible = False
    for sample, feas in sampleset.data(fields=['sample','is_feasible']):
        if first_run:
            best_sample = sample
        if feas:
            best_sample = sample
            feasible = True
            break

    # Print the solution as which stocks to buy
    print("Solution:\n")
    if not feasible:
        print("No feasible solution found.\n")
    else:
        print("Best feasible solution found:")
        buy_order={}
        for stk in stocks:
            buy_order[f'{stk}'] = best_sample[stk]
        print(buy_order)
    print("\n")


data=pd.read_csv('ClosePrice.csv',index_col=0,parse_dates=True)
data_monthly=data.resample('ME').last()
last_price=data.iloc[-1]
rtn=(data/data.shift(1)-1).dropna().iloc[-10:]
cov=rtn.cov()*252
stocks=data.columns

forecast=(data_monthly/data_monthly.shift(1)-1).dropna().mean()*12

budget=1000000
init_holdings = {s: 0 for s in stocks}
max_num_shares = (budget / last_price).astype(int)
#print(init_holdings,max_num_shares)

print('############################','Prueba')

cqm_var=define_variables(stocks,max_num_shares)
cqm=build_cqm(stocks, cqm_var,data.iloc[-21:],forecast,cov,budget)
sampleset=sample_cqm(cqm)


print('############################','Run succesfull')
import utilities

solution=sampleset.first
print('Solution is feasible: ',solution.is_feasible)
print(solution)
buy_order={}
if solution.is_feasible==True:
    for s in stocks: 
        buy_order[s]=solution.sample[s]
    print(buy_order)
else:
    print('No Feasible Solution')

process_sampleset(sampleset, stocks)

