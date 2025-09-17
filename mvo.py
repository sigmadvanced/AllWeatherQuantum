# -*- coding: utf-8 -*-
"""
Created on Tue Aug 19 13:52:18 2025

@author: Laptop
"""
import numpy as np  # NumPy
import pandas as pd  # pandas
# put the hour in NY or bogota
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

class max_expected_rtn():
    def __init__(self, insts, data, forecast_rnt_dict, vol_rnt_dict,date):
        self.insts = insts
        self.data = data
        self.fcst_rnt = forecast_rnt_dict
        self.fcst_vol = vol_rnt_dict
        self.date = date
    
    def optimize(self):
        
        daily_dic={}
        forecast_rtn=[]
        three_years_ago = self.date - pd.DateOffset(years=3)
        
        num_stocks=len(self.insts)
        
        for inst in self.insts:
            daily_dic[inst]=self.data[inst]['Adj Close'][inst]
            # This is the forecast for the monthly return
            forecast_rtn.append(self.fcst_rnt[inst])
        
        daily_df=pd.concat(daily_dic,axis=1)
        daily_rtn=(daily_df/daily_df.shift(1)-1).loc[three_years_ago:]
        #cov_matrix=daily_rtn.cov()*252 # Covariance at annualized 
        
        # The problem must be in la grange optimization
        # Optimization objetive
        # Can be max expected return 
        
        def max_expected_rtn(weights):
            return -np.dot(weights,forecast_rtn)
                
        # Constraints formulas (must be a function of weights)
        
        def budget_constraints(weights):
            return np.sum(weights)-1
    
        
        # Specify bounds for weights (0,1) is for long only and (-1,1) us for short selling
        
        weight_bounds = [[0, 1]] * num_stocks # if a have different longs and shorts i can put the constraint for each asset
        
        constraints = [
                {'type': 'eq', 'fun': budget_constraints},
                # You can add more constraints for other sectors
            ]
        initial_weights = np.ones(num_stocks) / num_stocks

        
        result = minimize(max_expected_rtn, initial_weights, method='SLSQP', 
                  constraints=constraints, bounds=weight_bounds, 
                  options={'ftol': 1e-6})
        
        weights={}
        for i,indx in enumerate(result.x):
            weights[self.insts[i]]=round(indx,3)
                            
        return weights
def variance(weights, cov_matrix):
    portfolio_variance = np.dot(weights.T, np.dot(cov_matrix, weights))
    return  portfolio_variance  
        
def budget_constraints(weights):
        return np.sum(weights)-1
        
class mvo():
    def __init__(self, insts, data, forecast_rnt_dict, vol_rnt_dict,date):
        self.insts = insts
        self.data = data
        self.fcst_rnt = forecast_rnt_dict
        self.fcst_vol = vol_rnt_dict
        self.date = date
    
    def optimize(self):
        
        daily_dic={}
        forecast_rtn=[]
        three_years_ago = self.date - pd.DateOffset(years=3)        
        
        num_stocks=len(self.insts)
        
        
        for inst in self.insts:
            daily_dic[inst]=self.data[inst]['Adj Close'][inst]
            # This is the forecast for the monthly return
            forecast_rtn.append(self.fcst_rnt[inst])
            
        daily_df=pd.concat(daily_dic,axis=1)
        daily_rtn=(daily_df/daily_df.shift(1)-1).loc[three_years_ago:]
        #cov_mx=daily_rtn.cov()*252 # Covariance at annualized 
        #lw = LedoitWolf().fit(daily_rtn)
        #cov_mx= lw.covariance_*252
        m_df=daily_df.resample('m').last()
        monthly_rtn=((m_df/m_df.shift(1)-1).loc[three_years_ago:])#252 # Covariance at annualized 
        #cov_mx=daily_rtn.cov()*252
        lw = LedoitWolf().fit(monthly_rtn)
        cov_mx= lw.covariance_*12

        # Specify bounds for weights (0,1) is for long only and (-1,1) us for short selling
        
        weight_bounds = [[0, 1]] * num_stocks # if a have different longs and shorts i can put the constraint for each asset
        
        constraints = [
                {'type': 'eq', 'fun': budget_constraints}
            ]
        initial_weights = np.ones(num_stocks) / num_stocks

        
        result = minimize(variance, initial_weights, args=(cov_mx)
                          ,method='SLSQP', 
                  constraints=constraints, bounds=weight_bounds, 
                  )
        weights={}
        for i,indx in enumerate(result.x):
            weights[self.insts[i]]=round(indx,3)
        
        return weights

def var(weights, return_matrix, level):
    port_rtns = return_matrix @ weights   # T-length vector
    return -np.quantile(port_rtns, level)
        

        
class min_var():
    def __init__(self, insts, data, forecast_rnt_dict, vol_rnt_dict,date):
        self.insts = insts
        self.data = data
        self.fcst_rnt = forecast_rnt_dict
        self.fcst_vol = vol_rnt_dict
        self.date = date
    
    def optimize(self):
        
        daily_dic={}
        forecast_rtn=[]
        three_years_ago = self.date - pd.DateOffset(years=2)   
        significance_level=0.05
        
        num_stocks=len(self.insts)
        
        
        for inst in self.insts:
            daily_dic[inst]=self.data[inst]['Adj Close'][inst]
            # This is the forecast for the monthly return
            forecast_rtn.append(self.fcst_rnt[inst])
            
        daily_df=pd.concat(daily_dic,axis=1)
        daily_rtn=(daily_df/daily_df.shift(1)-1).loc[three_years_ago:]
        
        # Specify bounds for weights (0,1) is for long only and (-1,1) us for short selling
        
        weight_bounds = [[0, 1]] * num_stocks # if a have different longs and shorts i can put the constraint for each asset
        
        constraints = [
                {'type': 'eq', 'fun': budget_constraints}
            ]
        initial_weights = np.ones(num_stocks) / num_stocks

        
        result = minimize(var, initial_weights, args=(daily_rtn,significance_level)
                          ,method='SLSQP', 
                  constraints=constraints, bounds=weight_bounds, 
                  )
        weights={}
        for i,indx in enumerate(result.x):
            weights[self.insts[i]]=round(indx,3)
        
        return weights

class mvo_constraint:
    """
    Implements Mean-Variance Optimization (MVO) with constraints.
    """
    def __init__(self, insts,  data, forecast_returns, forecast_volatility, date):
        """
        Initializes the MVO class.

        Args:
            data (dict): Dictionary of historical price data for all assets.
                - Keys: asset names (including 'SPY').
                - Values: pd.DataFrame with 'Adj Close' column.
            forecast_returns (dict): Dictionary of forecasted monthly returns for each asset.
                - Keys: asset names (including 'SPY').
                - Values: monthly return (float).
            forecast_volatility (dict): Dictionary of forecasted volatility.
                - Keys: asset names.
                - Values: volatility (float).
            date (datetime.date): The date for which the optimization is performed.
        """
        self.insts = insts
        self.data = data
        self.forecast_returns = forecast_returns
        self.forecast_volatility = forecast_volatility
        self.date = date
        
        self.num_assets = len(self.insts)
        self.stock_assets = ['SPY','QQQ', 'IWM', 'EFA', 'EEM', 'VTI']
        self.bond_assets = ['TLT', 'IEF']
        self.commodity_assets = ['GLD', 'USO', 'DBC']
        self.currency_assets = ['UUP', 'FXE', 'FXY'] #Added currency asset-+s
        
    def _calculate_historical_returns(self):
        """
        Calculates historical daily returns for all assets, including SPY, over a lookback period.

        Args:
            lookback_years (int): Number of years to look back for historical data.

        Returns:
            pd.DataFrame: DataFrame of daily returns.
        """
        three_years_ago = self.date - pd.DateOffset(years=2)
        daily_prices = pd.concat({insts: self.data[insts]['Adj Close'][insts] for insts in self.insts},axis=1) # changed to use .index
        daily_returns = daily_prices.pct_change().dropna().loc[three_years_ago:]
        
        return daily_returns

    def calculate_beta_assets(self,market_returns):
        """
        Calculates the stock beta with respect to the market (SPY).

        Args:
            weights (np.ndarray): Portfolio weights.
            asset_returns (pd.DataFrame): DataFrame of daily returns for each asset.

        Returns:
            array: beta stock vs spy.
        """
        
        #non_spy=[i for i in self.inst!='SPY']
        # Ensure market_returns and portfolio_returns are aligned
        benchmark_rtn = market_returns['SPY'].loc[:]
        
        betas={}
        for asset in self.insts:
            asset_rtn = market_returns[asset].loc[:]
            cov_matrix = np.cov(asset_rtn, benchmark_rtn)[0, 1]
            bechmark_variance = np.var(benchmark_rtn)
            betas[asset]=cov_matrix / bechmark_variance
        
            
        return betas

    def _calculate_tracking_error(self, weights, market_returns, asset_returns):
        """
        Calculates the tracking error of the portfolio relative to the market (SPY).

        Args:
            weights (np.ndarray): Portfolio weights.
            market_returns (pd.Series): Daily returns of the market (SPY).
            asset_returns (pd.DataFrame): DataFrame of daily returns for each asset.

        Returns:
            float: Tracking error (annualized).
        """
        portfolio_returns = np.dot(asset_returns, weights)
        # Ensure market_returns and portfolio_returns are aligned
        common_dates = market_returns.index.intersection(portfolio_returns.index)
        if len(common_dates) == 0:
            return 0  # Return 0 if there are no common dates

        portfolio_returns = portfolio_returns.loc[common_dates]
        market_returns = market_returns.loc[common_dates]

        difference = portfolio_returns - market_returns
        annualized_tracking_error = np.std(difference) * np.sqrt(252)  # Assuming 252 trading days per year
        return annualized_tracking_error

    def optimize(self):
        """
        Optimizes the portfolio weights using Mean-Variance Optimization with constraints.

        Args:
            risk_aversion (float): Risk aversion coefficient.  Higher values indicate greater risk aversion.

        Returns:
            dict: Dictionary of optimized weights for each asset.
                  Returns an empty dict if the optimization fails.
        """

        historical_returns = self._calculate_historical_returns()
        expected_returns = np.array([self.forecast_returns[asset]  for asset in self.insts])  # Annualize
        cov_matrix = historical_returns.cov() * 252  # Annualize covariance
        betas=self.calculate_beta_assets(historical_returns)
        betas_list=[betas[b] for  b in betas]
        risk_aversion=0.5

        # Objective function: Minimize the negative of the utility function
        def objective_function(weights, mean_returns, cov_matrix, risk_aversion):
            optimal_rtn = np.dot(weights, mean_returns)
            portfolio_variance = np.dot(weights.T, np.dot(cov_matrix, weights))
            return -(optimal_rtn - risk_aversion * portfolio_variance)

        # Constraints
        # 1. Budget constraint: Sum of weights = 1
        budget_constraint = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}

        # 2. Bounds: Long only (0 <= weight <= 1)
        weight_bounds = [(0, 1)] * self.num_assets

        # 3. Stock weights constraint: 0.45 <= sum(stock weights) <= 0.70
        def stock_weights_min_constraint(weights, stock_assets):
            return 0.10-np.sum(weights[stock_indices])

        def stock_weights_max_constraint(weights, stock_assets):
            return  np.sum(weights[stock_assets])-0.7

        # 4. Bond weight constraint: All bonds weight <= 0.55
        def bond_weights_max_constraint(weights, bond_assets):
            return  np.sum(weights[bond_assets])-0.7

        # 5. Commodity weight constraint: Each commodity weight <= 0.25
        def commodity_weights_max_constraint(weights, commodity_assets):
            return  weights[commodity_assets]-0.7

        # 6. Portfolio beta constraint: beta <= 1
        #def portfolio_beta_constraint(weights, betas_values):
        #    return  np.dot(weights,betas_values)

        # 7. Tracking error constraint: tracking error <= 0.03
        #def tracking_error_constraint(weights, market_returns, asset_returns):
        #    return 0.03 - self._calculate_tracking_error(weights, market_returns, asset_returns
        stock_indices=[list(self.insts).index(asset) for asset in self.stock_assets]
        bond_indices=[list(self.insts).index(asset) for asset in self.bond_assets]
        commodities_indices=[list(self.insts).index(asset) for asset in self.commodity_assets]
        
        #print(stock_indices,self.insts)
        #print(commodities_indices,self.insts)
        #print(bond_indices,self.insts)
        
        #input('chekc')
        # Construct constraints list
        constraints = [
            budget_constraint,
            {'type': 'ineq', 'fun': stock_weights_min_constraint, 'args': (stock_indices,)},
            {'type': 'ineq', 'fun': stock_weights_max_constraint, 'args': (stock_indices,)},
            {'type': 'ineq', 'fun': bond_weights_max_constraint, 'args': (bond_indices,)},
            {'type': 'ineq', 'fun': commodity_weights_max_constraint, 'args': (commodities_indices,)},
            #{'type': 'ineq', 'fun': portfolio_beta_constraint, 'args': (betas_list,)}
            
        ]
        
        # Initial weights (equal weights)
        initial_weights = np.ones(self.num_assets) / len(self.insts)

        # Perform the optimization
        result = minimize(objective_function,
                            initial_weights,
                            args=(expected_returns, cov_matrix, risk_aversion),
                            method='SLSQP',
                            bounds=weight_bounds,
                            constraints=constraints)

              #print(result.x)
        weights={}
        for i,indx in enumerate(result.x):
            weights[self.insts[i]]=indx
        
        #print(result.x)
        #print(result.success)
        #print(weights)
        
        #input('checl')

        
        return weights