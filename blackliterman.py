# -*- coding: utf-8 -*-
"""
Created on Tue Aug 19 21:22:44 2025

@author: Laptop
"""

from collections import Counter
from numpy.linalg import inv
import pandas as pd
import numpy as np
from scipy.optimize import minimize


#https://gist.github.com/chrismilson/19a523c12a8b526e823218f16f705b19
#https://github.com/GianMarcoOddo/FinancialModeling-Black-Litterman-RiskParityAllocation/blob/main/BL-RiskParity-BackTesting/BL-RiskParity-BackTesting.ipynb
class blacklitterman():
    def __init__(self, insts, data, forecast_rnt_dict, vol_rnt_dict,date):
        self.insts = insts
        self.data = data
        self.fcst_rnt = forecast_rnt_dict
        self.fcst_vol = vol_rnt_dict
        self.date = date
    
    def optimize(self):
        
        ### Set global portfolio weights
        three_years_ago = self.date - pd.DateOffset(years=2)
        daily_dic={}
        forecast_rtn=[]
        risk_aversion=0.5
        tau = 0.05
        rtn_assets = {k: v for k, v in self.fcst_rnt.items() if k != 'date'}



        
        asset_classes = {
        'SPY': 'Equity', 'QQQ': 'Equity', 'IWM': 'Equity', 'EFA': 'Equity', 'EEM': 'Equity', 'VTI': 'Equity',
        'GLD': 'Commodities', 'USO': 'Commodities', 'DBC': 'Commodities',
        'TLT': 'Bonds', 'IEF': 'Bonds', 'HYG': 'Bonds',
        'UUP': 'Currencies', 'FXE': 'Currencies', 'FXY': 'Currencies'#,'VNQ':'RealState'
        }
        asset_class_weights = {
        'Equity': 0.55,
        'Bonds': 0.30,
        'Commodities': 0.10,
        'Currencies': 0.05}
        
        forecast_returns = pd.Series(rtn_assets)
        

        # Count ETFs in each class
        class_counts = Counter(asset_classes.values())

        # Compute market weights
        market_weights = {}
        for etf in self.insts:
            asset_class = asset_classes[etf]
            market_weights[etf] = asset_class_weights[asset_class] / class_counts[asset_class]

        
        market_weights = pd.Series(market_weights)
        
        
        
        for inst in self.insts:
            daily_dic[inst]=self.data[inst]['Adj Close'][inst]
            # This is the forecast for the monthly return
            forecast_rtn.append(self.fcst_rnt[inst])
            
        daily_df=pd.concat(daily_dic,axis=1)
        daily_rtn=(daily_df/daily_df.shift(1)-1).loc[three_years_ago:]
        cov_matrix=daily_rtn.cov()*252 # Covariance at annualized 

        # Prior (implied) returns
        pi = risk_aversion * cov_matrix @ market_weights

        # P matrix = Identity (1-to-1 view per ETF)
        P = np.eye(len(self.insts))
        Q = forecast_returns.values

        # Omega (uncertainty of your views)
        omega = np.diag(np.diag(P @ (tau * cov_matrix).values @ P.T))
        
        
        # Posterior expected returns
        middle = inv(inv(tau * cov_matrix) + P.T @ inv(omega) @ P)
        posterior_mean = middle @ (inv(tau * cov_matrix) @ pi + P.T @ inv(omega) @ Q)
        posterior_mean = pd.Series(posterior_mean, index=self.insts)

        # Posterior covariance matrix
        posterior_cov = cov_matrix + middle
        

        def objective(weights, mu, cov):
            return -weights @ mu + 0.5 * weights @ cov @ weights

        constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1})
        bounds = [(0, 1)] * len(self.insts)
        initial = np.ones(len(self.insts)) / len(self.insts)

        result = minimize(objective, initial, args=(posterior_mean.values, posterior_cov.values),
                          bounds=bounds, constraints=constraints)
        
        weights={}
        for i,indx in enumerate(result.x):
            weights[self.insts[i]]=indx

        
        return weights


