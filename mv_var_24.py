# -*- coding: utf-8 -*-
"""
Created on Tue Aug 19 21:26:57 2025

@author: Laptop
"""

import gurobipy as gp
from gurobipy import GRB
import cvxpy as cp
import pandas as pd
import numpy as np
from mvo import *
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf
from sklearn.cluster import KMeans
import os
from sklearn.decomposition import PCA
from sklearn.linear_model import LassoCV, RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

os.environ["OMP_NUM_THREADS"] = "1"
import math
def round_up(x, decimals=2):
    factor = 10 ** decimals
    return math.ceil(x * factor) / factor


    
class mvo_VaR_12():
    def __init__(self, insts, data, forecast_rnt_dict, vol_rnt_dict,date):
        self.insts = insts
        self.data = data
        self.fcst_rnt = forecast_rnt_dict
        self.fcst_vol = vol_rnt_dict
        self.date = date
    
    def optimize(self):
        
        print(f'############# Run optimization {self.date} ###############')
        VaR_t=0.025 # daily VaR
        confindence_var=0.05 # confidence interval
        three_years_ago = self.date - pd.DateOffset(years=3) 
        portion_rtn=2/4
        
        daily_dic={}
        forecast_rtn=[]
        
        max_rtn_w=max_expected_rtn(self.insts, self.data, self.fcst_rnt, self.fcst_vol,self.date).optimize()
        min_rtn_wv=mvo(self.insts, self.data, self.fcst_rnt, self.fcst_vol,self.date).optimize()
        min_rtn_wvar=min_var(self.insts, self.data, self.fcst_rnt, self.fcst_vol,self.date).optimize()

        max_rtn=0
        min_rtnv=0
        min_rtnvar=0
        
        # From historical data create df, return array and asset list
        asset_list=[]
        for inst in self.insts:
            daily_dic[inst]=self.data[inst]['Adj Close'][inst]
            # This is the forecast for the monthly return
            forecast_rtn.append(self.fcst_rnt[inst])
            asset_list.append(inst)
           
            max_rtn+=self.fcst_rnt[inst]*max_rtn_w[inst]
            min_rtnv+=self.fcst_rnt[inst]*min_rtn_wv[inst]
            min_rtnvar+=self.fcst_rnt[inst]*min_rtn_wvar[inst]
        
        min_rtn=max(min_rtnv,min_rtnvar)
        thold= min_rtn + portion_rtn*(max_rtn- min_rtn)
        print(f'obje {thold}, max {max_rtn}, min {min_rtn}')
        daily_df=pd.concat(daily_dic,axis=1)
        daily_rtn=(daily_df/daily_df.shift(1)-1).loc[three_years_ago:]
        m_df=daily_df.resample('m').last()
        monthly_rtn=((m_df/m_df.shift(1)-1).loc[three_years_ago:])#252 # Covariance at annualized 
        #cov_mx=daily_rtn.cov()*252
        lw = LedoitWolf().fit(monthly_rtn)
        cov_mx= lw.covariance_*12

        
        #print(f'thold rtn: {thold}')
        def var(weights, return_matrix, level):
            port_rtns = return_matrix @ weights   # T-length vector
            return -np.quantile(port_rtns, level)
        
        num_stocks=len(self.insts)
        weight_bounds = [[0, 1]] *num_stocks  # if a have different longs and shorts i can put the constraint for each asset
        def rtn_final(weights, f_rtn,tvalue):
            return np.dot(weights,f_rtn)-tvalue
        
        def budget_constraints(weights):
            return np.sum(weights)-1
        
        constraints = [
                {'type': 'eq', 'fun': budget_constraints},
                {'type': 'ineq', 'fun': rtn_final, 'args': (forecast_rtn,thold,)}]
        initial_weights = np.ones(num_stocks) / num_stocks

        result = minimize(var, initial_weights, args=(daily_rtn,confindence_var)
                          ,method='SLSQP', 
                  constraints=constraints, bounds=weight_bounds, 
                  )
        
        var_min=var(result.x,daily_rtn,confindence_var)
        sigma_results=np.dot(np.dot(result.x,cov_mx),result.x)
        
        print(f'var min {var_min}',f'VaR thold {VaR_t}',f'variance: {sigma_results}',f'rtn fcst: {np.dot(result.x,forecast_rtn)},re thold: { {thold}}')
        var_thold=round(max(round_up(abs(var_min)),VaR_t),3)
        print(f'VaR thodl: {var_thold}')
        #check if solution is feasible
        
        
        
        # Run model 
        # Create paramenter lenght
        T,n=daily_rtn.shape
        M = 1e10  # big-M
        
        # Create Guribi Variables
        x = cp.Variable(n)
        r_eps = cp.Variable()
        y = cp.Variable(T, boolean=True)

        mu = cp.Constant(forecast_rtn)
        #sigma = cp.Constant(cov_mx.values)#cp.psd_wrap(cp.Constant(cov_mx.values))  # Ensure symmetry
        sigma =cp.psd_wrap(cp.Constant(cov_mx))
        # Objetive variable
        #objective = cp.Minimize(-mu @ x + risk_aversion * cp.quad_form(x, sigma))
        objective = cp.Minimize(cp.quad_form(x, sigma))

        # Basic constraints
        constraints = [
            cp.sum(x) == 1, # sum weight=1
            x >= 0, # all positive
            x <= 1, # max allocation per asset,
            x@mu>=thold,# return constraint
            -r_eps <= var_thold, # VaR condition 
            r_eps <= daily_rtn.values @ x + M * (1 - y), # Condition of VaR threshold
            cp.sum(y) >= (1 - confindence_var) * T # Check confidence interval in VaR
        ]

        prob = cp.Problem(objective, constraints)
        prob.solve(solver=cp.GUROBI, verbose=False,reoptimize=True)
        if x.value is None:
            raise ValueError("Optimization failed: no feasible solution found")
        else:
            x_final_result=np.array(x.value).reshape(-1)
            try: 
                optimal_var=var(x_final_result,daily_rtn,confindence_var)
                sigma_optimal=np.dot(np.dot(x_final_result,cov_mx),x.value)
                print(f'Optimal return: {np.dot(x.value,forecast_rtn)} and optimal var: {optimal_var}, var: {r_eps.value}', f'otpimat variance: {sigma_optimal}')

            except:
                pass
        #print(x.value)
        #print(f'Optimal return: {np.dot(x.value,forecast_rtn)} and optimal var: {optimal_var}, var: {r_eps.value}', f'otpimat variance: {sigma_optimal}')
        #x.value show the results
  
        weights={}
        for i,indx in enumerate(x_final_result):
            weights[asset_list[i]]=round(indx,3)

        #print(weights)
        #input('check')
                        
        return weights


