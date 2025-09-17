# -*- coding: utf-8 -*-
"""
Created on Tue Aug 19 13:42:15 2025

@author: Laptop
"""
import pandas as pd
import numpy as np


class mom_unit():
    '''
    This class make a forecast of the next month return
    '''
    def __init__(self,data,date):
        self.df= data
        self.date = date
    def set_x(self):
        pass
        
    def run(self,inst):
        
        monthly_df=self.df[inst ].resample('m').last()
       # three_years_ago = monthly_df.index[-1] - pd.DateOffset(years=3)
        close_inst=self.df[inst ]['Adj Close'][inst]
       # three_years_ago = monthly_df.index[-1] - pd.DateOffset(years=3)
        #vol=(np.sqrt(261)*(close_inst/close_inst.shift(1)-1).rolling(30).std()).resample('m').last().shift(1)
        
        col_name=[]
        i_size=0
        for t in [1,3,12]:
            i_size+=1
            col_name.append(f'{t}m_rtn')
            monthly_df[f'{t}m_rtn']=(monthly_df['Adj Close']/monthly_df['Adj Close'].shift(t)-1)[inst]#/vol
        
        rtn=monthly_df[col_name].iloc[-1].mean()
        #print(inst,rtn)
        return rtn
    
class mom_avg_unit():
    '''
    This class make a forecast of the next month return
    '''
    def __init__(self,data,date):
        self.df= data
        self.date = date
    def set_x(self):
        pass
        
    def run(self,inst):
        monthly_df=self.df[inst ].resample('m').last()
        close_inst=self.df[inst ]['Close'][inst]
        # three_years_ago = monthly_df.index[-1] - pd.DateOffset(years=3)
        vol=(np.sqrt(261)*(close_inst/close_inst.shift(1)-1).rolling(30).std()).resample('m').last().shift(1)
        
        col_name=[]
        for t in [12]:
           col_name.append(f'{t}m_rtn')
           mom=(monthly_df['Close']/monthly_df['Close'].shift(1)-1)[inst].rolling(t).mean()*12
           monthly_df[f'{t}m_rtn']=mom#/vol
        #monthly_df['1m_rtn']=(monthly_df['Close']/monthly_df['Close'].shift(1)-1)[inst].shift(1)
        #col_name.append('1m_rtn')
        rtn=monthly_df[col_name].iloc[-1].mean()#*vol.iloc[-1]
        
        return rtn
    
    
class volatility_weight_sort():
    '''
    This class take the top 5 asset in mom and do a inverse volatility weightening
    '''
    def __init__(self, insts, data, forecast_rnt_dict, vol_rnt_dict,date):
        self.insts = insts
        self.data = data
        self.fcst_rnt = forecast_rnt_dict
        self.fcst_vol = vol_rnt_dict
        self.date = date
    
    def optimize(self):
        total_vol = 0
        weight = {}
        vol_inv={}
        # Step 1: Remove the 'date' key
        rtn_assets = {k: v for k, v in self.fcst_rnt.items() if k != 'date'}
        # compute 90th percentile of returns
        q90 = np.quantile(list(rtn_assets.values()), 0.9)

        #order_items= sorted(rtn_assets.items(), key=lambda item: item[1], reverse=True)
        eligibles = [k for k, v in rtn_assets.items() if v >= q90]
        non_eligibles = [k for k, v in rtn_assets.items() if v < q90]
        
        
        for inst in eligibles:
            vol_inv[inst]=1 / self.data[inst].loc[self.date,'vol_67d'][0]
            total_vol += vol_inv[inst]

        for inst in  eligibles:
            weight[inst] = vol_inv[inst] / total_vol
        
        for inst in  non_eligibles:
            weight[inst]=0
            
        return weight
    