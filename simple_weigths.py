# -*- coding: utf-8 -*-
"""
Created on Tue Aug 19 12:55:13 2025

@author: Laptop
"""

class zero_rtn_unit():
    '''
    This class make a forecast of the next month return
    '''
    def __init__(self, data,date):
        self.data = data
        self.date = date
    def set_x(self):
        pass
    
    def run(self,inst):
        pass                       
        #return 0
    

class volatility_weight_simple():
    '''
    This class weight all asset by its inverse volatility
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
        
        
        for inst in self.insts:
            vol_inv[inst]=1 / self.data[inst].loc[self.date,'vol_67d'][0]
            total_vol += vol_inv[inst]

        for inst in self.insts:
            weight[inst] = vol_inv[inst] / total_vol
        
        return weight
        
class equally_weight_simple():
    '''
    This class weight all asset by its inverse volatility
    '''
    def __init__(self, insts, data, forecast_rnt_dict, vol_rnt_dict,date):
        self.insts = insts
        self.data = data
        self.fcst_rnt = forecast_rnt_dict
        self.fcst_vol = vol_rnt_dict
        self.date = date
    
    def optimize(self):
        weight = {}
        
        n=len(self.insts)
        
        for inst in self.insts:
            weight[inst] = 1 / n
        
        return weight

import pandas as pd
from collections import defaultdict

class portfolio_60_40():
    '''
    This class weight all asset by its inverse volatility
    '''
    def __init__(self, insts, data, forecast_rnt_dict, vol_rnt_dict,date):
        self.insts = insts
        self.data = data
        self.fcst_rnt = forecast_rnt_dict
        self.fcst_vol = vol_rnt_dict
        self.date = date
        
        self.asset_category=pd.read_excel('world_etf_database_constrains.xlsx')
        self.category = dict(zip(self.asset_category['Ticker'],self.asset_category['Category']))
        
        cat_to_tickers = defaultdict(list)
        for ticker, cat in self.category.items():
            cat_to_tickers[cat.strip()].append(ticker)  # strip to clean spaces
            
        # Convert defaultdict to regular dict
        self.ticker_in_cat = dict(cat_to_tickers)
    
    def optimize(self):
        weight = {}
        us_w=0.6*1/len(self.ticker_in_cat['US'])
        us_gov_w=0.4*1/len(self.ticker_in_cat['US Gov'])
        
        #for inst in self.insts:
        #    weight[inst]=0
            
        
        for c in self.ticker_in_cat:
            #print(c)
            if c=='US':                
                for s in self.ticker_in_cat[c]:
                    weight[s]=us_w    
            elif c=='US Gov':
                for s in self.ticker_in_cat[c]:
                    weight[s]=us_gov_w    
            else:
                for s in self.ticker_in_cat[c]:
                    weight[s]=0
                
                    
        #print(weight)
        return weight
        


