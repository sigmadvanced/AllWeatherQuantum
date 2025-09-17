# -*- coding: utf-8 -*-
"""
Created on Tue Aug 19 12:12:18 2025

@author: Laptop
"""

import numpy as np  # NumPy
import pandas as pd  # pandas
# put the hour in NY or bogota
import time

from joblib import Parallel, delayed


def is_last_trading_day(date):
    date = pd.to_datetime(date)  # make sure it's a Timestamp
    return date == (date + pd.offsets.BMonthEnd(0))
def fisher_transform(high, close,low, length):
        """
        Optimized Fisher Transform using NumPy.

        Parameters:
            high (pd.Series): High prices
            low (pd.Series): Low prices
            length (int): Lookback window for normalization

        Returns:
            pd.Series: Fisher Transform values
        """

        n = len(close)
        
        min_low = low.rolling(length).min().values
        max_high =high.rolling(length).max().values

        # Avoid division by zero
        rng = max_high - min_low
        #rng[rng == 0] = 1e-10

        # Normalize and clip
        x = 2 * ((close.values - min_low) / rng - 0.5)
        x = np.clip(x, -0.999, 0.999)
        # Smoothed series
        value = np.zeros(n)
        for i in range(1, n):
            if np.isnan(x[i]):
                value[i] = value[i - 1]
            else:
                value[i] = 0.33 * x[i] + 0.67 * value[i - 1]

        fisher = 0.5 * np.log((1 + value) / (1 - value))
        return pd.Series(fisher, index=high.index)
    
    
class quantum_optimizer():
    def __init__(self,insts,dfs,start, end,init_aum,weights_dev,trade_cost,days_train,portfolio_optimizer,rtn_fcst_unit):
        self.insts=insts
        self.dfs=dfs
        self.start=start
        self.end=end
        self.init_aum=init_aum
        self.weights_dev=weights_dev
        self.trade_cost=trade_cost
        self.days_train=days_train
        self.portfolio=portfolio_optimizer
        self.forecast_rtn_unit=rtn_fcst_unit
        
    def run_forecast_for_inst(self, for_unit, inst):
        return inst, for_unit.run(inst)  
        # Initilialize classes
        
    # Create the portfolio instanse
    
    def init_portfolio_settings(self):
        # The portfolio pnl go thru all days of the year
        
        dates_index = pd.date_range(start=self.start, end=self.end, freq='D')
        # Reset the index to make the index a number
        
        portfolio_df=pd.DataFrame(index=dates_index).reset_index().rename(columns={'index':'Date'})
        portfolio_df.loc[0,'equity']=self.init_aum

        return portfolio_df

    def compute_meta_info(self,trade_range):
        #print(self.insts)
        '''
        strategy 
        Here put the indicators that must be calculated for all the history (try to do in out of sample)
        '''
        close_price={}
        for inst in self.insts:
            #print(asset)
            #df=pd.DataFrame(index=trade_range)
            # Create an instance to do calculations
            inst_df=self.dfs[inst].copy()#.droplevel(level=1, axis=1)
            # add indicators to the full df 
            self.dfs[inst][('weight_forecast',inst)]=(pd.DataFrame(self.dfs[inst].index.month).diff()!=0).astype(int).shift(-1).fillna(0).values
            self.dfs[inst][('daily_rtn',inst)]=(inst_df[('Adj Close',inst)]/inst_df[('Adj Close',inst)].shift(1)-1)
            self.dfs[inst][('vol_67d',inst)]=self.dfs[inst][('daily_rtn',inst)].rolling(67).std()
            #for l in [1,3,6,12]:
            #    self.dfs[inst][(f'{22*l}d_rtn',inst)]=(inst_df[('Adj Close',inst)]/inst_df[('Adj Close',inst)].shift(22)-1)
            
            #trend=inst_df['Close'].rolling(23).mean()-inst_df['Close'].rolling(63).mean()
            #self.dfs[inst][f'23d_66d_ma']=fisher_transform(trend,trend,trend,252)
        print('end compute data')
        #return 
    
    def init_pricing_data(self,trade_range):
        #print(self.insts)
        ''' 
        Here will create a valuation matrix of historical data for options, stocks, futures, in the same currency
        This dataframe will be used as the mark to market of all assets
        Will include all calendar days
        Price will be forward filled     
        '''
        pricing_data={}
        close_price={}
        for inst in self.insts:
            # Combine both indexes
            df=pd.DataFrame(index=trade_range)
            combined_index = self.dfs[inst].index.union(trade_range)

            # Reindex without losing data
            pricing_data[inst] = self.dfs[inst].reindex(combined_index)
            close_price[inst]=pricing_data[inst]['Close']

            # Here check if prices are in usd
            # Move forward all the prices
            pricing_data[inst]=pricing_data[inst].ffill()
        close_price=pd.concat(close_price,axis=1)
        for inst in self.insts:
            pricing_data[inst]['TradeDate']= close_price.notna().all(axis=1).astype(int)
        
        print('end pricing data')
        return pricing_data

    
    def run_simulation(self):
        # Set the initial parameters
        '''
        This run the similations
        '''
        # Set the range of the backtest 
        print('Initialize Simulation')
        date_range = pd.date_range(start=self.start,end=self.end,freq='D')
        portfolio_df = self.init_portfolio_settings()
        
        self.compute_meta_info(trade_range=date_range)
        
        price_df = self.init_pricing_data(date_range)
                
        available_df={}
        forecast_rtn_df=[]
        forecast_std_df=[]
        optimal_weights={}
        current_units= {inst: 0 for inst in self.insts}
        current_positions= {inst: 0 for inst in self.insts}
        n_available_date=0
        n_rebalance=0
        price_signal=False
        
        
        # Run for each date
        for i in portfolio_df.index:#portfolio_df['equity'].index:
            
            #################################    Daily Data preparation  ###############################
            # Set date and data availability
            
            date = portfolio_df.loc[i,'Date']# portfolio_df['equity'].loc[i,'Date']
            #print(date)
            
            if i==0:
                for inst in self.insts:
                    portfolio_df.loc[i,inst+"_units"]=0
                for inst in self.insts:
                    portfolio_df.loc[i,inst+"_pnl"]=0
            else:
                # Market section
                prev_date= portfolio_df.loc[i-1,'Date']
                last_price={}
                for inst in self.insts: 
                    try:
                        last_price[inst]=self.dfs[inst].loc[date,'Close'][0]
                    except:
                        last_price[inst]=np.nan
                        continue
                
                if all(np.isnan(value) == False for value in last_price.values()):
                    price_signal=True
                else:
                    price_signal=False
                         
                # Here if i want to add other asset classe i have to loop per asset class and add other dictionary
                # Check data
                for inst in self.insts: 
                    available_df[inst]=self.dfs[inst].loc[:date]
                    

                ################################# Alpha unit ############################################# 
                # Check weight_forecast date and set the 1 or 0 for rebal
                # also i can add a rebal if theres a change in conditions
                n_available={}
                for inst in self.insts:
                    try:
                        if self.dfs[inst].loc[date,'weight_forecast'][0]==1  and i>=self.days_train:
                            n_available[inst]=1
                        else:
                            n_available[inst]=0

                    except:
                        n_available[inst]=0
                        continue

                if all(value == 1 for value in n_available.values()):
                    w_forecast=1
                    n_rebalance+=1
                else:
                    w_forecast=0

                ############################## Forecast Unit ########################################            
                if w_forecast==1:
                    forecast_rtn={'date':date}
                    forecast_std={'date':date}
                    # Make the forecast of the monthly retruns
                    print(f'################### forecast unit ###################')
                    print(f'forecast unit for {date}')
        
                    for_unit = self.forecast_rtn_unit(available_df, date)
                    for_unit.set_x()
                        
                    start = time.time()
                        
                        #Parallelization run
                        #results = Parallel(n_jobs=-1)(
                        #    delayed(self.run_forecast_for_inst)(for_unit, inst)
                        #   for inst in self.insts)
                        #for inst, value in results:
                        #    forecast_rtn[inst] = value
                        #    forecast_std[inst] = 0
                    

                    for inst in self.insts:
                        forecast_rtn[inst]=for_unit.run(inst)
                        forecast_std[inst]=0#forecast_std_unit(available_df[ints].iloc[365*3:])
                    end = time.time()
                    print(f"Execution time: {end - start:.2f} seconds")

                    forecast_rtn_df.append(forecast_rtn[inst])
                    forecast_std_df.append(forecast_std[inst])

                ######################  Portfolio optimizer for outright/stock ####################################
                if w_forecast==1:
                    # initialize
                    # make the porfolio optimization 
                    # Find the units weight to trade the portfolio_optimizations
                    
                    print(f'Portfolio optimization {date}')
                    optimal_weights={}
                    # Debe devolver un dictionary the los pesos y los inst
                    optimal_weights=self.portfolio(self.insts, available_df, forecast_rtn, forecast_std,date).optimize()
                    
                ################## Trade unit ############################################
                # Nominal val pero inst
                total_nom=0
                nomina_asset_val={}

                # Check if it was a forecast date
                if w_forecast==1:
                    need_rebal=0
                    
                    #print(f'Portfolio setting:{date}')
                    for inst in self.insts:
                        # Using optimal weight find the optimal dollar position
                        dollar_allocations=optimal_weights[inst]*portfolio_df.loc[i-1,'equity']#portfolio_df['equity'].loc[date,'equity']
                        # Find the position in units today closing price (rebalance price)
                        current_positions[inst]=np.floor(dollar_allocations/available_df[inst].loc[date,'Close'][0])
                        portfolio_df.loc[i,inst+"_units"]=int(current_positions[inst])
                        nomina_asset_val[inst]=current_positions[inst]*available_df[inst].loc[date,'Close'][0]
                        total_nom+=nomina_asset_val[inst]     

                    for inst in self.insts:
                        portfolio_df.loc[i,inst+"_w"] = nomina_asset_val[inst]/total_nom
                        portfolio_df.loc[i,inst+"_optimal_w"] = optimal_weights[inst]
                        


                ###### If theres no rebalance 
                else: 
                    for inst in self.insts:
                        # Take the current positions
                        portfolio_df.loc[i,inst+"_units"]=portfolio_df.loc[i-1,inst+"_units"]
                        nomina_asset_val[inst]=portfolio_df.loc[i,inst+"_units"]*price_df[inst].loc[date,'Close'][0]
                        total_nom+=nomina_asset_val[inst]
                        
                    need_rebal=0
                    for inst in self.insts:
                        current_w=nomina_asset_val[inst]/np.where(total_nom==0,1,total_nom)
                        portfolio_df.loc[i,inst+"_w"] =current_w
                        if len(optimal_weights)!=0:
                            if current_w>=optimal_weights[inst]*(1.1) and price_df[inst].loc[date,'TradeDate'][0]==1:
                                need_rebal+=1
                            else:
                                need_rebal+=0



                ################## PnL valuation ##################################  

                day_pnl=0


                # pnl per instance
                for inst in self.insts:
                    # unit per instance
                    units = portfolio_df.loc[i-1,"{}_units".format(inst)]
                    if units !=0:
                        delta = price_df[inst].loc[date,'Adj Close'][0]- price_df[inst].loc[prev_date,'Adj Close'][0]
                        inst_pnl=delta*units
                        # Sum the pnl for each instance
                    else:
                        inst_pnl=0

                    rebal_cost=0
                    ## Check rebalance cost
                    if w_forecast==1:
                        trades=current_positions[inst]
                        rebalance_pric=available_df[inst].loc[date,'Close'][0]
                        rebal_cost=-1*np.abs(units-trades)*rebalance_pric*self.trade_cost
                        
                        
                        inst_pnl+=rebal_cost
            
                        
                    portfolio_df.loc[i,inst+"_pnl"]=inst_pnl
                    portfolio_df.loc[i,inst+"_rebal_cost"]=rebal_cost
                    
                    day_pnl+=inst_pnl
                    
                    #print(f'PnL : {inst_pnl}', f'unit {units}',f'Date: {date}' )
                
                
                # new pnl is yesterday pnl + today pnl
                
                portfolio_df.loc[i,'equity']=portfolio_df.loc[i-1,'equity']+day_pnl
                
                
        return portfolio_df
            
                