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
from scipy.stats import pearsonr
from statsmodels.tsa.stattools import grangercausalitytests
#from arch import arch_model


os.environ["OMP_NUM_THREADS"] = "1"
import math
def round_up(x, decimals=2):
    factor = 10 ** decimals
    return math.ceil(x * factor) / factor
def var(weights, return_matrix, level):
    port_rtns = return_matrix @ weights   # T-length vector
    return -np.quantile(port_rtns, level)


from joblib import Parallel, delayed
def select_variables_old(y_data,x_data_train, x_data):
     
    # Initialize an empty list to store the results
    corr_results = []
    new_variables = []  # To store the names of newly created variables
    new_variable_series={} # To store the series of newly created variables
    
    # Loop through each pair of (dependent, independent) columns
    for x_col in x_data.columns:
        temp_data = pd.concat([y_data,x_data_train[x_col]],axis=1).dropna()
        corr, pval_corr = pearsonr(temp_data[x_col], temp_data.iloc[:,0])
        if pval_corr<0.1:
            new_variables.append(x_col)
            new_variable_series[x_col] = x_data[x_col]#.shift(best_lag)
        
        test_result = grangercausalitytests(temp_data, maxlag=6, verbose=False)
        
        significant_lags = []
        for lag, result in test_result.items():
            p_value = result[0]['ssr_ftest'][1]  # Extract p-value
            if p_value < 0.1:
                significant_lags.append((lag, p_value))

                # If we have significant lags, pick the one with the minimum p-value
            if significant_lags:
                best_lag, min_p_value = min(significant_lags, key=lambda x: x[1])
                #granger_results.append((y_col, x_col, best_lag, min_p_value))
                # Create a new lagged variable for the independent variable
                new_var_name = f"{x_col}_lag_{best_lag}"
                new_variable_series[new_var_name] = x_data[x_col].shift(best_lag)
                        #macro[new_var_name] = macro[indep_col].shift(best_lag)      # all lags based on Gragner test are calculated for full dataset also                                         
                new_variables.append(new_var_name)  # Add the new variable name to the list
                    # Remove duplicate column names while preserving order
                seen = set()
                new_variables = [x for x in new_variables if not (x in seen or seen.add(x))]
                                            

    return new_variable_series
def _process_column(y_data, x_data_train, x_data, x_col, alpha=0.1, maxlag=6):
    results = {}
    new_vars = []

    # Align & drop missing
    temp_data = pd.concat([y_data, x_data_train[x_col]], axis=1).dropna()
    if temp_data.empty:
        return {}, []

    # === Pearson correlation ===
    corr, pval_corr = pearsonr(temp_data[x_col], temp_data.iloc[:, 0])
    if pval_corr < alpha:
        results[x_col] = x_data[x_col]
        new_vars.append(x_col)

    # === Granger test ===
    try:
        test_result = grangercausalitytests(temp_data, maxlag=maxlag, verbose=False)
    except Exception:
        return results, new_vars  # skip if regression fails

    significant_lags = []
    for lag, result in test_result.items():
        p_value = result[0]['ssr_ftest'][1]
        if p_value < alpha:
            significant_lags.append((lag, p_value))

    if significant_lags:
        best_lag, min_p_value = min(significant_lags, key=lambda x: x[1])
        new_var_name = f"{x_col}_lag_{best_lag}"
        results[new_var_name] = x_data[x_col].shift(best_lag)
        new_vars.append(new_var_name)

    return results, new_vars


def select_variables(y_data, x_data_train, x_data, alpha=0.1, maxlag=6, n_jobs=-1):
    # Run all columns in parallel
    processed = Parallel(n_jobs=n_jobs)(
        delayed(_process_column)(y_data, x_data_train, x_data, x_col, alpha, maxlag)
        for x_col in x_data.columns
    )

    # Combine results
    new_variable_series = {}
    new_variables = []
    seen = set()

    for res_dict, new_vars in processed:
        for k, v in res_dict.items():
            if k not in seen:
                new_variable_series[k] = v
                seen.add(k)
        for var in new_vars:
            if var not in seen:
                new_variables.append(var)
                seen.add(var)

    return new_variable_series

class pca_forecas_unit():
    '''
    This class make a forecast of the next month return
    '''
    def __init__(self, data,date):
        #self.inst = inst
        self.data = data
        self.date = date
            
    def set_x(self):
        close_dict={}
        all_rtn_dic={}
        
        for inst in self.data.keys():
            close_dict[inst]=self.data[inst][('Adj Close',inst)].resample('m').last()
            all_rtn_dic[f'{inst}_m1']=close_dict[inst]/close_dict[inst].shift(1)
         
        
        #close_df=pd.concat(close_dict,axis=1).dropna().loc[three_years_ago:]
        sample=pd.concat(all_rtn_dic,axis=1).dropna()
        three_years_ago = sample.index[-1] - pd.DateOffset(years=3)
        last_df=sample.loc[three_years_ago:]

        #print(last_df)
        # === Data split from your code ===
        self.X = last_df.copy()#.drop(columns=[f'forward_1_rtn'])  # predictors
        
        #y_test = y.iloc[-1:]
        self.X_train = self.X.iloc[:-3]
        
        # === PCA (keep 95% variance) ===
        #pca = PCA(n_components=0.95)  # automatically selects #components
        #scaler = StandardScaler()
        
        #self.X_train_pca = pca.fit_transform(scaler.fit_transform(self.X_train))
        #self.X_test_pca = pca.transform(scaler.transform(self.X_test))
        #self.X_full= pca.transform(scaler.transform(self.X))
        
    def run(self,inst):
        self.monthly_df=self.data[inst].resample('m').last()
        self.monthly_df['forward_1m_rtn']=(self.monthly_df['Adj Close'].shift(-1)/self.monthly_df['Adj Close']-1)[inst]
        self.monthly_df['forward_3m_rtn']=self.monthly_df['forward_1m_rtn'].iloc[::-1].rolling(3).mean().iloc[::-1]
        three_years_ago = self.monthly_df.index[-1] - pd.DateOffset(years=4)
        
        #self.X_train_pca[:,] = 
        
        extra_series=(self.monthly_df['Adj Close']/self.monthly_df['Adj Close'].shift(1)-1)[inst]
        
        #extra_train = np.column_stack([extra_series.loc[self.X_train.index].values])
        
        #full_extra = np.column_stack([extra_series.loc[self.X.index].values])
        
        # final features = [PCA features + raw extra columns]
        #self.X_train_pca = pd.concat([self.X_train,extra_series.loc[self.X_train.index]],axis=1)#np.hstack([self.X_train, extra_train])
        #self.X_full_pca = pd.concat([self.X, extra_series.loc[self.X.index]],axis=1)#np.hstack([self.X, full_extra])
        
        
        y = self.monthly_df['forward_1m_rtn'].loc[three_years_ago:]
        y_train = y.iloc[:-3]
        
        #df_x_train=pd.DataFrame(self.X_train_pca,index=self.X_train.index)
        #df_x_full=pd.DataFrame(self.X_full_pca,index=self.X.index)
        #print(y_train.shape,df_x_train.shape)
        #print(inst)
        select_series=select_variables(y_train,self.X_train,self.X)
        #print(len(select_series.keys()))
        selected_variables=pd.concat(select_series,axis=1).dropna()
        
        
        # === Try both LassoCV and RidgeCV ===
        lasso = LassoCV(cv=5, random_state=42)
        #ridge = RidgeCV(alphas=np.logspace(-3, 3, 20), cv=5)

        lasso.fit(selected_variables.iloc[:-3], y_train.loc[selected_variables.index[:-3]])
        #ridge.fit(selected_variables.iloc[:-3], y_train.loc[selected_variables.index[:-3]])
        
        #print(selected_variables.columns)
        # === Prediction on test set ===
        predi_values = lasso.predict(selected_variables.iloc[-1:])
        #predi_values = ridge.predict(selected_variables.iloc[-1:])
        #print(predi_values)
        return predi_values[0]#np.mean([lass[0],rid[0]])#(predi_values+1)**12-1

class m1_kmeans_unit():
    '''
    This class make a forecast of the next month return
    '''
    def __init__(self, data,date):
        self.data = data
        self.date = date
    def set_x(self):
        pass
    def run(self,inst):
        
        monthly_df=self.data[inst].resample('m').last()
        close_inst=self.data[inst][('Close',inst)].copy()#.resample('m').last()
        three_years_ago = monthly_df.index[-1] - pd.DateOffset(years=3)
        
        col_name=[]
        for t in [1,3,6,12]:
            col_name.append(f'{t}m_rtn')
            
            #series=pd.Series()
            mom=(monthly_df['Close']/monthly_df['Close'].shift(t)-1).resample('m').last()
            vol=(close_inst/close_inst.shift(1)-1).rolling(t*22).std().resample('m').last().shift(1)
            inst_indicator[f'{t}m_rtn']=mom/vol
            
            
        #monthly_df[f'1m_vol']=(monthly_df['Close']/monthly_df['Close'].shift(1)-1)[inst].rolling(12).std()
        #max_=monthly_df['High'].rolling(12).max()
        #min_=monthly_df['Low'].rolling(12).max()
        #monthly_df['k_pct']=2*(monthly_df['Close']-min_)/(max_-min_)-0.5
        #col_name.append('1m_vol')
        predi_values=[]
    
        monthly_df[f'forward_1_rtn']=(monthly_df['Close'].shift(-1)/monthly_df['Close']-1)[inst]    
        last_df=monthly_df.loc[three_years_ago:].dropna()
        #print(last_df)
        x=last_df[col_name].iloc[:-1]
        x_test=last_df[col_name].iloc[-1:]

        y=last_df[f'forward_1_rtn'].iloc[:-1]
        y_test=last_df[f'forward_1_rtn'].iloc[-1:]
            
        # Fit KMeans on training x
        kmeans = KMeans(n_clusters=4, random_state=42)
        clusters = kmeans.fit_predict(x)
        # Assign training clusters to y
        train_df = pd.DataFrame({
                "y": y,
                "cluster": clusters
            })
            
            # Compute mean forward return by cluster
        cluster_means = train_df.groupby("cluster")["y"].mean()
            
            # Predict clusters for x_test
        test_clusters = kmeans.predict(x_test)
        
        predi_values=cluster_means.loc[test_clusters].values[0]
        #monthly_df.iloc[-1][col_name].mean()
        
    
        #print(predi_values)
        return predi_values#(predi_values+1)**12-1

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score


class m1_cross_kmeans_unit():
    '''
    This class make a forecast of the next month return
    '''
    def __init__(self, data,date):
        self.data = data
        self.date = date
    def set_x(self):
        self.inst_dict={}
        self.inst_norm_fit={}
        
        self.test_inst_dict={}
        self.fwd_rtn_dict={}
        self.fwd_norma_fit={}
         
        three_years_ago = self.date - pd.DateOffset(years=4)
        # for each asset make a df of the indicators
        for inst in self.data.keys():
            inst_indicator=pd.DataFrame()
            # Create the close price
            close_inst=self.data[inst][('Close',inst)].copy()#.resample('m').last()
            col_name=[]
            # Crea mom
            for t in [30,90,180,252]:
                col_name.append(f'{t}m_rtn')
                #col_name.append(f'{t}m_rtn')
                #series=pd.Series()
                mom=(close_inst/close_inst.shift(t)-1).resample('m').last()
                vol=(close_inst/close_inst.shift(1)-1).rolling(t).std().resample('m').last().shift(1)
                inst_indicator[f'{t}m_rtn']=mom/vol
            
            
            # Create trend
    
            scaler = StandardScaler()
            # Test and train
            final_set=inst_indicator.loc[three_years_ago:].dropna()
            #display(mom/vol)
            
            scaled_set=scaler.fit_transform(final_set.iloc[:-1])  
            self.inst_dict[inst] = pd.DataFrame(scaled_set, index=final_set.index[:-1], columns=final_set.columns)
            self.test_inst_dict[inst]=pd.DataFrame(scaler.transform(final_set.iloc[-1:]),index=final_set.index[-1:], columns=final_set.columns)
            self.inst_norm_fit[inst]=scaler
            
            scaler_fwd = StandardScaler()
            # Y variables
            m_price=close_inst.resample('m').last()
            fwd=(m_price.shift(-1)/m_price-1).loc[final_set.index].iloc[:-1].to_frame('forward_1m_rtn')
            self.fwd_rtn_dict[inst]=pd.DataFrame(scaler_fwd.fit_transform(fwd[['forward_1m_rtn']]),index=fwd.index,columns=fwd.columns)
            self.fwd_norma_fit[inst]=scaler_fwd
            #self.fwd_norma_fit[inst].inverse_transform()

           
        #print(self.inst_dict)
        #display(pd.concat(self.inst_dict,axis=1))
        
        #pca = PCA(n_components=0.95)  # automatically selects #components
        #scaler = StandardScaler()
        
        #self.X_train_pca = pca.fit_transform(scaler.fit_transform(self.X_train))
        #self.X_test_pca = pca.transform(scaler.transform(self.X_test))
        #self.X_full= pca.transform(scaler.transform(self.X))
        
        # Create sample to make a k mean cluster
        x_sample=pd.concat(self.inst_dict,axis=0)
        y_sample=pd.concat(self.fwd_rtn_dict,axis=0)
        
       
        
        best_k = None
        best_score = -1
        sil_scores = {}

        K = range(2, 11)  # silhouette needs at least 2 clusters

        for k in K:
            kmeans = KMeans(n_clusters=k, random_state=42).fit(x_sample)
            labels = kmeans.labels_
            score = silhouette_score(x_sample, labels)
            sil_scores[k] = score
            
            if score > best_score:
                best_k = k
                best_score = score
                
         # Fit KMeans on training x
        self.kmeans = KMeans(n_clusters=best_k, random_state=42)
        clusters = self.kmeans .fit_predict(x_sample)
        
        # Assign training clusters to y
        train_df = pd.DataFrame({
                "y": y_sample['forward_1m_rtn'],
                "cluster": clusters
            })
            
            # Compute mean forward return by cluster
        self.cluster_means = train_df.groupby("cluster")["y"].mean()
        display(self.cluster_means )
        
        
    def run(self,inst):
        test_clusters = self.kmeans .predict(self.test_inst_dict[inst])
        cluster_mean=pd.DataFrame(self.cluster_means .loc[test_clusters].values[0],index=self.test_inst_dict[inst].index,columns=['forward_1m_rtn'])
        #print(cluster_mean)
        predi_values=(cluster_mean*self.fwd_norma_fit[inst].scale_[0]+self.fwd_norma_fit[inst].mean_[0])
        
        return predi_values.values[0,0]*12#(predi_values+1)**12-1


#from tensorflow.keras.models import Sequential
#from tensorflow.keras.layers import Dense, Dropout
#from tensorflow.keras.callbacks import EarlyStopping

'''class m1_cross_nn_unit():
    
    #This class make a forecast of the next month return
    
    def __init__(self, data,date):
        self.data = data
        self.date = date
    def set_x(self):
        self.inst_dict={}
        self.inst_norm_fit={}
        
        self.test_inst_dict={}
        self.fwd_rtn_dict={}
        self.fwd_norma_fit={}
         
        three_years_ago = self.date - pd.DateOffset(years=4)
        # for each asset make a df of the indicators
        for inst in self.data.keys():
            inst_indicator=pd.DataFrame()
            # Create the close price
            close_inst=self.data[inst][('Adj Close',inst)].copy()#.resample('m').last()
            col_name=[]
            # Crea mom
            for t in [30,90,180,252]:
                col_name.append(f'{t}m_rtn')
                #col_name.append(f'{t}m_rtn')
                #series=pd.Series()
                mom=(close_inst/close_inst.shift(t)-1).resample('m').last()
                vol=(close_inst/close_inst.shift(1)-1).rolling(t).std().resample('m').last().shift(1)
                inst_indicator[f'{t}m_rtn']=mom/vol
            
            
            # Create trend
    
            scaler = StandardScaler()
            # Test and train
            final_set=inst_indicator.loc[three_years_ago:].dropna()
            #display(mom/vol)
            
            scaled_set=scaler.fit_transform(final_set.iloc[:-1])  
            self.inst_dict[inst] = pd.DataFrame(scaled_set, index=final_set.index[:-1], columns=final_set.columns)
            self.test_inst_dict[inst]=pd.DataFrame(scaler.transform(final_set.iloc[-1:]),index=final_set.index[-1:], columns=final_set.columns)
            self.inst_norm_fit[inst]=scaler
            
            scaler_fwd = StandardScaler()
            # Y variables
            m_price=close_inst.resample('m').last()
            fwd=(m_price.shift(-1)/m_price-1).loc[final_set.index].iloc[:-1].to_frame('forward_1m_rtn')
            self.fwd_rtn_dict[inst]=pd.DataFrame(scaler_fwd.fit_transform(fwd[['forward_1m_rtn']]),index=fwd.index,columns=fwd.columns)
            self.fwd_norma_fit[inst]=scaler_fwd
            #self.fwd_norma_fit[inst].inverse_transform()

        # Create sample to make a k mean cluster
        x_sample=pd.concat(self.inst_dict,axis=0)
        y_sample=pd.concat(self.fwd_rtn_dict,axis=0)
        
        self.model = Sequential([Dense(128, activation='tanh', 
        input_shape=(x_sample.shape[1],)),
        Dropout(0.3),
        Dense(64, activation='tanh'),
        Dense(1)  # regression output
        ])
        
        self.model .compile(optimizer='adam', loss='mse')

        # early stopping to avoid overfitting
        es = EarlyStopping(patience=10, restore_best_weights=True)
        self.history = self.model .fit(x_sample, y_sample,validation_split=0.2,epochs=100,   batch_size=32,callbacks=[es],verbose=0)
        
    def run(self,inst):
        cluster_mean= self.model.predict(self.test_inst_dict[inst],verbose=0)
        #print(cluster_mean)
        predi_values=(cluster_mean[0][0]*self.fwd_norma_fit[inst].scale_[0]+self.fwd_norma_fit[inst].mean_[0])
        
        return predi_values#.values#(predi_values+1)**12-1'''

class hist_rtn_forecas_unit():
    '''
    This class make a forecast of the next month return
    '''
    def __init__(self, data,date):
        self.data = data
        self.date = date
    def set_x(self):
        pass
            
    def run(self,inst):
        
        monthly_df=self.data[self.inst].resample('m').last()
        years_back = monthly_df.index[-1] - pd.DateOffset(years=2)
        
        predi_values=(monthly_df['Close'][self.inst]/monthly_df['Close'][self.inst].shift(1)-1).loc[years_back:]
                                
        return np.mean(predi_values)#(np.mean(predi_values)+1)**12-1

from statsmodels.tsa.arima.model import ARIMA

class tsmom():
    '''
    This class make a forecast of the next month return
    '''
    def __init__(self, data,date):
        self.data = data
        self.date = date
    def set_x(self):
        close_dict={}
        all_rtn_dic={}
        #daily_rtn_dic={}
        
        for inst in self.data.keys():
            close_dict[inst]=self.data[inst][('Adj Close',inst)].resample('m').last()
            all_rtn_dic[f'{inst}_m1']=close_dict[inst]/close_dict[inst].shift(1)-1
            #daily_rtn_dic[inst]=close_dict[inst]/close_dict[inst].shift(1)-1
        
        #close_df=pd.concat(close_dict,axis=1).dropna().loc[three_years_ago:]
        sample=pd.concat(all_rtn_dic,axis=1)
        #vol_sample=pd.concat(daily_rtn_dic,axis=1)
        three_years_ago = sample.index[-1] - pd.DateOffset(years=3)
        last_df=(sample/sample.rolling(12).std().shift(1)).loc[three_years_ago:]#.dropna()

        #print(last_df)
        # === Data split from your code ===
        self.X = last_df.copy()#.drop(columns=[f'forward_1_rtn'])  # predictors
        
        
        self.X_train = self.X.iloc[:-1]
        self.X_test = self.X.iloc[-1:]
        
        # === PCA (keep 95% variance) ===
        pca = PCA(n_components=0.95)  # automatically selects #components
        scaler = StandardScaler()
        
        self.X_train_pca = pca.fit_transform(scaler.fit_transform(self.X_train))
        self.X_test_pca = pca.transform(scaler.transform(self.X_test))
        #self.X_full= pca.transform(scaler.transform(self.X))
            
    def run(self,inst):
        
        monthly_df=self.data[inst].resample('m').last()
        years_back = monthly_df.index[-1] - pd.DateOffset(years=3)
        
        mom_rtn=(monthly_df['Close'][inst]/monthly_df['Close'][inst].shift(1)-1)
        std_roll=(monthly_df['Close'][inst]/monthly_df['Close'][inst].shift(1)-1).rolling(12).std().shift(1)
        tsmom=(mom_rtn/std_roll).loc[years_back:]#(mom_rtn.rolling(12).mean()/std_roll).loc[years_back:]#.loc[self.X.index]
        order = (2,0,1)  # example, choose with AIC/BIC or auto_arima
        arima_model = ARIMA(tsmom, order=order).fit()
        arima_fitted = arima_model.fittedvalues
        residuals = tsmom - arima_fitted
        residual_df = pd.DataFrame({"y": residuals },index=tsmom.index).shift(-1)
        
        # === Try both LassoCV and RidgeCV ===
        lasso = LassoCV(cv=5, random_state=42)
        #ridge = RidgeCV(alphas=np.logspace(-3, 3, 20), cv=5)

        lasso.fit(self.X_train_pca, residual_df.iloc[:-1])
        #ridge.fit(selected_variables.iloc[:-3], y_train.loc[selected_variables.index[:-3]])
        
        #print(selected_variables.columns)
        # === Prediction on test set ===
        predi_values = lasso.predict(self.X_test_pca)
       
        
        forecast = arima_model.get_forecast(steps=1)
        predi_values = (forecast.predicted_mean.iloc[0]*std_roll.iloc[-1]+predi_values[0])

        
        return predi_values#(np.mean(predi_values)+1)**12-1

class tsmom_arima_garch():
    '''
    This class make a forecast of the next month return
    '''
    def __init__(self, data,date):
        self.data = data
        self.date = date
    def set_x(self):
       pass            
    def run(self,inst):
        
        monthly_df=self.data[inst].resample('m').last()
        years_back = monthly_df.index[-1] - pd.DateOffset(years=3)
        
        mom_rtn=(monthly_df['Close'][inst]/monthly_df['Close'][inst].shift(1)-1)
        std_roll=(monthly_df['Close'][inst]/monthly_df['Close'][inst].shift(1)-1).rolling(12).std().shift(1)
        tsmom=(mom_rtn.rolling(12).mean()/std_roll).loc[years_back:]#.loc[self.X.index]
        order = (2,0,1)  # example, choose with AIC/BIC or auto_arima
        arima_model = ARIMA(tsmom, order=order).fit()
        arima_resid = arima_model.resid
        
        # === Step 2: Fit GARCH on ARIMA residuals ===
        garch = arch_model(arima_resid, vol='GARCH', p=1, q=1)
        garch_fit = garch.fit(disp="off")
        
        arima_forecast = arima_model.get_forecast(steps=1).predicted_mean.iloc[0]

        # GARCH volatility forecast (next period conditional volatility)
        garch_forecast = garch_fit.forecast(horizon=1)
        forecast = np.sqrt(garch_forecast.variance.values[-1, :])[0]
        
        predi_values = arima_forecast[0]+forecast[0]#(forecast.predicted_mean.iloc[0]+predi_values[0])*std_roll.iloc[-1]

        
        return predi_values#(np.mean(predi_values)+1)**12-1


    

class mvo_VaR():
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
        portion_rtn=1/4
        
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
        var_thold=max(abs(var_min)+0.005,VaR_t)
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

class expected_utility_VaR():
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
        risk_coeficient=1
        three_years_ago = self.date - pd.DateOffset(years=3) 
        
        daily_dic={}
        forecast_rtn=[]
        asset_list=[]
        
        for inst in self.insts:
            daily_dic[inst]=self.data[inst]['Adj Close'][inst]
            # This is the forecast for the monthly return
            forecast_rtn.append(self.fcst_rnt[inst])
            asset_list.append(inst)
           
        
        daily_df=pd.concat(daily_dic,axis=1)
        daily_rtn=(daily_df/daily_df.shift(1)-1).loc[three_years_ago:]
        m_df=daily_df.resample('m').last()
        monthly_rtn=((m_df/m_df.shift(1)-1).loc[three_years_ago:])#252 # Covariance at annualized 
        #cov_mx=daily_rtn.cov()*252
        lw = LedoitWolf().fit(monthly_rtn)
        cov_mx= lw.covariance_

        
        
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
        
        objective = cp.Minimize(-mu @ x+risk_coeficient*cp.quad_form(x, sigma))

        # Basic constraints
        constraints = [
            cp.sum(x) == 1, # sum weight=1
            x >= 0, # all positive
            x <= 1, # max allocation per asset,
            #x@mu>=thold,# return constraint
            -r_eps <= VaR_t, # VaR condition 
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

class top_mom_VaR():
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
        risk_coeficient=1
        three_years_ago = self.date - pd.DateOffset(years=3) 

        
        rtn_assets = {k: v for k, v in self.fcst_rnt.items() if k != 'date'}
        # compute 90th percentile of returns
        q90 = np.quantile(list(rtn_assets.values()), 0.9)

        #order_items= sorted(rtn_assets.items(), key=lambda item: item[1], reverse=True)
        eligibles = [k for k, v in rtn_assets.items() if v >= q90]
        non_eligibles = [k for k, v in rtn_assets.items() if v < q90]
        
     
        daily_dic={}
        forecast_rtn=[]
        asset_list=[]
        
        for inst in eligibles:
            daily_dic[inst]=self.data[inst]['Adj Close'][inst]
            # This is the forecast for the monthly return
            forecast_rtn.append(self.fcst_rnt[inst])
            asset_list.append(inst)
           
        
        daily_df=pd.concat(daily_dic,axis=1)
        daily_rtn=(daily_df/daily_df.shift(1)-1).loc[three_years_ago:]
        m_df=daily_df.resample('m').last()
        monthly_rtn=((m_df/m_df.shift(1)-1).loc[three_years_ago:])#252 # Covariance at annualized 
        #cov_mx=daily_rtn.cov()*252
        lw = LedoitWolf().fit(monthly_rtn)
        cov_mx= lw.covariance_

        
        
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
        
        objective = cp.Minimize(-mu @ x+risk_coeficient*cp.quad_form(x, sigma))

        # Basic constraints
        constraints = [
            cp.sum(x) == 1, # sum weight=1
            x >= 0, # all positive
            x <= 1, # max allocation per asset,
            #x@mu>=thold,# return constraint
            -r_eps <= VaR_t, # VaR condition 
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
            
        for i in non_eligibles:
            weights[i]=0
        #print(weights)
        #input('check')
                        
        return weights

class topmom_mvo_VaR():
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
        portion_rtn=1/4
        
        rtn_assets = {k: v for k, v in self.fcst_rnt.items() if k != 'date'}
        # compute 90th percentile of returns
        q90 = np.quantile(list(rtn_assets.values()), 0.9)

        #order_items= sorted(rtn_assets.items(), key=lambda item: item[1], reverse=True)
        eligibles = [k for k, v in rtn_assets.items() if v >= q90]
        non_eligibles = [k for k, v in rtn_assets.items() if v < q90]
        
        
        daily_dic={}
        forecast_rtn=[]
        
        max_rtn_w=max_expected_rtn(eligibles, self.data, self.fcst_rnt, self.fcst_vol,self.date).optimize()
        min_rtn_wv=mvo(eligibles, self.data, self.fcst_rnt, self.fcst_vol,self.date).optimize()
        min_rtn_wvar=min_var(eligibles, self.data, self.fcst_rnt, self.fcst_vol,self.date).optimize()

        max_rtn=0
        min_rtnv=0
        min_rtnvar=0
        
        # From historical data create df, return array and asset list
        asset_list=[]
        for inst in eligibles:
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
        
        num_stocks=len(eligibles)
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
        var_thold=max(abs(var_min)+0.005,VaR_t)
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
            
        for i in non_eligibles:
            weights[i]=0
        

        #print(weights)
        #input('check')
                        
        return weights
    
    
from collections import defaultdict

class expected_utility_constriant_VaR():
    def __init__(self, insts, data, forecast_rnt_dict, vol_rnt_dict,date):
        self.insts = insts
        self.data = data
        self.fcst_rnt = forecast_rnt_dict
        self.fcst_vol = vol_rnt_dict
        self.date = date
        
        self.asset_category=pd.read_excel('world_etf_database_constrains2.xlsx')
        self.category = dict(zip(self.asset_category['Ticker'],self.asset_category['Category']))
        
        cat_to_tickers = defaultdict(list)
        for ticker, cat in self.category.items():
            cat_to_tickers[cat.strip()].append(ticker)  # strip to clean spaces
            
        # Convert defaultdict to regular dict
        self.ticker_in_cat = dict(cat_to_tickers)
        
        
        self.limits=pd.read_excel('constraint_limits.xlsx')

        self.cat_lim_min = dict(zip(self.limits['category'],self.limits['min']))
        self.cat_lim_max = dict(zip(self.limits['category'],self.limits['max']))
        
        
    def optimize(self):
        
        print(f'############# Run optimization {self.date} ###############')
        VaR_t=0.02 # daily VaR
        confindence_var=0.05 # confidence interval
        risk_coeficient=0.5
        three_years_ago = self.date - pd.DateOffset(years=3) 
        
        daily_dic={}
        forecast_rtn=[]
        asset_list=[]
        
        #rtn_assets = {k: v for k, v in self.fcst_rnt.items() if k != 'date'}
        # compute 90th percentile of returns
        #print(self.fcst_rnt)
        for inst in self.insts:
            daily_dic[inst]=self.data[inst]['Adj Close'][inst]
            # This is the forecast for the monthly return
            forecast_rtn.append(self.fcst_rnt[inst])
            asset_list.append(inst)
        

        print(self.fcst_rnt)
        
        daily_df=pd.concat(daily_dic,axis=1)
        ma_200=daily_df.rolling(200).mean().resample('m').last().iloc[-1]
        daily_rtn=np.log(daily_df/daily_df.shift(1)).loc[three_years_ago:]
        m_df=daily_df.resample('m').last()
        monthly_rtn=(np.log(m_df/m_df.shift(1)).loc[three_years_ago:])#252 # Covariance at annualized 
        #cov_mx=daily_rtn.cov()*252
        lw = LedoitWolf().fit(daily_rtn)
        cov_mx= lw.covariance_*261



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
        
        #objective = cp.Minimize(-mu @ x+risk_coeficient*cp.quad_form(x, sigma))
        objective = cp.Minimize(-mu @ x+risk_coeficient*cp.quad_form(x, sigma))

        # Basic constraints
        constraints = [
            cp.sum(x) == 1, # sum weight=1
            x >= 0, # all positive
            #x <= 0.15, # max allocation per asset,
            #x*mu>=0,# return constraint
            -r_eps <= VaR_t, # VaR condition 
            r_eps <= daily_rtn.values @ x + M * (1 - y), # Condition of VaR threshold
            cp.sum(y) >= (1 - confindence_var) * T # Check confidence interval in VaR
        ]
        
        for inst in self.insts:
            # Max cash position
            if inst=='SHV' or inst=='BIL':
                inst_indx=asset_list.index(inst)
                constraints += [x[inst_indx] <= 0.35]
            # Max usd position
            elif inst=='UUP':
                    inst_indx=asset_list.index(inst)
                    constraints += [x[inst_indx] <= 0.25]
            else:
                if self.fcst_rnt[inst]<0:
                    idx_inst=asset_list.index(inst)
                    constraints += [x[idx_inst]<=0.01]
                else:
                    inst_indx=asset_list.index(inst)
                    constraints += [x[inst_indx] <= 0.15]
        
        # Region constriants
        #Max allocation to stock 0.55
        category_indx={}
        for c in self.ticker_in_cat:
            category_indx[c]=[]
            for asset in self.ticker_in_cat[c]:
                category_indx[c].append(asset_list.index(asset))
            
            constraints += [x[category_indx[c]].sum() >= self.cat_lim_min[c]]
            constraints += [x[category_indx[c]].sum() <= self.cat_lim_max[c]]
        
        print('positive returns only')
        
            
        prob = cp.Problem(objective, constraints)
        prob.solve(solver=cp.GUROBI, verbose=False,reoptimize=True)
        if x.value is None:
            raise ValueError("Optimization failed: no feasible solution found")
        else:
            x_final_result=np.array(x.value).reshape(-1)
            try: 
                optimal_var=var(x_final_result,daily_rtn,confindence_var)
                sigma_optimal=np.sqrt(np.dot(np.dot(x_final_result,cov_mx),x.value))
                print(f'Optimal return: {np.dot(x.value,forecast_rtn)} and optimal var: {optimal_var}, var: {r_eps.value}', f'optimal variance: {sigma_optimal}')

            except:
                pass

  
        weights={}
        for i,indx in enumerate(x_final_result):
            weights[asset_list[i]]=round(indx,3)
        
                    
        return weights


class expected_utility_cardinality_constraint():
    def __init__(self, insts, data, forecast_rnt_dict, vol_rnt_dict,date):
        self.insts = insts
        self.data = data
        self.fcst_rnt = forecast_rnt_dict
        self.fcst_vol = vol_rnt_dict
        self.date = date
        
        self.asset_category=pd.read_excel('world_etf_database_constrains2.xlsx')
        self.category = dict(zip(self.asset_category['Ticker'],self.asset_category['Category']))
        
        cat_to_tickers = defaultdict(list)
        for ticker, cat in self.category.items():
            cat_to_tickers[cat.strip()].append(ticker)  # strip to clean spaces
            
        # Convert defaultdict to regular dict
        self.ticker_in_cat = dict(cat_to_tickers)
        
        
        self.limits=pd.read_excel('constraint_limits.xlsx')

        self.cat_lim_min = dict(zip(self.limits['category'],self.limits['min']))
        self.cat_lim_max = dict(zip(self.limits['category'],self.limits['max']))
        
        
    def optimize(self):
        
        print(f'############# Run optimization {self.date} ###############')
        VaR_t=0.02 # daily VaR
        confindence_var=0.05 # confidence interval
        risk_coeficient=0.5
        three_years_ago = self.date - pd.DateOffset(years=3) 
        
        daily_dic={}
        forecast_rtn=[]
        asset_list=[]
        
        #rtn_assets = {k: v for k, v in self.fcst_rnt.items() if k != 'date'}
        # compute 90th percentile of returns
        #print(self.fcst_rnt)
        for inst in self.insts:
            daily_dic[inst]=self.data[inst]['Adj Close'][inst]
            # This is the forecast for the monthly return
            forecast_rtn.append(self.fcst_rnt[inst])
            asset_list.append(inst)
        
        
        daily_df=pd.concat(daily_dic,axis=1)
        ma_200=daily_df.rolling(200).mean().resample('m').last().iloc[-1]
        daily_rtn=np.log(daily_df/daily_df.shift(1)).loc[three_years_ago:]
        m_df=daily_df.resample('m').last()
        monthly_rtn=(np.log(m_df/m_df.shift(1)).loc[three_years_ago:])#252 # Covariance at annualized 
        #cov_mx=daily_rtn.cov()*252
        lw = LedoitWolf().fit(daily_rtn)
        cov_mx= lw.covariance_*261

        # Run model 
        # Create paramenter lenght
        T,n=daily_rtn.shape
        M = 1e10  # big-M
        
        # Create Guribi Variables
        x = cp.Variable(n)
        b = cp.Variable(n, boolean=True)
        
        r_eps = cp.Variable()
        y = cp.Variable(T, boolean=True)

        mu = cp.Constant(forecast_rtn)
        #sigma = cp.Constant(cov_mx.values)#cp.psd_wrap(cp.Constant(cov_mx.values))  # Ensure symmetry
        sigma =cp.psd_wrap(cp.Constant(cov_mx))
        # Objetive variable
        #objective = cp.Minimize(-mu @ x + risk_aversion * cp.quad_form(x, sigma))
        
        #objective = cp.Minimize(-mu @ x+risk_coeficient*cp.quad_form(x, sigma))
        objective = cp.Minimize(-mu @ x+risk_coeficient*cp.quad_form(x, sigma))

        # Basic constraints
        constraints = [cp.sum(x) == 1, # sum weight=1
            x >= 0, # all positive
            x <= 0.15, # max allocation per asset,
            #x*mu>=0,# return constraint
            x <= b,
            -r_eps <= VaR_t, # VaR condition 
            r_eps <= daily_rtn.values @ x + M * (1 - y), # Condition of VaR threshold
            cp.sum(y) >= (1 - confindence_var) * T # Check confidence interval in VaR
        ]
        
        # Region constriants
        #Max allocation to stock 0.55
        category_list={}
        positive_assets=[]
        positive_categories=0
        for c in self.ticker_in_cat:
            category_indx=[]
            positive=0
            for asset in self.ticker_in_cat[c]:
                if self.fcst_rnt[asset]>0:
                    positive=1
                    positive_assets.append(asset_list.index(asset))
                    category_indx.append(asset_list.index(asset))
                    # if is  positive must be included

            if positive==1:
                positive_categories+=1
                category_list[c]=category_indx
        w_=1/positive_categories
        
        for c in category_list:
            constraints += [x[category_list[c]].sum() >= w_*(1-0.50)]
            constraints += [x[category_list[c]].sum() <= 0.35]
        
        #category_limit={}
        #for c in self.ticker_in_cat:
        #    category_limit[c]=[]
        #    for asset in self.ticker_in_cat[c]:
        #        category_limit[c].append(asset_list.index(asset))    
        #    constraints += [x[category_limit[c]].sum() <= self.cat_lim_max[c]]
        
        constraints += [b[positive_assets].sum()==len(positive_assets)]
        for i in positive_assets:
            constraints += [x[i] >= 0.005*b[i]]
        
        print('constraint lenght',len(constraints))
        print('positive returns only')
        
            
        prob = cp.Problem(objective, constraints)
        prob.solve(solver=cp.GUROBI, verbose=False,reoptimize=True)
        if x.value is None:
            raise ValueError("Optimization failed: no feasible solution found")
        else:
            x_final_result=np.array(x.value).reshape(-1)
            try: 
                optimal_var=var(x_final_result,daily_rtn,confindence_var)
                sigma_optimal=np.sqrt(np.dot(np.dot(x_final_result,cov_mx),x.value))
                print(f'Optimal return: {np.dot(x.value,forecast_rtn)} and optimal var: {optimal_var}, var: {r_eps.value}', f'optimal variance: {sigma_optimal}')
                print(x_final_result[positive_assets])
            except:
                pass

  
        weights={}
        for i,indx in enumerate(x_final_result):
            weights[asset_list[i]]=round(indx,3)
        
                    
        return weights

class min_variance_constriant_VaR():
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
        
        
        self.limits=pd.read_excel('constraint_limits.xlsx')

        self.cat_lim_min = dict(zip(self.limits['category'],self.limits['min']))
        self.cat_lim_max = dict(zip(self.limits['category'],self.limits['max']))
        
        
    def optimize(self):
        
        print(f'############# Run optimization {self.date} ###############')
        VaR_t=0.025 # daily VaR
        confindence_var=0.05 # confidence interval
        risk_coeficient=1
        three_years_ago = self.date - pd.DateOffset(years=3) 
        
        daily_dic={}
        forecast_rtn=[]
        asset_list=[]
        
        for inst in self.insts:
            daily_dic[inst]=self.data[inst]['Close'][inst]
            # This is the forecast for the monthly return
            forecast_rtn.append(self.fcst_rnt[inst])
            asset_list.append(inst)
           
        q90 = np.quantile(forecast_rtn, 0.85)

        daily_df=pd.concat(daily_dic,axis=1)
        daily_rtn=(daily_df/daily_df.shift(1)-1).loc[three_years_ago:]
        m_df=daily_df.resample('m').last()
        monthly_rtn=((m_df/m_df.shift(1)-1).loc[three_years_ago:])#252 # Covariance at annualized 
        #cov_mx=daily_rtn.cov()*252
        lw = LedoitWolf().fit(daily_rtn)
        cov_mx= lw.covariance_*261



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
            x <= 0.15, # max allocation per asset,
            x*mu>=q90,# return constraint
            -r_eps <= VaR_t, # VaR condition 
            r_eps <= daily_rtn.values @ x + M * (1 - y), # Condition of VaR threshold
            cp.sum(y) >= (1 - confindence_var) * T # Check confidence interval in VaR
        ]
        
        # Region constriants
        #Max allocation to stock 0.55
        category_indx={}
        for c in self.ticker_in_cat:
            category_indx[c]=[]
            for asset in self.ticker_in_cat[c]:
                category_indx[c].append(asset_list.index(asset))
            
            constraints += [x[category_indx[c]].sum() >= self.cat_lim_min[c]]
            constraints += [x[category_indx[c]].sum() <= self.cat_lim_max[c]]
        
        
        

        prob = cp.Problem(objective, constraints)
        prob.solve(solver=cp.GUROBI, verbose=False,reoptimize=True)
        if x.value is None:
            raise ValueError("Optimization failed: no feasible solution found")
        else:
            x_final_result=np.array(x.value).reshape(-1)
            try: 
                optimal_var=var(x_final_result,daily_rtn,confindence_var)
                sigma_optimal=np.sqrt(np.dot(np.dot(x_final_result,cov_mx),x.value))
                print(f'Optimal return: {np.dot(x.value,forecast_rtn)} and optimal var: {optimal_var}, var: {r_eps.value}', f'optimal variance: {sigma_optimal}')

            except:
                pass

  
        weights={}
        for i,indx in enumerate(x_final_result):
            weights[asset_list[i]]=round(indx,3)
        
                    
        return weights


class rbc_constriant_VaR():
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
        
        
        self.limits=pd.read_excel('constraint_limits.xlsx')

        self.cat_lim_min = dict(zip(self.limits['category'],self.limits['min']))
        self.cat_lim_max = dict(zip(self.limits['category'],self.limits['max']))
        
        
    def optimize(self):
        
        print(f'############# Run optimization {self.date} ###############')
        VaR_t=0.025 # daily VaR
        confindence_var=0.05 # confidence interval
        risk_coeficient=1
        three_years_ago = self.date - pd.DateOffset(years=3) 
        
        daily_dic={}
        forecast_rtn=[]
        asset_list=[]
        
        #available_asset=[a for a if self.fcst_rnt[a] > 0]
        for inst in self.insts:
            daily_dic[inst]=self.data[inst]['Close'][inst]
            # This is the forecast for the monthly return
            forecast_rtn.append(self.fcst_rnt[inst])
            asset_list.append(inst)
           
        q90 = np.quantile(forecast_rtn, 0.85)

        daily_df=pd.concat(daily_dic,axis=1)
        daily_rtn=(daily_df/daily_df.shift(1)-1).loc[three_years_ago:]
        m_df=daily_df.resample('m').last()
        monthly_rtn=((m_df/m_df.shift(1)-1).loc[three_years_ago:])#252 # Covariance at annualized 
        #cov_mx=daily_rtn.cov()*252
        lw = LedoitWolf().fit(daily_rtn)
        cov_mx= lw.covariance_*261
        
    
        # Run model 
        # Create paramenter lenght
        T,n=daily_rtn.shape
        M = 1e10  # big-M
        # Create Guribi Variables
        x = cp.Variable(n)
        theta = cp.Variable()
        
        mc=cov_mx@x
        
        # Objetive variable
        # Build groups (only if positive expected return assets)
        groups = {}
        for c in self.ticker_in_cat:
            idxs = [asset_list.index(a) for a in self.ticker_in_cat[c]]
            if len(idxs) > 0:
                groups[c] = idxs

        # Group risk contributions
        group_rc = [cp.sum(cp.multiply(x[idxs], mc[idxs])) for idxs in groups.values()]

        # Objective: equalize group RC (Eq. 4.2 style)
        objective = cp.Minimize(cp.sum_squares(cp.hstack([rcg - theta for rcg in group_rc])))

        # Basic constraints
        constraints = [
            cp.sum(x) == 1, # sum weight=1
            x >= 0, # all positive
            #x <= 0.10, # max allocation per asset,
            #x*mu>=0,# return constraint
            #-r_eps <= VaR_t, # VaR condition 
            #r_eps <= daily_rtn.values @ x + M * (1 - y), # Condition of VaR threshold
            #cp.sum(y) >= (1 - confindence_var) * T # Check confidence interval in VaR
        ]
        
        # Risk constraint
        
        
        prob = cp.Problem(objective, constraints)
        prob.solve(solver=cp.GUROBI, verbose=False,reoptimize=True)
        if x.value is None:
            raise ValueError("Optimization failed: no feasible solution found")
        else:
            x_final_result=np.array(x.value).reshape(-1)
            try: 
                optimal_var=var(x_final_result,daily_rtn,confindence_var)
                sigma_optimal=np.sqrt(np.dot(np.dot(x_final_result,cov_mx),x.value))
                print(f'Optimal return: {np.dot(x.value,forecast_rtn)} and optimal var: {optimal_var}, var: {r_eps.value}', f'optimal variance: {sigma_optimal}')

            except:
                pass

  
        weights={}
        for i,indx in enumerate(x_final_result):
            weights[asset_list[i]]=round(indx,3)
        
                    
        return weights
class expected_utility_constriant_VaR2():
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
        
        
        self.limits=pd.read_excel('constraint_limits.xlsx')

        self.cat_lim_min = dict(zip(self.limits['category'],self.limits['min']))
        self.cat_lim_max = dict(zip(self.limits['category'],self.limits['max']))
        
        
    def optimize(self):
        
        print(f'############# Run optimization {self.date} ###############')
        VaR_t=0.02 # daily VaR
        confindence_var=0.05 # confidence interval
        risk_coeficient=0.5
        three_years_ago = self.date - pd.DateOffset(years=3) 
        
        daily_dic={}
        forecast_rtn=[]
        asset_list=[]
        
        #rtn_assets = {k: v for k, v in self.fcst_rnt.items() if k != 'date'}
        # compute 90th percentile of returns
        #print(self.fcst_rnt)
        for inst in self.insts:
            daily_dic[inst]=self.data[inst]['Adj Close'][inst]
            # This is the forecast for the monthly return
            forecast_rtn.append(self.fcst_rnt[inst])
            asset_list.append(inst)
        

        
        
        daily_df=pd.concat(daily_dic,axis=1)
        ma_200=daily_df.rolling(50).mean().resample('m').last().iloc[-1]
        daily_rtn=np.log(daily_df/daily_df.shift(1)).loc[three_years_ago:]
        m_df=daily_df.resample('m').last()
        monthly_rtn=(np.log(m_df/m_df.shift(1)).loc[three_years_ago:])#252 # Covariance at annualized 
        #cov_mx=daily_rtn.cov()*252
        lw = LedoitWolf().fit(daily_rtn)
        cov_mx= lw.covariance_*261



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
        
        objective = cp.Minimize(-mu @ x+risk_coeficient*cp.quad_form(x, sigma))

        # Basic constraints
        constraints = [
            cp.sum(x) == 1, # sum weight=1
            x >= 0, # all positive
            x <= 0.10, # max allocation per asset,
            #x*mu>=0,# return constraint
            -r_eps <= VaR_t, # VaR condition 
            r_eps <= daily_rtn.values @ x + M * (1 - y), # Condition of VaR threshold
            cp.sum(y) >= (1 - confindence_var) * T # Check confidence interval in VaR
        ]
        
        # Region constriants
        groups = {}
        for c in self.ticker_in_cat:
            idxs = [asset_list.index(a) for a in self.ticker_in_cat[c]]
            if len(idxs) > 0:
                groups[c] = idxs
                
        #target_weights=1/len(groups)
        #print(target_weights)
        #for g in groups:
        #    constraints+=[x[groups[g]]>=0.05]

        prob = cp.Problem(objective, constraints)
        prob.solve(solver=cp.GUROBI, verbose=False,reoptimize=True)
        if x.value is None:
            raise ValueError("Optimization failed: no feasible solution found")
        else:
            x_final_result=np.array(x.value).reshape(-1)
            try: 
                optimal_var=var(x_final_result,daily_rtn,confindence_var)
                sigma_optimal=np.sqrt(np.dot(np.dot(x_final_result,cov_mx),x.value))
                print(f'Optimal return: {np.dot(x.value,forecast_rtn)} and optimal var: {optimal_var}, var: {r_eps.value}', f'optimal variance: {sigma_optimal}')
                #for g in groups:
                #    print(g,x.value[groups[g]])
            except:
                pass

  
        weights={}
        for i,indx in enumerate(x_final_result):
            weights[asset_list[i]]=round(indx,3)
        
                    
        return weights
