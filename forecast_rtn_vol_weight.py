# -*- coding: utf-8 -*-
"""
Created on Tue Aug 19 13:45:22 2025

@author: Laptop
"""

from sklearn.svm import SVR
import numpy as np  # NumPy
import pandas as pd  # pandas
from sklearn.linear_model import LassoCV, RidgeCV
from scipy.stats import pearsonr
from statsmodels.tsa.stattools import grangercausalitytests
from joblib import Parallel, delayed
# --- 2) ADX implementation (Wilder's smoothing) ---
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score



def adx_ind(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.DataFrame:
    """
    Calculate ADX, +DI, -DI using Wilder's smoothing.
    Returns a DataFrame with columns: +DI, -DI, DX, ADX.
    """
    high = high.astype(float)
    low = low.astype(float)
    close = close.astype(float)

    # True Range (TR)
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)

    # Directional Movement (+DM, -DM)
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    plus_dm = pd.Series(plus_dm, index=high.index)
    minus_dm = pd.Series(minus_dm, index=high.index)

    # Wilder's smoothing (RMA) for TR, +DM, -DM
    tr_rma = tr.ewm(alpha=1/period, adjust=False).mean()
    plus_dm_rma = plus_dm.ewm(alpha=1/period, adjust=False).mean()
    minus_dm_rma = minus_dm.ewm(alpha=1/period, adjust=False).mean()

    # Directional Indicators
    plus_di = 100 * (plus_dm_rma / tr_rma)
    minus_di = 100 * (minus_dm_rma / tr_rma)

    # DX and ADX
    dx = (100 * (plus_di - minus_di).abs() / (plus_di + minus_di)).replace([np.inf, -np.inf], np.nan)
    adx_val = dx.ewm(alpha=1/period, adjust=False).mean()

    out = pd.DataFrame({
        "+DI": plus_di,
        "-DI": minus_di,
        "DX": dx,
        "ADX": adx_val
    })
    return out


def _process_column(y_data, x_data_train, x_data, x_col, alpha=0.05, maxlag=7):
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


def select_variables(y_data, x_data_train, x_data, alpha=0.05, maxlag=6, n_jobs=-1):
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


class mom_lasso_forecas_unit():
    '''
    This class make a forecast of the next month return
    '''
    def __init__(self, data,date):
        self.data = data
        self.date = date
    def set_x(self):
         close_dict={}
         all_rtn_dic={}
        
         for inst in self.data.keys():
             close_dict[inst]=self.data[inst][('Adj Close',inst)].resample('m').last()
             all_rtn_dic[f'{inst}_m1']=np.log(close_dict[inst]/close_dict[inst].shift(1))
             
         #close_df=pd.concat(close_dict,axis=1).dropna().loc[three_years_ago:]
         sample=pd.concat(all_rtn_dic,axis=1).dropna()
         last_df=sample.loc[:]

         #print(last_df)
         # === Data split from your code ===
         self.X = last_df.copy()#.drop(columns=[f'forward_1_rtn'])  # predictors
         #y_test = y.iloc[-1:]
         self.X_train_pca = self.X.iloc[:-3]
         
         # === PCA (keep 95% variance) ===
         pca = PCA(n_components=0.95)  # automatically selects #components
         scaler = StandardScaler()
         
         self.X_train_pca = pca.fit_transform(scaler.fit_transform(self.X_train_pca))
         
         self.X_full_pca= pca.transform(scaler.transform(self.X))
         #df_x_train=pd.DataFrame(self.X_train_pca,index=self.X_train.index)
         self.X_full=pd.DataFrame(self.X_full_pca,index=self.X.index).astype(float)
         self.X_full.columns = self.X_full.columns.astype(str)
       
         
    def run(self,inst):
        three_years_ago = self.X.index[-1] - pd.DateOffset(years=4)

        high=self.data[inst]['High'][inst]
        low=self.data[inst]['Low'][inst]
        close_inst=self.data[inst]['Close'][inst]
        
        # Forward return 
        daily_rtn=close_inst/close_inst.shift(1)-1
        monthly_df=self.data[inst].resample('m').last()
        
        avg_mean=self.X.shift(-1).mean(axis=1)
        mean_s=np.log(monthly_df['Adj Close'].shift(-1)/monthly_df['Adj Close'])[inst]


        # Forward 3 month monthly average in yearly terms
        monthly_df['forward_1m_rtn']=(mean_s-avg_mean)[::-1].rolling(3).mean()[::-1]*12
        
        
        #three_years_ago = monthly_df.index[-1] - pd.DateOffset(years=5)
        
        # adx indicator
        adx_all=adx_ind(high, low, close_inst, period=14)
        adx=adx_all[['ADX']]
        adx_diff_15=adx-adx.shift(15)[['ADX']]
        adx_diff_30=adx-adx.shift(30)
        self.X_full['adx']=adx.resample('m').last()
        self.X_full['adx_diff_15']=adx_diff_15.resample('m').last()
        self.X_full['adx_diff_30']=adx_diff_30.resample('m').last()
        self.X_full['+DI']=adx_all[['+DI']].resample('m').last()
        self.X_full['-DI']=adx_all[['-DI']].resample('m').last()
        self.X_full['DX']=adx_all[['DX']].resample('m').last()
        
        # standar deviation
        vol=(np.sqrt(261)*(close_inst/close_inst.shift(1)-1).rolling(30).std()).resample('m').last().shift(1)
        
        col_name=[]
        for t in [1,3,6,12]:
            col_name.append(f'{t}m_rtn')
            #series=pd.Series()
            #monthly_df[f'{t}m_rtn']=
            mom=(12/t)*(monthly_df['Adj Close']/monthly_df['Adj Close'].shift(1)-1)[inst].rolling(t).mean()
            
            #display(mom)
            #display(vol)
            self.X_full[f'{t}m_rtn']=mom/vol
        
        self.X_full['Oscillator_22']=np.log(close_inst/close_inst.rolling(22).mean()).resample('m').last()
        self.X_full['Oscillator_50']=np.log(close_inst/close_inst.rolling(50).mean()).resample('m').last()
        self.X_full['Oscillator_100']=np.log(close_inst/close_inst.rolling(100).mean()).resample('m').last()
        self.X_full['Oscillator_200']=np.log(close_inst/close_inst.rolling(200).mean()).resample('m').last()
        
        
        self.X_full['k_pct_30']=((close_inst-low.rolling(30).max())/(high.rolling(30).max()-low.rolling(30).min())).resample('m').last()
        self.X_full['k_pct_180']=((close_inst-low.rolling(180).max())/(high.rolling(180).max()-low.rolling(180).min())).resample('m').last()
        self.X_full['k_pct_252']=((close_inst-low.rolling(252).max())/(high.rolling(252).max()-low.rolling(252).min())).resample('m').last()
        
        #y_test = y.iloc[-1:]
        
        self.X_train = self.X_full.iloc[:-3].dropna()
        y_train=monthly_df['forward_1m_rtn'].loc[self.X_train.index]
        
        #display(self.X_train)
        # Select other variables with lags
        select_series=select_variables(y_train,self.X_train,self.X_full)
        #print(len(select_series.keys()))
        selected_variables=pd.concat(select_series,axis=1).loc[:].dropna()
        
        
        
        x=selected_variables.iloc[:-3].dropna()
        #display(x)
        x_test=selected_variables.iloc[-1:]

        y=monthly_df['forward_1m_rtn'].loc[x.index]
        y_test=monthly_df['forward_1m_rtn'].iloc[-1:]

        # === Try both LassoCV and RidgeCV ===
        lasso = LassoCV(cv=5, random_state=42)
        #ridge = RidgeCV()
        lasso.fit(x, y)
        #ridge.fit(x, y)
        
        #print(selected_variables.columns)
        # === Prediction on test set ===
        #y_pred_scaled = ridge.predict(x_test)
        y_pred_scaled = lasso.predict(x_test)

        # Step 5: Fit SVR model
        #svr = SVR(kernel='rbf', C=1.0, epsilon=0.01)
        #svr.fit(x,y)

        # Step 6: Predict and evaluate
        #y_pred_scaled = svr.predict(x_test)
                      
        return y_pred_scaled[0]#np.mean(predi_values)

class volatility_weight_by_mom():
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
            vol_inv[inst]=1/ self.data[inst].loc[self.date,'vol_67d'][0]
            total_vol += vol_inv[inst]

        for inst in self.insts:
            weight[inst] = vol_inv[inst] / total_vol
        
        return weight

class standar_scaler():
    def __init__(self):
        self.mean=np.nan
        self.std=np.nan
        
    def fit_transform(self,df):
        self.mean=df.mean(axis=0)
        self.std=df.std(axis=0)
        stand=(df-self.mean)/self.std 
        return   stand     
            

class cross_kmeans_rtn_unit():
        '''
        This class make a forecast of the next month return
        '''
        def __init__(self, data,date):
            self.data = data
            self.date = date
        def set_x(self):
            #
            #self.inst_norm_fit={}
            
            self.inst_dict={}
            self.train_inst_dict={}
            self.test_inst_dict={}            
            self.fwd_rtn_dict={}
            self.fwd_rtn_train={}
            
            self.close_prices={}
            self.close_prices_m={}
            self.vol={}
            
            three_years_ago = self.date - pd.DateOffset(years=4)
            # for each asset make a df of the indicators
            for inst in self.data.keys():
                inst_indicator=pd.DataFrame()
                # Create the close price
                self.close_prices[inst]=self.data[inst][('Adj Close',inst)].copy()
                self.close_prices_m[inst]=self.close_prices[inst].resample('m').last()
                
                self.vol[inst]=(np.sqrt(261)*np.log(self.close_prices[inst]/self.close_prices[inst].shift(1)).rolling(30).std()).resample('m').last()

                col_name=[]
                # Crea mom
                for t in [1,3,6,12]:
                    col_name.append(f'{t}m_rtn')
                    #col_name.append(f'{t}m_rtn')
                    #series=pd.Series()
                    mom=np.log(self.close_prices_m[inst]/self.close_prices_m[inst].shift(t))
                    
                    inst_indicator[f'{t}m_rtn']=(12/t)*(mom/self.vol[inst].shift(1)).loc[three_years_ago:].iloc[:-1].dropna()
                #for l in [20,50,100,200]:
                #    relative_osc-(self.close_prices[inst]-self.close_prices[inst].rolling(l).mean())
                #    inst_indicator[f'{t}m_rtn']=relative_osc/self.vol[inst].shift(1)
            
                
                self.inst_dict[inst] =inst_indicator
                self.train_inst_dict[inst] =inst_indicator.loc[three_years_ago:].iloc[:-1].dropna()
                self.test_inst_dict[inst] =inst_indicator.iloc[-1:]
            
            train_df=pd.concat(self.train_inst_dict,axis=0)

            m_price=pd.concat(self.close_prices_m,axis=1)
            fwd=np.log(m_price.shift(-1)/m_price)#.loc[train_df.index].iloc[:-1]#.to_frame('forward_1m_rtn')
            avg_fwd=fwd.mean(axis=1)
            
            for inst in self.data.keys():
                train_idx=self.train_inst_dict[inst].index
                self.fwd_rtn_dict[inst]=(12*(fwd[inst]-avg_fwd)/self.vol[inst]).loc[train_idx]
            
            y_train_df=pd.concat(self.fwd_rtn_dict,axis=0).to_frame('fwd_1m_rtn')
            
            # normalize
            self.scaler_x = standar_scaler()
             # Test and train
            scaled_set_x=self.scaler_x.fit_transform(train_df)
            self.x_scaled_set = pd.DataFrame(scaled_set_x, columns=train_df.columns)
            
            self.scaler_y = standar_scaler()
            scaled_set_y=self.scaler_y.fit_transform(y_train_df)

            self.y_scaled_set = pd.DataFrame(scaled_set_y, columns=y_train_df.columns)
            
           
            
            best_k = None
            best_score = -1
            sil_scores = {}

            K = range(2, 6)  # silhouette needs at least 2 clusters

            for k in K:
                kmeans = KMeans(n_clusters=k, random_state=42).fit(self.x_scaled_set)
                labels = kmeans.labels_
                score = silhouette_score(self.x_scaled_set, labels)
                sil_scores[k] = score
                
                if score > best_score:
                    best_k = k
                    best_score = score
                    
             # Fit KMeans on training x
            self.kmeans = KMeans(n_clusters=best_k, random_state=42)
            clusters = self.kmeans .fit_predict(self.x_scaled_set)
            
            # Assign training clusters to y
            train_df = pd.DataFrame({
                    "y": self.y_scaled_set['fwd_1m_rtn'],
                    "cluster": clusters
                })
            
                # Compute mean forward return by cluster
            self.cluster_means = train_df.groupby("cluster")["y"].mean()
            display(self.cluster_means )
            
            
        def run(self,inst):
            norm_inst=(self.test_inst_dict[inst]-self.scaler_x.mean)/self.scaler_x.std
            test_clusters = self.kmeans.predict(norm_inst)
            
            cluster_mean=pd.DataFrame(self.cluster_means.loc[test_clusters].values[0],index=self.test_inst_dict[inst].index,columns=['fwd_1m_rtn'])
            #print(cluster_mean)
            

            predi_values=(cluster_mean*self.scaler_y.std['fwd_1m_rtn']+self.scaler_y.mean['fwd_1m_rtn'])*self.vol[inst].iloc[-1]

            return predi_values.values[0,0]#(predi_values+1)**12-1

    
class cross_svm_rtn_unit():
        '''
        This class make a forecast of the next month return
        '''
        def __init__(self, data,date):
            self.data = data
            self.date = date
        def set_x(self):
            #
            #self.inst_norm_fit={}
            
            self.inst_dict={}
            self.train_inst_dict={}
            self.test_inst_dict={}            
            self.fwd_rtn_dict={}
            self.fwd_rtn_train={}
            
            self.close_prices={}
            self.close_prices_m={}
            self.vol={}
            
            three_years_ago = self.date - pd.DateOffset(years=4)
            # for each asset make a df of the indicators
            for inst in self.data.keys():
                inst_indicator=pd.DataFrame()
                # Create the close price
                self.close_prices[inst]=self.data[inst][('Adj Close',inst)].copy()
                self.close_prices_m[inst]=self.close_prices[inst].resample('m').last()
                
                self.vol[inst]=(np.sqrt(261)*np.log(self.close_prices[inst]/self.close_prices[inst].shift(1)).rolling(30).std()).resample('m').last()

                col_name=[]
                # Crea mom
                for t in [1,3,12]:
                    col_name.append(f'{t}m_rtn')
                    #col_name.append(f'{t}m_rtn')
                    #series=pd.Series()
                    mom=np.log(self.close_prices_m[inst]/self.close_prices_m[inst].shift(t))
                    
                    inst_indicator[f'{t}m_rtn']=(12/t)*(mom/self.vol[inst].shift(1)).loc[three_years_ago:].iloc[:-1].dropna()
                #for l in [20,50,100,200]:
                #    relative_osc-(self.close_prices[inst]-self.close_prices[inst].rolling(l).mean())
                #    inst_indicator[f'{t}m_rtn']=relative_osc/self.vol[inst].shift(1)
            
                
                self.inst_dict[inst] =inst_indicator
                self.train_inst_dict[inst] =inst_indicator.loc[three_years_ago:].iloc[:-1].dropna()
                self.test_inst_dict[inst] =inst_indicator.iloc[-1:]
            
            train_df=pd.concat(self.train_inst_dict,axis=0)

            m_price=pd.concat(self.close_prices_m,axis=1)
            fwd=np.log(m_price.shift(-1)/m_price)#.loc[train_df.index].iloc[:-1]#.to_frame('forward_1m_rtn')
            avg_fwd=fwd.mean(axis=1)
            
            for inst in self.data.keys():
                train_idx=self.train_inst_dict[inst].index
                self.fwd_rtn_dict[inst]=(12*(fwd[inst]-avg_fwd)/self.vol[inst]).loc[train_idx]
            
            y_train_df=pd.concat(self.fwd_rtn_dict,axis=0).to_frame('fwd_1m_rtn')
            
            # normalize
            self.scaler_x = standar_scaler()
             # Test and train
            scaled_set_x=self.scaler_x.fit_transform(train_df)
            self.x_scaled_set = pd.DataFrame(scaled_set_x, columns=train_df.columns)
            
            self.scaler_y = standar_scaler()
            scaled_set_y=self.scaler_y.fit_transform(y_train_df)

            self.y_scaled_set = pd.DataFrame(scaled_set_y, columns=y_train_df.columns)
            
            self.svr = SVR(kernel='rbf', C=1.0, epsilon=0.01)
            self.svr.fit(self.x_scaled_set,self.y_scaled_set)

            # Step 6: Predict and evaluate
            #y_pred_scaled = svr.predict(x_test)
                         
            
           
            
            
        def run(self,inst):
            norm_inst=(self.test_inst_dict[inst]-self.scaler_x.mean)/self.scaler_x.std
            cluster_mean = self.svr.predict(norm_inst)

            predi_values=(cluster_mean*self.scaler_y.std['fwd_1m_rtn']+self.scaler_y.mean['fwd_1m_rtn'])*self.vol[inst].iloc[-1]
            return predi_values[0]#(predi_values+1)**12-1