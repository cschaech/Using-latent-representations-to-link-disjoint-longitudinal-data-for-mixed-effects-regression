import torch
from torch import nn
import torch.nn.functional as F
from torch.distributions.normal import Normal
from torch.distributions.categorical import Categorical
import numpy as np
from datetime import timedelta
import time
from math import sqrt

import random
seed = 1234
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

class Progress_Bar():
    def __init__(self, epochs, steps_per_epoch, metrics, avg_over_n_steps=100, sleep_print=0.25):

        self.epochs = epochs
        self.steps_per_epoch = steps_per_epoch 
        self.total_steps = self.epochs * steps_per_epoch
        self.remaining_steps = self.epochs * steps_per_epoch
        self.avg_over_n_steps = avg_over_n_steps
        self.tic = time.time() 
        self.sleep_print = sleep_print
        self.iteration = 0
        self.metrics = metrics
        self.time_metrics = ['Progress', 'ETA', 'Epoch', 'Iteration', 'ms/Iteration']
        
        self.dict = {
                    'Progress' : "0.000%",
                    'ETA' : 0.0,
                    'Epoch' : int(1),
                    'Iteration' : int(0),
                    'ms/Iteration' : 0.0,
                    'time': [time.time()]
                    }

        self.dict.update({metric: [] for metric in metrics})
        self.dict.update({metric+' last ep': [] for metric in metrics})
        self.dict.update({metric+' impr': 0.0 for metric in metrics})
        
    @staticmethod
    def format_number(number, min_length):
        decimal_count = len(str(number).split('.')[0])  
        decimal_places = max(min_length - decimal_count, 0) 

        formatted_number = "{:.{}f}".format(number, decimal_places)
        return formatted_number
    
    def ret_sign(self, number, min_length):
        if number > 0.0:
            sign_str = '\033[92m{}\033[00m'.format("+" + self.format_number(np.abs(number), min_length))
        elif number < 0.0:
            sign_str = '\033[91m{}\033[00m'.format("-" + self.format_number(np.abs(number), min_length))
        else:
            sign_str = '---'
        return  sign_str      

    def update(self, values):   
        self.remaining_steps -= 1   
        for key, value in values.items():
            self.dict[key].append(value) 
            
        if self.dict['Iteration'] == 1:
            for key, value in values.items():
                self.dict[key+' last ep'].append(value) 
             
        self.dict['Iteration'] += 1
        
        epoch = int(np.ceil(self.dict['Iteration'] / self.steps_per_epoch))

        if self.dict['Epoch'] < epoch:
            for key in self.metrics:
                self.dict[key+' last ep'].append(np.mean(self.dict[key][-self.steps_per_epoch:]))
                self.dict[key+' impr'] = self.dict[key+' last ep'][-2] - self.dict[key+' last ep'][-1]
            self.dict['Epoch'] = epoch
     
        self.dict['time'].append(time.time())
  
        avg_steps = np.min((self.dict['Iteration'], self.avg_over_n_steps))
        avg_time = (self.dict['time'][-1] - self.dict['time'][-avg_steps-1]) / avg_steps 
        
        self.dict['ETA'] = timedelta(seconds=int(self.remaining_steps * avg_time))         
        self.dict['ms/Iteration'] = self.format_number(avg_time*1000.0, 4)
        self.dict['Progress'] = self.format_number(100.0 * self.dict['Iteration'] / self.total_steps, 3)+'%'

        if time.time() - self.tic > self.sleep_print:
            metric_string =  [f'\033[95m{key}\033[00m: {self.dict[key]}' for key in self.time_metrics]       
            metric_string += [f'\033[33m{key}\033[00m: {self.format_number(np.mean(self.dict[key][-avg_steps:]), 5)} ({self.ret_sign(self.dict[key+" impr"], 4)})' for key in self.metrics]               
            metric_string =  "\033[96m - \033[00m".join(metric_string)
            print(f"\r{metric_string}.           ", end='', flush=True)   
            self.tic = time.time()      


def create_structure(neurons, 
                     act,
                     use_bn,
                     use_ln,
                     dropout,
                     layer_order=['linear', 'batch_norm', 'layer_norm', 'act', 'dropout']
                     ):

    layers = []

    for neurons_in, neurons_out in zip(neurons, neurons[1:]):
        for operation in layer_order:
            if operation == 'linear':
                layers.append(nn.Linear(neurons_in, neurons_out))
            elif operation == 'act' and act != None:
                layers.append(act)                      
            elif operation == 'dropout' and dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            elif operation == 'layer_norm' and use_ln:
                layers.append(nn.LayerNorm(neurons_out))
            elif operation == 'batch_norm' and use_bn:
                layers.append(nn.BatchNorm1d(neurons_out))   
                            
    return nn.Sequential(*layers)

  
class Encoder(nn.Module):
    def __init__(self, 
                 input_dim,
                 act,                  
                 hidden_dims,             
                 output_dim,  
                 use_bn=False,
                 use_ln=False,
                 dropout=0.0,
                 ):
        super(Encoder, self).__init__()

        self.model = create_structure(neurons=[input_dim]+hidden_dims, 
                                      act=act,
                                      use_bn=use_bn,
                                      use_ln=use_ln,
                                      dropout=dropout,
                                      )

        self.mu = nn.Linear(hidden_dims[-1], output_dim)
        self.log_sig = nn.Linear(hidden_dims[-1], output_dim)

        self.prior = Normal(
            torch.zeros(torch.Size([output_dim])), 
            torch.ones(torch.Size([output_dim])))

    def encode(self, inp):
        x = self.model(inp)
        mu = self.mu(x)
        log_sig = self.log_sig(x)
        return mu, log_sig

    def calc_kl_div(self, mu, log_sig):
        log_sig_sq = 2.0 * log_sig
        return torch.mean(0.5 * torch.sum(mu.square() + torch.exp(log_sig_sq) - 1.0 - log_sig_sq, dim=1))

    def sample(self, mu, log_sig):
        kl = self.calc_kl_div(mu, log_sig)
        eps = self.prior.sample(torch.Size([log_sig.size(dim=0)])) 
        z = mu + log_sig.exp() * eps
        return z, kl

    def forward(self, inp):
        mu, log_sig = self.encode(inp)
        z, kl_div = self.sample(mu, log_sig)
        return z, mu, kl_div
    

class Exp_CumSum(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return torch.cumsum(torch.exp(x).clamp(min=1e-8), dim=-1)


class Decoder(nn.Module):
    def __init__(self, 
                 item_meaning,
                 act,                  
                 input_dim,  
                 hidden_dims,             
                 use_bn = False,
                 use_ln = False,
                 dropout = 0.0,
                 ):
        super(Decoder, self).__init__()

        self.model = create_structure(neurons=[input_dim]+hidden_dims, 
                                      act=act,
                                      use_bn=use_bn,
                                      use_ln=use_ln,
                                      dropout=dropout,
                                      )

        self.item_meaning = item_meaning
        self.num_cuts = torch.tensor([len(item)-1 for item in item_meaning])

        self.f = nn.Linear(hidden_dims[-1], len(self.item_meaning))
        self.k = nn.ModuleList([nn.Sequential(*[nn.Linear(hidden_dims[-1], cp)], Exp_CumSum()) for cp in self.num_cuts])

    def decode(self, inp):
        x = self.model(inp)
        f_x = self.f(x)
        cutpoints = [layer(x) for layer in self.k]  
        cum_probs = [F.sigmoid(cutpoints[i] - f_x[:,i].unsqueeze(1).repeat(1, cp)).clamp(1e-8, 1-1e-8) for i,cp in enumerate(self.num_cuts)]    
        probs = [torch.stack([cum_probs[j][:,0]] + [cum_probs[j][:,i]-cum_probs[j][:,i-1]for i in range(1,cp)] + [1.0-cum_probs[j][:,-1]]).t().clamp(1e-8, 1-1e-8) for j,cp in enumerate(self.num_cuts)]
        return probs

    def calc_rec_loss(self, probs, data):
        data_tr = torch.stack([torch.where(data_col.unsqueeze(1) == self.item_meaning[i])[-1] for i, data_col in enumerate(data.t())]).t().to(torch.int32)  
        log_probs = torch.stack([probs[i][torch.arange(data_tr[:, i].size(0)), data_tr[:, i]].log() for i in range(data_tr.size(-1))]).t()
        n_log_likeli = - log_probs.mean(0).sum()
        return n_log_likeli
    
    def generate_data(self, probs, sample=False):
        if sample == True:
            generated_data = torch.stack([torch.multinomial(prob, num_samples=1).squeeze(-1) for prob in probs]) 
        elif sample == False:
            #generated_data = torch.stack([torch.argmax(prob, dim=-1) for prob in probs]) 
            #generated_data = torch.stack([(p * torch.stack([self.item_meaning[k] for i in range(p.size(0))])).sum(-1) for k,p in enumerate(probs)])#.sum(0)
            #generated_data = generated_data.to(torch.float32).detach().t()

            generated_data = torch.stack([torch.argmax(prob, dim=-1) for prob in probs]) 
            generated_data = torch.stack([self.item_meaning[i][item] for i, item in enumerate(generated_data)]).t().to(torch.float32).detach()

        return generated_data

    def forward(self, inp, data):     
        probs = self.decode(inp)
        rec_loss = self.calc_rec_loss(probs, data)
        return rec_loss, probs


class Mixed_model(nn.Module):
    def __init__(self, n_fixed_eff, n_rand_eff, lat_dim, n_pat, phi_mode, sigma_mode):
        super(Mixed_model, self).__init__()
        self.phi_mode = phi_mode
        self.sigma_mode = sigma_mode
        self.n_fixed_eff = n_fixed_eff
        self.n_rand_eff = n_rand_eff
        self.lat_dim = lat_dim
        self.n_pat = n_pat
        self.const = torch.log(torch.tensor(2.0 * torch.pi))

        if sigma_mode == 'full':
            self.E_param = nn.Parameter(torch.randn(lat_dim, lat_dim))

        elif sigma_mode == 'individual_full':
            self.E_param = nn.ParameterList([nn.Parameter(torch.randn(lat_dim, lat_dim)) for _ in range(n_pat)])

        if sigma_mode == 'diagonal':
            self.E_param = nn.Parameter(torch.zeros(lat_dim))

        elif sigma_mode == 'individual_diagonal':
            self.E_param = nn.ParameterList([nn.Parameter(torch.zeros(lat_dim)) for _ in range(n_pat)])

        if phi_mode == 'full':
            self.L_param = nn.Parameter(torch.randn(n_rand_eff*lat_dim, n_rand_eff*lat_dim))

        elif phi_mode == 'diagonal':
            self.L_param = nn.Parameter(torch.zeros(n_rand_eff*lat_dim))            

    def get_params(self, patients_ind):
        if self.phi_mode == 'full':
            L = torch.tril(self.L_param)
            Phi = torch.mm(L, L.t())

        elif self.phi_mode == 'diagonal':
            Phi = torch.diag(self.L_param.exp() + 1e-7)

        if self.sigma_mode == 'full':
            E = torch.tril(self.E_param)
            Sigma = torch.mm(E, E.t())
            Sigma_list = [Sigma for _ in range(len(patients_ind))]

        elif self.sigma_mode == 'individual_full':
            E_list = [torch.tril(self.E_param[pat]) for pat in patients_ind]
            Sigma_list = [torch.mm(E_i, E_i.t()) for E_i in E_list]                

        elif self.sigma_mode == 'diagonal':
            Sigma_list = [torch.diag(self.E_param.exp() + 1e-7) for _ in range(len(patients_ind))]

        elif self.sigma_mode == 'individual_diagonal':
            Sigma_list = [torch.diag(E_i.exp() + 1e-7) for E_i in self.E_param]

        return Phi, Sigma_list   
    
    def get_EBLUE(self, X_list, Z_list, y_list, patients_ind):
        Phi, Sigma_list = self.get_params(patients_ind)
        Z_Phi_Zt_list = [Z_i @ Phi @ Z_i.t() for Z_i in Z_list]
        Vinv_list = [torch.linalg.inv(Z_Phi_Zt_i + 1e-6 + torch.kron(Sigma_i, torch.eye(int(Z_Phi_Zt_i.size(0)/self.lat_dim)))) for Sigma_i, Z_Phi_Zt_i in zip(Sigma_list, Z_Phi_Zt_list)]
        Xt_Vinv_list = [X_i.t() @ Vinv_i for X_i, Vinv_i in zip(X_list, Vinv_list)]

        Xt_Vinv_X = torch.stack([Xt_i_Vinv_i @ X_i for Xt_i_Vinv_i, X_i in zip(Xt_Vinv_list, X_list)]).sum(dim=0)
        Xt_Vinv_y = torch.stack([Xt_i_Vinv_i @ y_i for Xt_i_Vinv_i, y_i in zip(Xt_Vinv_list, y_list)]).sum(dim=0)

        EBLUE = torch.linalg.solve(Xt_Vinv_X, Xt_Vinv_y)
        return EBLUE, Vinv_list, Xt_Vinv_X, Phi

    def forward(self, Z_list, X_list, y_list, patients_ind, calc_ml=False, calc_pred=False):
        EBLUE, Vinv_list, Xt_Vinv_X, Phi = self.get_EBLUE(X_list, Z_list, y_list, patients_ind)

        r_list = [y_i - X_i @ EBLUE for y_i, X_i in zip(y_list, X_list)]
        rt_Vinv_r = torch.stack([r_i.t() @ Vinv_i @ r_i for r_i, Vinv_i in zip(r_list, Vinv_list)]).sum()
        logdet_V = - torch.stack([torch.logdet(Vinv_i) for Vinv_i in Vinv_list]).sum()
        n_samples_d = sum([len(Z_i) for Z_i in Z_list])
        
        if calc_ml == True:  
            loss = 0.5 * (logdet_V + rt_Vinv_r + n_samples_d * self.const) #/ n_samples

        elif calc_ml == False:        
            loss = 0.5 * (logdet_V + rt_Vinv_r + torch.logdet(Xt_Vinv_X) + (n_samples_d - self.n_fixed_eff*self.lat_dim) * self.const) #/ n_samples
            
        if calc_pred == True:
            pred = torch.cat([(X_i @ EBLUE + Z_i @ Phi @ Z_i.t() @ Vinv_i @ r_i).reshape((self.lat_dim, -1)).t() for X_i, Z_i, Vinv_i, r_i in zip(X_list, Z_list, Vinv_list, r_list)])    
            return loss, pred
            
        elif calc_pred == False:        
            return loss


def initialize(test_dict, lat_dim, tests):
    for key in tests:

        test_dict[key]['encoder'] = Encoder(
            input_dim=test_dict[key]['df_encoded'].size(-1),
            hidden_dims=[250], 
            output_dim=lat_dim, 
            act=torch.nn.Tanh())
        
        test_dict[key]['decoder'] = Decoder(
            item_meaning=[col.unique() for col in test_dict[key]['df'].t()],                            
            input_dim=lat_dim,
            hidden_dims=[250], 
            act=torch.nn.Tanh())      
        
    test_dict['previous_nML'] = torch.tensor(float('inf'))     

    test_dict['optimizer_vae'] = torch.optim.Adam(
        [{'params': test_dict[key]['encoder'].parameters(), 'lr': 0.01} for key in tests] + 
        [{'params': test_dict[key]['decoder'].parameters(), 'lr': 0.01} for key in tests])     
        
    return test_dict   


def get_ind_df(pat, df):
    return df.iloc[np.where(df['patient_id'] == pat)[0]]

def get_design_matrix(df_effects, fixed_effects_keys, random_effects_keys, lat_dim): 
    patient_id = df_effects['patient_id'].unique()
    X_list = [torch.from_numpy(np.array(get_ind_df(pat, df_effects)[fixed_effects_keys])).to(torch.float32) for pat in patient_id]
    X_list = [torch.block_diag(*[X_i for _ in range(lat_dim)]) for X_i in X_list]
    Z_list = [torch.from_numpy(np.array(get_ind_df(pat, df_effects)[random_effects_keys])).to(torch.float32) for pat in patient_id]
    Z_list = [torch.block_diag(*[Z_i for _ in range(lat_dim)]) for Z_i in Z_list]   
    return X_list, Z_list


def get_current_z_and_z_list(test_dict, tests, ind_dict_use, patients, lat_dim, use_mu=True):
    num_tests_all = torch.concatenate([ind_dict_use[pat]['num_tests'] for pat in patients])
    z = torch.zeros((num_tests_all.size(-1), lat_dim))

    ind_df = {}
    for key in tests:
        ind_df[key] = torch.concatenate([ind_dict_use[pat][key + '_tests'] for pat in patients])

    for key in tests:
        if ind_df[key].sum() == 0:
            continue

        df_ind = torch.concatenate([ind_dict_use[pat][key + '_df_ind'] for pat in patients])
        data_enc = test_dict[key]['df_encoded'][df_ind].to(torch.float32)
        with torch.no_grad():
            mu, log_sig = test_dict[key]['encoder'].encode(data_enc)
            z_test = mu if use_mu else test_dict[key]['encoder'].sample(mu, log_sig)[0]
        z[ind_df[key]] += z_test

    z = z / num_tests_all.unsqueeze(-1)

    pat_ind = []
    offset = 0
    for pat in patients:
        n_obs = len(ind_dict_use[pat]['time_points'])
        pat_ind.append(torch.arange(offset, offset + n_obs))
        offset += n_obs

    z_list = [z[ind].t().flatten().to(torch.float32) for ind in pat_ind]
    return z, z_list


def fit_mixed_model_from_z(z_list, design_df, fixed_keys, random_keys, patients, lat_dim,
        phi_mode='diagonal', sigma_mode='diagonal', lr=0.1, max_iter=250, max_eval=500):
    X_list_fit, Z_list_fit = get_design_matrix(design_df, fixed_keys, random_keys, lat_dim)
    mixed_model = Mixed_model(len(fixed_keys), len(random_keys), lat_dim, len(patients), phi_mode, sigma_mode)
    optimizer_mm = torch.optim.LBFGS([
        {'params': mixed_model.parameters(), 'lr': lr, 'max_iter': max_iter, 'max_eval': max_eval}
    ])

    def closure():
        optimizer_mm.zero_grad()
        nML = mixed_model(Z_list_fit, X_list_fit, z_list, patients, calc_ml=True)
        nML.backward()
        return nML

    optimizer_mm.step(closure)
    nML, z_pred = mixed_model(Z_list_fit, X_list_fit, z_list, patients, calc_ml=True, calc_pred=True)
    return nML.detach(), z_pred, mixed_model


def make_fresh_test_dict(base_test_dict, tests, lat_dim, seed=None):
    if seed is not None:
        torch.manual_seed(seed)

    fresh_test_dict = {}
    keep_keys = ['items', 'df_items', 'df', 'df_encoded', 'present']
    for key in tests:
        fresh_test_dict[key] = {k: base_test_dict[key][k] for k in keep_keys if k in base_test_dict[key]}

    return initialize(fresh_test_dict, lat_dim, tests)


def refit_vae_and_mixed_model(design_df, fixed_keys, random_keys, train_epochs, batch_size=None, iterations=None,
                              mm_max_iter=100, mm_max_eval=150, seed=None, verbose=False):
    if train_epochs <= 0:
        raise ValueError('Full VAE refit needs train_epochs > 0.')

    patients_fit = np.array(list(ind_dict.keys()))
    if batch_size is None:
        batch_size = patient_batch_size

    fit_test_dict = make_fresh_test_dict(test_dict, tests, lat_dim, seed=seed)
    nML, z_pred, z_list, mixed_model = train_vae(
        fit_test_dict, epochs=train_epochs, batch_size=batch_size,
        fixed_keys=fixed_keys, random_keys=random_keys, design_df=design_df,
        fit_vae=True, return_model_fit=True, iterations=iterations,
        mm_max_iter=mm_max_iter, mm_max_eval=mm_max_eval,
        verbose=verbose
    )
    return nML, fit_test_dict



def train_vae(test_dict, epochs, batch_size, phi_mode='diagonal', sigma_mode='diagonal', alpha=0.5, zeta=1, eta=10, gamma=1,
              fixed_keys=None, random_keys=None, design_df=None, ind_dict_use=None, tests=None, lat_dim=None,
              fit_vae=True, return_model_fit=False, z_cache=None, iterations=None,
              mm_max_iter=250, mm_max_eval=500, verbose=True): #   

    if tests is None:
        tests = [
            key for key, value in test_dict.items()
            if isinstance(value, dict) and 'df' in value and 'df_encoded' in value
        ]

    missing_inputs = []
    if fixed_keys is None:
        missing_inputs.append('fixed_keys')
    if random_keys is None:
        missing_inputs.append('random_keys')
    if design_df is None:
        missing_inputs.append('design_df')
    if ind_dict_use is None:
        missing_inputs.append('ind_dict_use')
    if lat_dim is None:
        missing_inputs.append('lat_dim')
    if len(tests) == 0:
        missing_inputs.append('tests')

    if missing_inputs:
        raise ValueError(
            'train_vae is defined in get_models.py and cannot access notebook globals. '
            f'Pass these inputs explicitly: {missing_inputs}'
        )

    if fit_vae:
        needs_initialization = (
            'optimizer_vae' not in test_dict
            or any('encoder' not in test_dict[key] or 'decoder' not in test_dict[key] for key in tests)
        )
        if needs_initialization:
            test_dict = initialize(test_dict, lat_dim, tests)

    patients = np.array(list(ind_dict_use.keys()))       
    num_patients = len(patients)
    batch_size = min(batch_size, num_patients)
    steps = iterations if iterations is not None else max(int(np.ceil(num_patients / batch_size)), 1)

    if not fit_vae:
        patients_fit = np.array(list(ind_dict_use.keys()))
        if z_cache is None:
            z, z_list = get_current_z_and_z_list(test_dict, tests, ind_dict_use, patients_fit, lat_dim)
        else:
            z, z_list = z_cache

        nML, z_pred, mixed_model = fit_mixed_model_from_z(
            z_list, design_df, fixed_keys, random_keys, patients_fit, lat_dim, phi_mode, sigma_mode,
            max_iter=mm_max_iter, max_eval=mm_max_eval
        )

        if return_model_fit:
            return nML, z_pred, z_list, mixed_model

        test_dict['mixed_model'] = mixed_model
        return z, z_pred, z_list, test_dict

    rng = np.random.default_rng(1234)
    X_list_fit, Z_list_fit = get_design_matrix(design_df, fixed_keys, random_keys, lat_dim)
    patient_to_design_ind = {pat: i for i, pat in enumerate(design_df['patient_id'].unique())}
    test_dict['mixed_model'] = Mixed_model(len(fixed_keys), len(random_keys), lat_dim, len(patients), phi_mode, sigma_mode) 
    test_dict['optimizer_mm'] = torch.optim.LBFGS([{'params': test_dict['mixed_model'].parameters(), 'lr': 0.1,  'max_iter': mm_max_iter, 'max_eval': mm_max_eval}])              
    test_dict['history'] = {**{t: [] for t in tests}, **{t+'_tot_err': [] for t in tests}, **{'nELBO': [], 'KL': [], 'Rec MM': [], 'Residuals': [], 'nML': [], 'nML_train':[], 'nML_epoch':[], 'epoch':[]}}


    for epoch in range(epochs):
        if verbose:
            print('\nTrain VAE')
            
            progBar_vae = Progress_Bar(epochs, steps, ['nELBO', 'KL', 'Rec MM', 'Residuals', 'nML'] + tests + [t+'_tot_err' for t in tests])
        
        for step in range(steps):
            test_dict['optimizer_vae'].zero_grad(set_to_none=True)
            batch_ind = rng.choice(num_patients, size=batch_size, replace=False)
            patients_batch = patients[batch_ind]
            num_tests = [ind_dict_use[pat]['num_tests'] for pat in patients_batch]
            lengths = [len(num) for num in num_tests]
            num_tests = torch.concatenate(num_tests)
            pat_ind_batch = [np.arange(pat) + (0 if i == 0 else np.sum(lengths[:i])) for i, pat in enumerate(lengths)]

            z = torch.zeros((num_tests.size(-1), lat_dim))
            kl_avg = 0

            data_df = {}
            ind_df = {}
            for key in tests:
                df_ind = torch.concatenate([ind_dict_use[pat][key+'_df_ind'] for pat in patients_batch])
                ind_df[key] = torch.concatenate([ind_dict_use[pat][key+'_tests'] for pat in patients_batch])
                
                data_df[key] = test_dict[key]['df'][df_ind]
                data_enc = test_dict[key]['df_encoded'][df_ind]

                mu, log_sig = test_dict[key]['encoder'].encode(data_enc)
                z_test, kl = test_dict[key]['encoder'].sample(mu, log_sig)
                kl_avg += kl
                z[ind_df[key]] += z_test

            z /= num_tests.unsqueeze(-1)
            z_pred = z
            
            if epoch > 0:
                Z_list_batch = [Z_list_fit[patient_to_design_ind[pat]] for pat in patients_batch]
                X_list_batch = [X_list_fit[patient_to_design_ind[pat]] for pat in patients_batch]
                M = sum([len(Z_i) for Z_i in Z_list_batch])
                z_list = [z[ind].t().flatten().to(torch.float32) for ind in pat_ind_batch]

                nMl, z_pred = test_dict['mixed_model'](Z_list_batch, X_list_batch, z_list, patients_batch, calc_ml=True, calc_pred=True)
                nMl = nMl / M
                residuals = ((z_pred - z) ** 2).sum(1).mean()              
            
            if epoch == 0:  
                z_pred = z
                residuals = torch.tensor([0.0])
                nMl = torch.tensor([0.0])

            kl_avg /= len(tests)

            update_dict = {}
            rec_loss = 0               
            for key in tests:
                rec, probs = test_dict[key]['decoder'](z_pred[ind_df[key]], data_df[key].to(torch.int32))
                data_pred = test_dict[key]['decoder'].generate_data(probs, sample=False)

                rec_loss += rec
                update_dict[key] = (data_pred - data_df[key]).abs().sum(-1).mean()
                update_dict[key+'_tot_err'] = (data_pred.sum(-1) - data_df[key].sum(-1)).abs().mean()

            rec_loss /= len(tests)
            
            nelbo = alpha * kl_avg + eta * residuals + zeta * rec_loss + gamma * nMl
            nelbo.backward()

            test_dict['optimizer_vae'].step()
            
            update_dict = {**update_dict,
                **{'nELBO': nelbo.item(), 
                'KL': alpha * kl_avg.item(), 
                'Rec MM': zeta * rec_loss.item(), 
                'Residuals': eta * residuals.item(),
                'nML': gamma * nMl.item()}}
            
            for key, item in update_dict.items():
                test_dict['history'][key] += [item]
            test_dict['history']['epoch'] += [epoch]
            
            if verbose:
                progBar_vae.update(update_dict)         

        if verbose:
            print('\nTrain Mixed-Model')
        test_dict['optimizer_mm'] = torch.optim.LBFGS([{'params': test_dict['mixed_model'].parameters(), 'lr': 0.1,  'max_iter': mm_max_iter, 'max_eval': mm_max_eval}])        

        num_tests = [ind_dict_use[pat]['num_tests'] for pat in patients]
        lengths = [len(num) for num in num_tests]
        num_tests = torch.concatenate(num_tests)
        pat_ind = [np.arange(pat) + (0 if i == 0 else np.sum(lengths[:i])) for i, pat in enumerate(lengths)]

        with torch.no_grad():
            z = torch.zeros((num_tests.size(-1), lat_dim))

            ind_df = {}
            for key in tests:
                df_ind = torch.concatenate([ind_dict_use[pat][key+'_df_ind'] for pat in patients])
                ind_df[key] = torch.concatenate([ind_dict_use[pat][key+'_tests'] for pat in patients])

                data_enc = test_dict[key]['df_encoded'][df_ind]
                mu, log_sig = test_dict[key]['encoder'].encode(data_enc)
                z_test, kl = test_dict[key]['encoder'].sample(mu, log_sig)
                z[ind_df[key]] += z_test
                
            z /= num_tests.unsqueeze(-1)

        z_list = [z[ind].t().flatten().to(torch.float32) for ind in pat_ind]

        if verbose:
            progBar_mm = Progress_Bar(mm_max_iter, 1, ['nML'])

        def closure():
            test_dict['optimizer_mm'].zero_grad()
            nML = test_dict['mixed_model'](Z_list_fit, X_list_fit, z_list, patients, calc_ml=True)
            nML.backward()
            if verbose:
                progBar_mm.update({'nML': nML.item()})
            test_dict['history']['nML_train'] += [nML.item()]
            test_dict['history']['nML_epoch'] += [epoch]
            return nML

        test_dict['optimizer_mm'].step(closure)
        nML, z_pred = test_dict['mixed_model'](Z_list_fit, X_list_fit, z_list, patients, calc_ml=True, calc_pred=True)
                            
    if return_model_fit:
        return nML.detach(), z_pred, z_list, test_dict['mixed_model']

    return  z, z_pred, z_list, test_dict                

def is_recoverable_linalg_error(err):
    err_text = str(err).lower()
    return (
        isinstance(err, torch._C._LinAlgError)
        or 'linalg' in err_text
        or 'singular' in err_text
    )    