%% input parameters
src_dir             = 'L:\DAChallenge\DA_CASE01_12092025\DA_CASE01_TR\models';
correl_pat          = '%s/IsotropicGP-SP.mat';
r_cut               = 0.05;% cutoff length-scale for fit
initial_guess       = 'zero'; % uniform, lsq or zero
algorithm           = 'trust-region-reflective'; % trust-region-reflective, interior-point, 'active-set';
font_size           = 24;
n_kappa             = 128;
% reached a minimum of      -11.8
% <u^2> (direct): 0.000171283
% u'/U_bulk     : 0.0654376
% u'/u_tau      : 1.24827
% RLL(0)        : 0.000165764
% noise         : 3.11255e-07
% sigma/U_b     : 0.00278951
% sigma/u_tau   : 0.0532119
% position error: 1.09672e-05 m (~0.112304 px)
% SNR           : 27.4 dB
% epsilon       : 0.000223751 W/kg
% epsilon_ref   : 0.000439702 W/kg
% tau_eta       : 0.0668525 s
% tau_eta_ref   : 0.0476893 s
% kmax eta      : 0.878153 
% saving to L:\DAChallenge\DA_CASE01_12092025\DA_CASE01_TR\models/IsotropicGP-SP.mat

%% input parameters
src_dir             = 'L:\DAChallenge\DA_CASE01\DA_CASE01_TR\models';
correl_pat          = '%s/IsotropicGP-TR.mat';
r_cut               = 0.1;% cutoff length-scale for fit
initial_guess       = 'zero'; % uniform, lsq or zero
algorithm           = 'trust-region-reflective'; % trust-region-reflective, interior-point, 'active-set';
font_size           = 24;
n_kappa             = 128;

%{

%}
%% input parameters
src_dir             = 'L:\DAChallenge\DA_CASE01\DA_CASE01_TR\models';
correl_pat          = '%s/IsotropicGP-FP.mat';
r_cut               = 0.055;% cutoff length-scale for fit
initial_guess       = 'zero'; % uniform, lsq or zero
algorithm           = 'trust-region-reflective'; % trust-region-reflective, interior-point, 'active-set';
font_size           = 24;
n_kappa             = 128;
%{
reached a minimum of      -14.4
<u^2> (direct): 0.000195461
u'/U_bulk     : 0.0699037
u'/u_tau      : 1.33346
RLL(0)        : 0.000192112
noise         : 9.84579e-07
sigma/U_b     : 0.0049613
sigma/u_tau   : 0.0946403
position error: 2.11653e-05 m (~0.216733 px)
SNR           : 23.0 dB
epsilon       : 0.000332005 W/kg
epsilon_ref   : 0.000439702 W/kg
tau_eta       : 0.0548817 s
tau_eta_ref   : 0.0476893 s
kmax eta      : 0.878153 
saving to L:\DAChallenge\DA_CASE01\DA_CASE01_TR\models/IsotropicGP-FP.mat
%}

%% input parameters
src_dir             = 'L:\DAChallenge\DA_CASE01\DA_CASE01_TR\models';
correl_pat          = '%s/IsotropicGP-TP.mat';
r_cut               = 0.1;% cutoff length-scale for fit
initial_guess       = 'uniform'; % uniform, lsq or zero
algorithm           = 'trust-region-reflective'; % trust-region-reflective, interior-point, 'active-set';
font_size           = 24;
n_kappa             = 128;

%{
reached a minimum of      -36.7
<u^2> (direct): 0.000217463
u'/U_bulk     : 0.0737331
u'/u_tau      : 1.40651
RLL(0)        : 0.000212658
noise         : 4.67563e-06
sigma/U_b     : 0.0108116
sigma/u_tau   : 0.206239
position error: 9.04551e-06 m (~0.092626 px)
SNR           : 16.7 dB
epsilon       : 0.000521149 W/kg
epsilon_ref   : 0.000439702 W/kg
tau_eta       : 0.0438045 s
tau_eta_ref   : 0.0476893 s
kmax eta      : 1.75631 
saving to L:\DAChallenge\DA_CASE01\DA_CASE01_TR\models/IsotropicGP-TP.mat
%}

