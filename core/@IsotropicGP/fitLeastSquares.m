function theta = fitLeastSquares(obj, rcut)
    % fits histogram-based longitudinal and transverse autocorrelation 
    % functions to the model, by minimising the sum-of-squares distance
    % 
    % useful as a way of finding an initial guess
    % 
    % Input:
    %   obj     IsotropicGP
    %   rcut    cutoff length-scale for evaluating fit
    %           ignores particle pairs beyond r > rcut
    %% evaluate kernel 
    RLL_kernel  = obj.sincbasis(obj.rvec, 0); % basis for RLL(r), n_r x n_kappa
    RNN_kernel  = 1/2*(RLL_kernel + obj.cosinebasis(obj.rvec,0));% basis for RNN(r), n_r x n_kappa
    % add in kernel hyperparameter for noise at r==0
    % theta* = [sigmasq; theta]
    RLL_kernel  = [zeros(obj.n_r,1) RLL_kernel];
    RNN_kernel  = [zeros(obj.n_r,1) RNN_kernel];
    % kernel to evaluate DLL, DNN, SLL and SNN at rvec,
    % as a function of hyperparameters theta*
    % these functions should always be positive...
    DLL_kernel  = 2*(1 - RLL_kernel);
    DNN_kernel  = 2*(1 - RNN_kernel);
    SLL_kernel  = 2*(1 + RLL_kernel);
    SNN_kernel  = 2*(1 + RNN_kernel);

    %% evaluate from histogram
    DLL_hist    = obj.DLL_sum ./ max(1, obj.r_hist);
    DNN_hist    = obj.DNN_sum ./ max(1, obj.r_hist);
    SLL_hist    = obj.SLL_sum ./ max(1, obj.r_hist);
    SNN_hist    = obj.SNN_sum ./ max(1, obj.r_hist);
    
    %% apply mask to exclude data beyond rcut
    mask        = obj.rvec <= rcut;
    DLL_kernel  = diag(mask)*DLL_kernel;
    DNN_kernel  = diag(mask)*DNN_kernel;
    SLL_kernel  = diag(mask)*SLL_kernel;
    SNN_kernel  = diag(mask)*SNN_kernel;

    %% evaluate residual compared to histogram
    theta       = lsqnonneg([DLL_kernel; sqrt(2)*DNN_kernel; SLL_kernel; sqrt(2)*SNN_kernel], ...
                            [DLL_hist;   sqrt(2)*DNN_hist;   SLL_hist;   sqrt(2)*SNN_hist]);
end