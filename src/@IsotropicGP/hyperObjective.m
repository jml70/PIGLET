function [f, grad] = hyperObjective(obj, theta_star, rcut)
    % hyperObjective evaluates the model log likelihood of
    % observations given data for a model theta_star
    % 
    % Input:
    %   obj         IsotropicGP
    %   theta_star  model hyperparameters
    %   rcut        cutoff length-scale for evaluating fit
    %               ignores particle pairs beyond r > rcut
    % Output:
    %   f           negative log likelihood of observations given model
    %   grad        gradient of f with respect to hyperparameters
    %% evaluate kernel 
    % basis functions for kernel
    [RLL_kernel, RNN_kernel] = obj.kernelBasis(obj.rvec, 0);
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
    
    %% evaluate contribution to log likelihood in sum
    DLL_r       = DLL_kernel * theta_star;
    DNN_r       = DNN_kernel * theta_star;
    SLL_r       = SLL_kernel * theta_star;
    SNN_r       = SNN_kernel * theta_star;

    %% cutoff contributions from r > rcut
    mask        = (obj.rvec <= rcut)';
    DLL_sum_cut = obj.DLL_sum .* mask;
    DNN_sum_cut = obj.DNN_sum .* mask;
    SLL_sum_cut = obj.SLL_sum .* mask;
    SNN_sum_cut = obj.SNN_sum .* mask;
    r_hist_cut  = obj.r_hist .* mask;

    %% evaluate log likelihood
    f           =   DLL_sum_cut ./ DLL_r ...
                +   SLL_sum_cut ./ SLL_r ...
                +    r_hist_cut .* log(DLL_r .* SLL_r) ...
                + 2*DNN_sum_cut ./ DNN_r ...
                + 2*SNN_sum_cut ./ SNN_r ...
                + 2*r_hist_cut  .* log(DNN_r .* SNN_r);
    f           = sum(f,1);
    
    % evaluate gradient with respect to theta*
    grad        =   (r_hist_cut - DLL_sum_cut ./ DLL_r) .* DLL_kernel ./ DLL_r ...
                +   (r_hist_cut - SLL_sum_cut ./ SLL_r) .* SLL_kernel ./ SLL_r ...
                + 2*(r_hist_cut - DNN_sum_cut ./ DNN_r) .* DNN_kernel ./ DNN_r ...
                + 2*(r_hist_cut - SNN_sum_cut ./ SNN_r) .* SNN_kernel ./ SNN_r;
    grad        = sum(grad,1);
    grad        = grad(:);

    %% normalise both by number of data
    % this avoids problems with numerical precision
    n_hist      = sum(obj.r_hist,'all');
    f           = f/n_hist;
    grad        = grad/n_hist;
end