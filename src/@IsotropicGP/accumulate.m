function accumulate(obj, correlation)
    % accumulate(correlation)
    % 
    % accumulate data from another two-point correlation model
    % is equivalent to performing addTrainingData with the data
    % used to train the correlation model <correlation>
    %
    % Input:
    %   correlation     (1,1)   IsotropicTwoPointCorrelation
    arguments
        obj         (1,1) IsotropicGP
        correlation (1,1) IsotropicGP
    end
    assert(isequal(obj.splineorder, obj.splineorder), 'order of spline must match');
    assert(isequal(obj.rvec, obj.rvec), 'radial coordinate must match');
    assert(isequal(obj.knots, obj.knots), 'knot points must match');
    assert(isequal(obj.n_covar, obj.n_covar), 'number of features/correlation functions must match');

    obj.u_var_sum   = obj.u_var_sum     + correlation.u_var_sum;
    obj.a_var_sum   = obj.a_var_sum     + correlation.a_var_sum;
    obj.au_var_sum  = obj.au_var_sum    + correlation.au_var_sum;
    obj.n_var_sum   = obj.n_var_sum     + correlation.n_var_sum;

    obj.r_hist      = obj.r_hist        + correlation.r_hist;
    obj.r2_sum      = obj.r2_sum        + correlation.r2_sum;
    obj.DLL_sum     = obj.DLL_sum       + correlation.DLL_sum;
    obj.DNN_sum     = obj.DNN_sum       + correlation.DNN_sum;
    obj.SLL_sum     = obj.SLL_sum       + correlation.SLL_sum;
    obj.SNN_sum     = obj.SNN_sum       + correlation.SNN_sum;
end