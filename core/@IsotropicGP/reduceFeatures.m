function ret = reduceFeatures(obj, featureIndex)
    % reduceFeatures(featureIndex)
    % 
    % return a duplicate IsotropicGP object
    % with features in the feature tensor specified by featureIndex
    %
    % i.e. 3 x M feature tensor is feature_{ij}
    % is reduced to 3 x M' where
    %   j = featureIndex
    %   M'= length(featureIndex)
    arguments
        obj             (1,1)   IsotropicGP
        featureIndex    (1,:)   double {mustBePositive,mustBeInteger} = 1
    end
    assert(all(featureIndex >= 1 & featureIndex <= obj.featureDimension), 'feature index outside of range [1,%d]', obj.featureDimension);
    tauprime        = obj.tau(featureIndex);
    ret             = IsotropicGP(obj.rvec, tauprime);
    [~,mapping]     = ismember(ret.lags, obj.lags);
    % map data
    ret.theta_U     = obj.theta_U(:, mapping);
    ret.r_hist      = obj.r_hist(:, mapping);
    ret.r2_sum      = obj.r2_sum(:, mapping);
    ret.DLL_sum     = obj.DLL_sum(:, mapping);
    ret.DNN_sum     = obj.DNN_sum(:, mapping);
    ret.SLL_sum     = obj.SLL_sum(:, mapping);
    ret.SNN_sum     = obj.SNN_sum(:, mapping);
    ret.u_var       = obj.u_var;
    ret.a_var       = obj.a_var;
    ret.au_var      = obj.au_var;
    ret.u_var_sum   = obj.u_var_sum;
    ret.a_var_sum   = obj.a_var_sum;
    ret.au_var_sum  = obj.au_var_sum;
    ret.n_var_sum   = obj.n_var_sum;
end