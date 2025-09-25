function accumulate(obj, gp)
    % accumulate(gp)
    % 
    % accumulate data from another channel flow Gaussian process model
    %
    % Input:
    %   gp     (1,1)   ChannelGP
    arguments
        obj         (1,1) ChannelGP
        gp          (1,1) ChannelGP
    end
    % mean velocity profile training data
    obj.CtY_U       = obj.CtY_U         + gp.CtY_U;
    obj.CtC_U       = obj.CtC_U         + gp.CtC_U;
    obj.n_train_U   = obj.n_train_U     + gp.n_train_U;
    % reynolds stress training data
    obj.CtY_UU      = obj.CtY_UU        + gp.CtY_UU;
    obj.CtC_UU      = obj.CtC_UU        + gp.CtC_UU;
    obj.n_train_UU  = obj.n_train_UU    + gp.n_train_UU;
    % noise training data
    obj.CtY_noise   = obj.CtY_noise     + gp.CtY_noise;
    obj.CtC_noise   = obj.CtC_noise     + gp.CtC_noise;
    obj.n_train_noise=obj.n_train_noise + gp.n_train_noise;
    % gp training data
    obj.R_phys_four_train= obj.R_phys_four_train+ gp.R_phys_four_train;
    obj.n_train_hyper   = obj.n_train_hyper     + gp.n_train_hyper;
    obj.n_train_noise   = obj.n_train_noise     + gp.n_train_noise;
    obj.uiuj_train      = obj.uiuj_train        + gp.uiuj_train;
    % accumulate weights
    obj.meanWeightSum   = obj.meanWeightSum     + gp.meanWeightSum;
    obj.nWeightSum      = obj.nWeightSum        + gp.nWeightSum;
    obj.meanWeight      = obj.meanWeightSum / obj.nWeightSum;
end
