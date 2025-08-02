function accumulate(obj, correlation)
    % accumulate(correlation)
    % 
    % accumulate data from another two-point correlation model
    % is equivalent to performing addTrainingData with the data
    % used to train the correlation model <correlation>
    %
    % Input:
    %   correlation     (1,1)   TwoPointCorrelation
    arguments
        obj         (1,1) GPChannelFlowCorrelation
        correlation (1,1) GPChannelFlowCorrelation
    end
    % mean velocity profile training data
    obj.CtY_U       = obj.CtY_U + correlation.CtY_U;
    obj.CtC_U       = obj.CtC_U + correlation.CtC_U;
    obj.n_train_U   = obj.n_train_U + correlation.n_train_U;
    % reynolds stress training data
    obj.CtY_UU      = obj.CtY_UU + correlation.CtY_UU;
    obj.CtC_UU      = obj.CtC_UU + correlation.CtC_UU;
    obj.n_train_UU  = obj.n_train_UU + correlation.n_train_UU;
    % noise training data
    obj.CtY_noise   = obj.CtY_noise + correlation.CtY_noise;
    obj.CtC_noise   = obj.CtC_noise + correlation.CtC_noise;
    obj.n_train_noise=obj.n_train_noise + correlation.n_train_noise;
    % correlation training data
    obj.Rij_train_four= obj.Rij_train_four + correlation.Rij_train_four;
    obj.n_train_hyper = obj.n_train_hyper + correlation.n_train_hyper;
    obj.meanWeightSum = obj.meanWeightSum + correlation.meanWeightSum;
end
