function resetKernelTrainingData(obj)
    % resetKernelTrainingData(obj)
    % reset training data for kernel hyperparameters
    arguments
        obj     (1,1)   HomogeneousGP
    end
    obj.trainingEpoch  = obj.modelEpoch; % reset training epoch to current model epoch
    obj.nWeightVarSum  = 0;
    obj.varWeightSum   = 0;
    obj.nWeightSum     = 0;
    obj.meanWeightSum  = 0;
    obj.n_train_noise  = 0;
    obj.CtY_noise      = zeros(3,1);
    obj.CtC_noise      = zeros(3,3);
end