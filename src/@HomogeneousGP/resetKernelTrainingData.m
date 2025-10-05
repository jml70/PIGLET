function resetKernelTrainingData(obj, epoch)
    % resetKernelTrainingData(obj, epoch)
    % reset training data for kernel hyperparameters
    % Input:
    %  epoch   (1,1)   double  epoch for which training data is reset
    arguments
        obj     (1,1)   HomogeneousGP
        epoch   (1,1)   double
    end
    obj.trainingEpoch  = epoch;
    obj.nWeightVarSum  = 0;
    obj.varWeightSum   = 0;
    obj.nWeightSum     = 0;
    obj.meanWeightSum  = 0;
    obj.n_train_noise  = 0;
    obj.CtY_noise      = zeros(3,1);
    obj.CtC_noise      = zeros(3,3);
end