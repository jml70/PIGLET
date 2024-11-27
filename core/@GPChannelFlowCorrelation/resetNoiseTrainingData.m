function resetNoiseTrainingData(obj)
    % resetNoiseTrainingData()
    %
    % reset history of training data used to find noise
    obj.CtC_noise       = zeros(3,3);
    obj.CtY_noise       = zeros(3,1);
    obj.n_train_noise   = 0;
end
