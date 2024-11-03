function resetVarianceTrainingData(obj)
    % resetVarianceTrainingData()
    %
    % reset the history of training data used to find single point
    % variance and covariance
    obj.CtY_UU = 0;
    obj.CtC_U  = 0;
    error('not implemented')
end
