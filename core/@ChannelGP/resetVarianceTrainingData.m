function resetVarianceTrainingData(obj)
    % resetVarianceTrainingData()
    %
    % reset the history of training data used to find single point
    % variance and covariance
    obj.CtC_UU      = zeros(obj.n_basis(1), obj.n_basis(1));
    obj.CtY_UU      = zeros(obj.n_basis(1), 3, 3);
    obj.n_train_UU  = 0;
end
