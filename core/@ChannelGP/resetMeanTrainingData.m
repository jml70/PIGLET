function resetMeanTrainingData(obj)
    % resetMeanTrainingData()
    %
    % reset history of training data used to find mean flow
    obj.CtC_U       = zeros(obj.n_basis(1), obj.n_basis(1));
    obj.CtY_U       = zeros(obj.n_basis(1), 3);
    obj.n_train_U   = 0;
end
