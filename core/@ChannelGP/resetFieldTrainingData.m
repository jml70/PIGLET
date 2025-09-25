function resetFieldTrainingData(obj)
    % covarianceInnerProduct
    obj.R_phys_four     = zeros(obj.n_basis, 3, obj.n_basis, 3, obj.n_k2, obj.n_k3, obj.n_tau);
    obj.uiuj_train      = zeros(obj.n_basis, 3, 3);
    obj.n_train_hyper   = 0;

    % mean flow field
    obj.meanWeightSum  = zeros(obj.n_basis, 3, obj.n_k2, obj.n_k3);
    obj.nWeightSum     = 0;
end
