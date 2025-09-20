function resetFieldTrainingData(obj)
    obj.Rij_train_four = zeros(obj.n_basis(1), 3, obj.n_basis(1), 3, obj.n_k2, obj.n_k3, obj.n_tau);
    obj.uiuj_train     = zeros(obj.n_basis(1), 3, 3);
    obj.meanWeightSum  = zeros(obj.n_basis(1), 3, obj.n_k2, obj.n_k3);
    obj.n_train_hyper  = 0;
end
