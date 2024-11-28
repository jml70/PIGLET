function resetFieldTrainingData(obj, epoch)
    obj.Rij_train_four = zeros(obj.n_basis(1), 3, obj.n_basis(1), 3, obj.n_k2, obj.n_k3, obj.n_tau);
    obj.n_train_hyper  = 0;
    obj.trainingEpoch  = epoch;
end
