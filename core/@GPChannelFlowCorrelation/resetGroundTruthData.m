function resetGroundTruthData(obj)
    obj.Rij_xcorr_four = zeros(obj.n_basis(1), 3, obj.n_basis(1), 3, obj.n_k2, obj.n_k3, obj.n_tau);
    obj.n_xcorr        = 0;
end
