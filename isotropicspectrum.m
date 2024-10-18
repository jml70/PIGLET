function Eij = isotropicspectrum(E3D, kvec, k1vec, k2vec, k3vec)
    % Eij = isotropicspectrum(E3D, kvec, k1vec, k2vec, k3vec, wvec, cospectrum)
    % 
    % evaluate the residual between the isotropic cospectrum implied by 
    % E3D(kvec) and cospectrum
    %
    % Input:
    %   E3D     (:,1)   3D energy spectrum (as flattened vector)
    %   kvec    (nk,1)   wavenumber coordinate of 3D energy spectrum
    %   k1vec   (nx1,1)   wavenumber coordinate in x1 direction
    %   k2vec   (nx2,1)   wavenumber coordinate in x2 direction
    %   k3vec   (nx3,1)   wavenumber coordinate in x3 direction
    %   wvec    (nt,1)   frequency coordinate in time direction
    arguments
        E3D     (:,:)   
        kvec    (:,1)
        k1vec   (:,1)
        k2vec   (:,1)
        k3vec   (:,1)
    end
    n_kappa = length(kvec);
    assert(size(E3D,1) == n_kappa, 'expected energy spectrum to match size of kvec');
    
    %% evaluate isotropic 3D spectrum
    [k1m,k2m,k3m] = ndgrid(k1vec, k2vec, k3vec);
    k           = sqrt(k1m.^2 + k2m.^2 + k3m.^2);
    khat        = cat(5, k1m, k2m, k3m) ./ max(eps, k);
    E_k         = interp1(kvec, E3D, k, 'linear', 0);% extrapolate with zeros
    % E_k should be n_x1 x n_x2 x n_x3 x n_t
    Eij         = shiftdim(eye(3), -4) - khat.*permute(khat, [1 2 3 4 6 5]);
    Eij         = Eij .* E_k;
end