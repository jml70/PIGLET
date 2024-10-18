function [f,gradE3D] = isotropicresidual(E3D, kvec, k1vec, k2vec, k3vec, wvec, cospectrum, rho)
    % [f,g] = isotropicresidual(E3D, kvec, k1vec, k2vec, k3vec, wvec, cospectrum)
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
    %   cospectrum (nx1,nx2,nx3,nt,3,3) velocity cospectrum to fit
    %   rho     (nx1,nx2,nx3,nt) weighting of cospectrum
    arguments
        E3D     (:,1)   
        kvec    (:,1)
        k1vec   (:,1)
        k2vec   (:,1)
        k3vec   (:,1)
        wvec    (:,1)
        cospectrum (:,:,:,:,3,3)
        rho     (:,:,:,:) {mustBeNonnegative}
    end
    n_kappa = length(kvec);
    n_x1    = length(k1vec);
    n_x2    = length(k2vec);
    n_x3    = length(k3vec);
    n_t     = length(wvec);
    assert(size(cospectrum,1) == n_x1, 'expected size(cospectrum,1) to match length(k1vec)');
    assert(size(cospectrum,2) == n_x2, 'expected size(cospectrum,1) to match length(k1vec)');
    assert(size(cospectrum,3) == n_x3, 'expected size(cospectrum,1) to match length(k1vec)');
    assert(size(cospectrum,4) == n_t , 'expected size(cospectrum,1) to match length(k1vec)');
    assert(size(rho,1) == n_x1, 'expected size(rho,1) to match length(k1vec)');
    assert(size(rho,2) == n_x2, 'expected size(rho,1) to match length(k1vec)');
    assert(size(rho,3) == n_x3, 'expected size(rho,1) to match length(k1vec)');
    assert(size(rho,4) == n_t , 'expected size(rho,1) to match length(k1vec)');

    %% evaluate 3D isotropic spectrum
    E3D         = reshape(E3D, n_kappa, n_t);
    [k1m,k2m,k3m] = ndgrid(k1vec, k2vec, k3vec);
    k           = sqrt(k1m.^2 + k2m.^2 + k3m.^2);
    khat        = cat(5, k1m, k2m, k3m) ./ max(eps, k);
    E_k         = interp1(kvec, E3D, k, 'linear', 0);% extrapolate with zeros
    % E_k should be n_x1 x n_x2 x n_x3 x n_t
    Pij         = shiftdim(eye(3), -4) - khat.*permute(khat, [1 2 3 4 6 5]);
    Eij         = Pij .* E_k;
    
    %% evaluate residual
    res       = cospectrum - Eij;
    res       = ifft(res,[],4);
    res       = ifft(res,[],3);
    res       = ifft(res,[],2);
    res       = ifft(res,[],1,'symmetric');
    f         = sum(abs(res).^2 .* rho, 'all');

    %% evaluate gradient of residual
    if nargout < 2
        return;
    end
    % weight residual and find fourier transform
    res         = res.*rho/(n_t*n_x1*n_x2*n_x3);
    res         = fft(res,[],4);
    res         = fft(res,[],3);
    res         = fft(res,[],2);
    res         = fft(res,[],1);
    % find gradient of residual with respect to E(k) on grid
    gradE       = -2* sum(res .* Pij, [5 6]);
    gradE       = real(gradE);
    % find gradient of residual with respect to optimisation variable E3D
    gradE3D     = zeros(n_kappa, n_t);
    for ix = 1 : n_kappa
        for it = 1 : n_t
            delta           = zeros(n_kappa, n_t);
            delta(ix,it)  = 1;
            E_k0            = interp1(kvec, delta, k, 'linear', 0);
            gradE3D(ix,it)  = dot(gradE(:), sparse(E_k0(:)));
        end
    end
    gradE3D(kvec==0,:) = 0;% zero coefficient for zero mode
    gradE3D=gradE3D(:);
end