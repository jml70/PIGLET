function fromIsotropicGP(obj, isoGP)
    % fromIsotropicGP(obj, isoGP)
    %
    % Convert an isotropic GP to a homogeneous GP
    %
    % Input:
    %   isoGP    (1,1)   IsotropicGP object
    % Output:
    %   obj      (1,1)   HomogeneousGP object
    arguments
        obj     (1,1) HomogeneousGP
        isoGP   (1,1) IsotropicGP
    end

    %% get 3D energy spectral density from isotropic GP
    [k1m,k2m,k3m] = ndgrid(obj.k1vec, obj.k2vec, obj.k3vec); % obj.n_x(1), obj.n_x(2), obj.n_x(3)
    % magnitude of wavenumber vector
    k2           = k1m.^2 + k2m.^2 + k3m.^2;
    % 3D energy spectral density
    E_k         = isoGP.energySpectralDensity(sqrt(k2)); % obj.n_x(1), obj.n_x(2), obj.n_x(3)
    E_k         = shiftdim(E_k, -2); % 1,1,obj.n_x(1), obj.n_x(2), obj.n_x(3)

    %% update spectral density tensor
    % see equation 6.193 in Pope (2000)
    kmat        = cat(4, k1m, k2m, k3m); % obj.n_x(1), obj.n_x(2), obj.n_x(3), 3
    % find unit vector outer product
    k2          = shiftdim(k2,-2); % 1,1,obj.n_x(1), obj.n_x(2), obj.n_x(3)
    kmat        = permute(kmat, [4 5 1 2 3]); % 3, 1, obj.n_x(1), obj.n_x(2), obj.n_x(3)
    kikj        = kmat .* permute(kmat, [2 1 3 4 5]); % 3,3,obj.n_x(1), obj.n_x(2), obj.n_x(3)
    kikj        = kikj ./ k2; 
    % factorise spectral density tensor to get kernel factor
    obj.kernelFactor= sqrt(E_k ./ (4*pi*k2)) .* (eye(3) - kikj); % (3,3,obj.n_x(1), obj.n_x(2), obj.n_x(3))
    obj.kernelFactor(:,:,1,1,1) = 0; % zero mode has zero energy
    
    %% update single-point variance
    uvar         = obj.updateVariance(); % based on current kernel
    % scale to match variance of isotropic GP
    uvar_hit     = isoGP.variance(); % 3x1
    scale        = sqrt(uvar_hit ./ uvar);
    obj.kernelFactor = obj.kernelFactor* scale;
    uvar         = obj.updateVariance(); % updated variance for scaled kernel
    assert(abs(uvar - uvar_hit) < 1e-10, 'failed to match single-point variance of isotropic GP');
end
