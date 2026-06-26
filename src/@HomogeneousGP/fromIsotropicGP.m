function fromIsotropicGP(obj, hit, options)
    % fromIsotropicGP(obj, hit)
    %
    % Convert an isotropic GP to a homogeneous GP model
    %
    % Input:
    %   hit      (1,1)   IsotropicGP object
    %   truncate (1,1)
    arguments
        obj     (1,1) HomogeneousGP
        hit     (1,1) IsotropicGP
        options.Truncate (1,1) logical = false
    end

    %% copy noise variance
    obj.noiseVariance = hit.noiseVariance;
    obj.accNoiseVariance = hit.accNoiseVariance;
    % copy flow metadata
    obj.flow = hit.flow;

    %% initialise mean flow from HIT
    % since HIT model defines mean flow on a smaller grid, we need to
    % extrapolate to the larger grid by assuming periodicity
    % assume periodicity of HIT model in all directions
    dx                  = hit.domainSize ./ (hit.n_x-1);
    period              = dx .* hit.n_x; 
    % map to periodic domain
    x1period            = mod(obj.x1vec - hit.domain(1,1), period(1)) + hit.domain(1,1);
    x2period            = mod(obj.x2vec - hit.domain(1,2), period(2)) + hit.domain(1,2);
    x3period            = mod(obj.x3vec - hit.domain(1,3), period(3)) + hit.domain(1,3);
    [x1m,x2m,x3m]       = ndgrid(x1period, x2period, x3period);
    % x1m, x2m, x3m are now within the periodic domain of the HIT model
    U_mean              = hit.meanFlow([x1m(:)'; x2m(:)'; x3m(:)']); % 3,P
    U_mean              = reshape(U_mean, [3, obj.n_x(1), obj.n_x(2), obj.n_x(3)]);
    U_mean              = permute(U_mean, [2 3 4 1]); % n1,n2,n3,3
    % set mean flow
    obj.setMeanFlow(U_mean);

    %% get 3D energy spectral density from isotropic GP
    [k1m,k2m,k3m]   = ndgrid(obj.k1vec, obj.k2vec, obj.k3vec);
    kmat            = permute(cat(4, k1m, k2m, k3m), [4 5 1 2 3]); % 3,1,n1,n2,n3
    % magnitude of wavenumber vector
    k2              = sum(kmat.^2,1);
    % 3D energy spectral density
    E_k             = hit.energySpectralDensity(sqrt(k2)); % obj.n_x(1), obj.n_x(2), obj.n_x(3)
    % zero spectral density beyond cutoff wavenumber
    %kcut        = max([obj.k1vec, obj.k2vec, obj.k3vec]); % whichever dim is largest wavenumber
    %E_k(k2>=kcut^2)=0;
    % reshape
    
    %% update spectral density tensor
    % see equation 6.193 in Pope (2000)
    % definition of wavenumber vector does not have conjugate symmetry
    % due to modular arithmetic. 
    ik1p        = [1 obj.n_x(1):-1:2];
    ik2p        = [1 obj.n_x(2):-1:2];
    ik3p        = [1 obj.n_x(3):-1:2];
    % factorise spectral density tensor to get kernel factor
    
    %{
    % construct a matrix U U' so that UU' * k = 0
    % we also require that U' * k^* = 0, where k^* is the conjugate
    % wavenumber to k. Usuually k^*=-k, but at the folding frequency the 
    % conjugate symmetry is slightly different
    % this constructs a matrix U which is guaranteed to possess complex
    % conugate symmetry. U(:,2) and U(:,3) are perpendicular to k, except
    % in special case of the Nyquist plane, when we need a degenerate
    % projection operator
    minus_kikj  = pagemtimes(kmat, 'none', kmat(:,:,ik1p,ik2p,ik3p), 'ctranspose'); 
    minus_kikj  = 0.5*(minus_kikj + pagectranspose(minus_kikj));
    [U,S]       = pagesvd(minus_kikj);
    clear minus_kikj;
    U           = U(:,2:3,:,:,:);
    U(:,1,:,:,:)= U(:,1,:,:,:) .* (S(2,2,:,:,:) < 1e-10); % zero out vector when it is not a null vector
    clear S;
    obj.kernelFactor = sqrt(E_k ./ (4*pi*k2)) .* U; % (3,3,obj.n_x(1), obj.n_x(2), obj.n_x(3))
    obj.kernelFactor(:,:,1,1,1) = 0; % zero mode has zero energy
    % enforce conjugate symmetry exactly
    obj.kernelFactor = complex(obj.kernelFactor); % force storage as complex 
    % check: is U'k = 0?
    check       = norm(pagemtimes(obj.kernelFactor, 'ctranspose', kmat, 'none'), 'fro');
    assert(check < 1e-10, 'kernel factorisation was not incompressible');
    % check: does the solution have conjugate symmetry?
    check       = max(abs(obj.kernelFactor - obj.kernelFactor(:,:,ik1p,ik2p,ik3p)), [], 'all');
    assert(check < 1e-10, 'kernel factorisation does not have conjugate symmetry')
    clear U;
    %}

    % find projection operator P_ij = delta_ij - k_i k_j / k^2, which projects onto the plane perpendicular to k
    Pmat            = kmat .* permute(kmat, [2 1 3 4 5]) ./ k2; % 3,3,obj.n_x(1), obj.n_x(2), obj.n_x(3)
    Pmat            = eye(3) - Pmat;
    clear kmat;    
    % factorise spectral density tensor to get kernel factor
    obj.kernelFactor= sqrt(E_k ./ (4*pi*k2)) .* Pmat; % (3,3,obj.n_x(1), obj.n_x(2), obj.n_x(3))
    obj.kernelFactor(:,:,1,1,1) = 0; % zero mode has zero energy
    clear kikj;
    % exclude Nyquist frequency for even DFT
    if mod(obj.n_x(1),2) == 0
        obj.kernelFactor(:,:,obj.n_x(1)/2+1,:,:) = 0;
    end
    if mod(obj.n_x(2),2) == 0
        obj.kernelFactor(:,:,:,obj.n_x(2)/2+1,:) = 0;
    end
    if mod(obj.n_x(3),2) == 0
        obj.kernelFactor(:,:,:,:,obj.n_x(3)/2+1) = 0;
    end
    % check: does the solution have conjugate symmetry?
    check       = max(abs(obj.kernelFactor - obj.kernelFactor(:,:,ik1p,ik2p,ik3p)), [], 'all');
    assert(check < 1e-10, 'kernel factorisation does not have conjugate symmetry')
    clear U;

    %% optionally, truncate high-frequency modes
    % truncate the high wavenumber modes using the 2/3 rule
    % this ensures that accelerations produced by high freuquency
    % fluctuations are not aliased into other modes
    if options.Truncate
        kmax        = max([obj.k1vec,obj.k2vec,obj.k3vec]);
        toobig      = (k2) > (2/3*kmax)^2;
        obj.kernelFactor(:,:,toobig) = 0;
        %obj.meanWeights(:,:,toobig) = 0;
    end

    %% update single-point variance
    uvar         = obj.updateVariance(); % based on current kernel
    % scale to match variance of isotropic GP
    uvar_hit     = hit.variance([0;0;0]); % 3x1
    scale        = sqrt(sum(uvar_hit) ./ sum(uvar));
    obj.kernelFactor = obj.kernelFactor* scale;
    uvar         = obj.updateVariance(); % updated variance for scaled kernel
    %assert(norm(uvar - uvar_hit) < 1e-8, 'failed to match single-point variance of isotropic GP');
end
