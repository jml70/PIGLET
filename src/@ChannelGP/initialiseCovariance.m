function R_phys = initialiseCovariance(obj, sigma, options)
    % initialiseCovariance
    %
    % initialise two-point covariance model with a set of Gaussian blobs 
    % corresponding to a set of features like
    %   u_i(x)    = A_i exp( -1/2 * (x-x0)' * diag(sigma.^2) * (x-x0) )
    %
    % optionally, apply solenoidal and no-slip constraints
    %
    % Input:
    %  obj          (1,1) GPChannelFlowCorrelation
    %   sigma       (3,1) % width of Gaussian kernel
    % Optional name-value pair inputs:
    %  Solenoidal   (1,1) logical = true  % if true, apply solenoidal constraint
    %  NoSlip       (1,1) logical = false % if true, apply no slip constraint
    % Output:
    %  R_phys       (n_x1,3,n_x1,3,n_k2,n_k3) covariance model evaluated in physical space

    arguments
        obj         (1,1) ChannelGP
        sigma       (3,1) % width of Gaussian kernel
        options.Solenoidal  (1,1) logical = true % apply solenoidal constraint
        options.NoSlip      (1,1) logical = false % apply no slip constraint
    end
    n_spline    = obj.n_basis(1);
    n_x1        = length(obj.x1vec);

    %% find projection matrices
    fprintf('building constraint...\n');
    % define the image of correlation matrices in spline/fourier space
    % which are consistent with the constraints
    Q_proj      = obj.constrainedKernel(options.Solenoidal,options.NoSlip);
    % project a fourier space representation onto its nearest consistent
    % representation in physical space
    P_proj      = zeros(3*n_x1,3*n_x1,obj.n_k2,obj.n_k3);
    Phi1        = obj.splinebasis(obj.x1vec, 0); % zeroth derivative (interpolant) at grid points
    Phi1_block  = blkdiag(Phi1, Phi1, Phi1);
    for ik2 = 1 : obj.n_k2
        for ik3 = 1 : obj.n_k3
            Q_k = Phi1_block * Q_proj(:,:,ik2,ik3);
            P_k = Q_k * pinv(Q_k);
            P_proj(:,:,ik2,ik3) = P_k;
        end
    end

    %% define Gaussian smoothing kernel
    [x1m,x1p]   = ndgrid(obj.x1vec, obj.x1vec);
    G_x         = exp(-(x1m-x1p).^2 / sigma(1)^2);
    G_x         = 1/2*(G_x+G_x');% ensure Hermitian symmetry
    G_x_block   = blkdiag(G_x, G_x, G_x);

    % Gaussian kernel in Fourier space
    [k2m,k3m]   = ndgrid(obj.k2vec, obj.k3vec);
    G_k         = exp(-k2m.^2*sigma(2)^2 - k3m.^2*sigma(3)^2);

    %% apply Gaussian kernel to projection matrix
    P_proj      = pagemtimes(P_proj, G_x_block);
    P_proj      = P_proj .* shiftdim(G_k, -2);

    %% find target covariance
    uiuj_profile= obj.reynoldsStress([1;0;0]*obj.x1vec);

    %% solve for kernel coefficients
    fprintf('solving for kernel coefficients...\n');
    n_coef      = 3*n_x1;
    A           = zeros(n_coef);
    tic;
    for i = 1 : n_coef
        % evaluate covariance model where only J(i,i) is nonzero
        R_phys_four= pagemtimes(P_proj(:,i,:,:), 'none', P_proj(:,i,:,:), 'ctranspose');
        %Rij_phys= ifft(ifft(R_phys_four,[],3),[],4,'symmetric');
        %Rij_r0  = Rij_phys(:,:,1,1);
        Rij_r0  = real(mean(R_phys_four,[3 4]));% faster than IFFT
         % find the variance if only J(i,i) were nonzero
        Rkk_r0  = diag(Rij_r0); 
        A(:,i)  = Rkk_r0;
        fprintf('.');
    end
    b           = [uiuj_profile(:,1,1); uiuj_profile(:,2,2); uiuj_profile(:,3,3)];
    J_best      = lsqnonneg(A, b);
    b_best      = A*J_best;
    % form into matrix
    J_best      = diag(J_best);
    fprintf('\n');
    fprintf('took %0.1fs\n', toc);
    
    %% project onto nearest solution that satisfies constraints
    fprintf('projecting onto constraints...\n');
    R_phys_four    = zeros(n_x1*3,n_x1*3,obj.n_k2,obj.n_k3);
    for ik2 = 1 : obj.n_k2
        for ik3 = 1 : obj.n_k3
            % solve for R_k = Q_k * J * Q_k' in a way that minimises
            % residual
            P_k     = P_proj(:,:,ik2,ik3);
            R_phys_four(:,:,ik2,ik3) = P_k * J_best * P_k';
        end
    end

    %% convert to spline coefficients
    % we now seek to compute the factorisation
    % R_phys_four = Phi1_block * QL * QL' * Phi1_block'
    % for each wavenumber

    % first, we convert R_phys_four to spline space
    Phi_inv     = full(inv(Phi1_block));
    R_spline_four = pagemtimes(Phi_inv, pagemtimes(R_phys_four, Phi_inv'));

    % now, we compute the QL factorisation
    % R_spline_four = Q_proj * L * L' * Q_proj'
    % note that Q_proj is orthogonal, so
    % Q_proj' * R_spline_four * Q_proj = L * L'
    LL_spline_four  = pagemtimes(Q_proj, 'ctranspose', pagemtimes(R_spline_four, Q_proj), 'none');
    kernelRank      = size(Q_proj,2); % rank of resulting kernel matrices
    kernelFactor    = zeros(3*n_spline, kernelRank, obj.n_k2, obj.n_k3);
    % now, we compute the Cholesky factorisation of LL_spline_four
    for ik2 = 1: obj.n_k2
        for ik3 = 1 : obj.n_k3
            H       = LL_spline_four(:,:,ik2,ik3);
            % ensure exactly Hermitian
            H       = 1/2*(H + H');
            [L_k,p] = chol(H, 'lower');
            while p ~= 0
                % add a small nugget to the diagonal until Cholesky decomposition succeeds
                lambda  = 1e-10 * norm(H); % 1e-12*max eigenvalue of H
                H       = H + lambda*eye(size(H));
                [L_k,p] = chol(H, 'lower');
            end
            % save in array
            kernelFactor(:,:,ik2,ik3) = Q_proj(:,:,ik2,ik3)*L_k;
        end
    end
    % store factor in object
    obj.kernelFactor = kernelFactor;

    %% convert back to physical space
    % evaluate kernel from its factorisation
    R_spline_four = pagemtimes(obj.kernelFactor, 'none', obj.kernelFactor, 'ctranspose');
    % convert to physical space in x1-x1' plane
    Phi1_block  = full(Phi1_block);
    R_phys_four = pagemtimes(Phi1_block, pagemtimes(R_spline_four, Phi1_block'));
    % convert to physical space in x2-x3 plane
    R_phys      = ifft(ifft(R_phys_four,[],3),[],4,'symmetric');
    % shift r2=0 and r3=0 to centre of array
    R_phys      = fftshift(fftshift(R_phys,4),3);
    % reshape to (n_x1,3,n_x1,3,n_k2,n_k3)
    R_phys      = reshape(R_phys, n_x1, 3, n_x1, 3, obj.n_k2, obj.n_k3);
end