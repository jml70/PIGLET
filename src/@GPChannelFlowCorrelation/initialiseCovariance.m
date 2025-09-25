function Rij_phys = initialiseCovariance(obj, sigma, options)
    % initialiseCovariance
    %
    % initialise two-point covariance model with a set of Gaussian blobs 
    % corresponding to a set of features like
    %   u_i(x)    = A_i exp( -1/2 * (x-x0)' * diag(sigma.^2) * (x-x0) )
    %
    % with uncorrel
    %
    arguments
        obj         (1,1) GPChannelFlowCorrelation
        sigma       (3,1) % width of Gaussian kernel
        options.Solenoidal  (1,1) logical = true % apply solenoidal constraint
        options.NoSlip      (1,1) logical = true % apply no slip constraint
    end
    n_spline    = obj.n_basis(1);
    n_x1        = length(obj.x1vec);

    %% find projection matrices
    fprintf('building constraint...\n');
    % define the image of correlation matrices in fourier space
    % which are consistent with the constraints
    Q_proj      = obj.constrainedKernel(options.Solenoidal,options.NoSlip);
    % project a fourier space representation onto its nearest consistent
    P_proj      = zeros(3*n_x1,3*n_x1,obj.n_k2,obj.n_k3);
    for ik2 = 1 : obj.n_k2
        for ik3 = 1 : obj.n_k3
            Q_k = Q_proj(:,:,ik2,ik3);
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
        Rij_four= pagemtimes(P_proj(:,i,:,:), 'none', P_proj(:,i,:,:), 'ctranspose');
        %Rij_phys= ifft(ifft(Rij_four,[],3),[],4,'symmetric');
        %Rij_r0  = Rij_phys(:,:,1,1);
        Rij_r0  = real(mean(Rij_four,[3 4]));% faster than IFFT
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
    Rij_four    = zeros(n_x1*3,n_x1*3,obj.n_k2,obj.n_k3);
    for ik2 = 1 : obj.n_k2
        for ik3 = 1 : obj.n_k3
            % solve for R_k = Q_k * J * Q_k' in a way that minimises
            % residual
            P_k     = P_proj(:,:,ik2,ik3);
            Rij_four(:,:,ik2,ik3) = P_k * J_best * P_k';
        end
    end

    %% convert back to physical space
    Rij_phys    = ifft(ifft(Rij_four,[],3),[],4,'symmetric');
    Rij_phys    = fftshift(fftshift(Rij_phys,4),3);
    Rij_phys    = reshape(Rij_phys, n_spline, 3, n_spline, 3, obj.n_k2, obj.n_k3);

    %% convert to spline coefficients
    B0_grid     = obj.splinebasis(obj.x1vec, 0); % zeroth derivative (interpolant) at grid points
    Phi         = blkdiag(B0_grid,B0_grid,B0_grid);
    Phi_inv     = full(inv(Phi));
    Rij_four    = pagemtimes(Phi_inv, pagemtimes(Rij_four, Phi_inv'));
    % reshape
    Rij_four    = reshape(Rij_four, n_spline, 3, n_spline, 3, obj.n_k2, obj.n_k3);
    obj.Rij_four= Rij_four;
end