function Rij_grid = fit(obj, options)
    % fit(options)
    %
    % fit two-point correlation function to training data
    %
    % Optional named arguments:
    %   Solenoidal  (1,1)   solenoidal flag. if true, enforces mass
    %                       continuity of incompressible velocity field
    %   NoSlip      (1,1)   wall boundary condition flag. if true, enforces
    %                       no slip condition at walls
    %   MaxIter      (1,1)  sets the maximum number of iterations used for
    %                       fitting correlation function using gradient descent
    %   PGTol       (1,1)   sets tolerance on convergence for gradient descent
    arguments
        obj                 (1,1)   GPChannelFlowCorrelation
        options.Solenoidal  (1,1)   logical = true % flag to apply solenoidal constraint
        options.Symmetry    (1,1)   logical = true % flag to apply mirror symmetry constraint
        options.NoSlip      (1,1)   logical = true % flag to apply wall boundary constraint
        options.Regularise  (1,1)   logical = false % flag to use regularisation of energy
        options.MaxIter     (1,1)   {mustBeInteger,mustBeNonnegative} = 100 % maximum iterations for positive definite least squares minimisation
        options.PGTol       (1,1)   double = 1e-6 % tolerance for objective gradient convergence
        options.RhoSquare   (1,1)   logical = false % use square of weight parameter?
        options.UpdateMean  (1,1)   logical = false % update estimate of mean flow?
        options.IsotropicNoise (1,1)logical = true  % use isotropic noise model
    end
    n_spline        = obj.n_basis(1);
    n_k2            = obj.n_k2;
    n_k3            = obj.n_k3;

    %% optional: update mean flow weights
    if options.UpdateMean
        obj.meanWeight = obj.meanWeightSum / obj.n_train_hyper;
    end

    %% evaluate spline basis at grid collocation points
    B0x1_grid       = obj.splinebasis(obj.x1vec, 0); % zeroth derivative (interpolant) at grid points
    % full spline basis
    Phi             = blkdiag(B0x1_grid, B0x1_grid, B0x1_grid);
    Phi_inv         = full(inv(Phi));

    %% solve for unbiased two point correlation function
    Rij_train_four  = obj.Rij_train_four / obj.n_train_hyper;
    Rij_train_four  = ifft(ifft(Rij_train_four,[],5),[],6,'symmetric');
    % compensate for bias in density of training data
    % this means Rij_train_four is no longer positive definite
    Rij_train_four  = Rij_train_four ./ reshape(obj.rho_train_x2, [1 1 1 1 obj.n_k2 1]);
    Rij_train_four  = Rij_train_four ./ reshape(obj.rho_train_x3, [1 1 1 1 1 obj.n_k3]);
    % extract variance at x2=0,x3=0 of each velocity component
    Rij0_train      = Rij_train_four(:,:,:,:,1);
    Rij0_train      = reshape(Rij0_train, [3*n_spline 3*n_spline]);
    Rij0_train_var  = diag(Rij0_train);
    % Fourier transform back
    Rij_train_four  = fft(fft(Rij_train_four,[],5),[],6);
    % reshape to (3*n_spline,3*n_spline,n_k2,n_k3)
    Rij_train_four  = reshape(Rij_train_four, [3*n_spline,3*n_spline,obj.n_k2,obj.n_k3]);

    % evaluate current model on x1-x1' grid
    Rij_grid_four   = reshape(obj.Rij_four, [3*n_spline,3*n_spline,obj.n_k2,obj.n_k3]);
    Rij_grid_four   = pagemtimes(Rij_grid_four, full(Phi)');
    Rij_grid_four   = pagemtimes(full(Phi), Rij_grid_four);

    %% estimate noise variance
    % anisotropic noise model
    u_noise_var     = obj.CtC_noise \ obj.CtY_noise;
    if options.IsotropicNoise
        % approximate with isotropic noise model
        obj.noiseVariance= mean(u_noise_var);
    else
        obj.noiseVariance= u_noise_var(:);
    end
    
    %% formulate continuity constraint
    fprintf('formulating constraints...\n');
    Q_proj          = obj.constrainedKernel(options.Solenoidal, options.NoSlip);

    %% ensure mirror symmetry in plane x3=0
    % under the mirror symmetry transformation in x3=0
    %   x1 -> x1, x2 -> x2, x3 -> -x3
    %   x1 -> x1, k2 -> k2, k3 -> -k3
    %    u -> u ,  v -> v ,  w -> -w
    % hence:
    %   Rij(x1', x1, kx2, kx3) = Rij(x1', x1, kx2, -kx3)
    %       for (i,j) = (1,1), (2,2), (3,3), (1,2), (2,1)
    % and
    %   Rij(x1', x1, kx2, kx3) =-Rij(x1', x1, kx2, -kx3)
    %       for (i,j) = (1,3), (3,1), (2,3), (3,2)
    if options.Symmetry
        fprintf('enforcing mirror symmetry...\n');
        ik3p            = 1 : n_k3;
        ik3m            = knnsearch(obj.k3vec(:), -obj.k3vec(:), 'K', 1);
        Rij_train_four  = reshape(Rij_train_four, [n_spline 3 n_spline 3 obj.n_k2 obj.n_k3]);
        for i = 1 : 3
            for j = 1 : 3
                flipsign        = (1 - 2*(i==3)) * (1 - 2*(j==3));
                Rij_train_four(:,i,:,j,:,ik3p)  = 1/2*(Rij_train_four(:,i,:,j,:,ik3p) + flipsign * Rij_train_four(:,i,:,j,:,ik3m));
            end
        end
        Rij_train_four = reshape(Rij_train_four, [n_spline*3 n_spline*3 obj.n_k2 obj.n_k3]);
    end

    %% find nearest positive-definite solution 
    % solution satisfies the boundary conditions and continuity
    % solution is nearest to uiuj_covariance in the least-squares
    % sense, weighted by factor of rho(x,x',y,z)
    fprintf('solving with constraints and positive definite condition...\n');
    tic;
    % choose weights in proportion to bias
    rho_x           = ones(3*n_spline,1);
    rho_xxyz        = reshape(rho_x, [3*n_spline 1 1 1]) ...
                    .*reshape(rho_x, [1 3*n_spline 1 1]) ...
                    .*reshape(obj.rho_train_x2, [1 1 obj.n_k2 1]) ...
                    .*reshape(obj.rho_train_x3, [1 1 1 obj.n_k3]);
    % we want to minimise
    %   || rho*R - rho*Y ||^2
    % but lsqrdft2 minimises
    %   rho * || R - Y ||^2
    % so we need to square the weight term here
    %[~,Rij_train_four]= lsqrdft2(Rij_train_four, Q_proj, rho_xxyz.^2, options.MaxIter, options.PGTol);
    % scratch that - performance is worse with rho^2 option
    if options.RhoSquare
        rho_xxyz=rho_xxyz.^2;
    end
    % normalise weight
    rho_xxyz = rho_xxyz / norm(rho_xxyz,'fro');
    
    if obj.MaskInducingPoints == false
        % solve, using projection of solution onto nearest positive definite matrix
        StartPoint = Rij_train_four;
    else
        % solve, with initial guess from previous solution
        StartPoint = Rij_grid_four;
    end
    [~,Rij_train_four]= lsqrdft2(Rij_train_four, Q_proj, rho_xxyz, ...
        'n_max_iter', options.MaxIter, ...
        'pgtol', options.PGTol, ...
        'Y0', StartPoint);
    
    fprintf('took %0.1f seconds\n', toc);

    %% apply POD filter to ensure consistent energy
    % we re-weight the eigenvalues of all the POD modes to give a
    % total signal energy consistent with the single point estimate of KE
    target_ke       = sum(Rij0_train_var);
    Rij0            = mean(real(Rij_train_four), [3 4]);% correlation plane at x2=x3=0
    total_ke        = trace(Rij0);
    excess_variance = max(0, total_ke - target_ke)/(3*n_spline);
    fprintf('total  model energy = %g\n', total_ke);
    fprintf('target model energy = %g\n', target_ke);
    fprintf('excess variance     = %g\n', excess_variance);
    fprintf('model noise         = %g\n', obj.noiseVariance);
    
    if excess_variance > 0 && options.Regularise
        %% obtain eigenvalues
        fprintf('model has excess energy. correcting eigenvalues:\n');
        lambda0    = zeros(3*n_spline,n_k2,n_k3);
        for ik = 1 : n_k2*n_k3
            lambda0(:,ik) = eig(1/2*(Rij_train_four(:,:,ik) + Rij_train_four(:,:,ik)'));
        end
        % ensure eigenvalues are positive definite for this calculation
        lambda0     = max(0, real(lambda0));% enforce positive definite condition if not already
        lambda0     = lambda0/(n_k2*n_k3);% renormalise to account for fourier transform weight
        total_ke_eig= sum(lambda0, 'all');
        fprintf('energy from eigenvalues   = %g\n', total_ke_eig);
        fprintf('error in energy           = %g\n', total_ke_eig - total_ke);

        %% estimate noise level
        objective   = @(N) sum(lambda0.^2./max(eps,lambda0+N), 'all') - target_ke;
        noise0      = mean(lambda0,'all') * (1-target_ke/total_ke);
        noise       = fsolve(objective, noise0);
        if noise<0
            warning('solver estimated negative noise: %g\n',noise);
        end
        noise       = max(0, noise);%ensure solution is positive
        gain        = lambda0 ./ (lambda0 + noise);
        filtered_ke = sum(gain.*lambda0,'all');
        fprintf('noise level:  %g\n', noise);
        fprintf('max eig:      %g\n', max(lambda0(:)));
        fprintf('mean eig:     %g\n', mean(lambda0(:)));
        fprintf('maximum gain: %g\n', max(gain(:)));
        fprintf('minimum gain: %g\n', min(gain(:)));
        fprintf('average gain: %g\n', mean(gain(:)));
        fprintf('error in KE:  %6.3f%%\n', (filtered_ke-target_ke)/target_ke*100);

        %% update eigenvalues
        for ik = 1 : n_k2*n_k3
            % we do not re-use lambda0 here because
            % a) we do not need to
            % b) the ordering might change if there is numerical instability in eig
            [Phi,lam]= eig(1/2*(Rij_train_four(:,:,ik) + Rij_train_four(:,:,ik)'));
            lam     = max(0,real(diag(lam)));
            lam     = lam.^2 ./ max(eps, lam + noise*n_k2*n_k3);
            Rij_train_four(:,:,ik) = Phi * diag(lam) * Phi';
        end

        %% obtain eigenvalues
        fprintf('checking solution with corrected eigenvalues:\n');
        lambda0    = zeros(3*n_spline,n_k2,n_k3);
        for ik = 1 : n_k2*n_k3
            lambda0(:,ik) = eig(1/2*(Rij_train_four(:,:,ik) + Rij_train_four(:,:,ik)'));
        end
        lambda0     = max(0, real(lambda0));% enforce positive definite condition if not already
        lambda0     = lambda0/(n_k2*n_k3);% renormalise to account for fourier transform weight
        % ensure eigenvalues are positive definite for this calculation
        total_ke_eig= sum(lambda0, 'all');
        fprintf('energy from eigenvalues   = %g\n', total_ke_eig);
        fprintf('error in energy           = %g\n', total_ke_eig - target_ke);

        %% increase noise variance to account for filter
        %obj.noiseVariance = obj.noiseVariance + excess_variance;
    end
    
    %% ensure mirror symmetry in plane x3=0
    % under the mirror symmetry transformation in x3=0
    %   x1 -> x1, x2 -> x2, x3 -> -x3
    %   x1 -> x1, k2 -> k2, k3 -> -k3
    %    u -> u ,  v -> v ,  w -> -w
    % hence:
    %   Rij(x1', x1, kx2, kx3) = Rij(x1', x1, kx2, -kx3)
    %       for (i,j) = (1,1), (2,2), (3,3), (1,2), (2,1)
    % and
    %   Rij(x1', x1, kx2, kx3) =-Rij(x1', x1, kx2, -kx3)
    %       for (i,j) = (1,3), (3,1), (2,3), (3,2)
    if options.Symmetry
        fprintf('enforcing mirror symmetry...\n');
        ik3p            = 1 : n_k3;
        ik3m            = knnsearch(obj.k3vec(:), -obj.k3vec(:), 'K', 1);
        Rij_train_four  = reshape(Rij_train_four, [n_spline 3 n_spline 3 obj.n_k2 obj.n_k3]);
        for i = 1 : 3
            for j = 1 : 3
                flipsign        = (1 - 2*(i==3)) * (1 - 2*(j==3));
                Rij_train_four(:,i,:,j,:,ik3p)  = 1/2*(Rij_train_four(:,i,:,j,:,ik3p) + flipsign * Rij_train_four(:,i,:,j,:,ik3m));
            end
        end
        Rij_train_four = reshape(Rij_train_four, [n_spline*3 n_spline*3 obj.n_k2 obj.n_k3]);
    end
    
    %% finalise solution
    % transform back to spline coefficient space
    Rij_train_four  = pagemtimes(Rij_train_four, Phi_inv');
    Rij_train_four  = pagemtimes(Phi_inv, Rij_train_four);
    % reshape to [n_spline 3 n_spline 3 n_k2 n_k3]
    Rij_train_four  = reshape(Rij_train_four, [n_spline 3 n_spline 3 obj.n_k2 obj.n_k3]);
    % update model 
    obj.Rij_four    = Rij_train_four;
    obj.modelEpoch  = obj.trainingEpoch + 1; % increment epoch
    obj.Rij_four_sqrt=[];% delete this; it will be recomputed later if needed
    
    %% evaluate solution on Cartesian grid
    % inverse transform
    Rij_grid        = ifft(ifft(obj.Rij_four,[],5),[],6,'symmetric');
    % shift origin to r2vec==0, r3vec==0
    Rij_grid        = fftshift(fftshift(Rij_grid,6),5);
    % evaluate inner product with spline
    Rij_grid        = tensorprod(full(B0x1_grid), Rij_grid, 2, 1);% size now n_spline,3,n_spline,3,n_k2,n_k3
    Rij_grid        = tensorprod(Rij_grid, full(B0x1_grid), 3, 2);% size now n_spline,3,3,n_k2,n_k3,n_spline
    % order as n_spline,n_spline,n_k2,n_k3,3,3
    Rij_grid        = permute(Rij_grid, [1 6 4 5 2 3]);
end
