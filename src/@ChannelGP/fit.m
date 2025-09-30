function R_phys = fit(obj, options)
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
    %   RhoSquare   (1,1)   if true, uses square of weight parameter
    %                       for projection onto nearest positive definite solution
    %   UpdateMean  (1,1)   if true, updates estimate of mean flow from
    %                       the sample mean of the weights
    %   IsotropicNoise (1,1)if true, uses isotropic noise model
    arguments
        obj                 (1,1)   ChannelGP
        options.Solenoidal  (1,1)   logical = obj.Solenoidal % flag to apply solenoidal constraint
        options.Symmetry    (1,1)   logical = true % flag to apply mirror symmetry constraint
        options.NoSlipBC    (1,1)   logical = obj.NoSlipBC % flag to apply wall boundary constraint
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

    %% estimate noise variance
    % anisotropic noise model
    u_noise_var     = obj.CtC_noise \ obj.CtY_noise;
    if options.IsotropicNoise
        % approximate with isotropic noise model
        obj.noiseVariance= mean(u_noise_var);
    else
        obj.noiseVariance= u_noise_var(:);
    end

    %% solve for unbiased two point correlation function
    R_phys_four     = obj.R_phys_four / obj.n_train_hyper;
    R_phys_four     = ifft(ifft(R_phys_four,[],5),[],6,'symmetric');
    % compensate for bias in density of training data
    % this means R_phys_four is no longer positive definite
    R_phys_four     = R_phys_four ./ reshape(obj.rho_train_x2, [1 1 1 1 obj.n_k2 1]);
    R_phys_four     = R_phys_four ./ reshape(obj.rho_train_x3, [1 1 1 1 1 obj.n_k3]);
    % extract variance at x2=0,x3=0 of each velocity component
    R00_train       = R_phys_four(:,:,:,:,1,1);
    R00_train       = reshape(R00_train, [3*n_spline 3*n_spline]);
    R00_train_var   = diag(R00_train);
    % Fourier transform back
    R_phys_four= fft(fft(R_phys_four,[],5),[],6);
    % reshape to (3*n_spline,3*n_spline,n_k2,n_k3)
    R_phys_four= reshape(R_phys_four, [3*n_spline,3*n_spline,obj.n_k2,obj.n_k3]);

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
        R_phys_four  = reshape(R_phys_four, [n_spline 3 n_spline 3 obj.n_k2 obj.n_k3]);
        for i = 1 : 3
            for j = 1 : 3
                flipsign        = (1 - 2*(i==3)) * (1 - 2*(j==3));
                R_phys_four(:,i,:,j,:,ik3p)  = 1/2*(R_phys_four(:,i,:,j,:,ik3p) + flipsign * R_phys_four(:,i,:,j,:,ik3m));
            end
        end
        R_phys_four = reshape(R_phys_four, [n_spline*3 n_spline*3 obj.n_k2 obj.n_k3]);
    end

    %% formulate continuity constraint
    % the Kernel is defined in Spline/Fourier space by positive semidefinite matrices
    %   R_k     = Q_k * L_k * L_k' * Q_k'
    % where L_k is the unconstrained Cholesky factor of the kernel
    % and Q_k is the projection matrix enforcing the constraints
    fprintf('formulating constraints...\n');
    Q_proj          = obj.constrainedKernel(options.Solenoidal, options.NoSlipBC);
    % transform constraints to physical space
    Q_proj          = pagemtimes(full(Phi), Q_proj); 

    %% find nearest positive-definite solution 
    % lsqrdft2 minimises
    %   rho * || R_phys - Y_phys ||^2
    % where R_phys is our estimate of the two-point velocity correlation function
    % and Y_phys is our model of the two-point velocity correlation function
    % whose Fourier coefficients are defined by:
    %   Y_k = Q_k*L_k*L_k'*Q_k''
    % where L_k is unconstrained Cholesky factor of the kernel
    %
    % this ensures that the solution satisfies the boundary conditions and continuity
    % and is close to our empirical estimate in the least-squares
    % sense, weighted by factor of rho(x,x',y,z)
    fprintf('solving with constraints and positive definite condition...\n');
    tic;
    % choose weights in proportion to bias
    rho_x           = ones(3*n_spline,1);
    rho_xxyz        = reshape(rho_x, [3*n_spline 1 1 1]) ...
                    .*reshape(rho_x, [1 3*n_spline 1 1]) ...
                    .*reshape(obj.rho_train_x2, [1 1 obj.n_k2 1]) ...
                    .*reshape(obj.rho_train_x3, [1 1 1 obj.n_k3]);
    
    
    % sometimes, we can obtain a better solution when we choose
    % the weighting rho = rho(x,x',y,z)^2
    % (i.e. we weight more strongly the regions where we have more data)
    % (Performance is usually worse with this option, but in some cases it can help)
    if options.RhoSquare
        rho_xxyz=rho_xxyz.^2;
    end
    % normalise weight
    rho_xxyz = rho_xxyz / norm(rho_xxyz,'fro');
    
    StartPoint=[];% solve using default initial guess
    if obj.MaskInducingPoints
        % solve, with initial guess from previous solution
        StartPoint = obj.kernel(); % Spline/Fourier coefficients
        StartPoint = pagemtimes(full(Phi), pagemtimes(StartPoint, full(Phi')));% Phys/Fourier coefficients
    end
        
    [kernelFactorPhys, R_four] = lsqrdft2(R_phys_four, Q_proj, rho_xxyz, ...
        'n_max_iter', options.MaxIter, ...
        'pgtol', options.PGTol, ...
        'Y0', StartPoint);
    
    fprintf('took %0.1f seconds\n', toc);

    %% transform back to spline basis
    obj.kernelFactor   = pagemtimes(Phi_inv, kernelFactorPhys);
    obj.modelEpoch     = obj.trainingEpoch + 1; % increment epoch
    
    %% evaluate solution on Cartesian grid
    % inverse Fourier transform
    R_phys          = ifft(ifft(R_four,[],4),[],3,'symmetric');
    % shift origin to r2vec==0, r3vec==0
    R_phys          = fftshift(fftshift(R_phys,4),3);
    % reshape to n_spline,3,n_spline,3,n_k2,n_k3
    R_phys          = reshape(R_phys, [n_spline 3 n_spline 3 n_k2 n_k3]);
    % order as n_spline,n_spline,n_k2,n_k3,3,3
    R_phys          = permute(R_phys, [1 6 4 5 2 3]);
end
