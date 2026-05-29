function obj = fromPointCloud(obj, pos, vel, options)
    % Initialise HomogeneousGP model from point cloud of position and velocity data. 
    % This estimates the mean flow field by fitting a set of Fourier modes to the data.
    % The covariance is initialised to a Gaussian blob, with lengthscale set by options.scale
    %
    % Input:
    %   pos             (3,N)       positions of input
    %   vel             (3,N)       velocities of input
    %   options.scale   (1,1)       lengthscale for initial covariance
    %   options.MaxIterations (1,1) maximum number of iterations for fminunc
    %   options.pgtol    (1,1)      optimality tolerance for fminunc
    arguments
        obj             (1,1)      HomogeneousGP
        pos             (3,:)      
        vel             (3,:)      
        options.scale   (1,1)       = 1     % lengthscale for initial covariance
        options.MaxIterations (1,1) = 1000;   % maximum number of iterations for fminunc
        options.pgtol    (1,1)      = 1e-6
        options.m        (1,1)      = 10;     % memory for L-BFGS approximation
        options.noiseVariance       = [];      % initial estimate of noise variance
        options.Homogeneity (1,3) logical  = false(1,3); % flag to indicate homogeneous dimensions of mean flow
        options.MirrorSymmetry (1,3) logical = false(1,3); % flag to indicate dimensions with mirror symmetry
    end

    %% check input sizes
    P = size(pos,2);
    assert(size(vel,2) == P, 'pos and vel should have the same number of columns');

    %% prior mean and variance
    u_mean      = mean(vel,2);           % uniform mean flow
    u_var       = mean(var(vel,[],2));   % isotropic variance
    % mirror anti-symmetry in any direction implies DC mode is zero
    if any(options.MirrorSymmetry)
        u_mean  = zeros(3,1);
        u_var   = mean(vel.^2,2);
    end

    %% initialise with isotropic energy spectral density
    % the isotropic model is used as an intermediate step to initialise the energy spectral density
    % for the Gaussian kernel
    %   f(r) = theta_U * exp(-r^2/sigma^2)
    % the lengthscale is related to the cutoff wavenumber by
    %  sigma = pi/kappa
    hit         = IsotropicGP([0 1], 0, pi/options.scale, 'gaussian');
    hit.noiseVariance = u_var;
    hit.theta_U = u_var;
    U_mean      = reshape(u_mean, [1 1 1 3]);   % reshape to (n1,n2,n3,3) for setMeanFlow
    U_mean      = repmat(U_mean, obj.n_x);      % replicate to grid size
    hit.setMeanFlow(U_mean, obj.x1vec, obj.x2vec, obj.x3vec);
    obj.fromIsotropicGP(hit);
    
    %% impose symmetries
    if options.Homogeneity(1)
        % apply statistical homogeneity of mean flow in x direction
        % this means that energy in all wavenumbers with kx > 0 are zero
        obj.kernelFactor(:,:,2:end,:,:) = 0;
    end
    if options.Homogeneity(2)
        % apply statistical homogeneity of mean flow in y direction
        % this means that energy in all wavenumbers with ky > 0 is zero
        obj.kernelFactor(:,:,:,2:end,:) = 0;
    end
    if options.Homogeneity(3)
        % apply statistical homogeneity of mean flow in y direction
        % this means that energy in all wavenumbers with ky > 0 is zero
        obj.kernelFactor(:,:,:,:,2:end) = 0;
    end
    if options.MirrorSymmetry(1)
        % Mirror symmetry in x direction means only odd kx wavenumbers have
        % non-zero contributions
        obj.kernelFactor(:,:,1:2:end,:,:) = 0;
    end
    if options.MirrorSymmetry(2)
        % Mirror symmetry in y direction means only odd ky wavenumbers have
        % non-zero contributions
        obj.kernelFactor(:,:,:,1:2:end,:) = 0;
    end
    if options.MirrorSymmetry(3)
        % Mirror symmetry in z direction means only odd kz wavenumbers have
        % non-zero contributions
        obj.kernelFactor(:,:,:,:,1:2:end) = 0;
    end
    % re-calculate scale of kernel
    uvar_model   = obj.updateVariance();
    scale        = sqrt(sum(u_var) ./ sum(uvar_model));
    obj.kernelFactor = obj.kernelFactor * scale;
    uvar_model   = obj.updateVariance(); % updated variance for scaled kernel
    
    %% fit mean flow to data
    % fit using the dataObjective function, which minimises a cost function of the form
    %  J = sum(Phi(x_i)*L*eta - u(x_i)) / sigma^2 + sum(eta.^2)
    % where Phi(x_i) is the Fourier basis function
    % L is the Cholesky factor of the covariance matrix
    % and eta are real-valued coefficients for the Fourier modes

    fprintf('   solving with fminunc quasi-newton algorithm\n');
    % solve with fminunc
    fminunc_opts    = optimoptions('fminunc', ...
        'Algorithm', 'quasi-newton', ...
        'HessianApproximation', {'lbfgs',options.m}, ...
        'SpecifyObjectiveGradient', true, ...
        'MaxIterations', options.MaxIterations, ...
        'MaxFunctionEvaluations', options.MaxIterations*3, ...
        'OptimalityTolerance', options.pgtol, ...
        'StepTolerance', options.pgtol, ...
        'Display', 'iter');
    objective       = @(X) obj.dataObjective(X, pos, vel, []);
    weightsize      = numel(obj.kernelFactor(1,:));
    [normweights, res1, exitflag, output] = fminunc(objective, zeros(weightsize,1), fminunc_opts);
    fprintf('   fminunc exited with flag %d\n', exitflag);
    fprintf('   final residual:  %10.3g\n', res1);
    disp(output);

    obj.meanWeights = obj.toTensorWeights(normweights, 'Normalised', true);

    %% update estimate of variance
    % recalculate the variance of the data and rescale the kernel factor to match the data variance
    U_mean  = obj.meanFlow(pos); % 3,P
    u_prime = vel - U_mean; % 3,P
    u_var   = mean(u_prime.^2,'all');
    R00     = obj.updateVariance(); % update variance based on current kernel
    rescale = u_var ./ mean(R00); % rescale the variance to match the data variance
    obj.kernelFactor = obj.kernelFactor * sqrt(rescale);
    R00     = obj.updateVariance(); % update variance based on current kernel
    assert(abs(mean(R00) - u_var) < 1e-9*u_var, 'variance after rescaling should be close to data variance');

    % update estimate of velocity noise variance
    % assume signal to noise ratio of ~100 for initial estimate
    if isempty(options.noiseVariance)
        obj.noiseVariance = u_var / 100;
    else
        assert( isscalar(options.noiseVariance) || (isvector(options.noiseVariance) && length(options.noiseVariance) == 3), ...
            'noise must be scalar or 3x1 vector');
        obj.noiseVariance = options.noiseVariance(:);
    end
end
