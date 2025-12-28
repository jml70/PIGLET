function fit(obj, rcut, options)
    % fit(solenoidal)
    %
    % fit correlation function to training data
    %
    % Input:
    %   rcut            cutoff lengthscale; do not fit to data beyond this scale
    % Optional arguments:
    %   InitialGuess    method for initial guess of algorithm, 'lsq' or 'uniform'
    %   Algorithm       algorithm for minimisiation with fmincon
    %                   'interior-point' (default),
    %                   'trust-region-reflective', 'sqp', 'sqp-legacy',
    %                   'active-set'
    arguments
        obj         (1,1)   IsotropicGP
        rcut        (1,1)   double = obj.rvec(end)
        options.InitialGuess = 'lsq' % lsq or uniform
        options.Algorithm = 'interior-point'
    end

    %% fit variance
    obj.u_var       = obj.u_var_sum / obj.n_var_sum;

    %% solve optimisation
    % solver options
    optim          = optimoptions('fmincon',...
        'MaxIterations', 1e4, ... 
        'MaxFunctionEvaluations', 1e6,...
        'Algorithm', options.Algorithm, ...
        'SpecifyObjectiveGradient', true, ...
        'EnableFeasibilityMode', false,...
        'ConstraintTolerance', 1e-6, ...
        'Display', 'final-detailed');

    if strcmpi(options.InitialGuess, 'lsq')
        % initial guess: least squares estimate
        theta0star      = obj.fitLeastSquares(rcut);
        fprintf('using least squares initial guess\n');
    elseif strcmpi(options.InitialGuess, 'uniform')
        % initial guess: uniform spectrum with small noise
        theta0          = obj.u_var/obj.n_kappa * ones(obj.n_kappa,1);
        sigma0          = obj.u_var*1e-3;
        theta0star      = [sigma0; theta0];
        fprintf('using uniform spectrum initial guess\n');
    else
        error('unrecognised initial guess type %s', initialGuess);
    end
    sigma_lb        = obj.u_var*1e-6;% lower bound on noise
    % solve optimisaiton for non-negative theta*
    objective       = @(x) obj.hyperObjective(x, rcut);
    thetastar       = fmincon(objective, theta0star, [], [], [], [], [sigma_lb; zeros(obj.n_kappa,1)], [], [], optim);
    noiseVariance   = thetastar(1);
    theta           = thetastar(2:end);

    %% evaluate
    obj.noiseVariance= noiseVariance;
    obj.theta_U     = theta(:);
    [obj.RLL, obj.RNN] = obj.correlation(obj.r_edges);
end