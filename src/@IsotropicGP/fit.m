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
        options.InitialGuess = 'zero' % lsq, uniform, kolmogorov or zero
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
        'ConstraintTolerance', 1e-8, ...
        'StepTolerance', 1e-8, ...
        'FunctionTolerance', 1e-8, ...
        'Display', 'final-detailed');

    if strcmpi(options.InitialGuess, 'lsq')
        % initial guess: least squares estimate
        theta0star      = obj.fitLeastSquares(rcut);
        fprintf('using least squares initial guess\n');
    elseif strcmpi(options.InitialGuess, 'uniform')
        % initial guess: uniform spectrum with small noise
        theta0          = obj.u_var/obj.n_kappa * ones(obj.n_kappa,1);
        sigma0          = obj.u_var*1e-4;%obj.u_var*2e-3;
        theta0star      = [sigma0; theta0];
        fprintf('using uniform spectrum initial guess\n');
    elseif strcmpi(options.InitialGuess, 'kolmogorov')
        % initial guess: k^(-5/3) spectrum
        theta0          = obj.kappa(:).^(-5/3 - 4);
        theta0          = theta0 / sum(theta0) * obj.u_var;
        sigma0          = obj.u_var*1e-4;%obj.u_var*2e-3;
        theta0star      = [sigma0; theta0];
        fprintf('using k^(-5/3) spectrum initial guess\n');
    elseif strcmpi(options.InitialGuess, 'zero')
        theta0          = zeros(obj.n_kappa,1);
        sigma0          = obj.u_var*1e-4;%obj.u_var*2e-3;
        theta0star      = [sigma0; theta0];
        fprintf('using zero initial guess\n');
    else
        error('unrecognised initial guess type %s', initialGuess);
    end
    sigma_lb        = obj.u_var*1e-6;% lower bound on noise
    % solve optimisaiton for non-negative theta*
    objective       = @(x) obj.hyperObjective(x, rcut);
    [thetastar,fval]= fmincon(objective, theta0star, [], [], [], [], [sigma_lb; zeros(obj.n_kappa,1)], [], [], optim);
    noiseVariance   = thetastar(1);
    theta           = thetastar(2:end);
    fprintf('reached a minimum of %10.3g\n', fval);
    
    %% evaluate
    obj.noiseVariance= noiseVariance;
    obj.theta_U     = theta(:);
    [obj.RLL, obj.RNN] = obj.correlation(obj.r_edges);
end