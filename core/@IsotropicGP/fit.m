function fit(obj, rcut, initialGuess)
    % fit(solenoidal)
    %
    % fit correlation function to training data
    %
    % Input:
    %   rcut            cutoff lengthscale; do not fit to data beyond this scale
    %   initialGuess    method for initial guess of algorithm, 'lsq' or 'uniform'
    arguments
        obj         (1,1)   IsotropicGP
        rcut        (1,1)   double = obj.rvec(end)
        initialGuess = 'lsq' % lsq or uniform
    end

    %% fit variance
    obj.u_var       = obj.u_var_sum / obj.n_var_sum;
    obj.a_var       = obj.a_var_sum / obj.n_var_sum;
    obj.au_var      = obj.au_var_sum/ obj.n_var_sum;

    %% solve optimisation
    % solver options
    options     = optimoptions('fmincon',...
        'MaxIterations', 1e4, ... 
        'MaxFunctionEvaluations', 1e6,...
        'Algorithm', 'trust-region-reflective', ...
        'SpecifyObjectiveGradient', true, ...
        'EnableFeasibilityMode', false,...
        'ConstraintTolerance', 1e-6, ...
        'Display', 'final-detailed');

    if strcmpi(initialGuess, 'lsq')
        % initial guess: least squares estimate
        theta0star      = obj.fitLeastSquares(rcut);
        fprintf('using least squares initial guess\n');
    elseif strcmpi(initialGuess, 'uniform')
        % initial guess: uniform spectrum with small noise
        theta0          = obj.u_var/obj.n_kappa * ones(obj.n_kappa,1);
        sigma0          = obj.u_var*1e-2;
        theta0star      = [sigma0; theta0];
        fprintf('using uniform spectrum initial guess\n');
    else
        error('unrecognised initial guess type %s', initialGuess);
    end
    sigma_lb        = obj.u_var*1e-6;% lower bound on noise
    % solve optimisaiton for non-negative theta*
    objective       = @(x) obj.hyperObjective(x, rcut);
    thetastar       = fmincon(objective, theta0star, [], [], [], [], [sigma_lb; zeros(obj.n_kappa,1)], [], [], options);
    noiseVariance   = thetastar(1);
    theta           = thetastar(2:end);

    %% evaluate
    obj.noiseVariance= noiseVariance;
    obj.theta_U     = theta(:);
    [obj.RLL, obj.RNN] = obj.correlation(obj.r_edges);
end