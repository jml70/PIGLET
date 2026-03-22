function out = predictPCG(obj, query, pos, vel, acc, options)
    % interpolate data (pos,vel) at query points query
    % using Gaussian process regression
    %
    % we use an approximate method to generate the maximum a posteriori 
    % estimate of the flow field using the preconditioned conjugate gradient method
    %
    % BaseGP does not define the dataObjective, designMatrixProduct, 
    % toProcessWeights or toNormalised weights methods.
    % these methods must be implemented in a subclass
    %
    % Input:
    %   query       (3,Q)   spatial coordinates of Q query points
    %   pos         [3,P]   spatial coordinates of P points 
    %   vel         [3,P]   velocity sampled at each of P points
    %   acc         [3,P]   optional: acceleration sampled at each of P points
    % Optional named parameters
    %   MaxIterations    (1,1)   maximum number of iterations for solver
    %   pgtol       (1,1)   tolerance on gradient for termination
    %   m           (1,1)   number of vectors for L-BFGS-B, 5-20 is good
    % Output:
    %   a structure containing the following fields
    %   velocity    (3,Q)   ML estimate of velocity field at Q query points
    arguments
        obj         (1,1)   BaseGP
        query       (3,:)   double
        pos         (3,:)   double
        vel         (3,:)   double
        acc         (3,:)   double = zeros(3,0)
        options.PCGTolerance (1,1) double {mustBePositive} = 1e-6
        options.MaxIterations(1,1) double {mustBePositive,mustBeInteger} = 200
        options.Algorithm (1,1) string {mustBeMember(options.Algorithm, ["LBFGS","ADAM","quasi-newton","trust-region","none"])} = "quasi-newton"
        options.pgtol   (1,1) double {mustBePositive} = 1e-6
        options.m       (1,1) double {mustBePositive,mustBeInteger} = 10 % number of vectors for LBFGS-B, choose 5-20
    end
    P                   = size(pos,2);
    Q                   = size(query,2);
    assert(size(query,1)==3,'query must be a 3 x Q array');
    assert(size(pos,1)==3, 'pos must be a 3 x P array');
    assert(size(vel,1)==3, 'vel must be a 3 x %d array',P);
    % particle cloud data must be right size
    assert(size(vel,2) == P, 'vel must be a 3 x %d', P);
    assert(size(acc,2) == P || size(acc,2)==0, 'acc must be 3 x %d or empty');

    %% initialise output structure
    % add fields to options to be consistent with predict interface
    options.ApproximateKernel   = false;  % use approximate method to evaluate input kernel
    options.Uncertainty         = false;  % compute uncertainty
    options.GenerateEnsemble    = false;  % generate ensemble of realisations of the process weights
    options.EnsembleSize        = 1;      % number of realisations to generate
    options.EnsembleTraining    = false;  % update training data with conditional ensemble
    options.EnsembleUncertainty = false;  % compute uncertainty from ensemble
    options.Robust              = false;  % use robust estimation using leave-one-out cross-validation
    options.RobustThreshold     = 4;      % z-score threshold for outlier detection using LOO-CV
    options.KernelThreshold     = inf;    % threshold for maximum z-score of whitened input

    out                 = struct();
    out.options         = options; % record of options
    out.position        = query;
    out.velocity        = nan(size(query));
    out.uncertainty     = nan(size(query));
    out.vel_noise       = zeros(size(vel)); % estimated noise in input
    out.vel_noise_var   = 0;  % variance of error in input
    out.outlier         = false(1,P); % flag indicating outliers
    out.ensemble        = struct(); % empty struct for now

    %% subtract mean flow with Reynolds decomposition
    u_prime         = obj.reynolds(pos, vel); 
    yvec            = u_prime(:); % flatten with component as fastest increasing

    %% solve using pcg
    function Ky = kernelProduct(y)
        % compute product of kernel matrix with vector y, without forming kernel matrix explicitly
        y           = reshape(y, [3 P]); % unflatten
        Ky          = obj.covarianceInnerProduct(pos, pos, y); % Kyy, using covariance inner product method
        Ky          = Ky(:) + obj.noiseVariance * y(:); % flatten output and add noise term
    end
    % estimate maximum PCG iterations as sqrt(N)
    % where N = 3P is the size of the kernel matrix
    n_max_pcg_iter = ceil(sqrt(3*P));
    t_pcg          = tic;
    fprintf('   solving for input with PCG with %d iterations...\n', n_max_pcg_iter);
    [ywhite,flag,relres,iter]  = pcg(@kernelProduct, yvec, options.PCGTolerance, n_max_pcg_iter);
    Ky             = kernelProduct(ywhite);
    y_interp       = obj.covarianceInnerProduct(pos, pos, reshape(ywhite,[3 P])); % Kyy*y, using covariance inner product method
    y_interp       = y_interp(:);
    Ky_error       = Ky - yvec;
    fprintf('      PCG returned flag %d after %d iterations, took %.3fs\n', flag, iter, toc(t_pcg));
    fprintf('      PCG relative residual: |K*y^-y|/|y| = %g\n', norm(Ky_error)/norm(yvec));

    %% estimate signal without noise
    fprintf('   evaluating measument noise...\n');
    y_noise         = yvec - y_interp;
    y_norm          = mean(y_interp.^2);
    noise_norm      = mean(y_noise.^2);
    SNR             = y_norm/noise_norm;
    out.vel_noise   = reshape(y_noise, [3 P]);
    out.vel_noise_var= noise_norm;
    fprintf('      mean square signal: %g\n', y_norm);
    fprintf('      mean square noise:  %g\n', noise_norm);
    fprintf('      model noise:        %g\n', obj.noiseVariance);
    fprintf('      estimated SNR:      %.1f dB\n', 10*log10(SNR));

    %% get weights for solution
    fprintf('   solving for initial weights...\n');
    tic;
    [~,weights] = obj.covarianceInnerProduct(zeros(3,0), pos, reshape(ywhite, [3 P]));
    weights     = weights + obj.meanWeights; % account for mean
    n_weights       = numel(weights);
    weightsize      = size(weights);
    
    %% normalise weights
    normweights     = obj.toNormalisedWeights(weights);
    fprintf('      # weights : %d\n', n_weights);
    fprintf('      rms weight: %g\n', rms(normweights));
    fprintf('      max weight: %g\n', max(abs(normweights)));
    fprintf('      took %0.2f s\n', toc);

    %% define objective function
    % apply preconditioner
    scale           = obj.dataObjectivePreconditioner(pos);
    normweights     = normweights ./ scale;
    % objective function, with preconditioner
    objective       = @(X) obj.dataObjective(X, pos, vel, acc, 'scale', scale);

    %% debug plot: visualise weights
    %{
    weightfield     = reshape(normweights, [obj.n_x 3]);
    figure(100);
    clf;
    iz              = 32;
    dx              = mean(diff(obj.x3vec));
    rng             = abs(pos(3,:) - obj.x3vec(iz)) < dx/2;
    layout          = tiledlayout(1,3);
    [x1m,x2m]=ndgrid(obj.x1vec,obj.x2vec);
    for c = 1 : 3
        nexttile;
        pcolor(x1m, x2m, weightfield(:,:,iz,c), 'FaceColor','interp','Edgecolor','none');
        hold on;
        plot(pos(1,rng), pos(2,rng), 'kx');
        quiversc(pos(1,rng), pos(2,rng), vel(1,rng), vel(2,rng), 0.05, 'k')
        axis equal tight xy;
        clim([-1 1]*0.2)
        xlim(obj.x1vec([1 65]))
        ylim(obj.x2vec([1 65]))
    end
    % visualise in 3D
    figure(101); 
    clf;
    vis=sum(weightfield.^2,4).^0.5;
    vol3d('CData', vis(:,:,:,1), ...
        'XData', obj.x2vec([1 end]), ...
        'YData', obj.x1vec([1 end]),...
        'ZData', obj.x3vec([1 end]))
    view(3)
    axis equal tight xy
    hold on
    plot3(pos(2,:), pos(1,:), pos(3,:), 'k.')
    xlim(obj.x1vec([1 65]))
    ylim(obj.x2vec([1 65]))
    zlim(obj.x3vec([1 65]))

    alphamap('rampup')
    alphamap(0.3*alphamap)
    %}

    %% refine solution using gradient descent
    if strcmpi(options.Algorithm, "ADAM")
        fprintf('   solving with ADAM\n');
        % solve with ADAM
        ADAMopts            = struct();
        ADAMopts.x0         = normweights(:);% initial condition
        ADAMopts.TolFun     = options.pgtol;% tolerance for convergence
        ADAMopts.TolX       = options.pgtol;%
        ADAMopts.alpha      = 1e-7; % learning rate
        ADAMopts.beta1      = 0.9;  % exponential decay rate for the first moment estimates
        ADAMopts.beta2      = 0.99; % exponential decay rate for the second moment estimates
        ADAMopts.epsilon    = 1e-8; % small constant to prevent division by zero
        ADAMopts.MaxIter    = options.MaxIterations;% maximum number of iterations
        ADAMopts.MaxFunEvals= options.MaxIterations*3; % maximum number of function evaluations
        ADAMopts.GradObj    = 'on'; % objective function returns gradient
        ADAMopts.DerivativeCheck = 'off'; % check gradient
        ADAMopts.UseParallel   = false; % use parallel computing
        ADAMopts.Display       = 'iter'; % display iteration information
        ADAMopts.OutputFcn     = []; % no output function
        ADAMopts.PlotFcns      = []; % no plot function
        %  [x, fval, exitflag, output] = fmin_adam(fun, x0 <, stepSize, beta1, beta2, epsilon, nEpochSize, options>)
        [normweights, res1, flag, info] = fmin_adam(objective, ... 
            ADAMopts.x0, ...
            ADAMopts.alpha, ...
            ADAMopts.beta1, ADAMopts.beta2, ...
            ADAMopts.epsilon, ...
            1, ...
            ADAMopts);
        fprintf('   ADAM exited with flag %d\n', flag);
        fprintf('   final residual:  %10.3g\n', res1);
        disp(info);
    elseif strcmpi(options.Algorithm, "LBFGS")
        % solve with BFGS
        BFGSopts        = struct();
        BFGSopts.x0     = normweights(:);% initial condition
        BFGSopts.maxIts = options.MaxIterations;% maximum number of iterations 
        BFGSopts.maxTotalIts=options.MaxIterations*3;% total iters, including linesearch
        BFGSopts.pgtol  = options.pgtol;% tolerance for convergence
        BFGSopts.factr  = 1e1;  % see lbfgsb source code. "1e1 for high accuracy"
        BFGSopts.m      = options.m;% Number of limited-memory vectors to use in the algorithm
        
        % invoke solver
        fprintf('   solving iteratively with BFGS\n');
        lb              =-inf(n_weights,1);
        ub              = inf(n_weights,1);
        [normweights,res1,info]= lbfgsb(objective, lb, ub, BFGSopts);
        fprintf('   final residual:  %10.3g\n', res1);
        disp(info);
    elseif strcmpi(options.Algorithm, 'quasi-newton')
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
        [normweights, res1, exitflag, output] = fminunc(objective, normweights(:), fminunc_opts);
        fprintf('   fminunc exited with flag %d\n', exitflag);
        fprintf('   final residual:  %10.3g\n', res1);
        disp(output);
    elseif strcmpi(options.Algorithm, 'trust-region')
        assert(isempty(acc), 'acceleration data not supported with trust-region algorithm');
        fprintf('   solving with fminunc trust-region algorithm\n');
        % solve with fminunc trust-region algorithm, using exact Hessian-vector products
        hessian         = @(Hinfo, v) obj.dataObjectiveHessianProduct(Hinfo, v);
        fminunc_opts    = optimoptions('fminunc', ...
            'Algorithm', 'trust-region', ...
            'SpecifyObjectiveGradient', true, ...
            'HessianMultiplyFcn', hessian, ...
            'SubproblemAlgorithm', 'cg', ...
            'MaxPCGIter', options.MaxPCGIter, ...
            'MaxIterations', options.MaxIterations, ...
            'MaxFunctionEvaluations', options.MaxIterations*3, ...
            'OptimalityTolerance', options.pgtol, ...
            'StepTolerance', options.pgtol, ...
            'Display', 'iter');
        [normweights, res1, exitflag, output] = fminunc(objective, normweights(:), fminunc_opts);
        fprintf('   fminunc exited with flag %d\n', exitflag);
        fprintf('   final residual:  %10.3g\n', res1);
        disp(output);
    elseif strcmpi(options.Algorithm, 'none')
        % pass
    else
        error('unknown optimization algorithm %s', options.Algorithm);
    end

    %% convert back from normalised, real-valued format
    normweights         = normweights .* scale;% undo preconditioner
    weights             = obj.toProcessWeights(normweights);
    
    %% store weights in ensemble
    out.ensemble        = struct();
    out.ensemble.size   = 1; % one realisation only: the mean
    out.ensemble.weights= weights;
    out.ensemble.meanWeights= weights;
    out.ensemble.input  = struct('pos', pos, 'vel', vel, 'acc', acc);

    %% evaluate solution on query points
    fprintf('   evaluating solution at %d query points ...', Q);
    tic;
    out.velocity        = obj.designMatrixProduct(weights, query);
    out.uncertainty     = nan([3 Q]);
    fprintf('took %0.2fs\n', toc);
end