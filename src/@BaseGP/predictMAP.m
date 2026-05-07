function out = predictMAP(obj, query, pos, vel, acc, options)
    % interpolate data (pos,vel) at query points query
    % using Gaussian process regression
    %
    % we use an approximate method to generate the maximum a posteriori 
    % estimate of the flow field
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
    %   Pmax        (1,1)   maximum number of points for initial guess
    %   MaxIterations    (1,1)   maximum number of iterations for solver
    %   pgtol       (1,1)   tolerance on gradient for termination
    %   n_stdev     (1,1)   bound on normalised weights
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
        options.Pmax    (1,1) double {mustBePositive,mustBeInteger} = 5000 % 
        options.MaxIterations(1,1) double {mustBePositive,mustBeInteger} = 200
        options.MAPAlgorithm (1,1) string {mustBeMember(options.MAPAlgorithm, ["LBFGS","ADAM","quasi-newton","trust-region","none"])} = "quasi-newton"
        options.pgtol   (1,1) double {mustBePositive} = 1e-6
        options.m       (1,1) double {mustBePositive,mustBeInteger} = 10 % number of vectors for LBFGS-B, choose 5-20
        options.MaxPCGIter (1,1) double {mustBePositive,mustBeInteger} = 5 % maximum number of iterations for conjugate gradient solver for Hessian-vector products
        options.InitialCondition double = []; % optional initial condition for solver, should be of size compatible with number of weights
        options.EnsembleUncertaninty (1,1) logical = false; % compute uncertainty from ensemble
        options.EnsembleSize (1,1) double {mustBePositive,mustBeInteger} = 1; % number of ensemble members to generate for uncertainty quantification
        options.EnsembleTraining (1,1) logical = false; % update training data with conditional ensemble
        options.Ensemble (1,1) logical = false; % store ensemble members in output structure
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
    out.pos0            = zeros(3,0);

    %% subtract mean flow with Reynolds decomposition
    [u_prime, u_mean]   = obj.reynolds(pos, vel); 

    %% construct initial guess based on a subset of the data
    if isempty(options.InitialCondition)
        fprintf('   constructing initial guess\n');
        tic;
        P0          = min(P, options.Pmax); % limit initial guess
        i0          = randperm(P, P0); % choose Psubset particles at random
        u_prime0    = u_prime(:, i0); 
        pos0        = pos(:, i0);
        out.pos0    = pos0;

        ksize       = 3*P0;
        fprintf('   constructing %d x %d covariance kernel from %d/%d data points\n', ksize*[1 1], P0, P);
        yvec        = u_prime0(:);  % flatten with component as fastest increasing
        
        % evaluate kernel and noise
        [Kyy,Knoise]= obj.inputKernel(pos0, 'Approximate', false); % [3*P0 3*P0]
        Kyy_trace   = trace(Kyy);
        % evaluate noise to signal ratio
        NSR         = ksize*obj.noiseVariance / Kyy_trace;

        fprintf('   model noise   is %g\n', obj.noiseVariance);
        fprintf('   signal energy is %g\n', Kyy_trace);
        fprintf('   signal to noise  %0.1f dB\n', -10*log10(NSR));
        fprintf('   took %0.3f s\n', toc);

        %% attempt to solve with cholesky decompositoin
        fprintf('   solving for whitened observation\n');
        tic;
        [Kyy_chol,flag] = chol(Kyy, 'lower');
        fprintf('   cholesky decomposition took %0.3fs\n', toc);
        if flag ~= 0
            error('cholesky decomposition failed, matrix is not positive definite');
        end
        fprintf('   cholesky decomposition was successful\n');
        tic;
        % solve L*L' x = y
        % inv(L') inv(L) L L' x = y
        % 
        ywhite          = (Kyy_chol') \ (Kyy_chol \ yvec);
        fprintf('   solution of K\\y took %0.2fs, err=%g\n', toc, norm(Kyy*ywhite-yvec,'fro'));
        clear Kyy_chol; % free memory

        %% estimate signal without noise
        fprintf('   evaluating measument noise...\n');
        y_interp        = (Kyy - Knoise)*ywhite;
        y_noise         = yvec - y_interp;
        y_norm          = mean(y_interp.^2);
        noise_norm      = mean(y_noise.^2);
        SNR             = y_norm/noise_norm;
        out.vel_noise   = reshape(y_noise, [3 P0]);
        out.vel_noise_var= noise_norm;
        fprintf('      mean square signal: %g\n', y_norm);
        fprintf('      mean square noise:  %g\n', noise_norm);
        fprintf('      model noise:        %g\n', obj.noiseVariance);
        fprintf('      estimated SNR:      %.1f dB\n', 10*log10(SNR));
        clear Kyy; % free memory

        %% get weights for solution
        fprintf('   solving for initial weights...\n');
        tic;
        if options.Pmax == 1 
            % hack for zero initial guess
            weights     = obj.meanWeights;
        else
            [~,weights] = obj.covarianceInnerProduct(zeros(3,0), pos0, reshape(ywhite, [3 P0]));
            weights     = weights + obj.meanWeights; % account for mean
        end
        fprintf('   initial guess took %0.2fs\n', toc);
    else
        fprintf('   using user-provided initial condition\n');
        weights     = options.InitialCondition;
    end

    %% size of weight vector
    n_weights       = numel(weights);
    weightsize      = size(weights);
    
    %% normalise weights
    normweights     = obj.toVectorWeights(weights, 'Normalised', true);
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

    %% refine solution using gradient descent
    if strcmpi(options.MAPAlgorithm, "ADAM")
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
    elseif strcmpi(options.MAPAlgorithm, "LBFGS")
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
    elseif strcmpi(options.MAPAlgorithm, 'quasi-newton')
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
    elseif strcmpi(options.MAPAlgorithm, 'trust-region')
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
    elseif strcmpi(options.MAPAlgorithm, 'none')
        % pass
    else
        error('unknown optimization algorithm %s', options.MAPAlgorithm);
    end

    %% convert back from normalised, real-valued format
    normweights         = normweights .* scale;% undo preconditioner
    weights             = obj.toTensorWeights(normweights, 'Normalised', true);
    
    %% store weights in ensemble
    out.ensemble        = struct();
    out.ensemble.size   = options.EnsembleSize; % one realisation only: the mean
    out.ensemble.weights= []; % leave empty for now, as these can be very large. store mean weights in separate field;
    out.ensemble.meanWeights= weights;
    out.ensemble.input  = struct('pos', pos, 'vel', vel, 'acc', acc);

    %% evaluate solution on query points
    fprintf('   evaluating solution at %d query points ...', Q);
    tic;
    out.velocity        = obj.designMatrixProduct(weights, query);
    out.uncertainty     = nan([3 Q]);
    fprintf('took %0.2fs\n', toc);

    %% compute uncertainty if requested
    GenerateEnsemble = options.EnsembleUncertaninty || options.EnsembleTraining || options.Ensemble;
    GenerateEnsemble = GenerateEnsemble && options.EnsembleSize > 1;
    if ~GenerateEnsemble
        return;
    end

    %% generate ensemble of conditional paths
    % use Matheron update rule to generate ensemble of paths conditioned on the data
    % the solution of K\y is approximated using the MAP objective
    fprintf('   generating ensemble of %d conditional paths ...\n', options.EnsembleSize);
    out.ensemble.weights= nan(size(weights)); % preallocate
    out.uncertainty     = zeros([3 Q]); % initialise uncertainty
    for p = 1 : options.EnsembleSize
        %% generate a random path and condition on the data using the Matheron update rule
        t_path          = tic;
        % generate a random realisation of the process weights
        w_path_norm     = randn(size(normweights));
        w_path          = obj.toTensorWeights(w_path_norm, 'Normalised', true);
        % evaluate path at the input points
        vel_path        = obj.designMatrixProduct(w_path, pos);
        % add noise to the path to generate a realisation of the data
        vel_path_noisy  = vel_path + diag(sqrt(obj.noiseVariance))*randn(size(vel_path));
        % look at change in path
        % the expected value of this change is
        % E[vel_delta] = E[vel - vel_path_noisy + u_mean] 
        %              = E[vel] - E[vel_path_noisy] + E[vel]
        %              = E[vel]
        vel_delta       = vel - vel_path_noisy + u_mean;
        % solve for weights corresponding to the change in path
        fprintf('   path %d of %d ...\n', p, options.EnsembleSize);
        % solve with fminunc
        fminunc_opts    = optimoptions('fminunc', ...
            'Algorithm', 'quasi-newton', ...
            'HessianApproximation', {'lbfgs',options.m}, ...
            'SpecifyObjectiveGradient', true, ...
            'MaxIterations', options.MaxIterations, ...
            'MaxFunctionEvaluations', options.MaxIterations*3, ...
            'OptimalityTolerance', options.pgtol, ...
            'StepTolerance', options.pgtol, ...
            'Display', 'final');
        % objective function, no acceleration data, no preconditioner
        objective       = @(X) obj.dataObjective(X, pos, vel_delta);

        [w_delta_norm, res1, exitflag, output] = fminunc(objective, normweights-w_path_norm, fminunc_opts);
        w_path_norm     = w_path_norm + w_delta_norm;
        w_path          = obj.toTensorWeights(w_path_norm, 'Normalised', true);
        fprintf('   took %0.2fs, flag %d, residual %10.3g\n', toc(t_path), exitflag, res1);

        %% optionally, compute uncertainty from ensemble
        if options.EnsembleUncertaninty
            % evaluate solution at query points
            vel_ensemble    = obj.designMatrixProduct(w_path, query);
            % update uncertainty with ensemble variance
            out.uncertainty = out.uncertainty + (vel_ensemble - out.velocity).^2 / options.EnsembleSize;
        end

        %% optionally, store ensemble members in output structure
        if options.Ensemble || options.EnsembleTraining
            out.ensemble.weights(:,p,:,:,:) = w_path;
        end
    end

    %% if requested, update training data with conditional ensemble
    if options.EnsembleTraining
        obj.addEnsembleTrainingData(ensemble)
    end
end