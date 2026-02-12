function out = predictMLE(obj, query, pos, vel, acc, options)
    % interpolate data (pos,vel) at query points query
    % using Gaussian process regression
    %
    % we use an approximate method to generate the maximum likelihood
    % estimate via gradient descent
    %
    % BaseGP does not define the dataObjective, evaluateWeightsAt or 
    % weightVector methods, so this method must be implemented in a subclass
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
        options.n_sigma (1,1) double {mustBePositive} = 4
        options.pgtol   (1,1) double {mustBePositive} = 1e-6
        options.m       (1,1) double {mustBePositive,mustBeInteger} = 10 % number of vectors for LBFGS-B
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
    vel         = obj.reynolds(pos, vel); 

    %% construct initial guess based on a subset of the data
    tic;
    P0          = min(P, options.Pmax); % limit initial guess
    i0          = randperm(P, P0); % choose Psubset particles at random
    vel0        = vel(:, i0); 
    pos0        = pos(:, i0);

    ksize       = 3*P0;
    fprintf('   constructing %d x %d covariance kernel from %d/%d data points\n', ksize*[1 1], P0, P);
    yvec        = vel0(:);  % flatten with component as fastest increasing
    
    Kyy         = obj.covarianceTensor(pos0,pos0,'Approximate',false,'Matrix',true);   % [3*P0 3*P0]
    % add noise
    Knoise      = speye(ksize)* obj.noiseVariance;
    Kyy         = Kyy + Knoise;
    % ensure real and symmetric
    Kyy         = 1/2*real(Kyy + Kyy');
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
    if flag == 0
        fprintf('   cholesky decomposition was successful\n');
        tic;
        % solve L*L' x = y
        % inv(L') inv(L) L L' x = y
        % 
        ywhite          = (Kyy_chol') \ (Kyy_chol \ yvec);
        fprintf('   solution of K\\y took %0.2fs, err=%g\n', toc, norm(Kyy*ywhite-yvec,'fro'));
    else
        fprintf('   choleksky decomposition failed, repairing kernel with Nystrom method\n');
        fprintf('   solving for %d eigenvalues ... ', ksize);
        t_eig               = tic;
        [Uyy,Kyy_eigs]      = eig(Kyy);
        energy_frac         = 0.9999;% aim to recover 99.99% of signal energy
        n_modes             = find(cumsum(Kyy_eigs)>Kyy_trace*energy_frac, 1, 'first');

        fprintf('      max eig:   %f\n', max(Kyy_eigs));
        fprintf('      min eig:   %f\n', min(Kyy_eigs));
        fprintf('      avg noise: %g\n', obj.noiseVariance);
        fprintf('      %6d / %6d eigs > 0\n', nnz(Kyy_eigs>0), numel(Kyy_eigs));
        fprintf('      %6d / %6d eigs > %g\n',nnz(Kyy_eigs>obj.noiseVariance), numel(Kyy_eigs), obj.noiseVariance);
        fprintf('      took %0.1f s\n', toc(t_eig));

        %% report on repair
        K_total_energy      = sum(Kyy_eigs);% represents energy of underlying signal
        K_truncated_energy  = sum(Kyy_eigs(1:n_modes));% represents energy contained in truncated signal
        K_norm              = sum(Kyy_eigs.^2);% frobenius norm of K
        K_error_norm        = sum(Kyy_eigs(n_modes+1:end).^2);% frobenius norm of residual
        fprintf('   reconstructing, %d/%d modes\n', n_modes, ksize);
        fprintf('      |Kyy|         = %g\n', sum(Kyy_eigs.^2));
        fprintf('      |Kyy - Kyy+|  = %g = %5.2f%%\n', K_error_norm, K_error_norm/K_norm*100);
        fprintf('      tr(Kyy )      = %g\n', K_total_energy);
        fprintf('      tr(Kyy+)      = %g\n', K_truncated_energy);
        fprintf('      %0.2f%% of energy captured\n', K_truncated_energy/K_total_energy*100);

        %% solve 
        tic;
        fprintf('   solving for whitened event\n');
        Sigma_vec           = Kyy_eigs(1:n_modes);
        Uyy                 = Uyy(:,1:n_modes);
        Sigma               = diag(sparse(Sigma_vec));
        assert(all(Sigma_vec>0), 'event variance must be positive');
        % evaluate whitened event by projecting onto POD mode and
        % normalising by standard deviation
        ywhite              = sqrt(Sigma) \ (Uyy' * yvec);
        % avoid numerical errors by limiting extreme events
        fprintf('      POD coefficient rms = %g\n', rms(ywhite));
        fprintf('      POD coefficient max = %g\n', max(abs(ywhite)));
        ywhite              = max(-n_sigma, min(n_sigma, ywhite));
        n_clipped           = nnz(ywhite == -n_sigma | ywhite == n_sigma);
        fprintf('      clipped %d coefficients at %0.1f sigma, %0.2f%% below threshold\n', ...
            n_clipped, n_sigma, (1-n_clipped/n_modes)*100);
        % solve Kyy*event_white = event
        ywhite              = Uyy  * (sqrt(Sigma) \ ywhite);
        fprintf('   solution took %0.1f s\n', toc);
        clear Uyy
    end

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

    %% get weights for solution
    fprintf('   solving for initial weights...\n');
    tic;
    [~,weights]     = obj.covarianceInnerProduct(zeros(3,0), pos0, reshape(ywhite, [3 P0]));
    n_weights       = numel(weights);
    weightsize      = size(weights);
    
    %% normalise weights
    normweights     = obj.toNormalisedWeights(weights);

    fprintf('      # weights : %d\n', n_weights);
    fprintf('      rms weight: %g\n', rms(normweights));
    fprintf('      max weight: %g\n', max(abs(normweights)));
    fprintf('      took %0.2f s\n', toc);

    %% refine solution using gradient descent
    fprintf('   solving iteratively with BFGS\n');
    
    % solve with BFGS
    BFGSopts        = struct();
    BFGSopts.x0     = normweights(:);% initial condition
    BFGSopts.maxIts = options.MaxIterations;% maximum number of iterations 
    BFGSopts.pgtol  = options.pgtol;% tolerance for convergence
    BFGSopts.factr  = 1e1;  % see lbfgsb source code. "1e1 for high accuracy"
    BFGSopts.m      = options.m;% Number of limited-memory vectors to use in the algorithm
    % objective function
    objective       = @(X) obj.dataObjective(X, pos, vel, acc);
    % invoke solver
    % bound weights by maximum number of standard deviations away from mean
    lb              =-ones(n_weights,1)*options.n_sigma;
    ub              = ones(n_weights,1)*options.n_sigma;
    [normweights,res1,info]= lbfgsb(objective, lb, ub, BFGSopts);
    fprintf('final residual:  %10.3g\n', res1);
    disp(info);

    %% convert back from normalised, real-valued format
    weights             = obj.toProcessWeights(normweights);
    
    %% evaluate solution on query points
    fprintf('   evaluating solution at %d query points ...', Q);
    tic;
    out.velocity        = obj.designMatrixProduct(weights, query);;
    out.uncertainty     = nan([3 Q]);
    fprintf('took %0.2fs\n', toc);
end