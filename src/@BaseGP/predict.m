function out = predict(obj, query, pos, vel, acc, options)
    % predict data (xm,um,tau(m)) at query points (xn,tau(n))
    % using Gaussian process regression
    %
    % Input:
    %   query       (:,Q)   spatial(&temporal) coordinates of Q query points
    %   pos         (:,P)   spatial(&temporal) coordinates of P input points 
    %   vel         (3,P)   velocity sampled at each of P input points
    %   acc         (:,P)   acceleration sampled at each of P input points
    % Optional named parameters
    %   Robust          (1,1)   flag whether to use outlier rejection for robust regression
    %   RobustThreshold (1,1)   sigma-threshold at which to clip POD coefficients
    %   Uncertainty     (1,1)   flag to compute uncertainy
    %   EnsembleTraining(1,1)   flag to update training data
    %   EnsembleSize    (1,1)   number of realisations to generate if requested
    %   GenerateEnsemble (1,1)  flag to generate ensemble of realisations of the process weights
    % Output:
    %   a structure containing the following fields
    %   velocity    (3,Q)   GPR prediction of feature data at Q query points
    %   uncertainty (3,Q)   uncertainty in reconstruction, if requested
    %   vel_noise   (1,P)   array with estimate of noise on each measured velocity input
    %   vel_noise_var (1,1) mean square noise estimate in velocity input
    %   outlier     (1,P)   array with flag indicating outliers
    %   options     (1,1)   structure containing summary of optional input arguments
    %   ensemble   (1,1)    structure containing ensemble of realisations of the process weights, if requested
    arguments
        obj         (1,1)   BaseGP
        query       (:,:)   double
        pos         (:,:)   double
        vel         (:,:)   double
        acc         (:,:)   double = [] % optional acceleration input
        options.ApproximateKernel   (1,1) = false;  % use approximate method to evaluate input kernel
        options.Uncertainty         (1,1) = false;  % compute uncertainty
        options.GenerateEnsemble    (1,1) = false;  % generate ensemble of realisations of the process weights
        options.EnsembleSize        (1,1) = obj.ensembleSize; % number of realisations to generate
        options.EnsembleTraining    (1,1) = false;  % update training data with conditional ensemble
        options.EnsembleUncertainty (1,1) = false;  % compute uncertainty from ensemble
        options.Robust              (1,1) = false;  % use robust estimation using leave-one-out cross-validation
        options.RobustThreshold     (1,1) = 4;      % z-score threshold for outlier detection using LOO-CV
        options.KernelThreshold     (1,1) = inf;    % threshold for maximum z-score of whitened input
    end
    P                   = size(pos,2);
    Q                   = size(query,2);
    % check input dimensions are consistent
    assert(size(pos  ,1) == obj.inputDimension, 'pos must be %d x P', obj.inputDimension);
    assert(size(query,1) == obj.inputDimension, 'query must be %d x Q', obj.inputDimension);
    % particle cloud data must be right size
    assert(size(vel,1) == obj.spatialDimension, 'vel must be %d x P', obj.spatialDimension);
    assert(size(vel,2) == P, 'vel must contain the same number of inputs as pos');
    % check whether acceleration data should be used for regression
    options.UseAcceleration = ~isempty(acc);
    if options.UseAcceleration
        assert(size(acc,1) == obj.spatialDimension, 'acc must be %d x P', obj.spatialDimension);
        assert(size(acc,2) == P, 'acc must contain the same number of inputs as pos');
    end
    % check whether uncertainty is duplicated
    if(options.EnsembleUncertainty && options.Uncertainty)
        warning('EnsembleUncertainty is redundant when Uncertainty is also requested');
        options.EnsembleUncertainty = false;
    end

    %% determine whether ensemble will be needed
    % We need to generate an ensemble of realisations of the process weights if:
    % if the user has requested it
    % 1) for output
    % 2) to update the training data
    % 3) to compute uncertainty from the ensemble
    % 4) to use acceleration data for regression via ensemble Kalman update
    options.GenerateEnsemble = ...
            options.GenerateEnsemble ...
        ||  options.EnsembleTraining ...
        || options.EnsembleUncertainty ...
        || options.UseAcceleration;
    
    %% initialise output structure
    out                 = struct();
    out.options         = options; % record of options
    out.position        = query;
    out.velocity        = nan(size(query));
    out.uncertainty     = nan(size(query));
    out.vel_noise       = zeros(size(vel)); % estimated noise in input
    out.vel_noise_var   = 0;  % variance of error in input
    out.outlier         = false(1,P); % flag indicating outliers
    out.ensemble        = struct(); % empty struct for now

    %% sort input
    % this accelerates calculations for channel flow model
    [~,order]           = sort(pos(1,:));
    pos                 = pos(:,order);
    vel                 = vel(:,order);
    if options.UseAcceleration
        acc             = acc(:,order);
    end
    %% evaluate velocity fluctuation relative to mean
    [uprime,vel_mean]   = obj.reynolds(pos, vel);
    % save as input vector
    input_vec           = uprime(:);
    inputsize           = numel(input_vec);

    %% evaluate covariance of input 
    fprintf('   evaluating %d x %d input covariance\n', inputsize*[1 1]);
    tic;
    K_input             = obj.covarianceTensor(pos, pos, 'Approximate', options.ApproximateKernel);
    K_input             = reshape(K_input, [inputsize inputsize]);
    % ensure symmetric 
    K_input             = 1/2 * (K_input + K_input.');

    %% add noise contribution on diagonal
    % add spatially uniform noise contribution to diagonal
    if isscalar(obj.noiseVariance)
        % isotropic noise
        K_input_noise   = speye(inputsize) * obj.noiseVariance;
    else
        % anisotropic noise
        assert(numel(obj.noiseVariance) == 3, 'expected length(noise)==3');
        K_input_noise   = kron(speye(inputsize/3), diag(sparse(obj.noiseVariance)));
    end
    % add noise contribution to diagonal
    K_input             = K_input + K_input_noise;

    %% report
    fprintf('      |K| = %g\n', norm(K_input, 'fro'));
    fprintf('      took %0.1f s\n', toc);

    %% attempt cholesky decomposition
    tic;
    fprintf('   performing cholesky decomposition...\n');
    [L_K,cholesky_pivot] = chol(K_input, 'lower');
    fprintf('      cholesky decomposition took %0.2f s\n', toc);

    %% evaluate whitened event
    if cholesky_pivot ~= 0
        %% ensure positive definite condition
        % matrix is not definite, truncate to retain only 99.99% of signal
        % energy
        tic;
        fprintf('   cholesky decomposition failed. repairing kernel. \n')
        fprintf('   solving for eigenvalues...\n');% ensure symmetric correlation matrix
        
        %% find eigenvalues, sorted in descending magnitude
        trK                 = trace(K_input);
        [K_U,K_eigs]        = eig(K_input);
        [K_eigs,order]      = sort(real(diag(K_eigs)), 'descend');
        K_U                 = K_U(:,order);
    
        fprintf('      max eig:   %f\n', max(K_eigs));
        fprintf('      min eig:   %f\n', min(K_eigs));
        fprintf('      avg noise: %g\n', mean(obj.noiseVariance));
        fprintf('      %6d / %6d eigs > 0\n', nnz(K_eigs>0), numel(K_eigs));
        fprintf('      %6d / %6d eigs > %g\n', ...
            nnz(K_eigs>min(obj.noiseVariance)), ...
            numel(K_eigs), min(obj.noiseVariance));
        fprintf('      took %0.1f s\n', toc);

        %% solve using truncated modes
        energy_frac     = 0.9999;% aim to recover 99.99% of signal energy
        n_modes         = find(cumsum(K_eigs)>trK*energy_frac, 1, 'first');
        if isempty(n_modes)
            n_modes     = inputsize;
        end

        K_total_energy     = sum(K_eigs);% represents energy of underlying signal
        EE_truncated_energy = sum(K_eigs(1:n_modes));% represents energy contained in truncated signal
        EE_norm             = sum(K_eigs.^2);% frobenius norm of EE
        EE_error_norm       = sum(K_eigs(n_modes+1:end).^2);% frobenius norm of residual
        fprintf('   reconstructing, %d/%d modes\n', n_modes, inputsize);
        fprintf('      |EE| = %g\n', sum(K_eigs.^2));
        fprintf('      |EE - EE+| = %g = %5.2f%%\n', EE_error_norm, EE_error_norm/EE_norm*100);
        fprintf('      tr(EE ) = %g\n', K_total_energy);
        fprintf('      tr(EE+) = %g\n', EE_truncated_energy);
        fprintf('      %0.2f%% of energy captured\n', EE_truncated_energy/K_total_energy*100);
        
        % solve for approximate kernel inverse
        K_Sigma_vec     = K_eigs(1:n_modes);
        K_U             = K_U(:,1:n_modes);
        Sigma           = diag(sparse(K_Sigma_vec));
        K_inv           = K_U * (Sigma \ K_U');
        if options.Uncertainty
            % we need this matrix later for uncertainty calculation
            % K_inv = L_K_inv * L_K_inv'
            L_K_inv     = K_U * inv(sqrt(Sigma));
        end

        assert(all(K_Sigma_vec>0), 'event variance must be positive');

        % evaluate whitened event by projecting onto POD mode and
        % normalising by standard deviation
        input_white     = sqrt(Sigma) \ (K_U' * input_vec(:));
        % avoid numerical errors by limiting extreme events
        fprintf('      POD coefficient rms = %g\n', rms(input_white));
        fprintf('      POD coefficient max = %g\n', max(abs(input_white)));
        input_white     = max(-options.KernelThreshold, min(options.KernelThreshold, input_white));
        n_clipped       = nnz(input_white == -options.KernelThreshold | input_white == options.KernelThreshold);
        fprintf('      clipped %d coefficients at %0.1f sigma, %0.2f%% below threshold\n', ...
            n_clipped, options.KernelThreshold, (1-n_clipped/n_modes)*100);
        % solve EE*event_white = event
        input_white     = K_U  * (sqrt(Sigma) \ input_white);
        fprintf('   projection took %0.1f s\n', toc);
        
        fprintf('   K\\y took %0.1f s\n', toc);
    else
        tic;
        % matrix is definite, do not truncate modes
        n_modes         = inputsize;
        % solve for K_yy^-1 = L_K_inv' * L_K_inv using Cholesky decomposition
        % K_yy = L_K * L_K'
        % K_yy^-1 = inv(L_K') * inv(L_K)
        % y_white = L_K' \ (L_K \ y_vec)
        input_white     = (L_K \ input_vec(:));
        fprintf('      POD coefficient rms = %g\n', rms(input_white));
        fprintf('      POD coefficient max = %g\n', max(abs(input_white)));
        input_white     = max(-options.KernelThreshold, min(options.KernelThreshold, input_white));
        n_clipped       = nnz(input_white == -options.KernelThreshold | input_white == options.KernelThreshold);
        fprintf('      clipped %d coefficients at %0.1f sigma, %0.2f%% below threshold\n', ...
            n_clipped, options.KernelThreshold, (1-n_clipped/n_modes)*100);
        input_white     = L_K' \ input_white;
        K_inv           = L_K' \ (L_K \ eye(inputsize));

        if options.Uncertainty
            % we need this matrix later for uncertainty calculation
            % K_inv = L_K_inv * L_K_inv'
            L_K_inv     = inv(L_K)';
        end
        fprintf('   K\\y took %0.1f s\n', toc);
    end

    %% evaluate measurement noise
    fprintf('   evaluating measument noise...\n');
    % this evaluates inner product between covariance of data
    % (without noise model) and whitened event. ideally, we should have
    %   K_input*input_white = input_vec
    % but the presence of noise and clipping means this is not so
    input_exact         = K_input * input_white;
    input_interp        = input_exact - K_input_noise * input_white;
    input_noise         = input_vec - input_interp;
    input_energy        = mean(input_vec.^2);
    input_noise_energy  = mean(input_noise.^2);
    input_SNR           = input_energy/input_noise_energy;
    % reorder to cell array corresponding to input
    out.vel_noise       = mat2cell(reshape(input_noise, 3, []), 3, P);
    out.vel_noise_var   = input_noise_energy;
    fprintf('      |K K^-1 y - y|/|y|  %g %%\n', norm(input_exact-input_vec,'fro')/norm(input_vec,'fro') * 100)
    fprintf('      mean square signal: %g\n', input_energy);
    fprintf('      mean square noise:  %g\n', input_noise_energy);
    fprintf('      rms noise:          %g\n', sqrt(input_noise_energy));
    fprintf('      max noise:          %g\n', max(abs(input_noise)));
    if isscalar(obj.noiseVariance)
        fprintf('      model noise:        %g\n', obj.noiseVariance);
    else
        fprintf('      model noise:        %g %g %g\n', obj.noiseVariance);
    end
    fprintf('      estimated SNR:      %.1f dB\n', 10*log10(input_SNR));

    %% do leave-one-out cross-validation
    % equations 5.12 from Rasmussen 
    loocv_mean      = input_vec - input_white ./ diag(K_inv);
    loocv_var       = 1 ./ diag(K_inv);
    % compute z-score from leave-one-out cross-validation
    loocv_zscore    = (input_vec - loocv_mean) ./ sqrt(loocv_var);
    % identify outliers
    loocv_outlier   = abs(loocv_zscore) > options.RobustThreshold;
    n_outlier       = nnz(loocv_outlier);
    fprintf('      mean-square z-score:%g\n', mean(loocv_zscore.^2));
    fprintf('      %d inputs were outside |z| > %0.2f\n', n_outlier, options.RobustThreshold);

    %% robust fitting using subset of input data
    if options.Robust        
        b_outlier       = any(reshape(loocv_outlier, 3, []), 1);
        b_keep          = ~b_outlier;
        if any(b_outlier)
            fprintf('   rejected %d inputs, performing regression to remaining %d inputs\n', nnz(b_outlier), nnz(b_keep));
            % reject outliers and re-run regression
            pos         = pos(:,b_keep);
            vel         = vel(:,b_keep);
            if options.UseAcceleration
                acc     = acc(:,b_keep);
            end
            out         = obj.predict(query, pos, vel, acc, ...
                'ApproximateKernel', options.ApproximateKernel, ...
                'Uncertainty', options.Uncertainty, ...
                'GenerateEnsemble', options.GenerateEnsemble, 'EnsembleTraining', options.EnsembleTraining, 'EnsembleSize', options.EnsembleSize, ...
                'Robust', false, 'RobustThreshold', options.RobustThreshold, ...
                'KernelThreshold', options.KernelThreshold);
            out.outlier  = b_outlier;
            return
        end
    end

    %% optionally, generate ensemble of realisations of the process weights
    if options.GenerateEnsemble
        fprintf('   generating %d realisations of process weights...\n', options.EnsembleSize);
        t_ens       = tic;
        out.ensemble= obj.generateEnsemble(pos, vel, options.EnsembleSize, vel_mean, K_inv);
        fprintf('   took %0.1f s\n', toc(t_ens));
    end

    %% optionally, use acceleration data for regression via ensemble Kalman update
    if options.UseAcceleration
        fprintf('   updating prediction using acceleration data...\n');
        t_acc       = tic;
        % evaluate acceleration field weights from velocity field weights
        %out.ensemble.targetWeights = obj.accelerationField(out.ensemble.weights);
        out.ensemble.targets = obj.acceleration(pos, out.ensemble.weights);
        % update ensemble using acceleration data
        out.ensemble = obj.predictEnsemble(...
            pos, acc, obj.accNoiseVariance, ...
            out.ensemble);
        fprintf('   took %0.1f s\n', toc(t_acc));
    end

    %% optionally, add training data for Expectation-Maximisation routine
    if options.EnsembleTraining
        fprintf('   updating training data...\n');
        tic;
        obj.addEnsembleTrainingData(pos, vel, out.ensemble.weights, out.ensemble.meanWeights);
        fprintf('   took %0.1f s\n', toc);
    end

    %% reconstruct flow at query points
    if options.GenerateEnsemble
        % if acceleration data was used, velocity is already evaluated
        tic;
        fprintf('   reconstructing flow at %d query points ... ', Q);
        % use ensemble mean to reconstruct mean from weights
        out.velocity  = obj.designMatrixProduct(out.ensemble.meanWeights, query);
        fprintf('took %0.1f s\n', toc);
    else
        %% add mean flow field
        fprintf('   reconstructing mean flow ... ');
        tic;
        uq_bar         = obj.meanFlow(query);
        fprintf('took %0.1f s\n', toc);

        %% reconstruct features at query points xq from whitened event
        fprintf('   reconstructing turbulent fluctuation ... ');
        tic;
        % evaluate in ordinary GPR case
        [uquery,weights] = obj.covarianceInnerProduct(...
            query, ...
            pos, reshape(input_white, 3, []), ...
            'Approximate', true);
        weights         = weights + obj.meanWeights;
        uquery          = reshape(uquery, [3 Q]);
        % add mean flow
        out.velocity    = uquery + uq_bar;
        % store in ensemble of size 1
        out.ensemble.size=1;
        out.ensemble.weights = weights;
        out.ensemble.meanWeights= weights;
        out.ensemble.input = struct('pos', pos, 'vel', vel, 'acc', acc);
        fprintf('took %0.1f s\n', toc);
    end

    %% optionally, evaluate uncertainty
    if options.Uncertainty
        fprintf('   evaluating GPR uncertainty... ');
        t_uncert    = tic;
        u_var       = obj.predictUncertainty(query, pos, L_K_inv);
        fprintf('took %0.1f s\n', toc(t_uncert));
        out.uncertainty = u_var;
    elseif options.EnsembleUncertainty
        fprintf('   evaluating uncertainty from %d process realisations... ', options.EnsembleSize);
        t_uncert    = tic;
        % evaluate velocity at query points from each realisation of the weights
        U_mean      = obj.designMatrixProduct(out.ensemble.meanWeights, query);% 3,Q,1
        u_field     = obj.designMatrixProduct(out.ensemble.weights, query);% 3,Q,n_paths
        u_prime     = u_field - U_mean;
        out.uncertainty = mean(u_prime.^2, 3);
        out.ensemble.output = u_field;
        fprintf('took %0.1f s\n', toc(t_uncert));
    end