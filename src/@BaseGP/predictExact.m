function out = predictExact(obj, query, pos, vel, acc, options)
    % predict data (xm,um,tau(m)) at query points (xn,tau(n))
    % using exact Gaussian process regression
    %
    % Input:
    %   query       (:,Q)   spatial(&temporal) coordinates of Q query points
    %   pos         (:,P)   spatial(&temporal) coordinates of P input points 
    %   vel         (3,P)   velocity sampled at each of P input points
    %   acc         (3,P)   acceleration sampled at each of P input points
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
        options.Normalised          (1,1) = false;  % use normalised weights
        options.Ensemble            (1,1) = false;  % generate and save ensemble of realisations at query points
        options.EnsembleWeights     (1,1) = false;  % generate and save ensemble of realisations of the process weights
        options.EnsembleSize        (1,1) = obj.ensembleSize; % number of realisations to generate
        options.EnsembleTraining    (1,1) = false;  % update training data with conditional ensemble
        options.EnsembleUncertainty (1,1) = false;  % compute uncertainty from ensemble
        options.EnsembleDatastore   (1,:) = [];     % path to datastore for storing ensemble realisations as tall array
        options.EnsembleKalman      (1,1) = false;  % use Kalman update to incorporate acceleration information
        options.Robust              (1,1) = false;  % use robust estimation using leave-one-out cross-validation
        options.RobustThreshold     (1,1) = 4;      % z-score threshold for outlier detection using LOO-CV
        options.MaxInputSize        = [];     % not used
        options.PartitionMethod     = [];     % not used
    end
    P                   = size(pos,2);
    Q                   = size(query,2);
    % check whether uncertainty is duplicated
    if(options.EnsembleUncertainty && options.Uncertainty)
        warning('EnsembleUncertainty is redundant when Uncertainty is also requested');
        options.EnsembleUncertainty = false;
    end
    UseAcceleration     = ~isempty(acc);
    if UseAcceleration
        assert(size(acc,2) == P, 'acc must contain the same number of inputs as pos');
    end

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
    if UseAcceleration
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
    [K_input, K_input_noise] = obj.inputKernel(pos, 'Approximate', options.ApproximateKernel);
    % report
    fprintf('      |K| = %g\n', norm(K_input, 'fro'));
    fprintf('      took %0.1f s\n', toc);

    %% attempt cholesky decomposition
    tic;
    fprintf('   performing cholesky decomposition...\n');
    [L_K,cholesky_pivot] = chol(K_input, 'lower');
    fprintf('      cholesky decomposition took %0.2f s\n', toc);
    if cholesky_pivot ~= 0
        error('cholesky decomposition failed, kernel is not positive definite');
    end

    % solve for K\y using Cholesky decomposition
    % K_yy = L_K * L_K'
    % K_yy^-1 = inv(L_K') * inv(L_K)
    % y_white = L_K' \ (L_K \ y_vec)
    tic;
    input_white     = L_K' \ (L_K \ input_vec(:));
    fprintf('   K\\y took %0.1f s\n', toc);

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

    %% robust fitting using subset of input data
    if options.Robust
        %% do leave-one-out cross-validation
        fprintf('   performing leave-one-out cross-validation for outlier detection...\n');
        diag_K_inv      = L_K\speye(inputsize);
        diag_K_inv      = sum(diag_K_inv.^2, 2); % diagonal of K^-1
        % equations 5.12 from Rasmussen 
        loocv_mean      = input_vec - input_white ./ diag_K_inv;
        loocv_var       = 1 ./ diag_K_inv;
        % compute z-score from leave-one-out cross-validation
        loocv_zscore    = (input_vec - loocv_mean) ./ sqrt(loocv_var);
        % identify outliers
        loocv_outlier   = abs(loocv_zscore) > options.RobustThreshold;
        n_outlier       = nnz(loocv_outlier);
        fprintf('      mean-square z-score:%g\n', mean(loocv_zscore.^2));
        fprintf('      %d inputs were outside |z| > %0.2f\n', n_outlier, options.RobustThreshold);

        b_outlier       = any(reshape(loocv_outlier, 3, []), 1);
        b_keep          = ~b_outlier;
        if any(b_outlier)
            fprintf('   rejected %d inputs, performing regression to remaining %d inputs\n', nnz(b_outlier), nnz(b_keep));
            % reject outliers and re-run regression
            pos         = pos(:,b_keep);
            vel         = vel(:,b_keep);
            if UseAcceleration
                acc     = acc(:,b_keep);
            end
            new_options = options;
            new_options.Robust = false; % avoid infinite loop of robust regression
            new_options  = namedargs2cell(new_options);
            out         = obj.predictExact(query, pos, vel, acc, ...
                new_options{:});
            out.outlier  = b_outlier;
            return
        end
    end

    %% reconstruct flow at query points
    if isa(obj, 'IsotropicGP')
        %% add mean flow field
        fprintf('   reconstructing mean flow ... ');
        tic;
        uq_bar         = obj.meanFlow(query);
        fprintf('took %0.1f s\n', toc);

        %% reconstruct features at query points xq from whitened event
        fprintf('   reconstructing turbulent fluctuation ... ');
        tic;
        % evaluate in ordinary GPR case
        uquery          = obj.covarianceInnerProduct(...
            query, ...
            pos, reshape(input_white, 3, []), ...
            'Approximate', true);
        uquery          = reshape(uquery, [3 Q]);
        % add mean flow
        out.velocity    = uquery + uq_bar;
        % create ensemble structure with empty weights
        out.ensemble.size=0;
        out.ensemble.meanWeights = [];
        out.ensemble.weights = [];
        out.ensemble.input = struct('pos', pos, 'vel', vel, 'acc', acc);
        fprintf('took %0.1f s\n', toc);
    else
        %% evaluate conditional mean weights
        % create ensemble structure with empty weights
        out.ensemble.Normalised=options.Normalised;
        out.ensemble.size   = options.EnsembleSize;
        out.ensemble.weights = [];
        out.ensemble.input  = struct('pos', pos, 'vel', vel, 'acc', acc);
        % ensemble of size zero generates only mean weights
        fprintf('   evaluating mean weights ... ');
        tic;
        [~, out.ensemble.meanWeights] = obj.covarianceInnerProduct(...
            zeros(3,0), pos, reshape(input_white, 3, []));
        % add unconditional mean to get conditional mean
        out.ensemble.meanWeights= out.ensemble.meanWeights + obj.meanWeights; 
        out.velocity            = obj.designMatrixProduct(out.ensemble.meanWeights, query);% 3,Q,1
        meanTensorWeights       = out.ensemble.meanWeights;
        out.ensemble.meanWeights= obj.toVectorWeights(out.ensemble.meanWeights, 'Normalised', options.Normalised);
        out.ensemble.varWeights = zeros(size(out.ensemble.meanWeights));
        fprintf('took %0.1f s\n', toc);

        %% generate ensemble of realisations of the process weights
        fprintf('   generating %d realisations of process weights...\n', options.EnsembleSize);
        t_ens       = tic;
        
        % minimise redundant calculations by passing in cholesky factor of input covariance
        % avoid storing the ensemble in memory if it is not requested as an output
        if options.EnsembleWeights
            weightsize    = size(out.ensemble.meanWeights);
            weightsize(2) = options.EnsembleSize;
            out.ensemble.weights = zeros(weightsize);
        end
        % initialise ensemble of outputs if requested
        if options.Ensemble
            out.ensemble.output = zeros([size(query) options.EnsembleSize]);
        end
        % initialise uncertainty 
        if options.EnsembleUncertainty
            out.uncertainty = zeros(size(query));
        end
        % initialise Kalman filter targets
        if options.EnsembleKalman
            out.ensemble.acc = zeros([size(acc), options.EnsembleSize]);
        end
        % generate each realisation sequentially to avoid memory issues
        for p = 1 : options.EnsembleSize
            %% generate a single realisation of the process weights
            % optionally, update training data with this realisation for Expectation-Maximisation routine
            ensemble = obj.generateEnsemble(pos, vel, 1, ...
                'CholeskyFactor', L_K, ...
                'Normalised', options.Normalised, ...
                'MeanTensorWeights', meanTensorWeights, ...
                'Seed', p, ...
                'Training', options.EnsembleTraining);

            %% compupute variance of weights
            out.ensemble.varWeights = out.ensemble.varWeights ...
                + (ensemble.weights - out.ensemble.meanWeights).^2 / options.EnsembleSize;

            %% optionally, evaluate contribution to velocity uncertainty
            if options.EnsembleUncertainty || options.Ensemble
                u_tensor        = obj.toTensorWeights(ensemble.weights, 'Normalised', options.Normalised);
                u_field         = obj.designMatrixProduct(u_tensor, query);% 3,Q,1
                u_prime         = u_field - out.velocity;
                out.uncertainty = out.uncertainty + u_prime.^2 / options.EnsembleSize;
                if options.Ensemble
                    out.ensemble.output(:,:,p) = u_field;
                end
            end

            %% optionally, compute acceleration field for Kalman update
            if options.EnsembleKalman
                out.ensemble.acc(:,:,p) = obj.acceleration(ensemble.weights, pos);
            end

            %% optionally, save ensemble of weights
            if options.EnsembleWeights || options.EnsembleKalman
                out.ensemble.weights(:,p) = ensemble.weights;
            end
            fprintf('.');
        end 
        fprintf('\n');
        fprintf('   ensemble generation took %0.1f s\n', toc(t_ens));

        %% optionally, refine prediction using ensemble Kalman update
        if options.EnsembleKalman
            error('not implemented yet');
            %% apply Kalman update to each realisation of the weights 
            KalmanGain      = obj.predictKalman(pos, acc, out.ensemble.acc, obj.accNoiseVariance);
            KalmanWeights   = 0;

            %% update mean prediction using Kalman weights
            % use previously generated ensemble of weights
            out.ensemble.meanWeights = 0;
            for p = 1 : options.EnsembleSize
                if options.EnsembleWeights
                    weights = out.ensemble.weights(:,p);
                else
                    %% regenerate a single realisation of the process weights
                    ensemble = obj.generateEnsemble(pos, vel, 1, ...
                        'CholeskyFactor', L_K, 'Normalised', options.Normalised, 'Seed', p);
                    weights = ensemble.weights;
                end
                out.ensemble.meanWeights = out.ensemble.meanWeights + ...
                    mean(KalmanGain(:,p)) * out.ensemble.weights(:,p);            
            end
            out.ensemble.meanWeights = mean(out.ensemble.weights, 2); % update mean weights from ensemble
            out.velocity            = obj.designMatrixProduct(out.ensemble.meanWeights, query);% 3,Q,1
        end
    end

    %% optionally, evaluate uncertainty
    if options.Uncertainty
        fprintf('   evaluating GPR uncertainty... ');
        t_uncert    = tic;
        u_var       = obj.predictUncertainty(query, pos, inv(L_K));
        fprintf('took %0.1f s\n', toc(t_uncert));
        out.uncertainty = u_var;
    end

    