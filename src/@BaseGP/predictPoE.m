function poe = predictPoE(obj, query, pos, vel, options)
    % predict data (xm,um,tau(m)) at query points (xn,tau(n))
    % using Gaussian process regression with product of experts approximation
    %
    % Input:
    %   query       (:,Q)   spatial(&temporal) coordinates of Q query points
    %   pos         (:,P)   spatial(&temporal) coordinates of P input points 
    %   vel         (3,P)   velocity sampled at each of P input points
    % Optional named parameters
    %   Robust          (1,1)   flag whether to use outlier rejection for robust regression
    %   RobustThreshold (1,1)   sigma-threshold at which to clip POD coefficients
    %   Uncertainty     (1,1)   flag to compute uncertainy
    %   EnsembleTraining(1,1)   flag to update training data
    %   EnsembleSize    (1,1)   number of realisations to generate if requested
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
        options.ApproximateKernel   (1,1) = false;  % use approximate method to evaluate input kernel
        options.MaxInputSize        (1,1) = 1000;   % maximum number of input points to use for each expert in product of experts approximation
        options.PartitionMethod     (1,1) string = 'random'; % method for partitioning experts. 'random', 'cluster'
        options.Uncertainty         (1,1) = false;  % compute uncertainty
        options.Normalised          (1,1) = false;  % whether to normalise the weights to have zero mean and unit variance
        options.Ensemble            (1,1) = false;  % generate and save ensemble of realisations at query points
        options.EnsembleSize        (1,1) = obj.ensembleSize; % number of realisations to generate
        options.EnsembleTraining    (1,1) = false;  % update training data with conditional ensemble
        options.EnsembleUncertainty (1,1) = false;  % compute uncertainty from ensemble
        options.EnsembleDatastore   (1,:) = [];     % path to datastore for storing ensemble realisations as tall array
        options.Robust              (1,1) = false;  % use robust estimation using leave-one-out cross-validation
        options.RobustThreshold     (1,1) = 4;      % z-score threshold for outlier detection using LOO-CV
    end
    P                   = size(pos,2);
    Q                   = size(query,2);
    % check input dimensions are consistent
    assert(size(pos  ,1) == obj.inputDimension, 'pos must be %d x P', obj.inputDimension);
    assert(size(query,1) == obj.inputDimension, 'query must be %d x Q', obj.inputDimension);
    % particle cloud data must be right size
    assert(size(vel,1) == obj.spatialDimension, 'vel must be %d x P', obj.spatialDimension);
    assert(size(vel,2) == P, 'vel must contain the same number of inputs as pos');

    %% initialise output structure
    poe                 = struct();
    poe.options         = options; % record of options
    poe.position        = query;
    poe.velocity        = nan(size(query));
    poe.uncertainty     = nan(size(query));
    poe.vel_noise       = zeros(size(vel)); % estimated noise in input
    poe.vel_noise_var   = 0;  % variance of error in input
    poe.outlier         = false(1,P); % flag indicating outliers
    poe.ensemble        = struct(); % empty struct for now
    
    %% partition input data into experts for product of experts approximation
    % equally sized experts
    n_experts           = ceil(P / options.MaxInputSize);
    if strcmpi(options.PartitionMethod, 'random')
        % partition into equally sized experts at random
        % idx is a vector with the index of each expert for each data point
        idx                 = repmat(1:n_experts, ceil(P/n_experts));
        idx                 = idx(1, randperm(P));
    elseif strcmpi(options.PartitionMethod, 'cluster')
        % partition into experts using k-means clustering
        % idx is a vector with the index of each expert for each data point
        n_experts           = ceil(P / options.MaxInputSize);
        idx                 = kmeans(pos', n_experts);
    else
        error('Unrecognised partition method %s', options.PartitionMethod);
    end
    % count size of experts
    P_experts = histcounts(idx, 0.5  + (0:n_experts));

    %% combine predictions from each expert
    % the weights of each experts are combined in proportion to the precision
    % of each expert's prediction, following the product of experts formulation
    %
    % W_POE = sum_e [ W_e * tau_e / tau_sum ]
    %
    % where
    %   tau_e = 1 / sigma_e^2 is the precision of expert e's prediction, and
    %   W_e is the weight of expert e's prediction, i.e. conditional mean of weights given expert e's input data
    %   sigma_e^2 is the variance of expert e's prediction, i.e. conditional variance of weights given expert e's input data    
    %   tau_sum = sum_e tau_e is the total precision of the combined prediction
    
    % compute combined weights as precision-weighted average of expert weights
    poe.ensemble.size   = options.EnsembleSize;
    poe.ensemble.meanWeights = 0;
    poe.ensemble.weights= 0;
    sum_precision       = 0;
    GenerateEnsemble    = options.Ensemble ...
        || options.Uncertainty ...
        || options.EnsembleUncertainty ...
        || options.EnsembleTraining;

    for e = 1 : n_experts
        fprintf('Evaluating expert %d/%d with %d input points...\n', e, n_experts, P_experts(e));
        t_expert        = tic;
        expert          = obj.predictExact(query, pos(:,idx==e), vel(:,idx==e), ...
            'ApproximateKernel', options.ApproximateKernel, ...
            'Ensemble', false, ...
            'EnsembleWeights', GenerateEnsemble, ...
            'EnsembleSize', options.EnsembleSize, ...
            'EnsembleTraining', false, ...
            'EnsembleUncertainty', false, ...
            'EnsembleDatastore', options.EnsembleDatastore, ...
            'Normalised', options.Normalised, ...
            'Robust', options.Robust, ...
            'RobustThreshold', options.RobustThreshold);
        fprintf('took %0.1f s\n', toc(t_expert));

        %% combine expert predictions using product of experts formulation
        precision               = 1 ./ (eps + expert.ensemble.varWeights); % precision of this expert's prediction
        sum_precision           = sum_precision + precision; % update total precision
        poe.ensemble.meanWeights= poe.ensemble.meanWeights + expert.ensemble.meanWeights .* precision;
        if GenerateEnsemble 
            poe.ensemble.weights= poe.ensemble.weights     + expert.ensemble.weights     .* precision;
        end
        poe.outlier(idx==e)     = expert.outlier; % update outlier flags
        clear expert;
    end

    % normalise combined weights by total precision
    poe.ensemble.meanWeights    = poe.ensemble.meanWeights ./ sum_precision;
    poe.ensemble.weights        = poe.ensemble.weights     ./ sum_precision;
    poe.ensemble.input          = struct('pos', pos, 'vel', vel); % save input data for potential use in ensemble training
    poe.ensemble.normalised     = false; % we always convert back to unnormalised weights for output

    % convert output to normalised format and back again
    % this ensures that output will lie within the latent space of weights
    % while remaining close to the PoE prediction in the input space
    if options.Normalised
        % weights have already been normalised, so we don't need to reproject
        % just need to convert to tensor format for use with designMatrixProduct
        poe.ensemble.meanWeights= obj.toTensorWeights(poe.ensemble.meanWeights, 'Normalised', true);
        poe.ensemble.weights    = obj.toTensorWeights(poe.ensemble.weights    , 'Normalised', true);
    else
        % weights were not normalised, so need to convert to normalised and
        % back again to complete projection step
        poe.ensemble.meanWeights= obj.toTensorWeights(poe.ensemble.meanWeights, 'Normalised', false); % to fourier space
        poe.ensemble.meanWeights= obj.toVectorWeights(poe.ensemble.meanWeights, 'Normalised', true ); % to normalised input 
        poe.ensemble.meanWeights= obj.toTensorWeights(poe.ensemble.meanWeights, 'Normalised', true ); % to fourier space
        % ensemble weights
        poe.ensemble.weights    = obj.toTensorWeights(poe.ensemble.weights    , 'Normalised', false);
        poe.ensemble.weights    = obj.toVectorWeights(poe.ensemble.weights    , 'Normalised', true );
        poe.ensemble.weights    = obj.toTensorWeights(poe.ensemble.weights    , 'Normalised', true );
    end
  
    %% compute final prediction at query points from combined weights
    poe.velocity            = obj.designMatrixProduct(poe.ensemble.meanWeights, query);

    %% optionally, compute uncertainty from ensemble of weights
    if options.EnsembleUncertainty
        poe.uncertainty = zeros(size(poe.velocity));
        for p = 1 : poe.ensemble.size
            %weights= obj.toTensorWeights(poe.ensemble.weights(:,p), 'Normalised', options.Normalised);
            poe.uncertainty = poe.uncertainty + ...
                (obj.designMatrixProduct(poe.ensemble.weights(:,p,:,:,:), query) - poe.velocity).^2 / poe.ensemble.size;
        end
    end

    %% optionally, update training data with conditional ensemble for Expectation-Maximisation routine
    if options.EnsembleTraining
        obj.addEnsembleTrainingData(poe.ensemble);
    end

    %% finally, return weights in vector format
    poe.ensemble.meanWeights= obj.toVectorWeights(poe.ensemble.meanWeights, 'Normalised', false); % to real valued coefficient
    poe.ensemble.weights    = obj.toVectorWeights(poe.ensemble.weights    , 'Normalised', false);
