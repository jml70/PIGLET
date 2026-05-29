function ensemble = generateEnsemble(obj, pos, vel, n_paths, options)
    % generateEnsemble(pos, vel, n_paths, vel_mean, K_inv)
    % 
    % generate realisations of the process weights conditioned on input data
    %
    % we use the Matheron update rule from Wilson (2021) to generate a set
    % of realisations of the flow field which are consistent with the
    % observations, drawn from a Gaussian distribution following the prior
    %
    % Input:
    %   pos         (3,P)       spatial coordinates of P points
    %   vel         (3,P)       velocity sampled at these points
    %   n_paths     (1,1)       number of realisations to generate
    % Optional inputs:
    %   CholeskyFactor(3P,3P)   lower triangular Cholesky factor of covariance kernel at these points
    %                           if not provided, it will be computed 
    %   MeanWeights (:,1)       mean of the conditional distribution of the weights, if already computed. 
    %                           if not provided, it will be computed from the mean flow and input data
    %
    %   Normalised  (1,1)       whether to normalise the weights to have zero mean and unit variance
    %   Datastore   (1,1)       path to datastore. if provided, generated weights will be stored in .mat files for FileDatastore.
    %   Seed        (1,1)       random seed for reproducibility
    %
    % Output:
    % ensemble, a structure containing the following fields
    %   weights    (:, T) 
    %               conditional realisations of process weights
    %               given the input data
    %   meanWeights (:,1)
    %              mean of the conditional distribution
    arguments
        obj                     (1,1)   HomogeneousGP
        pos                     (3,:)   double
        vel                     (3,:)   double
        n_paths                 (1,1)   double {mustBeInteger,mustBePositive} = obj.ensembleSize
        options.CholeskyFactor  (:,:)   double = [] % lower triangular Cholesky factor input kernel, if already computed
        options.MeanTensorWeights (3,1,:,:,:)   double = [] % mean of the conditional distribution of the weights, if already computed
        options.MeanVectorWeights (:,1)  double = [] % mean of the conditional distribution of the weights, if already computed
        options.Normalised      (1,1)   logical = false % whether to normalise the weights to have zero mean and unit variance
        options.Datastore       (1,:)   string = []
        options.Seed            (1,1)   double = 0; % random seed for reproducibility
        options.Training        (1,1)   logical = false; % whether to use these realisations to update the model in an Expectation-Maximisation routine
    end

    %% check if we are using a tall array to store the weights
    tall = ~isempty(options.Datastore);
    if tall
        if exist(options.Datastore, 'dir') ~= 7
            mkdir(options.Datastore);
        end
    end

    %% check input dimensions
    assert(obj.timeDimension == false, 'only single time correlation is supported');
    P                   = size(pos,2);
    assert(size(vel,2) == P, 'vel must have size (3,%d)', P);
    L_K                 = [];
    if ~isempty(options.CholeskyFactor)
        L_K             = options.CholeskyFactor;
        assert(size(L_K,1) == 3*P && size(L_K,2) == 3*P, 'cholesky factor CholeskyFactor must have size (%d,%d)', 3*P, 3*P);
    end

    %% optionally compute kernel at these points
    if isempty(L_K)
        K               = obj.inputKernel(pos, 'Approximate', false); % [3*P 3*P]
        [L_K,p]         = chol(K, 'lower');
        if p ~= 0
            error('covariance matrix is not positive definite');
        end
        clear K; % free memory
    end

    %% initialise ensemble structure
    ensemble            = struct();
    ensemble.size       = n_paths; % number of realisations in the ensemble
    % input data
    ensemble.input      = struct('pos', pos, 'vel', vel);
    % normalisation flag
    ensemble.normalised = options.Normalised;
    if options.Normalised
        weightsize      = 2*prod(obj.n_x);
    else
        weightsize      = 3*prod(obj.n_x);
    end

    % tall flag
    ensemble.tall       = tall;
    ensemble.datastore  = options.Datastore;

    if n_paths < 1
        % handle case of zero paths
        ensemble.weights= zeros([weightsize 0]);
        return;
    elseif tall
        % initialise tall array later
        ensemble.weights = [];
    else
        % initialise memory for weights for all paths
        ensemble.weights = zeros([weightsize n_paths]);
    end

    %% mean of the conditional distribution of the weights given input data
    if options.Training
        if ~isempty(options.MeanTensorWeights)
            assert(isequal(size(options.MeanTensorWeights,3,4,5), obj.n_x), ...
                'MeanTensorWeights must have size (3,1,%d,%d,%d)', obj.n_x(1), obj.n_x(2), obj.n_x(3));
            meanTensorWeights = options.MeanTensorWeights;
        elseif ~isempty(options.MeanVectorWeights)
            weightsize = 3*prod(obj.n_x);
            assert(size(options.MeanVectorWeights,1) == weightsize && size(options.MeanVectorWeights,2) == 1, ...
                'MeanVectorWeights must have size (%d,1)', weightsize);
            meanTensorWeights = obj.toTensorWeights(options.MeanVectorWeights, 'Normalised', false);
        else
            % compute mean of the conditional distribution of the weights given input data
            % this is used for the Matheron update rule to generate samples from the conditional distribution
            % and also to update the model in an Expectation-Maximisation routine
            [~, meanTensorWeights] = obj.covarianceInnerProduct(zeros(3,0), pos, vel); % 3 x 1 x n_x(1) x n_x(2) x n_x(3)
            meanTensorWeights = meanTensorWeights + obj.meanWeights; % add unconditional mean to get conditional mean
        end    
        obj.meanWeightSum = obj.meanWeightSum   + meanTensorWeights;
        obj.nWeightSum    = obj.nWeightSum      + 1;
    end

    %% create a sampling of conditional weights
    % enforce complex conjugate symmetry to get real-valued weights in physical space
    ik1_conj            = [1 obj.n_x(1) : -1 : 2]; % index of conjugate pair for k1
    ik2_conj            = [1 obj.n_x(2) : -1 : 2]; % index of conjugate pair for k2
    ik3_conj            = [1 obj.n_x(3) : -1 : 2]; % index of conjugate pair for k3

    for p = 1 : n_paths % loop to reduce memory footprint
        %% generate a single path of weights in Fourier space
        rng(options.Seed + p); % set random seed for reproducibility
        weights             = randn([size(obj.kernelFactor,2) 1 obj.n_x]); % 3 x 1 x n_x(1) x n_x(2) x n_x(3)
        % enforce complex conjugate symmetry to get real-valued weights in physical space
        weights             = ...
                          1/2 * (weights + weights(:, 1, ik1_conj, ik2_conj, ik3_conj)) ...
                        +1i/2 * (weights - weights(:, 1, ik1_conj, ik2_conj, ik3_conj));
        % apply kernel factor to get correct covariance structure in Fourier space
        weights             = pagemtimes(obj.kernelFactor, weights); % 3 1 n_x
        % account for Fourier normalisation
        weights             = weights * sqrt(prod(obj.n_x));
        % add unconditional mean
        weights             = weights + obj.meanWeights;
        
        %% generate a random sample of observations based on these weights
        input_path          = obj.designMatrixProduct(weights, pos); % 3 x P
        % add noise to observations
        % allow for anisotropic noise model
        input_path          = input_path + diag(sqrt(obj.noiseVariance)) * randn(3, P);
        input_path          = input_path(:);
        
        %% apply Matheron udpate rule to generate a sample from the conditional distribution
        % of the weights, given the observations
        input_path_delta    = vel(:) - input_path; % innovation in the input space
        input_path_delta    = L_K' \ (L_K \ input_path_delta); % whiten the innovation
        % update weights using Matheron update rule
        % Equation (4) from Wilson 
        [~,weight_delta]    = obj.covarianceInnerProduct(zeros(3,0), pos, reshape(input_path_delta, [3, P]));
        weights             = weights + weight_delta; % updated weights
        clear weight_delta; % free memory

        %% optionally, use this realisation to update the model in an Expectation-Maximisation routine
        if options.Training
            % evaluate noise on this relisation and update noise model
            input_interp        = obj.designMatrixProduct(weights, pos);% 3,P
            input_noise         = vel - input_interp;% 3,P
            % average noise on each data point over n_paths realisations
            input_noise_var     = mean(input_noise.^2,[2 3]);
            % update model of noise
            obj.CtY_noise       = obj.CtY_noise + input_noise_var * P;
            obj.CtC_noise       = obj.CtC_noise + eye(3) * P;
            obj.n_train_noise   = obj.n_train_noise + P;
            % evaluate variance of fluctuation with respect to process mean
            wprime              = weights - obj.meanWeights;
            weightVar           = pagemtimes(wprime, 'none', wprime, 'ctranspose');
            obj.varWeightSum    = obj.varWeightSum    + weightVar;
            obj.nWeightVarSum   = obj.nWeightVarSum   + size(weights,2);
            clear weightVar wprime;
        end

        %% convert to (normalised) real valued vector of weights
        weights            = obj.toVectorWeights(weights, 'Normalised', options.Normalised);

        %% store weights for this path
        if tall
            fs          = struct('SchemaVersion', 2);
            fs.Value    = {weights'};
            fname       = fullfile(options.Datastore, sprintf('array_r%d_00001_snapshot_0x1.mat', p));
            save(fname, '-struct', 'fs');
        else
            ensemble.weights(:,p) = weights;
        end
    end

    %% create tall array if using tall datastore
    if tall
        ensemble.weights = tall(fullfile(options.Datastore, 'array_r*_00001_snapshot_0x1.mat'));
    end
end