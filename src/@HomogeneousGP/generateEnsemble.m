function ensemble = generateEnsemble(obj, pos, vel, n_paths, vel_mean, K_inv)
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
    %   vel_mean    (3,P)       mean velocity at these points
    %   K_inv       (3P,3P)     inverse of covariance kernel at these points
    % if these inputs are not provided, they will be recalculated from the model
    %
    % Output:
    % ensemble, a structure containing the following fields
    %   weights    (:, T) 
    %               conditional realisations of process weights
    %               given the input data
    %   meanWeights (:,1)
    %              mean of the conditional distribution
    arguments
        obj         (1,1)   HomogeneousGP
        pos         (3,:)   double
        vel         (3,:)   double
        n_paths     (1,1)   double {mustBeInteger,mustBePositive} = obj.ensembleSize
        vel_mean    (3,:)   double = []
        K_inv       (:,:)   double = []
    end

    %% check input dimensions
    assert(obj.timeDimension == false, 'only single time correlation is supported');
    P                   = size(pos,2);
    assert(size(vel,2) == P, 'vel must have size (3,%d)', P);
    if ~isempty(vel_mean)
        assert(size(vel_mean,2) == P, 'vel_mean must have size (3,%d)', P);
    end
    if ~isempty(K_inv)
        assert(size(K_inv,1) == 3*P && size(K_inv,2) == 3*P, 'K_inv must have size (%d,%d)', 3*P, 3*P);
    end
    input_size          = 3 * P;

    %% optionally compute mean velocity at these points
    if isempty(vel_mean)
        vel_mean        = obj.meanFlow(pos);
    end

    %% optionally compute kernel at these points
    if isempty(K_inv)
        K               = obj.covarianceTensor(pos, pos, 'Matrix', true);
        if isscalar(obj.noiseVariance)
            K           = K + speye(input_size) * obj.noiseVariance;
        else
            K           = K + diag(repmat(obj.noiseVariance, P, 1));
        end
        [L,p]           = chol(K, 'lower');
        if p ~= 0
            error('covariance matrix is not positive definite');
        end
        clear K; % free memory
        K_inv           = L' \ (L \ eye(input_size));
        clear L; % free memory
    end

    %% evaluate whitened event vector
    uprime              = vel - vel_mean; % velocity fluctuation
    input               = uprime(:);
    input_white         = K_inv * input;
    input_size          = length(input);

    %% get conditional mean realisation
    [~, weight_mean]    = obj.covarianceInnerProduct(zeros(3,0), pos, reshape(input_white, [3 P]));

    %% handle case of zero paths
    if n_paths < 1
        weight_paths    = [];
        return;
    end

    %% create a sampling of conditional weights
    % generate random weights with Gaussian white noise distribution
    weight_paths        = randn([3 n_paths obj.n_x]); % 3 x n_paths x n_x(1) x n_x(2) x n_x(3)
    % enforce complex conjugate symmetry to get real-valued weights in physical space
    ik1_conj            = [1 obj.n_x(1) : -1 : 2]; % index of conjugate pair for k1
    ik2_conj            = [1 obj.n_x(2) : -1 : 2]; % index of conjugate pair for k2
    ik3_conj            = [1 obj.n_x(3) : -1 : 2]; % index of conjugate pair for k3
    for p = 1 : n_paths % loop to reduce memory footprint
        weight_paths(:,p,:,:,:) = ...
                          1/2 * (weight_paths(:,p,:,:,:) + weight_paths(:, p, ik1_conj, ik2_conj, ik3_conj)) ...
                        +1i/2 * (weight_paths(:,p,:,:,:) - weight_paths(:, p, ik2_conj, ik2_conj, ik3_conj));
        weight_paths(:,p,:,:,:) = pagemtimes(obj.kernelFactor, weight_paths(:,p,:,:,:));
    end
    % account for Fourier normalisation
    weight_paths        = weight_paths * sqrt(prod(obj.n_x));
    % generate a random sample of observations based on these weights
    input_paths         = obj.designMatrixProduct(weight_paths, pos); % 3 x P
    input_paths         = reshape(input_paths, input_size, n_paths);
    % add noise to observations
    % allow for anisotropic noise model
    input_noise         = diag(sqrt(obj.noiseVariance)) * randn(3, input_size/3 * n_paths);
    input_paths         = input_paths + reshape(input_noise, input_size, n_paths);

    % apply Matheron udpate rule to generate a sample from the conditional distribution
    % of the weights, given the observations
    input_paths_white   = K_inv * input_paths;
    clear input_paths;
    input_paths_delta   = reshape(input_white - input_paths_white, [3, P, n_paths]);
    clear input_paths_white;
    % update weights using Matheron update rule
    % Equation (4) from Wilson 
    [~,weight_delta]    = obj.covarianceInnerProduct(zeros(3,0), pos, input_paths_delta);
    clear input_paths_delta;
    weight_paths        = weight_paths + weight_delta; % updated weights
    clear weight_delta; % free memory

    %% add mean in-place
    weight_mean         = weight_mean  + obj.meanWeights;
    weight_paths        = weight_paths + obj.meanWeights;

    %% store in ensemble structure
    ensemble.size       = n_paths; % number of realisations in the ensemble
    % weights include the process mean
    ensemble.weights    = weight_paths;
    ensemble.meanWeights= weight_mean;
    % input data
    ensemble.input      = struct('pos', pos, 'vel', vel);
end