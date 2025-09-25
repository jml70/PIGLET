function [weight_paths, weight_mean] = generateConditionalPaths(obj, pos, uprime, K_inv, n_paths)
    % generateConditionalPaths
    % 
    % generate realisations of the velocity fluctuation conditioned on input data
    %
    % we use the Matheron update rule from Wilson (2021) to generate a set
    % of realisations of the flow field which are consistent with the
    % observations, drawn from a Gaussian distribution following the prior
    %
    % Input:
    %   pos         (3,P)       spatial coordinates of P points
    %   uprime      (3,P)       velocity fluctuation at these points
    %   K_inv       (3P,3P)     inverse of covariance kernel at these points
    %   n_paths     (1,1)       number of realisations to generate
    % Output:
    %   paths       (n_spline,3,n_k2,n_k3,n_paths) 
    %                           conditional realisations of process weights
    %                           given the input data
    %   weight_mean (n_spline,3,n_k2,n_k3)
    %                           mean of the conditional distribution
    arguments
        obj         (1,1)   ChannelGP
        pos         (3,:)   double
        uprime      (3,:)   double
        K_inv       (:,:)   double
        n_paths     (1,1)   double {mustBeInteger,mustBePositive} = 1
    end

    %% check input dimensions
    assert(obj.timeDimension == false, 'only single time correlation is supported');
    P                   = size(pos,2);
    assert(size(uprime,2) == P, 'uprime must have size (3,%d)', P);
    assert(size(K_inv,1) == 3*P && size(K_inv,2) == 3*P, 'K_inv must have size (%d,%d)', 3*P, 3*P);
    n_spline            = obj.n_basis(1);
    n_k2                = obj.n_k2;
    n_k3                = obj.n_k3;

    %% evaluate whitened event vector
    input               = uprime(:);
    input_white         = K_inv * input;
    input_size          = length(input);

    %% get conditional mean realisation
    weight_mean         = obj.weightVector(pos, reshape(input_white, [3 P]));

    %% handle case of zero paths
    if n_paths < 1
        weight_paths    = [];
        return;
    end

    %% create a sampling of conditional weights
    % generate random weights with Gaussian white noise distribution
    weight_paths        = randn(3*n_spline, n_paths, n_k2, n_k3);
    ik2_conj            = [1 n_k2 : -1 : 2]; % index of conjugate pair for k2
    ik3_conj            = [1 n_k3 : -1 : 2]; % index of conjugate pair for k3
    weight_paths        = 1/2 * (weight_paths + weight_paths(:, :, ik2_conj, ik3_conj)) ...
                        +1i/2 * (weight_paths - weight_paths(:, :, ik2_conj, ik3_conj));
    % weight distribution to match prior
    % kernelFactor is (3*n_spline,3*n_spline,n_k2,n_k3)
    weight_paths        = pagemtimes(obj.kernelFactor, weight_paths);
    % reshape to n_spline,3,k2,n_k3,n_paths array of weights
    weight_paths        = permute(weight_paths, [1 3 4 2]);% n_spline*3,n_k2,n_k3,n_paths
    weight_paths        = reshape(weight_paths, n_spline, 3, n_k2, n_k3, n_paths);

    % generate a random sample of observations based on these weights
    input_paths         = obj.evaluateWeightsAt(weight_paths, pos); % 3 x P
    input_paths         = reshape(input_paths, input_size, n_paths);
    % add noise to observations
    % allow for anisotropic noise model
    input_noise         = diag(sqrt(obj.noiseVariance)) * randn(3, input_size/3 * n_paths);
    input_paths         = input_paths + reshape(input_noise, input_size, n_paths);

    % apply Matheron udpate rule to generate a sample from the conditional distribution
    % of the weights, given the observations
    input_paths_white   = K_inv * input_paths;
    input_paths_delta   = reshape(input_white - input_paths_white, [3, P, n_paths]);
    % update weights using Matheron update rule
    % Equation (4) from Wilson 
    weight_paths        = weight_paths + obj.weightVector(pos, input_paths_delta);
end