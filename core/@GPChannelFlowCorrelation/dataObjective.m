function [f,grad] = dataObjective(obj, pos, vel, normweights)
    % [f, grad] = dataObjective(obj, pos, vel, weights)
    % 
    % computes the negative log-likelihood of the data (pos,vel)
    % given the Gaussian prior on the weights and noise described by the
    % model
    % 
    % Input:
    %   pos     (3,P)       position of input data
    %   vel     (3,P)       noisy observations
    %   weights (N,1)       normalised weight vector, in real-valued and flattened format
    % Output:
    %   f       (1,1)       negative log likelihood of these weights given the data
    %   grad    (N,1)       gradient in negative log likelihood
    arguments
        obj             (1,1) GPChannelFlowCorrelation
        pos             (3,:) double
        vel             (3,:) double
        normweights     (:,1) double
    end
    n_spline            = obj.n_basis;
    n_k2                = obj.n_k2;
    n_k3                = obj.n_k3;

    %% convert to complex weights with prior distribution
    % convert back from real valued format
    weights             = obj.unNormaliseWeights(normweights);

    %% evaluate log likelihood of weights
    % norm of gradient wrt. normalised weights is simple
    % see the calculation in check_conjgrad.m
    f_weights           = sum(normweights.^2,'all');
    grad_weights        = 2*normweights;

    %% evaluate model for underlying velocity field
    vel_model           = obj.evaluateWeightsAt(weights, pos);
    % error of model observations, should be distributed 
    % as Gaussian with zero mean and variance equal to obj.noiseVariance
    eps_model           = vel_model - vel;
    
    %% evaluate log-likelhood of noise
    % noise fit term: normalied error has unit variance 
    f_noise             = sum(eps_model.^2, 'all') / obj.noiseVariance;
    % combine penalties
    f                   = f_noise + f_weights;
    if nargout < 2
        return;
    end

    %% evaluate gradient of noise penalty
    % get gradient of normalised error
    assert(isscalar(obj.noiseVariance), 'only scalar noise supported');
    grad_noise          = 2/obj.noiseVariance * obj.weightVector(pos, eps_model, 'Normalised', true);
    % convert to complex ordering
    iconj2              = [1 n_k2:-1:2];
    iconj3              = [1 n_k3:-1:2];
    grad_noise          = 1/2 * (grad_noise + conj(grad_noise(:,:,iconj2,iconj3)));
    grad_noise          = real(grad_noise + 1i*(grad_noise(:,:,iconj2,iconj3)));
    grad_noise          = grad_noise(:);

    %% combine gradient of weight and data likelihood
    grad                = grad_noise(:) + grad_weights(:);

