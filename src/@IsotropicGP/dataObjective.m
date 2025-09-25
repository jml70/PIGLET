function [f,grad] = dataObjective(obj, pos, vel, normweight)
    % [f, grad] = dataObjective(obj, pos, vel, weights)
    % 
    % computes the negative log-likelihood of the data (pos,vel)
    % given the Gaussian prior on the weights and noise described by the
    % DFT model
    % 
    % Input:
    %   pos     (3,P)       position of input data
    %   vel     (3,P)       noisy observations
    %   weights (N,1)       normalised weight vector, in real-valued and flattened format
    % Output:
    %   f       (1,1)       negative log likelihood of these weights given the data
    %   grad    (N,1)       gradient in negative log likelihood

    %% convert to complex weights with prior distribution
    N                   = obj.n_DFT;
    normweight          = reshape(normweight, [3 1 N N N]);
    weights             = normweight;
    iconj               = [1 N:-1:2];% index of complex conjugate pair
    weights             = 1/2*(weights + weights(:,1,iconj,iconj,iconj)) ...
                        +1i/2*(weights - weights(:,1,iconj,iconj,iconj));
    weights             = pagemtimes(obj.Eij_sqrt, weights);
    % squeeze down to 3 N N N
    weights             = reshape(weights, [3 N N N]);

    %% evaluate log likelihood of weights
    % norm of gradient wrt. normalised weights is simple
    % see the calculation in check_conjgrad.m
    f_weights           = sum(normweight.^2,'all');
    grad_weights        = 2*normweight;

    %% evaluate model for underlying velocity field
    vel_model           = obj.evaluateWeightsAt(weights, pos);
    % normalised error of model observations, should be distributed 
    % as Gaussian with zero mean and unit variance
    eps_model           = (vel_model - vel) / sqrt(obj.noiseVariance);
    
    %% evaluate log-likelhood of noise
    % noise fit term: normalied error has unit variance 
    f_noise             = sum(eps_model.^2, 'all');
    % combine penalties
    f                   = f_noise + f_weights;
    if nargout < 2
        return;
    end

    %% evaluate gradient of noise penalty
    % evaluate Phi * eps, [N N N 3]
    [PhiEps,k1,k2,k3]   = finufft3grid(eps_model', pos', [N N N], obj.domain);
    assert(norm(k1 - obj.k1vec)<1e-6, 'expected wavenumber to match in x1 direction')
    assert(norm(k2 - obj.k2vec)<1e-6, 'expected wavenumber to match in x2 direction')
    assert(norm(k3 - obj.k3vec)<1e-6, 'expected wavenumber to match in x3 direction')
    % permute to [3 1 N N N] order
    PhiEps              = permute(PhiEps, [4 5 1 2 3]);
    % I don't understand why there is a complex conjugate here... but it
    % works!
    PhiEps              = conj(PhiEps) / N^3;% account for normalisation
    % find sqrt(Sigma) * Phi * eps, [3 1 N N N]
    grad_noise          = pagemtimes(obj.Eij_sqrt, PhiEps);
    grad_noise          = 2/sqrt(obj.noiseVariance) * grad_noise;
    % account for ordering we apply to construct real signal
    grad_noise          = squeeze(grad_noise);% 3 N N N
    %grad_noise          = 1/2*(grad_noise + grad_noise(:,iconj,iconj,iconj)) ...
    %                    +1i/2*(grad_noise - grad_noise(:,iconj,iconj,iconj));
    grad_noise          = 1/2*(1+1i)*grad_noise ...
                        + 1/2*(1-1i)*grad_noise(:,iconj,iconj,iconj);
    grad_noise          = real(grad_noise);

    %% combine gradient of weight and data likelihood
    grad                = grad_noise(:) + grad_weights(:);

