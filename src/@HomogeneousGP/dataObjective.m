function [f,grad] = dataObjective(obj, pos, vel, realWeight)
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
    arguments
        obj         (1,1)       HomogeneousGP
        pos         (3,:)       double {mustBeReal}
        vel         (3,:)       double {mustBeReal}
        realWeight  (:,1)       double {mustBeReal}
    end
    %% check sizes
    P                  = size(pos,2); % number of data points
    assert(size(vel,2) == P, 'size(vel) should be (3,%d)', P);
    assert(numel(realWeight) == 3*prod(obj.n_x), ...
        'size(weights) should be (%d,1)', 3*prod(obj.n_x));

    %% convert to complex weights with prior distribution
    realWeight          = reshape(realWeight, [3 1 obj.n_x]);
    weights             = realWeight;
    iconj1              = [1 obj.n_x(1):-1:2];% index of complex conjugate pair
    iconj2              = [1 obj.n_x(2):-1:2];
    iconj3              = [1 obj.n_x(3):-1:2];
    weights             = 1/2*(weights + weights(:,1,iconj1,iconj2,iconj3)) ...
                        +1i/2*(weights - weights(:,1,iconj1,iconj2,iconj3));
    weights             = pagemtimes(obj.kernelFactor, weights);
    
    %% evaluate log likelihood of weights
    % norm of gradient wrt. normalised weights is simple
    % see the calculation in check_conjgrad.m
    f_weights           = sum(realWeight.^2,'all');
    grad_weights        = 2*realWeight;

    %% evaluate model for underlying velocity field
    vel_model           = obj.designMatrixProduct(weights, pos);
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
    [PhiEps,k1,k2,k3]   = finufft3grid(eps_model', pos', obj.n_x, obj.domain);
    assert(norm(k1 - obj.k1vec)<1e-6, 'expected wavenumber to match in x1 direction')
    assert(norm(k2 - obj.k2vec)<1e-6, 'expected wavenumber to match in x2 direction')
    assert(norm(k3 - obj.k3vec)<1e-6, 'expected wavenumber to match in x3 direction')
    % permute to [3 1 N N N] order
    PhiEps              = permute(PhiEps, [4 5 1 2 3]);
    % I don't understand why there is a complex conjugate here... but it
    % works!
    PhiEps              = conj(PhiEps) / prod(obj.n_x);% account for normalisation
    % find sqrt(Sigma) * Phi * eps, [3 1 N N N]
    grad_noise          = pagemtimes(obj.kernelFactor, PhiEps);
    grad_noise          = 2/sqrt(obj.noiseVariance) * grad_noise;
    % account for ordering we apply to construct real signal
    grad_noise          = squeeze(grad_noise);% 3 N N N
    %grad_noise          = 1/2*(grad_noise + grad_noise(:,iconj,iconj,iconj)) ...
    %                    +1i/2*(grad_noise - grad_noise(:,iconj,iconj,iconj));
    grad_noise          = 1/2*(1+1i)*grad_noise ...
                        + 1/2*(1-1i)*grad_noise(:,iconj1,iconj2,iconj3);
    grad_noise          = real(grad_noise);

    %% combine gradient of weight and data likelihood
    grad                = grad_noise(:) + grad_weights(:);

