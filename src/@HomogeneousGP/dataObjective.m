function [f,grad,Hinfo] = dataObjective(obj, weightvec, pos, vel, acc, options)
    % [f, grad] = dataObjective(obj, pos, vel, weights)
    % 
    % computes the negative log-likelihood of the data (pos,vel)
    % given the Gaussian prior on the weights and noise described by the
    % DFT model
    % 
    % Input:
    %   weightvec   (:,1)       normalised weight vector, in real-valued and flattened format
    %   pos         (3,P)       position of input data
    %   vel         (3,P)       noisy observations
    %   acc         (3,P)       (optional) acceleration of input data, for use with Navier-Stokes model
    % Optional inputs:
    %   scale      (:,1)       diagonal preconditioner for the weight vector
    % Output:
    %   f       (1,1)       negative log likelihood of these weights given the data
    %   grad    (N,1)       gradient in negative log likelihood
    arguments
        obj         (1,1)       HomogeneousGP
        weightvec   (:,1)       double {mustBeReal}
        pos         (3,:)       double {mustBeReal}
        vel         (3,:)       double {mustBeReal}
        acc         (3,:)       double {mustBeReal} = [] % optional acceleration for use with Navier-Stokes model
        options.scale (:,1)    double {mustBeReal} = 1 % optional preconditioner
        % use convective acceleration: only enable this for data assimilation challenge!
        options.Convective (1,1) logical = false 
    end
    
    t_eval             = tic;
    %% check sizes
    weightsize         = numel(obj.kernelFactor(1,:));
    P                  = size(pos,2); % number of data points
    assert(size(vel,2) == P, 'size(vel) should be (3,%d)', P);
    assert(numel(weightvec) == weightsize, ...
        'size(weights) should be (%d,1)', weightsize);
    if ~isempty(acc)
        assert(size(acc,2) == P, 'size(acc) should be (3,%d)', P);
    end
    assert(isscalar(options.scale) || length(options.scale) == length(weightvec), ...
        'preconditioner scale should be scalar or same size as weight vector');
    assert(obj.weightFormat == 1, 'dataObjective is only compatible with fourier weight format');

    %% convert kernelFactor to complex
    % in subsequent calls within this function, we will use pagemtimes
    % pagemtimes is 10x slower when mixing real-complex inputs
    % we ensure the model stores the kernelFactor in complex form (even
    % though it is real-valued) for speed. cast to complex is free once
    % kernelFactor is complex. this costs memory but is acceptable.
    obj.kernelFactor    = complex(obj.kernelFactor);

    %% apply preconditioner
    weightvec           = weightvec .* options.scale;

    %% evaluate  log likelihood of weights
    % norm of gradient wrt. normalised weights is simple
    % see the calculation in check_conjgrad.m
    f_weights           = 0.5 * norm(weightvec, 'fro')^2;
    grad_weights        = weightvec;

    %% convert from normalised weights to complex weights
    weights             = obj.toTensorWeights(weightvec, 'Normalised', true); % 3,T,n1,n2,n3
    
    %% evaluate model for underlying velocity field
    vel_model           = obj.designMatrixProduct(weights, pos);
    % normalised error of model observations, should be distributed 
    % as Gaussian with zero mean and unit variance
    eps_model           = (vel_model - vel) ./ sqrt(obj.noiseVariance(:));
    
    %% evaluate log-likelhood of velocity noise
    % noise fit term: normalied error has unit variance 
    f_vel               = 0.5 * norm(eps_model, 'fro')^2;

    %% evaluate log likelihood of acceleration noise, if acc is provided
    f_acc               = 0;
    if ~isempty(acc)
        if options.Convective
            % use convective acceleration (u.gradu) for buggy data
            % assimilation challenge case01 dataset
            acc_model   = obj.convectiveAcceleration(pos, weights);
        else
            acc_model   = obj.acceleration(pos, weights);
        end
        eps_acc         = (acc_model - acc) ./ sqrt(obj.accNoiseVariance(:));
        f_acc           = 0.5 * norm(eps_acc, 'fro')^2;
    end

    %% combine penalties
    f                   = f_vel + f_weights + f_acc;
    if nargout < 2
        fprintf('   [f] = HomogeneousGP.dataObjective(x) = %g took %0.2f s\n', f, toc(t_eval));
        return;
    end

    %% evaluate gradient of noise penalty on velocity
    % evaluate Phi' * eps/sqrt(Sigma), [3 1 N N N]
    PhiEps              = obj.designMatrixTranspose(pos, eps_model ./ sqrt(obj.noiseVariance(:))); % 3,1,N,N,N
    % find Phi' * eps, [3 1 N N N]
    % factor of sqrt(prod(obj.n_x)) arises due to FFT normalisation
    grad_vel           = pagemtimes(obj.kernelFactor, 'ctranspose', PhiEps, 'none');
    grad_vel           = (sqrt(prod(obj.n_x))) * grad_vel;
    
    % inverse transform
    grad_vel           = ifft(ifft(ifft(grad_vel,[],3),[],4),[],5);%,'symmetric');
    grad_vel           = real(grad_vel) * sqrt(prod(obj.n_x));
    % permute to (n1,n2,n3,3,1)
    grad_vel           = permute(grad_vel, [3 4 5 1 2]); % n1,n2,n3,3,T
    % flatten to (3*n1*n2*n3,1)
    grad_vel           = grad_vel(:);

    %% evaluate gradient of acceleration penalty, if acc is provided
    grad_acc            = 0;
    if ~isempty(acc)
        if options.Convective
            % use convective acceleration (u.gradu) for buggy data
            % assimilation challenge case01 dataset
            [~,grad_acc]= obj.convectiveAcceleration(pos, weights, eps_acc./sqrt(obj.accNoiseVariance(:)));
        else
            [~,grad_acc]= obj.acceleration(pos, weights, eps_acc./sqrt(obj.accNoiseVariance(:)));
        end
        grad_acc        = conj(grad_acc);
        grad_acc        = pagemtimes(obj.kernelFactor * sqrt(prod(obj.n_x)), 'ctranspose', grad_acc, 'none');
        % inverse transform back to physical space weights
        % inverse transform
        grad_acc        = ifft(ifft(ifft(grad_acc,[],3),[],4),[],5);%,'symmetric');
        grad_acc        = real(grad_acc) * sqrt(prod(obj.n_x));
        % permute to (n1,n2,n3,2,1)
        grad_acc        = permute(grad_acc, [3 4 5 1 2]); % n1,n2,n3,2,1
        % flatten to (2*n1*n2*n3,1)
        grad_acc        = grad_acc(:);
    end

    %% combine gradient of weight and data likelihood
    grad                = grad_vel(:) + grad_weights(:) + grad_acc(:);
    grad                = grad .* options.scale;

    fprintf('   [f,g] = HomogeneousGP.dataObjective(x) = %g took %0.2f s\n', f, toc(t_eval));

    %% return info for Hessian-vector product
    if nargout < 3
        return;
    end
    Hinfo               = pos;
    