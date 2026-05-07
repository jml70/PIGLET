function Hv = dataObjectiveHessianProduct(obj, pos, v)
    % compute Hessian-vector product for the data objective, i.e. the 
    % second derivative of the data objective with respect to the weights
    % applied to a vector v. This is used in the conjugate gradient method
    % for solving linear systems involving the Hessian of the data objective.
    % 
    % The data objective is the negative log-likelihood of the observed data
    % given the weights, plus a Gaussian prior on the weights. Specifically:
    % 
    %   f = 1/2 * w'*w + 1/(2*sigma^2) * sum((vel - designMatrixProduct(weights, pos)).^2, 'all')
    %
    % where
    %   weights = pagemtimes(obj.kernelFactor * sqrt(prod(obj.n_x)), obj.toProcessWeights(weightvec))
    %   sigma^2 = obj.noiseVariance
    %
    % Input:
    %   pos     (3,P)       positions of data points
    %   v       (N,T)       vector (or matrix) to apply the Hessian to
    %
    % Output:
    %   Hv      (N,T)       result Hessian-vector product H*v
    arguments
        obj         (1,1)       HomogeneousGP
        pos         (3,:)       double {mustBeReal}
        v           (:,:)       double {mustBeReal}
    end
    T                   = size(v,2); % number of columns of the matrix v
    assert(size(v,1) == 3*prod(obj.n_x), ...
        'size(v) should be (%d,%d)', 3*prod(obj.n_x), T);

    %% first Hessian term: identity from the Gaussian prior on the weights
    Hv_prior            = v; % identity term from Gaussian prior on weights

    %% evaluate the contribution from the data likelihood term
    % the contribution from the data likelihood term is like
    %   H = L' * Phi' * Phi * L
    % where L is the linear operator that maps from normalised weights to to standard weights
    % and Phi is the linear operator that maps from weights to modelled velocities at the data points
    % the contribution to the Hessian-vector product is then
    %   Hv = L' * Phi' * Phi * L * v
    % we can evaluate this efficiently using the design matrix product and its transpose, without explicitly forming
    % the Hessian matrix.
    Hv                  = obj.toTensorWeights(v, 'Normalised', true); % 3,T,n1,n2,n3
    Hv                  = obj.designMatrixProduct(Hv, pos); % 3,T
    Hv                  = obj.designMatrixTranspose(pos, Hv); % 3,T,n1,n2,n3
    Hv                  = pagemtimes(obj.kernelFactor * sqrt(prod(obj.n_x)), 'ctranspose', Hv, 'none'); % 3,T,n1,n2,n3
    Hv                  = obj.toVectorWeights(Hv); % 3*prod(obj.n_x),T
    Hv                  = Hv / obj.noiseVariance; % scale by noise variance

    Hv                  = Hv + Hv_prior; % add prior contribution