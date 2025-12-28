function [ensemble, velocity] = predictEnsemble(obj, pos, target, targetNoise, ensemble, query)
    % predictEnsemble
    %  Predicts the output using an ensemble of realisations from a Gaussian
    %  Process model.
    %
    % Input:
    % obj           - A BaseGP object.
    % pos           - The position input data (3,P).
    % target        - The target input data (3,P).
    % targetNoise   - Noise in the target data (scalar)
    % ensemble      - structure containing ensemble information:
    %  .meanWeights     - mean of ensemble realisations
    %  .weights         - weights of ensemble realisations e.g. velocity field
    %  .targetWeights   - weights of target values in ensemble, e.g. acceleration field
    %  .size            - number of realisations in the ensemble
    % Optional input arguments:
    %   query       - (N,Q) double   query points where prediction is made
    %
    % Output:
    %   ensemble   (1,1)    structure containing updated ensemble of realisations 
    %                       of the conditional process weights
    %   velocity    (3,Q)    predicted velocity at query points (if specified)
    
    arguments
        obj         (1,1)   BaseGP
        pos         (:, :)  double
        target      (3, :)  double
        targetNoise (1,1)   double {mustBeNonnegative}
        ensemble    (1,1)   struct
        query       (:, :)  double = []
    end
    assert(size(pos,2) == obj.inputDimension, 'Input position dimension does not match model input dimension.');
    assert(obj.timeDimension == false, 'Only single time correlation is supported.');
    % number of input and query points
    P               = size(pos,2);
    Q               = size(query,2);
    if Q==0
        query       = zeros(obj.inputDimension,0);
    end
    assert(size(query,1) == obj.inputDimension, 'Query position dimension does not match model input dimension.');

    R               = ensemble.size; % number of ensemble members

    %% if target ensemble is not provided, use same weights as velocity ensemble
    if ~isfield(ensemble, 'targetWeights') || isempty(ensemble.targetWeights)
        ensemble.targetWeights = ensemble.weights;
    end

    %% evaluate target values at input points for each ensemble member
    targetEnsemble  = obj.designMatrixProduct(ensemble.targetWeights, pos);
    meanTarget      = mean(targetEnsemble, 3); % mean over ensemble members

    %% solve for conditional mean process weights 
    % centred target data
    y               = target - meanTarget; % (3,P)
    y               = y(:);
    % sample covariance matrix is ZZ'
    Z               = (targetEnsemble - meanTarget) / sqrt(R-1); % (3,P,R)
    Z               = reshape(Z, 3*P, R);

    % compute K\y using Woodbury identity
    % K = ZZ' + I * sigma^2
    % where Z are the fluctuations of target values from the ensemble
    % we can efficiently compute K\y as follows:
    %   K\y = y/sigma^2 - Z (I + Z'Z/sigma^2)^(-1) (Z'y)/sigma^4
    % note that this involves the inversion of an R x R matrix, where R is
    % the number of ensemble members, which is much smaller than P
    % compute K \ y
    sigma2          = targetNoise;
    M               = speye(R) + (Z' * Z) / sigma2;
    K_inv_y         = y / sigma2 - Z * (M \ (Z'*y)) / sigma2^2;

    % solve for conditional mean process weights 
    % mean update:
    %   mu_cond = mu - K_wy * K\y
    K_inv_y         = Z' * K_inv_y / sqrt(R-1);
    ensemble.meanWeights= ensemble.meanWeights - pagemtimes(ensemble.weights, K_inv_y);
    
    %% apply Matheron update rule to compute conditional ensemble weights
    delta_y         = target - targetEnsemble; % (3,P,R)
    delta_y         = reshape(delta_y, 3*P, R);% flatten
    % compute K\delta_y
    K_inv_delta_y   = delta_y / sigma2 - Z * (M \ (Z'*delta_y)) / sigma2^2;
    % compute Z' * K\delta_y / sqrt(R-1)
    K_inv_delta_y   = Z' * K_inv_delta_y / sqrt(R-1);
    % update each ensemble member
    % w' = w - K_wy * K\delta_y
    ensemble.weights = pagemtimes(ensemble.weights, K_inv_delta_y);

    ensemble        = rmfield(ensemble, 'targetWeights'); 

    %% optionally, evaluate mean field
    if nargout > 1 && ~isempty(query)
        % use ensemble mean to reconstruct mean from weights
        velocity  = obj.designMatrixProduct(ensemble.meanWeights, query);
    end


