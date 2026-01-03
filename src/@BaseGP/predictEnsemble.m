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
    %  .targets         - target values of ensemble realisation sampled on inputs (optional)
    %  .targetWeights   - weights of target values in ensemble, e.g. acceleration field
    %  .input.pos       - position of inputs used to generate ensemble
    %  .input.vel       - target velocities used to generate ensemble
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
    assert(size(pos,1) == obj.inputDimension, 'Input position dimension does not match model input dimension.');
    assert(obj.timeDimension == false, 'Only single time correlation is supported.');
    % number of input and query points
    P               = size(pos,2);
    Q               = size(query,2);
    if Q==0
        query       = zeros(obj.inputDimension,0);
    end
    assert(size(query,1) == obj.inputDimension, 'Query position dimension does not match model input dimension.');

    R               = ensemble.size; % number of ensemble members

    %% evaluate target values at input points for each ensemble member
    if isfield(ensemble, 'targets')
        targetEnsemble = ensemble.targets;
        assert(isequal(size(ensemble.targets), [3 P ensemble.size]), ...
            'expected ensemble targets to be 3 x %d x %d', [P ensemble.size]);
    elseif isfield(ensemble, 'targetWeights')
        targetEnsemble  = obj.designMatrixProduct(ensemble.targetWeights, pos);
    else
        % if target ensemble is not provided, use same weights as velocity ensemble
        targetEnsemble = obj.designMatrixProduct(ensemble.weights, pos);
        warning('using velocity ensemble... did you mean to do this?')
    end
    meanTarget      = mean(targetEnsemble, 3); % mean over ensemble members

    %% debug
    if ispc
        figure(100);
        clf;
        quiver3sc(pos(1,:), pos(2,:), pos(3,:), target(1,:), target(2,:), target(3,:), 5e-3, 'k');
        hold on;
        for t = 1 : ensemble.size
            quiver3sc(pos(1,:), pos(2,:), pos(3,:), ...
                targetEnsemble(1,:,t), targetEnsemble(2,:,t), targetEnsemble(3,:,t), 5e-3);
        end
        axis equal tight xy;
        view(3);
    end
    
    %% solve for conditional mean process weights 
    % centred target data
    y               = target - meanTarget; % (3,P)
    y               = y(:);
    % sample covariance matrix is ZZ'
    Z               = (targetEnsemble - meanTarget) / sqrt(R-1); % (3,P,R)
    Z               = reshape(Z, 3*P, R);
    
    % increase the additive noise so that the variance of the innovation
    % matches the sample variance o
    innovationVariance        = mean(y.^2);
    ensembleInnovationVariance= mean((targetEnsemble-meanTarget).^2, 'all') + targetNoise;
    sigma2                    = max(targetNoise, innovationVariance - ensembleInnovationVariance);
    fprintf('   using acceleration noise variance %0.2f\n', sigma2);

    % compute K\y using Woodbury identity
    % K = ZZ' + I * sigma^2
    % where Z are the fluctuations of target values from the ensemble
    % we can efficiently compute K\y as follows:
    %   K\y = y/sigma^2 - Z (I + Z'Z/sigma^2)^(-1) (Z'y)/sigma^4
    % note that this involves the inversion of an R x R matrix, where R is
    % the number of ensemble members, which is much smaller than P
    % compute K \ y
    M               = speye(R) + (Z' * Z) / sigma2;
    K_inv_y         = y / sigma2 - Z * (M \ (Z'*y)) / sigma2^2;
    % check:does solution satisfy K*(K\y) = y?
    K_K_inv_y       = K_inv_y*sigma2 + Z*(Z'*K_inv_y);
    assert(norm(K_K_inv_y - y) < 1e-9*norm(y), 'uh oh')

    % sample array W of *fluctuating* weights
    % use the sample mean to compute fluctuations. this avoids bias in the
    % prediction due to poor convergence in the sample mean.
    % note factor of sqrt(R-1) so that 
    %   R_wz = W*Z' = sum_{k=1}{R} W_k Y_k' / (R-1)
    W                   = (ensemble.weights - mean(ensemble.weights,2)) / sqrt(R-1);
    % solve for conditional mean process weights 
    % mean update:
    %   mu_cond = mu + K_wy * K\y
    ensemble.meanWeights= ensemble.meanWeights + pagemtimes(W, Z' * K_inv_y);
    
    %% apply Matheron update rule to compute conditional ensemble weights
    targetEnsembleNoise=sqrt(sigma2)*randn(3,P,R);% add noise draws
    delta_y         = target - (targetEnsemble + targetEnsembleNoise); % (3,P,R)
    delta_y         = reshape(delta_y, 3*P, R);% flatten
    % compute K\delta_y
    K_inv_delta_y   = delta_y / sigma2 - Z * (M \ (Z'*delta_y)) / sigma2^2;
    % check:does solution satisfy K*(K\dy) = dy?
    K_K_inv_delta_y = K_inv_delta_y*sigma2 + Z*(Z'*K_inv_delta_y);
    assert(norm(K_K_inv_delta_y - delta_y) < 1e-9*norm(delta_y), 'uh oh')
    % update each ensemble member
    % w' = w + K_wy * K\delta_y
    ensemble.weights = ensemble.weights + pagemtimes(W, Z' * K_inv_delta_y);
    
    %% optionally, evaluate mean field
    if nargout > 1 && ~isempty(query)
        % use ensemble mean to reconstruct mean from weights
        velocity  = obj.designMatrixProduct(ensemble.meanWeights, query);
    end


