function [ensemble, velocity] = predictEnsemble(obj, query, pos, vel, acc, options)
    % predict data (xm,um,tau(m)) at query points (xn,tau(n))
    % using Gaussian process regression
    % subsequently, use a Kalman update method to incorporate acceleration information
    %
    % Input:
    %   query       (:,Q)   spatial(&temporal) coordinates of Q query points
    %   pos         (:,P)   spatial(&temporal) coordinates of P input points 
    %   vel         (3,P)   velocity sampled at each of P input points
    %   acc         (:,P)   acceleration sampled at each of P input points
    % Optional named parameters
    %   Robust          (1,1)   flag whether to use outlier rejection for robust regression
    %   RobustThreshold (1,1)   sigma-threshold at which to clip POD coefficients
    %   Uncertainty     (1,1)   flag to compute uncertainy
    %   EnsembleTraining(1,1)   flag to update training data
    %   EnsembleSize    (1,1)   number of realisations to generate if requested
    %   GenerateEnsemble (1,1)  flag to generate ensemble of realisations of the process weights
    % Output:
    %   a structure containing the following fields
    %   velocity    (3,Q)   GPR prediction of feature data at Q query points
    %   uncertainty (3,Q)   uncertainty in reconstruction, if requested
    %   vel_noise   (1,P)   array with estimate of noise on each measured velocity input
    %   vel_noise_var (1,1) mean square noise estimate in velocity input
    %   outlier     (1,P)   array with flag indicating outliers
    %   options     (1,1)   structure containing summary of optional input arguments
    %   ensemble   (1,1)    structure containing ensemble of realisations of the process weights, if requested
    
    arguments
        obj         (1,1)   BaseGP
        query       (:,:)   double
        pos         (:,:)   double
        vel         (:,:)   double
        acc         (:,:)   double = [] % optional acceleration input
        options.ApproximateKernel   (1,1) = false;  % use approximate method to evaluate input kernel
        options.Uncertainty         (1,1) = false;  % compute uncertainty
        options.GenerateEnsemble    (1,1) = false;  % generate ensemble of realisations of the process weights
        options.EnsembleSize        (1,1) = obj.ensembleSize; % number of realisations to generate
        options.EnsembleTraining    (1,1) = false;  % update training data with conditional ensemble
        options.EnsembleUncertainty (1,1) = false;  % compute uncertainty from ensemble
        options.EnsembleDatastore   (1,:) = [];     % path to datastore for storing ensemble realisations as tall array
        options.Robust              (1,1) = false;  % use robust estimation using leave-one-out cross-validation
        options.RobustThreshold     (1,1) = 4;      % z-score threshold for outlier detection using LOO-CV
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


