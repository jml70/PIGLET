function KalmanGain = predictEnsembleKalman(obj, pos, target, targetEnsemble, targetNoise)
    % predict data (xm,um,tau(m)) at query points (xn,tau(n))
    % using Gaussian process regression with ensemble Kalman update
    %
    % Input:
    %   pos             (:,P)   spatial(&temporal) coordinates of P input points 
    %   target          (3,P)   target data at P input points
    %   targetEnsemble  (:,P,R) array containing R realisations of target data at P input points
    %   targetNoise     (1,1)   variance of noise in target data
    %
    % Output:
    %   targetWeights   (R,1)   weights of each ensemble member after Kalman update
    arguments
        obj             (1,1)   BaseGP
        pos             (3,:)   double
        target          (3,:)   double
        targetEnsemble  (:,:,:) double
        targetNoise     (1,1)   double
    end
    R   = size(targetEnsemble, 3); % number of ensemble members

    %% debug
    if ispc
        figure(100);
        clf;
        quiver3sc(pos(1,:), pos(2,:), pos(3,:), target(1,:), target(2,:), target(3,:), 5e-3, 'k');
        hold on;
        for t = 1 : R
            quiver3sc(pos(1,:), pos(2,:), pos(3,:), ...
                targetEnsemble(1,:,t), targetEnsemble(2,:,t), targetEnsemble(3,:,t), 5e-3);
        end
        axis equal tight xy;
        view(3);
    end
    
    %% solve for conditional mean process weights 
    % centred target data
    meanTarget      = mean(targetEnsemble, 3); % mean over ensemble members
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

    % find weights of each ensemble member by projecting K\y onto the ensemble fluctuations
    KalmanGain       = Z' * K_inv_y;