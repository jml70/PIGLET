function initialiseKernel(obj, targetVariance)
    % initialise the covariance model for Sigma_w
    % using a white noise field with variance targetVariance
    arguments
        obj             (1,1)   IncompressibleGP
        targetVariance  (1,1)   double {mustBePositive} = 1.0
    end

    % pick a point at the center of the domain
    centroid= mean(obj.centers, 2);
    M       = size(obj.centers, 2);
    obj.L_w = eye(obj.spatialDimension * M);
    K00     = obj.kernelCovariance(centroid, centroid);
    scale   = targetVariance / mean(diag(K00));
    obj.L_w = obj.L_w * sqrt(scale);
end
