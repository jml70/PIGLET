function K = covarianceTensor(obj, X1, X2)
    % Compute kernel covariance: Phi1 * Sigma_w * Phi2'
    % X1, X2: [3 x N1], [3 x N2]
    arguments
        obj     (1,1)   IncompressibleGP
        X1      (3,:)   double
        X2      (3,:)   double
    end

    % size of input
    N1      = size(X1, 2);
    N2      = size(X2, 2);
    % design matrices
    Phi1    = obj.designMatrix(X1);    % [3N1 x 3M]
    Phi2    = obj.designMatrix(X2);    % [3N2 x 3M]
    % Kernel
    K       = (Phi1 * obj.L_w) * (obj.L_w' * Phi2');   % [3N1 x 3N2]
    % reshape into 4D tensor [3 x N1 x 3 x N2]
    K       = reshape(K, 3, N1, 3, N2);
end