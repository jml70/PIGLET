function addTrainingData(obj, pos, vel, K, K_noise, K_U, K_S)
    % addTrainingData
    % 
    % adds observations to update the estimate of model hyperparameters 
    % the covariance kernel
    %   Kuu = K(pos(:,i), pos(:,j)) + Knoise
    % is provided in terms of its eigendecomposition
    %   Kuu = K_U * K_S * K_U'
    % 
    % Input parameters:
    %   pos         (1,M)   cell array, each entry contains:
    %       [3,P(m)] double: spatial coordinates of P(m) points at time tau(m)
    %   vel         (1,M)   cell array, each entry contains:
    %       [3,P(m)] double: velocity sampled at each of P(m) points
    %   K_U         (3*prod(P),n_modes) eigenvectors of velocity covariance kernel
    %   K_S         (n_modes,n_modes) eigenvalues of covariance kernel
    error('not implemented in base class')
end