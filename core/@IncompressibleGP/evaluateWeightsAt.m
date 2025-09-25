function vel = evaluateWeightsAt(obj, weights, pos)
    % evaluate the weights vector to return the velocity field
    % at specified query positions pos
    % 
    % Input:
    %   obj         (1,1)   IsotropicGP
    %   weights     (3M,T)  weights vector (optionally, matrix with T realisations of weights)
    %   pos         (3,P)   positions at which to evaluate the velocity field
    % 
    % Output:
    %   vel         (3,P,T) velocity field at specified positions
    arguments
        obj         (1,1)   IncompressibleGP
        weights     (:,:)   double
        pos         (3,:)   double
    end
    %% check input dimensions
    M       = size(obj.centers, 2); % number of RBF kernel centers
    assert(size(weights,1) == 3*M, ...
        'Weights vector has incorrect size. Expected %d rows, got %d.', ...
        3*M, size(weights,1));
    [~, P] = size(pos);
    [~, T] = size(weights);

    %% evaluate velocity field at query positions
    Phi     = obj.designMatrix(pos); % [3P x 3M]
    vel     = reshape(Phi * weights, 3, P, T); % [3 x P x T]
end