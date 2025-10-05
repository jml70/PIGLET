function u_at_X = designMatrixProduct(obj, weights, query)
    % designMatrixProduct   
    %   Evaluate flow field at query points from weights
    %   The flow field is represented by
    %       u(x) = Phi(x) * w
    %   where Phi(x) is the design matrix (Fourier basis functions)
    %   and w are the weights for each Fourier mode (Fourier coefficients)
    %
    % This function computes u(x) at the query points for given weights
    %
    % Input
    %   weights     (3,T,n_x(1),n_x(2),n_x(3)) double
    %               process weights for each Fourier mode
    %               optionally, there are T different sets of weights
    %               (e.g. from an ensemble)
    %   query       (3, Q)  coordinates of query points
    %
    % Output:
    %   u_at_X      (3,Q,T) array of velocity at query coordinates for each repeat
    arguments
        obj         (1,1)       HomogeneousGP
        weights     (3,1,:,:,:,:)   double {mustBeReal,mustBeNonempty}
        query       (3,:)       double {mustBeReal}
    end

    %% check input sizes
    Q       = size(query,2);        % number of query points
    T       = size(weights,2);      % number of repeats
    assert(size(weights,3) == obj.n_x(1), 'size(weights,3) should match length(obj.x1vec)');
    assert(size(weights,4) == obj.n_x(2), 'size(weights,4) should match length(obj.x2vec)');
    assert(size(weights,5) == obj.n_x(3), 'size(weights,5) should match length(obj.x3vec)');

    %% use NUFFT to evaluate at query points
    weights = permute(weights, [3 4 5 1 2]); % n_x(1),n_x(2),n_x(3),3,T
    weights = reshape(weights, obj.n_x(1), obj.n_x(2), obj.n_x(3), 3*T); % n_x(1),n_x(2),n_x(3),3*T
    u_at_X  = finuift3grid(obj.k1vec, obj.k2vec, obj.k3vec, ...
                weights, ...
                -query', ...
                obj.nufft_tolerance); % Q x 3*T
    u_at_X  = reshape(u_at_X, Q, 3, T); % Q x 3 x T
    u_at_X  = permute(u_at_X, [2 1 3]); % 3 x Q x T
end