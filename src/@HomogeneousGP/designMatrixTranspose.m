function weights = designMatrixTranspose(obj, query, u_at_X)
    % designMatrixTranspose
    % The flow field is represented by
    %       u(x) = Phi(x) * w
    % where Phi(x) is the design matrix (Fourier basis functions)
    % and w are the weights for each Fourier mode (Fourier coefficients)
    %
    % This function computes the inner product
    %   w   = Phi(x)'*u_at_X
    % and returns a set of weights w for each Fourier mode, given
    % the flow field u_at_X at query points
    %
    % Input
    %   u_at_X      (3,Q,T) array of velocity at query coordinates for each repeat
    %
    % Output:
    %   weights     (3,:,:,:,:)   double
    %              process weights for each Fourier mode
    arguments
        obj         (1,1)   HomogeneousGP
        query       (3,:)   double {mustBeReal}
        u_at_X      (3,:,:) double
    end

    %% check input sizes
    Q       = size(query,2);       % number of query points
    T       = size(u_at_X,3);      % number of repeats
    assert(size(u_at_X, 2) == Q, 'number of query points should match size of u_at_X');

    %% handle zero input case
    if Q == 0
        weights = zeros(3,T,obj.n_x(1),obj.n_x(2),obj.n_x(3));
        return;
    end

    %% conjugate pairs
    ik1p = [1 obj.n_x(1):-1:2];
    ik2p = [1 obj.n_x(2):-1:2];
    ik3p = [1 obj.n_x(3):-1:2];

    %% use NUFFT to evaluate at query points
    weights = zeros(3, T, obj.n_x(1), obj.n_x(2), obj.n_x(3));
    for t = 1 : T
        % compute nufft of test function at query points
        weights_t = finufft3grid(u_at_X(:,:,t)', ... % f, Q x 3
                    query', ... % x, Q x 3
                    obj.n_x, obj.domainSize, obj.nufft_tolerance);
        % weights_t is n_x(1) x n_x(2) x n_x(3) x 3 array, 
        % permute to   3 x 1 x n_x(1) x n_x(2) x n_x(3)
        weights_t = permute(weights_t, [4 5 1 2 3]); % 3,1,n1,n2,n3
        % enforce conjugate symmetry
        weights_t = 0.5*(weights_t + conj(weights_t(:,:,ik1p,ik2p,ik3p)));
        weights(:,t,:,:,:) = weights_t; % 3,1,n1,n2,n3
    end
    % correct for FFT normalisation
    weights = weights / prod(obj.n_x);
end