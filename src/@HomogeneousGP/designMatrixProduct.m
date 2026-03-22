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
    %   weights     (:,T) double
    %               process weights for each Fourier mode
    %               optionally, there are T different sets of weights
    %               (e.g. from an ensemble)
    %   query       (3, Q)  coordinates of query points
    %
    % Output:
    %   u_at_X      (3,Q,T) array of velocity at query coordinates for each repeat
    arguments
        obj         (1,1)   HomogeneousGP
        weights     (3,:,:,:,:)   double
        query       (3,:)   double {mustBeReal}
    end

    %% check input sizes
    Q       = size(query,2);        % number of query points
    T       = size(weights,2);      % number of repeats
    assert(isequal(size(weights), [3, T, obj.n_x]), ...
        'size of weights should be (3,%d,%d,%d,%d)', T, obj.n_x(1), obj.n_x(2), obj.n_x(3));

    %% enforce conjugate symmetry
    % should not be required since finuift3grid returns only real part of
    % transform...
    % ik1p = [1 obj.n_x(1):-1:2];
    % ik2p = [1 obj.n_x(2):-1:2];
    % ik3p = [1 obj.n_x(3):-1:2];
    % weights = 0.5*(weights + conj(weights(:,:,ik1p,ik2p,ik3p)));

    %% use NUFFT to evaluate at query points
    weights = permute(weights, [3 4 5 1 2]); % n_x(1),n_x(2),n_x(3),3,T
    % avoid out-of-memory errors
    maxT    = 1;%feature('numcores')*(isunix+1);
    t0      = 1 : maxT : T;
    n_chunk = length(t0);
    u_at_X  = cell(1,1,n_chunk);
    for c = 1 : n_chunk
        %weights = reshape(weights, obj.n_x(1), obj.n_x(2), obj.n_x(3), 3*T); % n_x(1),n_x(2),n_x(3),3*T
        tt  = t0(c):min(T, t0(c)+maxT-1);
        wchunk   = reshape(weights(:,:,:,:,tt), obj.n_x(1), obj.n_x(2), obj.n_x(3), []);

        u_at_X{c} = finuift3grid(obj.k1vec, obj.k2vec, obj.k3vec, ...
                    wchunk, ...
                    query', ...
                    obj.nufft_tolerance); % Q x 3*T
        u_at_X{c} = reshape(u_at_X{c}, Q, 3, length(tt)); % Q x 3 x T
        u_at_X{c} = permute(u_at_X{c}, [2 1 3]); % 3 x Q x T
    end
    u_at_X   = cell2mat(u_at_X);
end