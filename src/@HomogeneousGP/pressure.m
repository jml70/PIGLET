function p_at_X = pressure(obj, weights, query)
    % evaluate the pressure field at query points from process weights
    %
    % Input:
    %   weights     (3,T,n1,n2,n3) double
    %               process weights for each Fourier mode
    %   query       (3,Q) double
    %               spatial coordinates of Q query points
    % Output:
    %   p           (Q,T) double
    %               pressure field at query points
    arguments
        obj         (1,1)       HomogeneousGP
        weights     (3,:,:,:,:) double 
        query       (3,:)       double {mustBeReal}
    end
    Q           = size(query,2); % number of query points
    T           = size(weights,2); % number of realisations
    assert(isequal(size(weights), [3, T, obj.n_x]), ...
        'size of weights should be (3,%d,%d,%d,%d)', T, obj.n_x(1), obj.n_x(2), obj.n_x(3));
    
    %% compute pressure in Fourier space
    pweights    = obj.pressureField(weights); % (n1,n2,n3,T)

    %% evaluate at query points using NUFFT
    p_at_X      = finuift3grid(obj.k1vec, obj.k2vec, obj.k3vec, ...
                    pweights, ...
                    query', ...
                    obj.nufft_tolerance); % Q x T
